use crate::{
    Query, cosine,
    elastic::Lists,
    graph::Neighbor,
    index::{Engine, Source, frequencies},
    profile::{Phases, Timer},
    regional, terms,
    topology::Route,
    walk::{self, RouteConfig, WalkConfig},
};
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use rusqlite::OptionalExtension;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Strategy {
    Bm25,
    Exact,
    Global,
    Regional,
    /// Global rescue, the persisted HNSW graph, and the reranker, without the regional scan.
    Hybrid,
    #[value(skip)]
    Elasticsearch,
}

impl Strategy {
    /// Regional and hybrid search take their lexical list from the in-memory global rescue.
    pub fn uses_rescue(self) -> bool {
        matches!(self, Self::Regional | Self::Hybrid)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SearchConfig {
    pub limit: usize,
    pub depth: usize,
    pub graph_width: usize,
    pub max_regions: usize,
    pub max_chunks: usize,
    pub max_postings: usize,
    pub rescue: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rescue_max_scored: Option<usize>,
    /// Run the global keyword rescue on at most this many query terms, the ones in the
    /// fewest passages. Reranker coverage still uses every term. Unset uses all terms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rescue_max_terms: Option<usize>,
    /// Scan regions with int8 vectors and re-score this many best candidates exactly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regional_rescore: Option<usize>,
    /// Best-scoring leaf regions seeded into routing (default 2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing_entries: Option<usize>,
    /// Add this many nearest passages from the persisted global HNSW graph to
    /// the regional dense list (searched with `graph_width`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_candidates: Option<usize>,
    pub routing_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regional_rerank: Option<RegionalRerank>,
    /// Regional or hybrid reranker weights for queries that look like identifiers
    /// (see [`looks_like_identifier`]). Unset uses `regional_rerank` for every query.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifier_rerank: Option<RegionalRerank>,
    /// Reranker weights for Elasticsearch candidate lists. Unset keeps the default,
    /// so a control can give Elasticsearch the same reranker as regional search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elastic_rerank: Option<RegionalRerank>,
    /// Instant (RFC 3339) that Palace scoring resolves time words and recency against.
    /// Unset uses the clock. A replayed benchmark passes the question date here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub palace_now: Option<String>,
    /// Regional or hybrid search: after reranking, walk passage links from the top hits
    /// (see [`crate::walk`]). Needs `loci links-build`. Unset leaves the ranking unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub walk: Option<WalkConfig>,
    /// Regional or hybrid search: after reranking (and the walk, when set), re-rank by
    /// routes, a top hit and a passage one link from it scored as one unit (see
    /// [`crate::walk::RouteConfig`]). Needs `loci links-build`. Unset leaves the ranking
    /// unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<RouteConfig>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RegionalRerank {
    pub coverage: f64,
    pub cosine: f64,
    pub fusion: f64,
}

impl Default for RegionalRerank {
    fn default() -> Self {
        Self {
            coverage: 0.65,
            cosine: 0.25,
            fusion: 0.10,
        }
    }
}

impl RegionalRerank {
    fn validate(self) -> Result<()> {
        let weights = [self.coverage, self.cosine, self.fusion];
        ensure!(
            weights
                .into_iter()
                .all(|weight| (0.0..=1.0).contains(&weight))
                && (weights.into_iter().sum::<f64>() - 1.0).abs() <= 1e-9,
            "regional reranker weights must be in [0, 1] and sum to 1"
        );
        Ok(())
    }

    pub(crate) fn score(self, coverage: f64, cosine: f64, fusion: f64) -> f64 {
        self.coverage * coverage + self.cosine * cosine + self.fusion * fusion * 30.0
    }
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            limit: 100,
            depth: 200,
            graph_width: 256,
            max_regions: 12,
            max_chunks: 6_000,
            max_postings: 60_000,
            rescue: 40,
            rescue_max_scored: None,
            rescue_max_terms: None,
            regional_rescore: None,
            routing_entries: None,
            graph_candidates: None,
            routing_ms: 0,
            regional_rerank: None,
            identifier_rerank: None,
            elastic_rerank: None,
            palace_now: None,
            walk: None,
            route: None,
        }
    }
}

impl SearchConfig {
    /// Hybrid search with the settings frozen on HotpotQA and FiQA development queries:
    /// 150 graph candidates at width 128, 60 rescue hits from the 8 rarest query terms, and
    /// the 8% coverage, 92% cosine reranker over 200 candidates.
    pub fn hybrid(limit: usize) -> Self {
        Self {
            limit,
            depth: limit.max(200),
            graph_width: 128,
            rescue: 60,
            rescue_max_scored: Some(256_000),
            rescue_max_terms: Some(8),
            graph_candidates: Some(150),
            regional_rerank: Some(RegionalRerank {
                coverage: 0.08,
                cosine: 0.92,
                fusion: 0.0,
            }),
            // An exact code or ticket number may embed poorly; let its keyword match lead.
            identifier_rerank: Some(RegionalRerank::default()),
            ..Self::default()
        }
    }

    /// [`SearchConfig::hybrid`] plus the palace walk frozen on HotpotQA dev queries
    /// (`runs/walk/frozen-walk.json`): out-links of the top 5 hits, ambiguous titles resolved
    /// to the seed's place, the 8 best per seed,
    /// gated bonus weight 0.1, no protected prefix. Needs `loci links-build`.
    pub fn hybrid_walk(limit: usize) -> Self {
        Self {
            walk: Some(WalkConfig {
                seeds: 5,
                per_seed: 8,
                max_walked: 200,
                lambda: 0.1,
                protect: 0,
                incoming: false,
                variant: crate::walk::WalkVariant::Disambiguate,
            }),
            ..Self::hybrid(limit)
        }
    }

    /// [`SearchConfig::hybrid`] plus route scoring frozen on HotpotQA dev queries
    /// (`runs/walk/frozen-route.json`): the Phase 1 walk over plain links, then routes from
    /// the top 3 hits, 2 partners each, link weight 0.2, margin 0.05, no residual term,
    /// score-max merge, first hit protected. Needs `loci links-build`.
    pub fn hybrid_route(limit: usize) -> Self {
        Self {
            walk: Some(WalkConfig {
                seeds: 5,
                per_seed: 8,
                max_walked: 200,
                lambda: 0.1,
                protect: 0,
                incoming: false,
                variant: crate::walk::WalkVariant::Links,
            }),
            route: Some(RouteConfig {
                seeds: 3,
                partners: 2,
                residual: 0.0,
                link: 0.2,
                margin: 0.05,
                protect: 1,
                merge: crate::walk::RouteMerge::Max,
                variant: crate::walk::WalkVariant::Links,
            }),
            ..Self::hybrid(limit)
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.limit > 0 && self.limit <= self.depth,
            "require 0 < limit <= depth"
        );
        ensure!(self.depth <= i64::MAX as usize, "depth too large");
        ensure!(
            self.graph_width > 0
                && self.max_regions > 0
                && self.max_chunks > 0
                && self.max_postings > 0,
            "work budgets must be positive"
        );
        ensure!(
            self.rescue <= self.depth,
            "rescue depth exceeds candidate depth"
        );
        ensure!(
            self.rescue_max_scored
                .is_none_or(|budget| budget >= self.rescue && budget > 0),
            "bounded rescue must allow at least the configured number of rescue hits"
        );
        ensure!(
            self.regional_rescore
                .is_none_or(|rescore| rescore >= self.depth),
            "regional re-scoring must keep at least the candidate depth"
        );
        ensure!(
            self.rescue_max_terms.is_none_or(|cap| cap > 0),
            "rescue_max_terms must be positive"
        );
        ensure!(
            self.routing_entries.is_none_or(|entries| entries > 0),
            "routing needs at least one entry region"
        );
        ensure!(
            self.graph_candidates.is_none_or(|count| count > 0),
            "graph candidates must be positive"
        );
        ensure!(
            self.palace_now
                .as_deref()
                .is_none_or(|now| crate::palace::parse_timestamp(now).is_some()),
            "palace_now must be an RFC 3339 timestamp"
        );
        for weights in [
            self.regional_rerank,
            self.identifier_rerank,
            self.elastic_rerank,
        ]
        .into_iter()
        .flatten()
        {
            weights.validate()?;
        }
        if let Some(walk) = &self.walk {
            walk.validate()?;
        }
        if let Some(route) = &self.route {
            route.validate()?;
        }
        Ok(())
    }
}

#[derive(Default, Debug, Serialize)]
pub struct Work {
    pub regions_expanded: usize,
    pub regional_postings_read: usize,
    pub regional_chunks_scored: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub global_rescue_chunks_scored: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub global_rescue_budget_hit: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regional_or_rescue_chunks_scored: Option<usize>,
    pub vector_comparisons: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rescored_vector_comparisons: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_vector_comparisons: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elasticsearch_took_ms: Option<u64>,
    pub routing_comparisons: usize,
    pub global_lexical_returned: usize,
    pub rerank_vector_comparisons: usize,
    /// Top hits the palace walk started from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub walk_seeds: Option<usize>,
    /// Links or region members the walk read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub walk_edges_read: Option<usize>,
    /// Passages the walk added to the reranked list.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub walk_added: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct SearchResult {
    pub strategy: Strategy,
    pub hits: Vec<Hit>,
    pub candidates: Vec<String>,
    pub lexical_rescue_only_candidates: Vec<String>,
    pub expanded: Vec<Route>,
    pub stop_reason: &'static str,
    pub work: Work,
}

#[derive(Debug, Serialize)]
pub struct Hit {
    #[serde(flatten)]
    pub source: Source,
    pub score: f64,
    pub lexical_rank: Option<usize>,
    pub vector_rank: Option<usize>,
    pub global_lexical_rank: Option<usize>,
    /// Rank among the global HNSW graph's nearest passages, when that source ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_rank: Option<usize>,
    pub routes: Vec<Route>,
    /// The hit the palace walk reached this passage from, when it was walked to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub walked_from: Option<String>,
}

#[derive(Clone, Copy, Default)]
struct Candidate {
    lexical: Option<usize>,
    vector: Option<usize>,
    rescue: Option<usize>,
}

impl Candidate {
    fn fusion(&self) -> f64 {
        let reciprocal = |rank: usize| 1.0 / (60 + rank) as f64;
        let lexical = self.lexical.into_iter().chain(self.rescue).min();
        lexical.into_iter().chain(self.vector).map(reciprocal).sum()
    }
}

pub(crate) fn search(
    engine: &Engine,
    query: &Query,
    vector: &[f32],
    strategy: Strategy,
    config: &SearchConfig,
) -> Result<SearchResult> {
    search_with(engine, query, vector, strategy, config, None, None, None)
}

/// Regional or hybrid search restricted to the passages `allow` admits.
pub(crate) fn search_filtered(
    engine: &Engine,
    query: &Query,
    vector: &[f32],
    strategy: Strategy,
    config: &SearchConfig,
    allow: &[bool],
) -> Result<SearchResult> {
    ensure!(
        allow.len() == engine.ids.len(),
        "the filter must cover every passage"
    );
    search_with(
        engine,
        query,
        vector,
        strategy,
        config,
        None,
        Some(allow),
        None,
    )
}

pub(crate) fn profile_search(
    engine: &Engine,
    query: &Query,
    vector: &[f32],
    strategy: Strategy,
    config: &SearchConfig,
    phases: &mut Phases,
) -> Result<SearchResult> {
    search_with(
        engine,
        query,
        vector,
        strategy,
        config,
        None,
        None,
        Some(phases),
    )
}

pub(crate) fn search_external(
    engine: &Engine,
    query: &Query,
    vector: &[f32],
    config: &SearchConfig,
    lists: Lists,
) -> Result<SearchResult> {
    search_with(
        engine,
        query,
        vector,
        Strategy::Elasticsearch,
        config,
        Some(lists),
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_with(
    engine: &Engine,
    query: &Query,
    vector: &[f32],
    strategy: Strategy,
    config: &SearchConfig,
    external: Option<Lists>,
    allow: Option<&[bool]>,
    mut profile: Option<&mut Phases>,
) -> Result<SearchResult> {
    ensure!(
        allow.is_none() || strategy.uses_rescue(),
        "only regional and hybrid search accept a passage filter"
    );
    let query_terms = terms(&query.text).collect::<BTreeSet<_>>();
    let mut work = Work::default();
    let mut expanded = Vec::new();
    let mut routes = regional::Routes::default();
    let mut stop_reason = "complete";
    let mut rescue_scores = None;
    let mut graph_ranks = HashMap::new();
    // Hybrid search's candidate lists: the graph neighbours, then the keyword rescue.
    let mut hybrid_nearest = None;
    if strategy == Strategy::Hybrid {
        let count = config
            .graph_candidates
            .ok_or_else(|| anyhow::anyhow!("hybrid search needs graph_candidates"))?;
        let timer = Timer::start(&profile, "graph");
        let (graph, comparisons) = engine.nearest_dense(vector, count, config.graph_width);
        work.graph_vector_comparisons = Some(comparisons);
        // A filtered search keeps only admitted graph neighbours (post-filtering).
        let mut nearest = graph
            .into_iter()
            .filter(|hit| allow.is_none_or(|allow| allow[hit.id]))
            .collect::<Vec<_>>();
        for (rank, hit) in nearest.iter().enumerate() {
            graph_ranks.insert(hit.id, rank + 1);
        }
        nearest.sort_unstable_by(|a, b| b.cmp(a));
        nearest.truncate(config.depth);
        timer.finish(&mut profile);
        hybrid_nearest = Some(nearest);
    }
    let timer = Timer::start(&profile, "rescue");
    let global_lexical = match strategy {
        Strategy::Bm25 | Strategy::Global => engine.lexical(&query_terms, config.depth)?,
        Strategy::Regional | Strategy::Hybrid => {
            let index = engine.regional_index();
            // Keep only the rarest terms for the keyword rescue when the query is long.
            let rescue_terms = match config.rescue_max_terms {
                Some(cap) if query_terms.len() > cap => {
                    let mut ranked = query_terms
                        .iter()
                        .map(|term| (index.document_frequency(term), term))
                        .collect::<Vec<_>>();
                    ranked.sort_unstable();
                    ranked
                        .into_iter()
                        .take(cap)
                        .map(|(_, term)| term.clone())
                        .collect::<BTreeSet<_>>()
                }
                _ => query_terms.clone(),
            };
            let rescue = index.rescue_filtered(
                engine,
                &rescue_terms,
                config.rescue,
                config.rescue_max_scored,
                allow,
            )?;
            work.global_rescue_chunks_scored = rescue.scores.as_ref().map(|scores| scores.count);
            work.global_rescue_budget_hit = config.rescue_max_scored.map(|_| rescue.budget_hit);
            rescue_scores = rescue.scores;
            rescue.ranked
        }
        Strategy::Exact => Vec::new(),
        Strategy::Elasticsearch => external
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Elasticsearch lists are required"))?
            .lexical
            .clone(),
    };
    timer.finish(&mut profile);
    work.global_lexical_returned = global_lexical.len();
    let hybrid = matches!(
        strategy,
        Strategy::Regional | Strategy::Hybrid | Strategy::Global | Strategy::Elasticsearch
    );
    let timer = Timer::start(&profile, "weights");
    let weights = if hybrid {
        coverage_weights(engine, &query_terms)?
    } else {
        BTreeMap::new()
    };
    timer.finish(&mut profile);
    let mut candidates = BTreeMap::<usize, Candidate>::new();
    for (rank, &id) in global_lexical.iter().enumerate() {
        let candidate = candidates.entry(id).or_default();
        if strategy.uses_rescue() {
            candidate.rescue = Some(rank + 1);
        } else {
            candidate.lexical = Some(rank + 1);
        }
    }
    let nearest = match strategy {
        Strategy::Bm25 => Vec::new(),
        Strategy::Exact => {
            work.vector_comparisons = engine.ids.len();
            engine.exact(vector, config.depth)
        }
        Strategy::Global => {
            let (nearest, comparisons) = engine.nearest(vector, config.depth, config.graph_width);
            work.vector_comparisons = comparisons;
            nearest
        }
        Strategy::Elasticsearch => {
            let lists = external.expect("external rankings validated");
            work.elasticsearch_took_ms = Some(lists.took_ms);
            lists
                .vector
                .into_iter()
                .map(|id| Neighbor {
                    id,
                    similarity: 0.0,
                })
                .collect()
        }
        Strategy::Hybrid => hybrid_nearest.take().expect("hybrid graph ran above"),
        Strategy::Regional => {
            let selection = regional::select(
                engine,
                vector,
                config,
                &weights,
                rescue_scores.as_ref(),
                allow,
                &mut work,
                &mut profile,
            );
            stop_reason = selection.stop_reason;
            expanded = selection.expanded;
            routes = selection.routes;
            for (rank, id) in selection.lexical.into_iter().enumerate() {
                candidates.entry(id).or_default().lexical = Some(rank + 1);
            }
            let mut nearest = selection.nearest;
            if let Some(count) = config.graph_candidates {
                let timer = Timer::start(&profile, "graph");
                let (graph, comparisons) = engine.nearest_dense(vector, count, config.graph_width);
                work.graph_vector_comparisons = Some(comparisons);
                let regional = nearest.iter().map(|hit| hit.id).collect::<HashSet<_>>();
                // A filtered search keeps only admitted graph neighbours (post-filtering).
                let graph = graph
                    .into_iter()
                    .filter(|hit| allow.is_none_or(|allow| allow[hit.id]));
                for (rank, hit) in graph.enumerate() {
                    graph_ranks.insert(hit.id, rank + 1);
                    if !regional.contains(&hit.id) {
                        nearest.push(hit);
                    }
                }
                nearest.sort_unstable_by(|a, b| b.cmp(a));
                nearest.truncate(config.depth);
                timer.finish(&mut profile);
            }
            nearest
        }
    };
    for (rank, hit) in nearest.iter().enumerate() {
        candidates.entry(hit.id).or_default().vector = Some(rank + 1);
    }
    let mut fused = candidates.into_iter().collect::<Vec<_>>();
    fused.sort_unstable_by(|(a_id, a), (b_id, b)| {
        b.fusion().total_cmp(&a.fusion()).then(a_id.cmp(b_id))
    });
    let overflow = fused.split_off(fused.len().min(config.depth));
    // Reserve reranker slots for rescue hits even when both local lists agree.
    if strategy.uses_rescue() {
        let rescue = global_lexical.iter().copied().collect::<BTreeSet<_>>();
        for candidate in overflow.into_iter().filter(|(id, _)| rescue.contains(id)) {
            let replace = fused
                .iter()
                .rposition(|(id, _)| !rescue.contains(id))
                .expect("rescue fits within depth");
            fused.remove(replace);
            fused.push(candidate);
        }
    }
    let candidate_ids: Vec<String> = fused
        .iter()
        .map(|(id, _)| engine.ids[*id].clone())
        .collect();
    let lexical_rescue_only_candidates = fused
        .iter()
        .filter(|(_, signal)| {
            signal.rescue.is_some() && signal.lexical.is_none() && signal.vector.is_none()
        })
        .map(|(id, _)| engine.ids[*id].clone())
        .collect();
    if engine.manifest.retrieval_profile == Some(crate::index::RetrievalProfile::Palace)
        && matches!(
            strategy,
            Strategy::Exact | Strategy::Global | Strategy::Regional | Strategy::Hybrid
        )
    {
        let scored_ids: Vec<usize> = if strategy == Strategy::Exact {
            work.vector_comparisons = engine.ids.len();
            (0..engine.ids.len()).collect()
        } else {
            fused.iter().map(|(id, _)| *id).collect()
        };
        let signals: HashMap<usize, Candidate> = fused.iter().copied().collect();
        let candidate_ids = scored_ids
            .iter()
            .map(|id| engine.ids[*id].clone())
            .collect();
        let timer = Timer::start(&profile, "rerank");
        let explain = HitExplanation {
            strategy,
            signals: &signals,
            graph_ranks: &graph_ranks,
            routes: &routes,
            expanded: &expanded,
        };
        let hits = palace_hits(
            engine,
            query,
            vector,
            config,
            &scored_ids,
            &explain,
            &mut work,
        )?;
        timer.finish(&mut profile);
        return Ok(SearchResult {
            strategy,
            hits,
            candidates: candidate_ids,
            lexical_rescue_only_candidates,
            expanded,
            stop_reason,
            work,
        });
    }
    let total_weight = weights.values().sum::<f64>().max(f64::EPSILON);
    let rerank = rerank_weights(strategy, config, &query.text);
    let timer = Timer::start(&profile, "rerank");
    let mut reranked = Vec::with_capacity(fused.len());
    for (id, candidate) in fused {
        let (score, source) = if hybrid {
            // Every strategy reads coverage from the in-memory postings when they are
            // loaded, so an external engine's candidates are not charged for re-reading
            // and tokenizing passage text. Both paths match the same terms.
            let postings = if strategy.uses_rescue() {
                Some(engine.regional_index())
            } else {
                engine.loaded_regional_index()
            };
            let (matched_weight, source) = if let Some(index) = postings {
                let matched_weight = if rerank.coverage > 0.0 {
                    index.coverage(id, &weights)
                } else {
                    0.0
                };
                (matched_weight, None)
            } else {
                let source = engine.source(id)?;
                let document = frequencies(&source.text);
                let matched_weight = weights
                    .iter()
                    .filter(|(term, _)| document.contains_key(*term))
                    .map(|(_, weight)| weight)
                    .sum::<f64>();
                (matched_weight, Some(source))
            };
            let coverage = matched_weight / total_weight;
            let similarity = f64::from(cosine(vector, &engine.vectors[id]));
            work.rerank_vector_comparisons += 1;
            (
                rerank.score(coverage, similarity, candidate.fusion()),
                source,
            )
        } else {
            (candidate.fusion(), None)
        };
        reranked.push((id, candidate, score, source));
    }
    reranked
        .sort_unstable_by(|(a_id, _, a, _), (b_id, _, b, _)| b.total_cmp(a).then(a_id.cmp(b_id)));
    let mut candidate_ids = candidate_ids;
    let mut walked_from = HashMap::new();
    if let Some(walk) = config.walk.as_ref().filter(|_| strategy.uses_rescue())
        && let Some((links, places)) = engine.walk_graph()
    {
        let ranked = reranked
            .iter()
            .map(|&(id, _, score, _)| (id, score))
            .collect::<Vec<_>>();
        let context = walk::Context {
            engine,
            index: engine.regional_index(),
            links,
            places,
            query: &query.text,
            vector,
            weights: &weights,
            rerank,
        };
        let walked = walk::walk(&context, &ranked, walk, &mut work);
        for step in &walked {
            walked_from.insert(step.id, step.seed);
            candidate_ids.push(engine.ids[step.id].clone());
        }
        walk::merge(
            &mut reranked,
            walked
                .into_iter()
                .map(|step| (step.id, Candidate::default(), step.score, None)),
            walk.protect,
            |&(id, _, score, _)| (score, id),
        );
    }
    if let Some(route) = config.route.as_ref().filter(|_| strategy.uses_rescue())
        && let Some((links, places)) = engine.walk_graph()
    {
        let ranked = reranked
            .iter()
            .map(|&(id, _, score, _)| (id, score))
            .collect::<Vec<_>>();
        let context = walk::Context {
            engine,
            index: engine.regional_index(),
            links,
            places,
            query: &query.text,
            vector,
            weights: &weights,
            rerank,
        };
        let routed = walk::route(&context, &ranked, route, &mut work);
        for &id in &routed.added {
            candidate_ids.push(engine.ids[id].clone());
        }
        walked_from.extend(routed.via);
        let mut entries = reranked
            .drain(..)
            .map(|entry| (entry.0, entry))
            .collect::<HashMap<_, _>>();
        reranked = routed
            .order
            .into_iter()
            .map(|(id, score)| {
                let mut entry =
                    entries
                        .remove(&id)
                        .unwrap_or((id, Candidate::default(), score, None));
                entry.2 = score;
                entry
            })
            .collect();
    }
    let mut hits = Vec::new();
    for (id, candidate, score, source) in reranked.into_iter().take(config.limit) {
        let global_lexical_rank = if strategy.uses_rescue() {
            candidate.rescue
        } else {
            candidate.lexical
        };
        hits.push(Hit {
            source: match source {
                Some(source) => source,
                None => engine.source(id)?,
            },
            score,
            lexical_rank: candidate.lexical,
            vector_rank: candidate.vector,
            global_lexical_rank,
            graph_rank: graph_ranks.get(&id).copied(),
            routes: routes.for_hit(engine, id, &expanded),
            walked_from: walked_from.get(&id).map(|&seed| engine.ids[seed].clone()),
        });
    }
    timer.finish(&mut profile);
    Ok(SearchResult {
        strategy,
        hits,
        candidates: candidate_ids,
        lexical_rescue_only_candidates,
        expanded,
        stop_reason,
        work,
    })
}

/// Whether `text` reads as an identifier lookup rather than a question: at most four
/// words, one of which is made only of letters, digits, `-`, `_`, `.`, and `/` and mixes
/// letters with digits (`NOVA000X`, `LMP-201`), joins letters with an underscore
/// (`ERR_CONNECTION_RESET`), or is a number of three or more digits.
pub fn looks_like_identifier(text: &str) -> bool {
    let words = text.split_whitespace().collect::<Vec<_>>();
    !words.is_empty()
        && words.len() <= 4
        && words.iter().any(|word| {
            let word = word.trim_matches(|c: char| !c.is_alphanumeric());
            if !word
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'))
            {
                return false;
            }
            let letters = word.chars().any(char::is_alphabetic);
            let digits = word.chars().filter(char::is_ascii_digit).count();
            (letters && (digits > 0 || word.contains('_')))
                || (!letters
                    && digits >= 3
                    && digits == word.chars().filter(|c| c.is_alphanumeric()).count())
        })
}

/// Reranker weights `strategy` applies to a query with `text` under `config`.
pub(crate) fn rerank_weights(
    strategy: Strategy,
    config: &SearchConfig,
    text: &str,
) -> RegionalRerank {
    match strategy {
        Strategy::Regional | Strategy::Hybrid => match config.identifier_rerank {
            Some(weights) if looks_like_identifier(text) => weights,
            _ => config.regional_rerank.unwrap_or_default(),
        },
        // Elasticsearch candidates get the same identifier weights, so both engines share one reranker.
        Strategy::Elasticsearch => match config.identifier_rerank {
            Some(weights) if looks_like_identifier(text) => weights,
            _ => config.elastic_rerank.unwrap_or_default(),
        },
        _ => RegionalRerank::default(),
    }
}

/// IDF weight of each query term, used by the reranker's term coverage.
pub(crate) fn coverage_weights(
    engine: &Engine,
    query_terms: &BTreeSet<String>,
) -> Result<BTreeMap<String, f64>> {
    let mut weights = BTreeMap::new();
    let conn = engine.conn.get()?;
    let mut df = conn.prepare_cached("SELECT df FROM term_stats WHERE term=?")?;
    for term in query_terms {
        let count = df
            .query_row([term], |row| row.get::<_, usize>(0))
            .optional()?
            .unwrap_or(0);
        let idf =
            (1.0 + (engine.ids.len() as f64 - count as f64 + 0.5) / (count as f64 + 0.5)).ln();
        weights.insert(term.clone(), idf);
    }
    Ok(weights)
}

/// What a Palace-ranked hit reports about how retrieval reached it.
struct HitExplanation<'a> {
    strategy: Strategy,
    signals: &'a HashMap<usize, Candidate>,
    graph_ranks: &'a HashMap<usize, usize>,
    routes: &'a regional::Routes,
    expanded: &'a [Route],
}

fn palace_hits(
    engine: &crate::index::Engine,
    query: &Query,
    vector: &[f32],
    config: &SearchConfig,
    scored_ids: &[usize],
    explain: &HitExplanation<'_>,
    work: &mut Work,
) -> Result<Vec<Hit>> {
    let stats = engine
        .palace
        .as_ref()
        .context("palace profile is missing corpus document frequencies")?;
    let owned: Vec<(usize, crate::index::Source)> = scored_ids
        .iter()
        .map(|id| Ok((*id, engine.source(*id)?)))
        .collect::<Result<_>>()?;
    let views: Vec<crate::palace::Passage<'_>> = owned
        .iter()
        .map(|(id, source)| crate::palace::Passage {
            id: &source.id,
            source: &source.document,
            text: &source.text,
            room: metadata_str(&source.metadata, "room"),
            created_at: metadata_str(&source.metadata, "created_at"),
            filed_at: metadata_str(&source.metadata, "filed_at"),
            cosine: f64::from(cosine(vector, &engine.vectors[*id])),
            doc_len: stats.doc_len[*id] as usize,
        })
        .collect();
    work.rerank_vector_comparisons += views.len();
    let now = config
        .palace_now
        .as_deref()
        .and_then(crate::palace::parse_timestamp)
        .unwrap_or_else(jiff::Timestamp::now);
    let corpus = crate::palace::Corpus {
        documents: stats.documents,
        average_length: stats.average_length,
        document_frequency: stats.document_frequency.clone(),
    };
    let ranked = crate::palace::score(
        &query.text,
        &views,
        &corpus,
        now,
        &crate::palace::Weights::default(),
        &HashSet::new(),
    );
    drop(views);
    let ids: Vec<usize> = owned.iter().map(|(id, _)| *id).collect();
    let mut sources: Vec<Option<crate::index::Source>> =
        owned.into_iter().map(|(_, source)| Some(source)).collect();
    let mut hits = Vec::new();
    for row in ranked.into_iter().take(config.limit) {
        let id = ids[row.index];
        let source = sources[row.index]
            .take()
            .context("palace hit taken twice")?;
        let signal = explain.signals.get(&id).copied().unwrap_or_default();
        let global_lexical_rank = if explain.strategy.uses_rescue() {
            signal.rescue
        } else {
            signal.lexical
        };
        hits.push(Hit {
            source,
            score: row.combined,
            lexical_rank: signal.lexical,
            vector_rank: signal.vector,
            global_lexical_rank,
            graph_rank: explain.graph_ranks.get(&id).copied(),
            routes: explain.routes.for_hit(engine, id, explain.expanded),
            walked_from: None,
        });
    }
    Ok(hits)
}

fn metadata_str<'a>(metadata: &'a BTreeMap<String, serde_json::Value>, key: &str) -> &'a str {
    metadata
        .get(key)
        .and_then(|value| value.as_str())
        .unwrap_or("")
}

#[cfg(test)]
mod identifier_tests {
    use super::looks_like_identifier;

    #[test]
    fn identifiers_are_short_codes_not_questions() {
        for text in [
            "NOVA000X",
            "LMP-201",
            "lamp LMP-201",
            "ERR_CONNECTION_RESET",
            "customer_12847",
            "invoice 48213",
            "SKU-4421-B red",
            "Tax: 1099 paper form",
        ] {
            assert!(looks_like_identifier(text), "{text}");
        }
        for text in [
            "",
            "router reset",
            "how often is the vault key rotated",
            "Which band released an album in 1994?",
            "Who directed the 1999 film about a hacker",
            "top 10 tips",
            "kubernetes",
            "Long(100%)-Short(-100%) investment explanation",
        ] {
            assert!(!looks_like_identifier(text), "{text}");
        }
    }
}
