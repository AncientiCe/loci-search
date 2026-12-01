//! Palace walk: after reranking, follow title-mention links (or regions) from the top
//! hits to passages the first round missed, the second hop of a multi-hop question.
//!
//! A walked passage gets the reranker's own score (cosine and query-term coverage), plus
//! a gated bonus `lambda * seed * link * complementarity`: the seed's score relative to
//! the top hit, the link weight (a hub penalty `1 / ln(e + in-degree)`, split over the
//! passages one ambiguous title names), and the share of query IDF weight the walked
//! passage covers that its seed lacks. The first `protect` hits keep their places.
use crate::{
    cosine,
    index::Engine,
    links::Links,
    ranking::{RegionalRerank, Work, looks_like_identifier},
    regional::RegionalIndex,
    topology::Topology,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

/// In-links read per seed when `incoming` is on; hub titles have tens of thousands.
pub const MAX_IN_SCAN: usize = 64;

/// Which stored associations the walk follows from a seed.
#[derive(
    Clone, Copy, Debug, Default, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize,
)]
#[serde(rename_all = "snake_case")]
pub enum WalkVariant {
    /// Title-mention links only.
    #[default]
    Links,
    /// Links admitted only into the seed's place: its leaf regions and the leaves
    /// region edges join to them.
    Places,
    /// Links, with an ambiguous title resolved to the passages in the seed's place
    /// when any are (all of them, split, otherwise).
    Disambiguate,
    /// Control without links: members of the seed's leaf regions, best scored first.
    Region,
}

impl WalkVariant {
    pub const ALL: [Self; 4] = [Self::Links, Self::Places, Self::Disambiguate, Self::Region];
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WalkConfig {
    /// Top reranked hits to walk from.
    pub seeds: usize,
    /// Best walked passages kept per seed.
    pub per_seed: usize,
    /// Walked passages added in total.
    pub max_walked: usize,
    /// Weight of the gated bonus; 0 ranks walked passages by the reranker score alone.
    pub lambda: f64,
    /// Leading hits a walked passage may not displace.
    pub protect: usize,
    /// Also follow in-links (passages that mention the seed), at most [`MAX_IN_SCAN`].
    #[serde(default)]
    pub incoming: bool,
    #[serde(default)]
    pub variant: WalkVariant,
}

impl WalkConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.seeds > 0 && self.per_seed > 0 && self.max_walked > 0,
            "walk seeds, per-seed and total budgets must be positive"
        );
        ensure!(
            self.lambda.is_finite() && self.lambda >= 0.0,
            "walk lambda must be a non-negative number"
        );
        Ok(())
    }
}

/// Leaf regions of every passage, inverted from the topology's leaf memberships.
pub(crate) struct Places {
    offsets: Vec<u32>,
    leaves: Vec<u32>,
}

impl Places {
    pub(crate) fn build(topology: &Topology, passages: usize) -> Self {
        let leaf = |region: &usize| topology.regions[*region].children.is_empty();
        let mut counts = vec![0_u32; passages];
        for region in (0..topology.members.len()).filter(leaf) {
            for &member in &topology.members[region] {
                counts[member] += 1;
            }
        }
        let mut offsets = Vec::with_capacity(passages + 1);
        offsets.push(0_u32);
        for count in counts {
            offsets.push(offsets[offsets.len() - 1] + count);
        }
        let mut cursor = offsets.clone();
        let mut leaves = vec![0; offsets[passages] as usize];
        for region in (0..topology.members.len()).filter(leaf) {
            for &member in &topology.members[region] {
                leaves[cursor[member] as usize] = region as u32;
                cursor[member] += 1;
            }
        }
        Self { offsets, leaves }
    }

    pub(crate) fn leaves(&self, id: usize) -> &[u32] {
        &self.leaves[self.offsets[id] as usize..self.offsets[id + 1] as usize]
    }
}

/// What a walk reads: the prepared index, links and places, and the query's scoring.
pub(crate) struct Context<'a> {
    pub engine: &'a Engine,
    pub index: &'a RegionalIndex,
    pub links: &'a Links,
    pub places: &'a Places,
    pub query: &'a str,
    pub vector: &'a [f32],
    /// IDF weight per query term, as the reranker's coverage uses.
    pub weights: &'a BTreeMap<String, f64>,
    pub rerank: RegionalRerank,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Walked {
    pub id: usize,
    pub score: f64,
    pub seed: usize,
}

/// Passages one step from the top of `ranked` (sorted, with reranker scores) that it
/// lacks, best first. Empty for identifier queries and an empty link graph.
pub(crate) fn walk(
    context: &Context<'_>,
    ranked: &[(usize, f64)],
    config: &WalkConfig,
    work: &mut Work,
) -> Vec<Walked> {
    let Context {
        engine,
        index,
        links,
        places,
        ..
    } = *context;
    if ranked.is_empty() || links.edges() == 0 || looks_like_identifier(context.query) {
        work.walk_seeds = Some(0);
        work.walk_edges_read = Some(0);
        work.walk_added = Some(0);
        return Vec::new();
    }
    let weights = context.weights.values().copied().collect::<Vec<_>>();
    let total = weights.iter().sum::<f64>().max(f64::EPSILON);
    let masked = weights.len() <= 64;
    let mask_weight = |mask: u64| {
        weights
            .iter()
            .take(64)
            .enumerate()
            .filter(|(bit, _)| mask & (1 << bit) != 0)
            .map(|(_, weight)| weight)
            .sum::<f64>()
    };
    let present = ranked.iter().map(|&(id, _)| id).collect::<HashSet<_>>();
    let matcher = index.matcher(context.weights);
    let top = ranked[0].1;
    // Reranker score and term mask per target, shared across seeds.
    let mut scored = HashMap::<usize, (f64, u64)>::new();
    let mut best = HashMap::<usize, Walked>::new();
    let mut edges_read = 0;
    let seeds = &ranked[..config.seeds.min(ranked.len())];
    for &(seed, seed_score) in seeds {
        let relative = if top > 0.0 {
            (seed_score / top).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let seed_mask = matcher.covered(seed);
        // (target, link weight) pairs one step from the seed.
        let neighbors = if config.variant == WalkVariant::Region {
            // Members of the seed's leaves, cut to the `per_seed` nearest by cosine.
            let mut seen = HashSet::new();
            let mut nearest = Vec::new();
            for &leaf in places.leaves(seed) {
                for &member in &engine.topology.members[leaf as usize] {
                    edges_read += 1;
                    if !present.contains(&member) && seen.insert(member) {
                        nearest.push((cosine(context.vector, &engine.vectors[member]), member));
                    }
                }
            }
            work.rerank_vector_comparisons += nearest.len();
            nearest.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            nearest
                .into_iter()
                .take(config.per_seed)
                .map(|(_, member)| (member, 1.0))
                .collect::<Vec<_>>()
        } else {
            link_targets(
                context,
                seed,
                config.variant,
                config.incoming,
                &mut edges_read,
            )
        };
        let mut walked = Vec::new();
        for (target, link) in neighbors {
            if present.contains(&target) {
                continue;
            }
            let (base, mask) = *scored.entry(target).or_insert_with(|| {
                let mask = matcher.covered(target);
                let matched = if masked {
                    mask_weight(mask)
                } else {
                    index.coverage(target, context.weights)
                };
                let similarity = f64::from(cosine(context.vector, &engine.vectors[target]));
                work.rerank_vector_comparisons += 1;
                (context.rerank.score(matched / total, similarity, 0.0), mask)
            });
            let complement = mask_weight(mask & !seed_mask) / total;
            let score = base + config.lambda * relative * link * complement;
            walked.push(Walked {
                id: target,
                score,
                seed,
            });
        }
        // Several links from one seed to one target keep the best.
        walked.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        walked.dedup_by_key(|walked| walked.id);
        walked.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        walked.truncate(config.per_seed);
        for candidate in walked {
            best.entry(candidate.id)
                .and_modify(|kept| {
                    if candidate.score > kept.score {
                        *kept = candidate;
                    }
                })
                .or_insert(candidate);
        }
    }
    let mut walked = best.into_values().collect::<Vec<_>>();
    walked.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    walked.truncate(config.max_walked);
    work.walk_seeds = Some(seeds.len());
    work.walk_edges_read = Some(edges_read);
    work.walk_added = Some(walked.len());
    walked
}

/// The seed's place: its leaf regions and the leaves region edges join to them.
fn place_of(context: &Context<'_>, seed: usize) -> HashSet<u32> {
    context
        .places
        .leaves(seed)
        .iter()
        .flat_map(|&leaf| {
            std::iter::once(leaf).chain(
                context.engine.topology.regions[leaf as usize]
                    .edges
                    .iter()
                    .map(|edge| edge.target as u32),
            )
        })
        .collect()
}

fn in_place(places: &Places, place: &HashSet<u32>, id: usize) -> bool {
    places.leaves(id).iter().any(|leaf| place.contains(leaf))
}

/// (target, link weight) pairs one title link from `seed`: out-links grouped by title, an
/// ambiguous title split over the passages it names (or, for
/// [`WalkVariant::Disambiguate`], resolved to those in the seed's place), and in-links
/// when `incoming`. [`WalkVariant::Places`] keeps only targets in the seed's place.
fn link_targets(
    context: &Context<'_>,
    seed: usize,
    variant: WalkVariant,
    incoming: bool,
    edges_read: &mut usize,
) -> Vec<(usize, f64)> {
    let (links, places) = (context.links, context.places);
    let place = match variant {
        WalkVariant::Places | WalkVariant::Disambiguate => place_of(context, seed),
        _ => HashSet::new(),
    };
    let mut neighbors = Vec::new();
    let outgoing = links.outgoing(seed);
    *edges_read += outgoing.len();
    let mut groups = HashMap::<u64, Vec<usize>>::new();
    for &target in outgoing {
        let key = links.title_key(target as usize);
        // Untitled targets cannot share an ambiguous title.
        let key = if key == 0 {
            u64::MAX - u64::from(target)
        } else {
            key
        };
        groups.entry(key).or_default().push(target as usize);
    }
    let mut groups = groups.into_values().collect::<Vec<_>>();
    groups.sort_unstable_by_key(|group| group[0]);
    for mut group in groups {
        match variant {
            WalkVariant::Places => group.retain(|&id| in_place(places, &place, id)),
            WalkVariant::Disambiguate if group.len() > 1 => {
                let local = group
                    .iter()
                    .copied()
                    .filter(|&id| in_place(places, &place, id))
                    .collect::<Vec<_>>();
                if !local.is_empty() {
                    group = local;
                }
            }
            _ => {}
        }
        let share = 1.0 / group.len().max(1) as f64;
        neighbors.extend(
            group
                .into_iter()
                .map(|id| (id, share * hub_penalty(links, id))),
        );
    }
    if incoming {
        let incoming = &links.incoming(seed)[..links.incoming(seed).len().min(MAX_IN_SCAN)];
        *edges_read += incoming.len();
        neighbors.extend(
            incoming
                .iter()
                .map(|&id| id as usize)
                .filter(|&id| variant != WalkVariant::Places || in_place(places, &place, id))
                .map(|id| (id, hub_penalty(links, id))),
        );
    }
    neighbors
}

/// How accepted routes join the ranking.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteMerge {
    /// Every passage takes the larger of its own score and the best route it is on,
    /// then the list is re-sorted.
    #[default]
    Max,
    /// Seeds keep their scores; a partner whose route beats its seed alone follows the
    /// seed directly, other accepted partners take their route score.
    Interleave,
}

/// Route scoring: an answer may be a route through two places, a top hit `A` and a
/// passage `B` one title link from it, rather than one passage. A route scores as one
/// unit with the reranker's own weights,
///
/// `r(A, B) = rerank(coverage(A ∪ B), cos(q, A + B)) + residual * cos(q - A, B)
///            + link * w(A -> B) - margin`,
///
/// where `coverage(A ∪ B)` is the query IDF weight either passage covers, `A + B` the
/// normalized sum of the two vectors, `q - A` the part of the query `A` does not
/// explain (its cosine with `B` rewards a partner that answers what the seed lacks),
/// and `w` the link weight with its hub penalty. A route is accepted when `r` beats the
/// partner's own score; each seed keeps its `partners` best.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RouteConfig {
    /// Top hits routes start from.
    pub seeds: usize,
    /// Accepted partners kept per seed.
    pub partners: usize,
    /// Weight of the residual-query cosine `cos(q - A, B)`.
    pub residual: f64,
    /// Weight of the link weight `w(A -> B)`.
    pub link: f64,
    /// Subtracted from every route score; higher accepts fewer routes.
    pub margin: f64,
    /// Leading hits routes may not move or displace.
    pub protect: usize,
    #[serde(default)]
    pub merge: RouteMerge,
    /// Which links a route may take; [`WalkVariant::Region`] has no links and is rejected.
    #[serde(default)]
    pub variant: WalkVariant,
}

impl RouteConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.seeds > 0 && self.partners > 0,
            "route seeds and partners must be positive"
        );
        ensure!(
            [self.residual, self.link, self.margin]
                .iter()
                .all(|weight| weight.is_finite() && *weight >= 0.0),
            "route weights must be non-negative numbers"
        );
        ensure!(
            self.variant != WalkVariant::Region,
            "routes follow links; the region variant has none"
        );
        Ok(())
    }
}

/// A ranking after route scoring.
#[derive(Debug, Default)]
pub(crate) struct Routed {
    /// Every ranked passage and every accepted partner, in final order with final scores.
    pub order: Vec<(usize, f64)>,
    /// Accepted partner -> the seed of its best route.
    pub via: HashMap<usize, usize>,
    /// Accepted partners that were not in the ranking.
    pub added: Vec<usize>,
}

/// What route scoring knows about one passage.
#[derive(Clone, Copy)]
struct Place {
    /// Reranker score: the ranking's, or computed for a passage it lacks.
    score: f64,
    mask: u64,
    coverage: f64,
    cosine: f64,
}

/// One candidate route: a seed and a passage one link from it, with the features
/// [`RouteConfig`] weighs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pair {
    pub seed: usize,
    pub partner: usize,
    /// Link weight `w(seed -> partner)`, hub penalty and ambiguity split included.
    pub link: f64,
    /// The reranker's score of the pair as one unit: coverage of the union and cosine
    /// with the normalized vector sum.
    pub unit: f64,
    /// `cos(q - seed, partner)`: how well the partner matches what the seed leaves out.
    pub residual: f64,
    /// The partner's own reranker score.
    pub own: f64,
}

impl Pair {
    pub(crate) fn score(&self, config: &RouteConfig) -> f64 {
        self.unit + config.residual * self.residual + config.link * self.link - config.margin
    }
}

/// Every route from the top `seeds` of `ranked` along `variant`'s links, in seed order
/// and then partner order, with the links read.
pub(crate) fn pairs(
    context: &Context<'_>,
    ranked: &[(usize, f64)],
    seeds: usize,
    variant: WalkVariant,
    work: &mut Work,
) -> (Vec<Pair>, usize) {
    let Context {
        engine,
        index,
        rerank,
        ..
    } = *context;
    let weights = context.weights.values().copied().collect::<Vec<_>>();
    let total = weights.iter().sum::<f64>().max(f64::EPSILON);
    let masked = weights.len() <= 64;
    let mask_weight = |mask: u64| {
        weights
            .iter()
            .take(64)
            .enumerate()
            .filter(|(bit, _)| mask & (1 << bit) != 0)
            .map(|(_, weight)| weight)
            .sum::<f64>()
    };
    let matcher = index.matcher(context.weights);
    let own = ranked.iter().copied().collect::<HashMap<_, _>>();
    let mut known = HashMap::<usize, Place>::new();
    let mut describe = |id: usize, work: &mut Work| {
        *known.entry(id).or_insert_with(|| {
            let mask = matcher.covered(id);
            let matched = if masked {
                mask_weight(mask)
            } else {
                index.coverage(id, context.weights)
            };
            let coverage = matched / total;
            let cosine = f64::from(cosine(context.vector, &engine.vectors[id]));
            work.rerank_vector_comparisons += 1;
            Place {
                score: own
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| rerank.score(coverage, cosine, 0.0)),
                mask,
                coverage,
                cosine,
            }
        })
    };
    let mut edges_read = 0;
    let mut pairs = Vec::new();
    for &(seed, _) in &ranked[..seeds.min(ranked.len())] {
        let a = describe(seed, work);
        let mut strongest = BTreeMap::<usize, f64>::new();
        for (target, link) in link_targets(context, seed, variant, false, &mut edges_read) {
            if target != seed {
                let kept = strongest.entry(target).or_insert(link);
                *kept = kept.max(link);
            }
        }
        for (partner, link) in strongest {
            let b = describe(partner, work);
            let between = f64::from(cosine(&engine.vectors[seed], &engine.vectors[partner]));
            work.rerank_vector_comparisons += 1;
            let together = (a.cosine + b.cosine) / (2.0 + 2.0 * between).max(1e-9).sqrt();
            let coverage = if masked {
                mask_weight(a.mask | b.mask) / total
            } else {
                a.coverage.max(b.coverage)
            };
            pairs.push(Pair {
                seed,
                partner,
                link,
                unit: rerank.score(coverage, together, 0.0),
                residual: (b.cosine - a.cosine * between)
                    / (1.0 - a.cosine * a.cosine).max(1e-9).sqrt(),
                own: b.score,
            });
        }
    }
    (pairs, edges_read)
}

/// Re-rank `ranked` (sorted, with reranker scores) by routes from its top `seeds`.
/// Identifier queries and an empty link graph leave it unchanged. Adds to the walk
/// counters in `work`, so a walk and routes on one query report their sum.
pub(crate) fn route(
    context: &Context<'_>,
    ranked: &[(usize, f64)],
    config: &RouteConfig,
    work: &mut Work,
) -> Routed {
    let count = |work: &mut Work, seeds: usize, edges: usize, added: usize| {
        work.walk_seeds = Some(work.walk_seeds.unwrap_or(0) + seeds);
        work.walk_edges_read = Some(work.walk_edges_read.unwrap_or(0) + edges);
        work.walk_added = Some(work.walk_added.unwrap_or(0) + added);
    };
    if ranked.is_empty() || context.links.edges() == 0 || looks_like_identifier(context.query) {
        count(work, 0, 0, 0);
        return Routed {
            order: ranked.to_vec(),
            ..Routed::default()
        };
    }
    let seeds = config.seeds.min(ranked.len());
    let (pairs, edges_read) = pairs(context, ranked, seeds, config.variant, work);
    let routed = apply_routes(ranked, &pairs, config);
    count(work, seeds, edges_read, routed.added.len());
    routed
}

/// Accept routes from `pairs` (from [`pairs`] on `ranked`) and merge them into `ranked`.
pub(crate) fn apply_routes(
    ranked: &[(usize, f64)],
    pairs: &[Pair],
    config: &RouteConfig,
) -> Routed {
    let seeds = ranked
        .iter()
        .take(config.seeds)
        .map(|&(id, _)| id)
        .collect::<HashSet<_>>();
    let own = ranked.iter().copied().collect::<HashMap<_, _>>();
    // (seed, partner, route score, partner's own score), accepted routes only.
    let mut accepted = Vec::<(usize, usize, f64, f64)>::new();
    let mut start = 0;
    while start < pairs.len() {
        let seed = pairs[start].seed;
        let end = start
            + pairs[start..]
                .iter()
                .take_while(|pair| pair.seed == seed)
                .count();
        if seeds.contains(&seed) {
            let mut routes = pairs[start..end]
                .iter()
                .map(|pair| (pair.partner, pair.score(config), pair.own))
                .filter(|&(_, score, own)| score > own)
                .collect::<Vec<_>>();
            routes.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            routes.truncate(config.partners);
            accepted.extend(
                routes
                    .into_iter()
                    .map(|(partner, score, own)| (seed, partner, score, own)),
            );
        }
        start = end;
    }
    let mut via = HashMap::<usize, (usize, f64)>::new();
    for &(seed, partner, score, _) in &accepted {
        let best = via.entry(partner).or_insert((seed, score));
        if score > best.1 {
            *best = (seed, score);
        }
    }
    let mut added = accepted
        .iter()
        .filter(|route| !own.contains_key(&route.1))
        .map(|route| (route.1, route.3))
        .collect::<Vec<_>>();
    added.sort_unstable_by_key(|&(id, _)| id);
    added.dedup_by_key(|&mut (id, _)| id);
    let protect = config.protect.min(ranked.len());
    let mut order = ranked[..protect].to_vec();
    match config.merge {
        RouteMerge::Max => {
            let mut scores = ranked[protect..]
                .iter()
                .copied()
                .chain(added.iter().copied())
                .collect::<HashMap<_, _>>();
            for &(seed, partner, score, _) in &accepted {
                for id in [seed, partner] {
                    if let Some(kept) = scores.get_mut(&id) {
                        *kept = kept.max(score);
                    }
                }
            }
            let mut tail = scores.into_iter().collect::<Vec<_>>();
            tail.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            order.extend(tail);
        }
        RouteMerge::Interleave => {
            // A route that beats its seed alone pulls the partner directly behind the
            // seed; other accepted partners rank by their route score. Seeds keep theirs.
            let own_seed = |seed: usize| own.get(&seed).copied().unwrap_or(f64::NEG_INFINITY);
            let mut behind = HashMap::<usize, Vec<(usize, f64)>>::new();
            let mut lifted = HashMap::<usize, f64>::new();
            for &(seed, partner, score, _) in &accepted {
                if score >= own_seed(seed) {
                    behind
                        .entry(seed)
                        .or_default()
                        .push((partner, own_seed(seed)));
                } else {
                    let kept = lifted.entry(partner).or_insert(score);
                    *kept = kept.max(score);
                }
            }
            let pulled = behind
                .values()
                .flatten()
                .map(|&(id, _)| id)
                .collect::<HashSet<_>>();
            let mut tail = ranked[protect..]
                .iter()
                .copied()
                .chain(added.iter().copied())
                .filter(|(id, _)| !pulled.contains(id))
                .map(|(id, score)| (id, lifted.get(&id).map_or(score, |&r| r.max(score))))
                .collect::<Vec<_>>();
            tail.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            // Partners of protected seeds wait until the prefix ends.
            let waiting = ranked[..protect]
                .iter()
                .flat_map(|(seed, _)| behind.remove(seed).unwrap_or_default())
                .collect::<Vec<_>>();
            let mut emitted = order.iter().map(|&(id, _)| id).collect::<HashSet<_>>();
            // Emit `entries`, each followed by the partners pulled behind it.
            let mut emit = |order: &mut Vec<(usize, f64)>, entries: Vec<(usize, f64)>| {
                let mut stack = entries;
                stack.reverse();
                while let Some(entry) = stack.pop() {
                    if emitted.insert(entry.0) {
                        order.push(entry);
                        let mut next = behind.remove(&entry.0).unwrap_or_default();
                        next.reverse();
                        stack.extend(next);
                    }
                }
            };
            emit(&mut order, waiting);
            for entry in tail {
                emit(&mut order, vec![entry]);
            }
        }
    }
    Routed {
        order,
        via: via
            .into_iter()
            .map(|(partner, (seed, _))| (partner, seed))
            .collect(),
        added: added.into_iter().map(|(id, _)| id).collect(),
    }
}

fn hub_penalty(links: &Links, id: usize) -> f64 {
    1.0 / (std::f64::consts::E + links.incoming(id).len() as f64).ln()
}

/// Insert walked entries after the first `protect`, keeping best-first order by
/// `key` (score descending, then passage id), the reranker's own order.
pub(crate) fn merge<T>(
    ranked: &mut Vec<T>,
    walked: impl IntoIterator<Item = T>,
    protect: usize,
    key: impl Fn(&T) -> (f64, usize),
) {
    let mut tail = ranked.split_off(protect.min(ranked.len()));
    tail.extend(walked);
    tail.sort_by(|a, b| {
        let ((a_score, a_id), (b_score, b_id)) = (key(a), key(b));
        b_score.total_cmp(&a_score).then(a_id.cmp(&b_id))
    });
    ranked.append(&mut tail);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_keeps_the_protected_prefix_and_score_order() {
        let mut ranked = vec![(0, 0.9), (1, 0.8), (2, 0.5)];
        merge(&mut ranked, [(7, 0.95), (8, 0.6)], 1, |&(id, score)| {
            (score, id)
        });
        assert_eq!(ranked, [(0, 0.9), (7, 0.95), (1, 0.8), (8, 0.6), (2, 0.5)]);
        let mut unprotected = vec![(0, 0.9)];
        merge(&mut unprotected, [(3, 0.9)], 0, |&(id, score)| (score, id));
        assert_eq!(unprotected, [(0, 0.9), (3, 0.9)]);
    }

    #[test]
    fn invalid_walks_are_rejected() {
        let valid = WalkConfig {
            seeds: 10,
            per_seed: 16,
            max_walked: 200,
            lambda: 0.05,
            protect: 3,
            incoming: false,
            variant: WalkVariant::Links,
        };
        assert!(valid.validate().is_ok());
        assert!(WalkConfig { seeds: 0, ..valid }.validate().is_err());
        assert!(
            WalkConfig {
                lambda: -1.0,
                ..valid
            }
            .validate()
            .is_err()
        );
    }
}
