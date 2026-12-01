//! Phase 2 of the palace walk: route scoring, tuned on development queries only.
//!
//! The frozen plan ranks each query once at `limit = depth`; every grid point then runs the
//! Phase 1 walk and route scoring in process with the same [`crate::walk`] functions the
//! search path calls. Selected arms are re-run through the full search to confirm identical
//! top-100 rankings and timed. With Elasticsearch traces for the same queries, the
//! Elasticsearch candidate lists get Loci's shared reranker and the same walk and routes.
use super::{
    FrozenComparison, Interval, all_evidence, bootstrap, milliseconds, quality, validate_queries,
    walk::{Base, bases, latency, mean, percentile},
};
use crate::{
    Query,
    elastic::{self, Lists},
    index::Engine,
    ranking::{self, SearchConfig, Strategy, Work, coverage_weights, rerank_weights},
    terms,
    walk::{self, Pair, RouteConfig, RouteMerge, WalkConfig, WalkVariant},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    time::Instant,
};

pub const SEEDS: [usize; 3] = [3, 5, 10];
pub const PARTNERS: [usize; 2] = [1, 2];
pub const RESIDUAL: [f64; 2] = [0.0, 0.15];
pub const LINK: [f64; 3] = [0.1, 0.2, 0.3];
pub const MARGIN: [f64; 3] = [0.02, 0.05, 0.1];
pub const MERGES: [RouteMerge; 2] = [RouteMerge::Max, RouteMerge::Interleave];
pub const PROTECT: [usize; 2] = [0, 1];
/// Largest dev nDCG@10 loss (mean paired difference with the no-walk baseline).
pub const NDCG_TOLERANCE: f64 = 0.005;
/// Dev all-support@100 of the Phase 1 frozen walk (`runs/walk/frozen-walk.json`).
pub const SUPPORT_AT_100_FLOOR: f64 = 0.872;
/// Largest p95 in-process walk + route overhead, in milliseconds.
pub const OVERHEAD_P95_MS: f64 = 1.5;
const CUTOFF: usize = 100;

const SELECTION: &str = "maximise dev all-support@10, then nDCG@10, subject to mean paired \
    nDCG@10 difference with the no-walk baseline >= -0.005, all-support@100 >= 0.872 (the \
    Phase 1 frozen walk) and in-process walk + route overhead p95 <= 1.5 ms; then fewer seeds x \
    partners, lower residual, lower link, higher margin, lower protect, max before interleave. \
    Frozen only when it beats the baseline all-support@10. Two-fold check: the same rule on \
    one sha256(query id) half, with the all-support@100 floor set to the Phase 1 walk on that \
    half, scored on the other half.";

/// Per query: all-support at 2, 5, 10, 20 and 100, nDCG@10 and Recall@100.
#[derive(Clone, Copy, Default)]
struct Scores {
    at_2: f64,
    at_5: f64,
    at_10: f64,
    at_20: f64,
    at_100: f64,
    ndcg: f64,
    recall: f64,
}

#[derive(Clone, Copy, Default, Serialize)]
pub struct Metrics {
    all_support_at_2: f64,
    all_support_at_5: f64,
    all_support_at_10: f64,
    all_support_at_20: f64,
    all_support_at_100: f64,
    ndcg_at_10: f64,
    recall_at_100: f64,
    /// nDCG@10 over queries whose baseline already has every support passage in the top 10
    /// (the questions the first round already answers; routes must not hurt them).
    ndcg_at_10_supported_at_10: f64,
}

struct Outcome {
    scores: Vec<Scores>,
    rankings: Vec<Vec<usize>>,
    overhead_ms: Vec<f64>,
    added: Vec<usize>,
}

#[derive(Clone, Serialize)]
struct Trial {
    walk: Option<WalkConfig>,
    route: Option<RouteConfig>,
    metrics: Metrics,
    ndcg_at_10_delta: Interval,
    all_support_at_10_delta: Interval,
    gained_at_10: usize,
    lost_at_10: usize,
    added_mean: f64,
    overhead_p50_ms: f64,
    overhead_p95_ms: f64,
    eligible: bool,
}

/// A trial re-run through the full search (or computed from traces) and timed.
#[derive(Serialize)]
struct Arm {
    label: String,
    #[serde(flatten)]
    trial: Trial,
    #[serde(skip_serializing_if = "Option::is_none")]
    search_p50_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    search_p95_ms: Option<f64>,
}

#[derive(Serialize)]
struct Fold {
    tuned_on: usize,
    scored_on: usize,
    tuned_queries: usize,
    scored_queries: usize,
    selected: Option<RouteConfig>,
    baseline: Metrics,
    walk: Metrics,
    routed: Option<Metrics>,
    /// The full-dev selection scored on the same half, for comparison.
    full_dev_selection: Option<Metrics>,
}

/// Pair features from the top-10 seeds, summarised by the partner's role.
#[derive(Serialize)]
pub struct Features {
    partner_kind: &'static str,
    pairs: usize,
    /// Pair unit score minus the seed's score.
    unit_minus_seed: [f64; 3],
    /// Pair unit score minus the partner's own score.
    unit_minus_own: [f64; 3],
    residual: [f64; 3],
    link: [f64; 3],
}

#[derive(Serialize)]
pub struct RouteTuning {
    queries: usize,
    selection: &'static str,
    grid: BTreeMap<&'static str, String>,
    features: Vec<Features>,
    baseline: Arm,
    walk: Arm,
    /// Best eligible trial per merge mode.
    best_by_merge: Vec<Arm>,
    /// At the selected knobs: links-only (the selection), places, disambiguate; and the
    /// routes without the walk.
    variants_at_selected: Vec<Arm>,
    two_fold: Vec<Fold>,
    elasticsearch: Option<Vec<Arm>>,
    elasticsearch_counterpart: String,
    trials: Vec<Trial>,
    pub selected: Option<RouteConfig>,
    pub walk_config: WalkConfig,
}

/// Elasticsearch first-round lists for one query (passage ids, best first).
#[derive(Deserialize, Serialize)]
pub struct EsTrace {
    pub id: String,
    pub lexical: Vec<String>,
    pub vector: Vec<String>,
    pub took_ms: u64,
}

fn fold_of(query: &Query) -> usize {
    usize::from(Sha256::digest(query.id.as_bytes())[0] & 1)
}

/// Write `frozen` (a comparison report) with `walk` and `route` set on its Loci plan.
pub fn freeze_route(
    frozen: &std::path::Path,
    walk: &WalkConfig,
    route: &RouteConfig,
    out: &std::path::Path,
) -> Result<()> {
    let mut report: serde_json::Value = serde_json::from_slice(&std::fs::read(frozen)?)?;
    let plans = report["settings"]
        .as_array_mut()
        .context("frozen report has no settings")?;
    let plan = plans
        .iter_mut()
        .find(|plan| matches!(plan["strategy"].as_str(), Some("regional" | "hybrid")))
        .context("frozen report has no regional or hybrid plan")?;
    plan["config"]["walk"] = serde_json::to_value(walk)?;
    plan["config"]["route"] = serde_json::to_value(route)?;
    std::fs::write(out, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}

/// The Elasticsearch plan of a frozen comparison: config and options.
fn elastic_plan(frozen: &FrozenComparison) -> Result<(SearchConfig, elastic::Options)> {
    let plan = frozen
        .settings
        .iter()
        .find(|plan| plan.strategy == Strategy::Elasticsearch)
        .context("frozen report has no Elasticsearch plan")?;
    Ok((
        plan.config.clone(),
        plan.elastic
            .context("frozen Elasticsearch plan has no options")?,
    ))
}

/// Capture the frozen Elasticsearch plan's BM25 and kNN lists for every query.
pub fn capture_es_traces(
    engine: &Engine,
    queries: &[Query],
    frozen: &FrozenComparison,
    client: &elastic::Client,
) -> Result<Vec<EsTrace>> {
    let (config, options) = elastic_plan(frozen)?;
    let info = client.info()?;
    ensure!(
        info.documents == engine.ids.len(),
        "Elasticsearch index {} holds {} documents, the Loci index {}",
        info.index,
        info.documents,
        engine.ids.len()
    );
    let mut traces = Vec::with_capacity(queries.len());
    for query in queries {
        let vector = engine.query_vector(query)?;
        let lists = client.rankings(engine, query, &vector, config.depth, options, None)?;
        let names = |ids: &[usize]| ids.iter().map(|&id| engine.ids[id].clone()).collect();
        traces.push(EsTrace {
            id: query.id.clone(),
            lexical: names(&lists.lexical),
            vector: names(&lists.vector),
            took_ms: lists.took_ms,
        });
    }
    Ok(traces)
}

/// Route feature summary from the frozen plan's dev rankings, before any grid runs.
pub fn route_features(
    engine: &mut Engine,
    queries: &[Query],
    frozen: &FrozenComparison,
) -> Result<Vec<Features>> {
    let config = frozen.regional_config(engine)?.clone();
    let strategy = frozen.loci_strategy()?;
    engine.prepare(strategy, &config)?;
    engine.prepare_walk()?;
    validate_queries(engine, queries)?;
    let queries = queries
        .iter()
        .filter(|query| !query.required.is_empty())
        .collect::<Vec<_>>();
    let bases = bases(engine, &queries, strategy, &config)?;
    let baseline = run(engine, &bases, None, None)?;
    features(engine, &bases, &baseline)
}

pub fn route_dev(
    engine: &mut Engine,
    queries: &[Query],
    frozen: &FrozenComparison,
    traces: Option<&[EsTrace]>,
) -> Result<RouteTuning> {
    let config = frozen.regional_config(engine)?.clone();
    let strategy = frozen.loci_strategy()?;
    ensure!(
        config.limit == CUTOFF && config.walk.is_none() && config.route.is_none(),
        "route tuning needs a frozen top-100 plan without a walk or routes"
    );
    let walk_config = SearchConfig::hybrid_walk(CUTOFF)
        .walk
        .context("the walk preset has a walk")?;
    let walk_config = WalkConfig {
        variant: WalkVariant::Links,
        ..walk_config
    };
    engine.prepare(strategy, &config)?;
    engine.prepare_walk()?;
    validate_queries(engine, queries)?;
    let queries = queries
        .iter()
        .filter(|query| !query.required.is_empty())
        .collect::<Vec<_>>();
    ensure!(
        !queries.is_empty(),
        "no development queries have required passages"
    );
    let bases = bases(engine, &queries, strategy, &config)?;
    let folds = bases
        .iter()
        .map(|base| fold_of(base.query))
        .collect::<Vec<_>>();
    let all = vec![true; bases.len()];
    let baseline = run(engine, &bases, None, None)?;
    let supported = baseline
        .scores
        .iter()
        .map(|scores| scores.at_10 == 1.0)
        .collect::<Vec<_>>();
    let features = features(engine, &bases, &baseline)?;
    let walked = run(engine, &bases, Some(&walk_config), None)?;
    let baseline_trial = trial(None, None, &baseline, &baseline, &supported, &all);
    let walk_trial = trial(
        Some(walk_config),
        None,
        &walked,
        &baseline,
        &supported,
        &all,
    );
    eprintln!(
        "baseline: all-support@10 {:.4} @100 {:.4} nDCG@10 {:.4}; walk: @10 {:.4} @100 {:.4} nDCG@10 {:.4}",
        baseline_trial.metrics.all_support_at_10,
        baseline_trial.metrics.all_support_at_100,
        baseline_trial.metrics.ndcg_at_10,
        walk_trial.metrics.all_support_at_10,
        walk_trial.metrics.all_support_at_100,
        walk_trial.metrics.ndcg_at_10,
    );
    let mut outcomes = Vec::new();
    let mut trials = Vec::new();
    for seeds in SEEDS {
        for partners in PARTNERS {
            for residual in RESIDUAL {
                for link in LINK {
                    for margin in MARGIN {
                        for merge in MERGES {
                            for protect in PROTECT {
                                let route = RouteConfig {
                                    seeds,
                                    partners,
                                    residual,
                                    link,
                                    margin,
                                    protect,
                                    merge,
                                    variant: WalkVariant::Links,
                                };
                                let outcome =
                                    run(engine, &bases, Some(&walk_config), Some(&route))?;
                                let trial = trial(
                                    Some(walk_config),
                                    Some(route),
                                    &outcome,
                                    &baseline,
                                    &supported,
                                    &all,
                                );
                                eprintln!(
                                    "M={seeds} partners={partners} residual={residual} link={link} margin={margin} {merge:?} P={protect}: all-support@10 {:.4} @100 {:.4} nDCG@10 {:.4} overhead p95 {:.3} ms",
                                    trial.metrics.all_support_at_10,
                                    trial.metrics.all_support_at_100,
                                    trial.metrics.ndcg_at_10,
                                    trial.overhead_p95_ms
                                );
                                trials.push(trial);
                                outcomes.push(outcome);
                            }
                        }
                    }
                }
            }
        }
    }
    let floor = SUPPORT_AT_100_FLOOR;
    let selected_index = pick(&trials, floor, None).filter(|&index| {
        trials[index].metrics.all_support_at_10 > baseline_trial.metrics.all_support_at_10
    });
    let selected = selected_index.and_then(|index| trials[index].route);
    eprintln!("Selected: {selected:?}");
    // Two-fold generalisation: tune on one half, score on the other.
    let mut two_fold = Vec::new();
    for tuned_on in 0..2 {
        let tune = folds
            .iter()
            .map(|&fold| fold == tuned_on)
            .collect::<Vec<_>>();
        let score = tune.iter().map(|&tuned| !tuned).collect::<Vec<_>>();
        let on = |outcome: &Outcome, mask: &[bool]| metrics(&outcome.scores, &supported, mask);
        let fold_floor = on(&walked, &tune).all_support_at_100;
        let fold_trials = outcomes
            .iter()
            .zip(&trials)
            .map(|(outcome, full)| {
                trial(full.walk, full.route, outcome, &baseline, &supported, &tune)
            })
            .collect::<Vec<_>>();
        let fold_baseline = on(&baseline, &tune);
        let chosen = pick(&fold_trials, fold_floor, None).filter(|&index| {
            fold_trials[index].metrics.all_support_at_10 > fold_baseline.all_support_at_10
        });
        two_fold.push(Fold {
            tuned_on,
            scored_on: 1 - tuned_on,
            tuned_queries: tune.iter().filter(|&&t| t).count(),
            scored_queries: score.iter().filter(|&&s| s).count(),
            selected: chosen.and_then(|index| trials[index].route),
            baseline: on(&baseline, &score),
            walk: on(&walked, &score),
            routed: chosen.map(|index| on(&outcomes[index], &score)),
            full_dev_selection: selected_index.map(|index| on(&outcomes[index], &score)),
        });
    }
    eprintln!("Checking the selected arms through the full search");
    let mut baseline_arm = arm(
        engine,
        &bases,
        &config,
        strategy,
        "baseline",
        baseline_trial,
        &[],
    )?;
    let mut walk_arm = arm(
        engine,
        &bases,
        &config,
        strategy,
        "Phase 1 walk (links)",
        walk_trial,
        &[],
    )?;
    let mut best_by_merge = Vec::new();
    for merge in MERGES {
        if let Some(index) = pick(&trials, floor, Some(merge)) {
            best_by_merge.push(arm(
                engine,
                &bases,
                &config,
                strategy,
                &format!("best {merge:?}"),
                trials[index].clone(),
                &outcomes[index].rankings,
            )?);
        }
    }
    let mut variants_at_selected = Vec::new();
    if let Some(route) = selected {
        let mut arms = Vec::new();
        for variant in [
            WalkVariant::Links,
            WalkVariant::Places,
            WalkVariant::Disambiguate,
        ] {
            arms.push((
                format!("walk + routes, {variant:?}"),
                Some(WalkConfig {
                    variant,
                    ..walk_config
                }),
                RouteConfig { variant, ..route },
            ));
        }
        arms.push(("routes without the walk".into(), None, route));
        for (label, walk, route) in arms {
            let outcome = run(engine, &bases, walk.as_ref(), Some(&route))?;
            let trial = trial(walk, Some(route), &outcome, &baseline, &supported, &all);
            variants_at_selected.push(arm(
                engine,
                &bases,
                &config,
                strategy,
                &label,
                trial,
                &outcome.rankings,
            )?);
        }
    }
    eprintln!("Timing every verified arm, interleaved");
    {
        let mut arms = [&mut baseline_arm, &mut walk_arm]
            .into_iter()
            .chain(best_by_merge.iter_mut())
            .chain(variants_at_selected.iter_mut())
            .collect::<Vec<_>>();
        let configs = arms
            .iter()
            .map(|arm| SearchConfig {
                walk: arm.trial.walk,
                route: arm.trial.route,
                ..config.clone()
            })
            .collect::<Vec<_>>();
        for (arm, (p50, p95)) in arms
            .iter_mut()
            .zip(latency(engine, &bases, strategy, &configs)?)
        {
            arm.search_p50_ms = Some(p50);
            arm.search_p95_ms = Some(p95);
        }
    }
    let (elasticsearch, elasticsearch_counterpart) = match traces {
        None => (
            None,
            "skipped: no development Elasticsearch traces given".to_owned(),
        ),
        Some(traces) => {
            let es = es_arms(
                engine,
                frozen,
                &bases,
                traces,
                &walk_config,
                selected.as_ref(),
                &supported,
            )?;
            (
                Some(es),
                "Elasticsearch BM25 + kNN lists (frozen plan) captured for the dev queries, \
                 reranked in process by Loci's shared reranker; the walk and routes run from \
                 Elasticsearch's reranked list over the same Loci link graph. Deltas are against \
                 the Loci baseline."
                    .to_owned(),
            )
        }
    };
    let grid = BTreeMap::from([
        ("seeds", format!("{SEEDS:?}")),
        ("partners", format!("{PARTNERS:?}")),
        ("residual", format!("{RESIDUAL:?}")),
        ("link", format!("{LINK:?}")),
        ("margin", format!("{MARGIN:?}")),
        ("merge", format!("{MERGES:?}")),
        ("protect", format!("{PROTECT:?}")),
        ("variant", "links (others at the selected knobs)".to_owned()),
        ("walk", format!("{walk_config:?}")),
    ]);
    Ok(RouteTuning {
        queries: bases.len(),
        selection: SELECTION,
        grid,
        features,
        baseline: baseline_arm,
        walk: walk_arm,
        best_by_merge,
        variants_at_selected,
        two_fold,
        elasticsearch,
        elasticsearch_counterpart,
        trials,
        selected,
        walk_config,
    })
}

/// Index of the best eligible trial under the selection rule.
fn pick(trials: &[Trial], floor: f64, merge: Option<RouteMerge>) -> Option<usize> {
    trials
        .iter()
        .enumerate()
        .filter(|(_, trial)| {
            trial.eligible
                && trial.metrics.all_support_at_100 >= floor - 1e-9
                && merge.is_none_or(|merge| trial.route.is_some_and(|r| r.merge == merge))
        })
        .min_by(|(_, a), (_, b)| rank(a, b))
        .map(|(index, _)| index)
}

/// Selection order: better first.
fn rank(a: &Trial, b: &Trial) -> std::cmp::Ordering {
    let route = |trial: &Trial| trial.route.expect("grid trials have routes");
    let (x, y) = (route(a), route(b));
    let merge = |merge: RouteMerge| usize::from(merge == RouteMerge::Interleave);
    b.metrics
        .all_support_at_10
        .total_cmp(&a.metrics.all_support_at_10)
        .then(b.metrics.ndcg_at_10.total_cmp(&a.metrics.ndcg_at_10))
        .then((x.seeds * x.partners).cmp(&(y.seeds * y.partners)))
        .then(x.residual.total_cmp(&y.residual))
        .then(x.link.total_cmp(&y.link))
        .then(y.margin.total_cmp(&x.margin))
        .then(x.protect.cmp(&y.protect))
        .then(merge(x.merge).cmp(&merge(y.merge)))
}

fn context<'a>(engine: &'a Engine, base: &'a Base<'_>) -> Result<walk::Context<'a>> {
    let (links, places) = engine.walk_graph().context("prepare the walk first")?;
    Ok(walk::Context {
        engine,
        index: engine.regional_index(),
        links,
        places,
        query: &base.query.text,
        vector: &base.vector,
        weights: &base.weights,
        rerank: base.rerank,
    })
}

/// Walk, route and cut every base ranking in process, as the search path does.
fn run(
    engine: &Engine,
    bases: &[Base<'_>],
    walk_config: Option<&WalkConfig>,
    route: Option<&RouteConfig>,
) -> Result<Outcome> {
    let mut outcome = Outcome {
        scores: Vec::with_capacity(bases.len()),
        rankings: Vec::with_capacity(bases.len()),
        overhead_ms: Vec::with_capacity(bases.len()),
        added: Vec::with_capacity(bases.len()),
    };
    for base in bases {
        let context = context(engine, base)?;
        let started = Instant::now();
        let mut ranked = base.ranked.clone();
        let mut work = Work::default();
        let mut added = 0;
        if let Some(config) = walk_config {
            let walked = walk::walk(&context, &ranked, config, &mut work);
            added += walked.len();
            walk::merge(
                &mut ranked,
                walked.into_iter().map(|step| (step.id, step.score)),
                config.protect,
                |&(id, score)| (score, id),
            );
        }
        if let Some(config) = route {
            let routed = walk::route(&context, &ranked, config, &mut work);
            added += routed.added.len();
            ranked = routed.order;
        }
        ranked.truncate(CUTOFF);
        outcome.overhead_ms.push(milliseconds(started));
        let ids = ranked.iter().map(|&(id, _)| id).collect::<Vec<_>>();
        outcome.scores.push(score(engine, base, &ids));
        outcome.added.push(added);
        outcome.rankings.push(ids);
    }
    Ok(outcome)
}

fn score(engine: &Engine, base: &Base<'_>, ids: &[usize]) -> Scores {
    let names = ids
        .iter()
        .map(|&id| engine.ids[id].as_str())
        .collect::<Vec<_>>();
    let quality = quality(base.query, &names, &base.result);
    let all = |k| all_evidence(base.query, &names, k).unwrap_or(0.0);
    Scores {
        at_2: all(2),
        at_5: all(5),
        at_10: all(10),
        at_20: all(20),
        at_100: all(100),
        ndcg: quality.ndcg_at_10.unwrap_or(0.0),
        recall: quality.recall_at_100.unwrap_or(0.0),
    }
}

fn metrics(scores: &[Scores], supported: &[bool], mask: &[bool]) -> Metrics {
    let field = |get: fn(&Scores) -> f64| {
        mean(
            scores
                .iter()
                .zip(mask)
                .filter(|(_, keep)| **keep)
                .map(|(s, _)| get(s)),
        )
    };
    Metrics {
        all_support_at_2: field(|s| s.at_2),
        all_support_at_5: field(|s| s.at_5),
        all_support_at_10: field(|s| s.at_10),
        all_support_at_20: field(|s| s.at_20),
        all_support_at_100: field(|s| s.at_100),
        ndcg_at_10: field(|s| s.ndcg),
        recall_at_100: field(|s| s.recall),
        ndcg_at_10_supported_at_10: mean(
            scores
                .iter()
                .zip(supported)
                .zip(mask)
                .filter(|((_, supported), keep)| **supported && **keep)
                .map(|((s, _), _)| s.ndcg),
        ),
    }
}

fn delta(a: &[Scores], b: &[Scores], mask: &[bool], get: fn(&Scores) -> f64) -> Interval {
    let differences = a
        .iter()
        .zip(b)
        .zip(mask)
        .filter(|(_, keep)| **keep)
        .map(|((a, b), _)| get(a) - get(b))
        .collect::<Vec<_>>();
    bootstrap(&differences).unwrap_or(Interval {
        mean: 0.0,
        lower_95: 0.0,
        upper_95: 0.0,
    })
}

fn trial(
    walk: Option<WalkConfig>,
    route: Option<RouteConfig>,
    outcome: &Outcome,
    baseline: &Outcome,
    supported: &[bool],
    mask: &[bool],
) -> Trial {
    let metrics = metrics(&outcome.scores, supported, mask);
    let ndcg_at_10_delta = delta(&outcome.scores, &baseline.scores, mask, |s| s.ndcg);
    let overhead_p95_ms = percentile(&outcome.overhead_ms, 0.95);
    let (mut gained, mut lost) = (0, 0);
    for ((a, b), _) in outcome
        .scores
        .iter()
        .zip(&baseline.scores)
        .zip(mask)
        .filter(|(_, keep)| **keep)
    {
        if a.at_10 > b.at_10 {
            gained += 1;
        } else if a.at_10 < b.at_10 {
            lost += 1;
        }
    }
    Trial {
        walk,
        route,
        metrics,
        ndcg_at_10_delta,
        all_support_at_10_delta: delta(&outcome.scores, &baseline.scores, mask, |s| s.at_10),
        gained_at_10: gained,
        lost_at_10: lost,
        added_mean: mean(outcome.added.iter().map(|&n| n as f64)),
        overhead_p50_ms: percentile(&outcome.overhead_ms, 0.5),
        overhead_p95_ms,
        eligible: ndcg_at_10_delta.mean >= -NDCG_TOLERANCE && overhead_p95_ms <= OVERHEAD_P95_MS,
    }
}

/// Re-run a trial through the full search and check it ranks exactly as the grid did
/// (`expected` empty: compare with a fresh in-process run).
fn arm(
    engine: &mut Engine,
    bases: &[Base<'_>],
    config: &SearchConfig,
    strategy: Strategy,
    label: &str,
    trial: Trial,
    expected: &[Vec<usize>],
) -> Result<Arm> {
    let fresh;
    let expected = if expected.is_empty() {
        fresh = run(engine, bases, trial.walk.as_ref(), trial.route.as_ref())?.rankings;
        &fresh
    } else {
        expected
    };
    let config = SearchConfig {
        walk: trial.walk,
        route: trial.route,
        ..config.clone()
    };
    engine.prepare(strategy, &config)?;
    for (base, expected) in bases.iter().zip(expected) {
        let result = engine.search_prepared(base.query, strategy, &config)?;
        let ids = result
            .hits
            .iter()
            .map(|hit| {
                engine
                    .ids
                    .binary_search(&hit.source.id)
                    .unwrap_or(usize::MAX)
            })
            .collect::<Vec<_>>();
        ensure!(
            &ids == expected,
            "{label}: the full search ranked query {} differently from the grid",
            base.query.id
        );
    }
    log(label, &trial.metrics);
    Ok(Arm {
        label: label.to_owned(),
        trial,
        search_p50_ms: None,
        search_p95_ms: None,
    })
}

/// Route features from the top-10 seeds of every baseline ranking, by partner role.
fn features(engine: &Engine, bases: &[Base<'_>], baseline: &Outcome) -> Result<Vec<Features>> {
    let mut groups = BTreeMap::<&'static str, Vec<(Pair, f64)>>::new();
    for (base, ranking) in bases.iter().zip(&baseline.rankings) {
        let context = context(engine, base)?;
        let (pairs, _) = walk::pairs(
            &context,
            &base.ranked,
            10,
            WalkVariant::Links,
            &mut Work::default(),
        );
        let seed_score = base.ranked.iter().copied().collect::<HashMap<_, _>>();
        let top10 = &ranking[..ranking.len().min(10)];
        for pair in pairs {
            let support = base
                .query
                .required
                .iter()
                .any(|id| *id == engine.ids[pair.partner]);
            let kind = match (support, top10.contains(&pair.partner)) {
                (true, false) => "missing support (not in base top 10)",
                (true, true) => "support already in top 10",
                (false, _) => "not a support passage",
            };
            groups
                .entry(kind)
                .or_default()
                .push((pair, seed_score[&pair.seed]));
        }
    }
    let quartiles = |mut values: Vec<f64>| {
        values.sort_unstable_by(f64::total_cmp);
        [0.25, 0.5, 0.75].map(|q| percentile(&values, q))
    };
    Ok(groups
        .into_iter()
        .map(|(kind, pairs)| Features {
            partner_kind: kind,
            pairs: pairs.len(),
            unit_minus_seed: quartiles(pairs.iter().map(|(p, seed)| p.unit - seed).collect()),
            unit_minus_own: quartiles(pairs.iter().map(|(p, _)| p.unit - p.own).collect()),
            residual: quartiles(pairs.iter().map(|(p, _)| p.residual).collect()),
            link: quartiles(pairs.iter().map(|(p, _)| p.link).collect()),
        })
        .collect())
}

/// Elasticsearch's first round with Loci's shared reranker, then the walk and routes.
fn es_arms(
    engine: &Engine,
    frozen: &FrozenComparison,
    loci: &[Base<'_>],
    traces: &[EsTrace],
    walk_config: &WalkConfig,
    route: Option<&RouteConfig>,
    supported: &[bool],
) -> Result<Vec<Arm>> {
    let bases = es_bases(engine, frozen, loci, traces)?;
    let all = vec![true; bases.len()];
    // Deltas against the Loci baseline, so every row reads against one reference.
    let loci_baseline = run(engine, loci, None, None)?;
    let mut arms = Vec::new();
    let mut add = |label: &str, walk: Option<&WalkConfig>, route: Option<&RouteConfig>| {
        let outcome = run(engine, &bases, walk, route)?;
        let trial = trial(
            walk.copied(),
            route.copied(),
            &outcome,
            &loci_baseline,
            supported,
            &all,
        );
        log(label, &trial.metrics);
        arms.push(Arm {
            label: label.to_owned(),
            trial,
            search_p50_ms: None,
            search_p95_ms: None,
        });
        anyhow::Ok(())
    };
    add("Elasticsearch + shared reranker", None, None)?;
    add("Elasticsearch + Phase 1 walk", Some(walk_config), None)?;
    if let Some(route) = route {
        add(
            "Elasticsearch + walk + routes",
            Some(walk_config),
            Some(route),
        )?;
        add("Elasticsearch + routes, no walk", None, Some(route))?;
    }
    Ok(arms)
}

fn log(label: &str, metrics: &Metrics) {
    eprintln!(
        "{label}: all-support@2 {:.4} @5 {:.4} @10 {:.4} @20 {:.4} @100 {:.4} nDCG@10 {:.4} R@100 {:.4}",
        metrics.all_support_at_2,
        metrics.all_support_at_5,
        metrics.all_support_at_10,
        metrics.all_support_at_20,
        metrics.all_support_at_100,
        metrics.ndcg_at_10,
        metrics.recall_at_100
    );
}

/// Elasticsearch's traced first round for every Loci base, reranked in process by Loci's
/// shared reranker (the frozen Elasticsearch plan).
fn es_bases<'a>(
    engine: &Engine,
    frozen: &FrozenComparison,
    loci: &[Base<'a>],
    traces: &[EsTrace],
) -> Result<Vec<Base<'a>>> {
    let (config, _) = elastic_plan(frozen)?;
    let full = SearchConfig {
        limit: config.depth,
        ..config.clone()
    };
    let by_id = traces
        .iter()
        .map(|trace| (trace.id.as_str(), trace))
        .collect::<HashMap<_, _>>();
    let index = |name: &String| {
        engine
            .ids
            .binary_search(name)
            .map_err(|_| anyhow::anyhow!("unknown traced passage {name}"))
    };
    let mut bases = Vec::with_capacity(loci.len());
    for base in loci {
        let trace = by_id
            .get(base.query.id.as_str())
            .with_context(|| format!("no Elasticsearch trace for query {}", base.query.id))?;
        let lists = Lists {
            lexical: trace.lexical.iter().map(index).collect::<Result<_>>()?,
            vector: trace.vector.iter().map(index).collect::<Result<_>>()?,
            took_ms: trace.took_ms,
        };
        let result = ranking::search_external(engine, base.query, &base.vector, &full, lists)?;
        let ranked = result
            .hits
            .iter()
            .map(|hit| Ok((index(&hit.source.id)?, hit.score)))
            .collect::<Result<Vec<_>>>()?;
        bases.push(Base {
            query: base.query,
            result,
            ranked,
            vector: base.vector.clone(),
            weights: coverage_weights(engine, &terms(&base.query.text).collect())?,
            rerank: rerank_weights(Strategy::Elasticsearch, &config, &base.query.text),
        });
    }
    Ok(bases)
}

/// One arm minus another, paired per query.
#[derive(Serialize)]
pub struct Paired {
    label: String,
    all_support_at_2: Interval,
    all_support_at_5: Interval,
    all_support_at_10: Interval,
    all_support_at_20: Interval,
    all_support_at_100: Interval,
    ndcg_at_10: Interval,
    recall_at_100: Interval,
    /// Queries where the first arm has every support passage in the top 10 and the second
    /// does not (gained), and the reverse (lost); likewise at 100.
    gained_at_10: usize,
    lost_at_10: usize,
    gained_at_100: usize,
    lost_at_100: usize,
}

/// The frozen route plan on held-out queries: no grid, no selection.
#[derive(Serialize)]
pub struct RouteHeldOut {
    queries: usize,
    /// Queries skipped because they list no required passages.
    skipped_without_required: usize,
    walk: WalkConfig,
    route: RouteConfig,
    /// Loci arms, verified through the full search and timed in process (interleaved).
    loci: Vec<Arm>,
    elasticsearch: Option<Vec<Arm>>,
    elasticsearch_counterpart: String,
    paired: Vec<Paired>,
}

fn paired(label: &str, a: &Outcome, b: &Outcome) -> Paired {
    let all = vec![true; a.scores.len()];
    let interval = |get: fn(&Scores) -> f64| delta(&a.scores, &b.scores, &all, get);
    let count = |get: fn(&Scores) -> f64| {
        a.scores
            .iter()
            .zip(&b.scores)
            .fold((0, 0), |(up, down), (a, b)| {
                match get(a).total_cmp(&get(b)) {
                    std::cmp::Ordering::Greater => (up + 1, down),
                    std::cmp::Ordering::Less => (up, down + 1),
                    std::cmp::Ordering::Equal => (up, down),
                }
            })
    };
    let (gained_at_10, lost_at_10) = count(|s| s.at_10);
    let (gained_at_100, lost_at_100) = count(|s| s.at_100);
    let paired = Paired {
        label: label.to_owned(),
        all_support_at_2: interval(|s| s.at_2),
        all_support_at_5: interval(|s| s.at_5),
        all_support_at_10: interval(|s| s.at_10),
        all_support_at_20: interval(|s| s.at_20),
        all_support_at_100: interval(|s| s.at_100),
        ndcg_at_10: interval(|s| s.ndcg),
        recall_at_100: interval(|s| s.recall),
        gained_at_10,
        lost_at_10,
        gained_at_100,
        lost_at_100,
    };
    eprintln!(
        "{label}: all-support@10 {:+.4} [{:+.4}, {:+.4}] gained {} lost {}; nDCG@10 {:+.4} [{:+.4}, {:+.4}]",
        paired.all_support_at_10.mean,
        paired.all_support_at_10.lower_95,
        paired.all_support_at_10.upper_95,
        gained_at_10,
        lost_at_10,
        paired.ndcg_at_10.mean,
        paired.ndcg_at_10.lower_95,
        paired.ndcg_at_10.upper_95,
    );
    paired
}

/// Score a frozen route plan (a comparison report whose Loci plan carries a walk and routes,
/// written by `route-dev --freeze`) on held-out queries. The baseline is the same plan without
/// the walk and routes; with Elasticsearch traces for the same queries, Elasticsearch's first
/// round gets the shared reranker, then the frozen walk and routes. Nothing is tuned.
pub fn route_test(
    engine: &mut Engine,
    queries: &[Query],
    frozen: &FrozenComparison,
    traces: Option<&[EsTrace]>,
) -> Result<RouteHeldOut> {
    let routed_config = frozen.regional_config(engine)?.clone();
    let strategy = frozen.loci_strategy()?;
    let (Some(walk_config), Some(route)) = (routed_config.walk, routed_config.route) else {
        anyhow::bail!("the frozen plan has no walk or no routes");
    };
    ensure!(
        routed_config.limit == CUTOFF,
        "the frozen plan must rank the top {CUTOFF}"
    );
    let config = SearchConfig {
        walk: None,
        route: None,
        ..routed_config.clone()
    };
    engine.prepare(strategy, &config)?;
    engine.prepare_walk()?;
    validate_queries(engine, queries)?;
    let kept = queries
        .iter()
        .filter(|query| !query.required.is_empty())
        .collect::<Vec<_>>();
    ensure!(!kept.is_empty(), "no queries have required passages");
    let bases = bases(engine, &kept, strategy, &config)?;
    let all = vec![true; bases.len()];
    let baseline = run(engine, &bases, None, None)?;
    let routed = run(engine, &bases, Some(&walk_config), Some(&route))?;
    let supported = baseline
        .scores
        .iter()
        .map(|scores| scores.at_10 == 1.0)
        .collect::<Vec<_>>();
    let baseline_trial = trial(None, None, &baseline, &baseline, &supported, &all);
    let routed_trial = trial(
        Some(walk_config),
        Some(route),
        &routed,
        &baseline,
        &supported,
        &all,
    );
    eprintln!("Checking both arms through the full search");
    let mut loci = vec![
        arm(
            engine,
            &bases,
            &config,
            strategy,
            "baseline (hybrid)",
            baseline_trial,
            &baseline.rankings,
        )?,
        arm(
            engine,
            &bases,
            &config,
            strategy,
            "frozen walk + routes",
            routed_trial,
            &routed.rankings,
        )?,
    ];
    eprintln!("Timing both arms, interleaved");
    let configs = [config.clone(), routed_config];
    for (arm, (p50, p95)) in loci
        .iter_mut()
        .zip(latency(engine, &bases, strategy, &configs)?)
    {
        arm.search_p50_ms = Some(p50);
        arm.search_p95_ms = Some(p95);
    }
    let mut pairs = vec![paired("Loci routes - Loci baseline", &routed, &baseline)];
    let (elasticsearch, elasticsearch_counterpart) = match traces {
        None => (None, "skipped: no Elasticsearch traces given".to_owned()),
        Some(traces) => {
            let es = es_bases(engine, frozen, &bases, traces)?;
            let reranked = run(engine, &es, None, None)?;
            let es_routed = run(engine, &es, Some(&walk_config), Some(&route))?;
            let mut arms = Vec::new();
            for (label, walk, route, outcome) in [
                ("Elasticsearch + shared reranker", None, None, &reranked),
                (
                    "Elasticsearch + frozen walk + routes",
                    Some(walk_config),
                    Some(route),
                    &es_routed,
                ),
            ] {
                let trial = trial(walk, route, outcome, &baseline, &supported, &all);
                log(label, &trial.metrics);
                arms.push(Arm {
                    label: label.to_owned(),
                    trial,
                    search_p50_ms: None,
                    search_p95_ms: None,
                });
            }
            pairs.push(paired(
                "Loci routes - Elasticsearch + shared reranker",
                &routed,
                &reranked,
            ));
            pairs.push(paired(
                "Loci routes - Elasticsearch + routes",
                &routed,
                &es_routed,
            ));
            pairs.push(paired(
                "Elasticsearch + routes - Elasticsearch + shared reranker",
                &es_routed,
                &reranked,
            ));
            pairs.push(paired(
                "Loci baseline - Elasticsearch + shared reranker",
                &baseline,
                &reranked,
            ));
            (
                Some(arms),
                "Elasticsearch BM25 + kNN lists (frozen plan) captured for the same queries, \
                 reranked in process by Loci's shared reranker; the frozen walk and routes run \
                 from Elasticsearch's reranked list over the same Loci link graph. Arm deltas \
                 are against the Loci baseline; see `paired` for the other comparisons."
                    .to_owned(),
            )
        }
    };
    Ok(RouteHeldOut {
        queries: bases.len(),
        skipped_without_required: queries.len() - kept.len(),
        walk: walk_config,
        route,
        loci,
        elasticsearch,
        elasticsearch_counterpart,
        paired: pairs,
    })
}
