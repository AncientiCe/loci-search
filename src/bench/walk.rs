//! Phase 1 palace walk tuning on development queries only.
//!
//! The frozen plan runs once per query with `limit = depth`, so every reranked candidate
//! and its score is kept; each grid point then walks and merges in process with the same
//! [`crate::walk`] functions the search path calls, and the selected walks are re-run
//! through the full search to confirm identical top-100 rankings and to time them.
use super::{
    FrozenComparison, Interval, Quality, bootstrap, milliseconds, quality, validate_queries,
};
use crate::{
    Query,
    index::Engine,
    ranking::{
        RegionalRerank, SearchConfig, SearchResult, Strategy, coverage_weights, rerank_weights,
    },
    terms,
    walk::{self, WalkConfig, WalkVariant},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{collections::BTreeMap, path::Path, time::Instant};

pub const SEEDS: [usize; 3] = [5, 10, 20];
pub const PER_SEED: [usize; 3] = [8, 16, 32];
pub const LAMBDAS: [f64; 4] = [0.0, 0.02, 0.05, 0.1];
pub const PROTECT: [usize; 3] = [0, 3, 5];
pub const MAX_WALKED: usize = 200;
/// Largest dev nDCG@10 loss (mean paired difference) a selected walk may cost.
pub const NDCG_TOLERANCE: f64 = 0.005;
/// Largest p95 walk overhead a selected walk may cost, in milliseconds.
pub const OVERHEAD_P95_MS: f64 = 1.0;
/// Interleaved timing passes over every development query per arm.
const LATENCY_ROUNDS: usize = 3;
const CUTOFF: usize = 100;

const SELECTION: &str = "maximise dev all-support@100, then all-support@10, subject to mean paired \
    nDCG@10 difference >= -0.005 and walk overhead p95 <= 1 ms; then higher nDCG@10, fewer \
    seeds x per-seed, lower lambda, lower protect, variant order links, places, disambiguate, \
    region. A walk is frozen only when it beats the baseline on all-support@100, or ties it \
    and beats all-support@10.";

#[derive(Clone, Copy, Default, Serialize)]
pub struct Metrics {
    all_support_at_5: f64,
    all_support_at_10: f64,
    all_support_at_100: f64,
    ndcg_at_10: f64,
    recall_at_100: f64,
    /// nDCG@10 over queries whose baseline already has every support passage in the top 10.
    ndcg_at_10_supported_at_10: f64,
}

#[derive(Serialize)]
struct Trial {
    walk: WalkConfig,
    metrics: Metrics,
    ndcg_at_10_delta: Interval,
    all_support_at_100_delta: Interval,
    all_support_at_10_delta: Interval,
    gained_at_100: usize,
    lost_at_100: usize,
    walked_mean: f64,
    walked_in_top_100_mean: f64,
    overhead_p50_ms: f64,
    overhead_p95_ms: f64,
    eligible: bool,
}

/// A walk (or none) re-run through the full search and timed.
#[derive(Serialize)]
struct Arm {
    label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    walk: Option<WalkConfig>,
    metrics: Metrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    ndcg_at_10_delta: Option<Interval>,
    #[serde(skip_serializing_if = "Option::is_none")]
    all_support_at_100_delta: Option<Interval>,
    #[serde(skip_serializing_if = "Option::is_none")]
    overhead_p95_ms: Option<f64>,
    search_p50_ms: f64,
    search_p95_ms: f64,
}

#[derive(Serialize)]
pub struct WalkTuning {
    queries: usize,
    selection: &'static str,
    elasticsearch_counterpart: &'static str,
    baseline: Arm,
    /// Best grid point per variant under the selection rule, re-run in full.
    best_by_variant: Vec<Arm>,
    /// Every variant at the selected walk's knobs: the loci-versus-links difference.
    variants_at_selected: Vec<Arm>,
    /// The selected walk with in-links also followed.
    #[serde(skip_serializing_if = "Option::is_none")]
    incoming_ablation: Option<Arm>,
    trials: Vec<Trial>,
    pub selected: Option<WalkConfig>,
}

/// One development query's frozen-plan ranking and the inputs a walk scores with.
pub(super) struct Base<'a> {
    pub query: &'a Query,
    pub result: SearchResult,
    pub ranked: Vec<(usize, f64)>,
    pub vector: Vec<f32>,
    pub weights: BTreeMap<String, f64>,
    pub rerank: RegionalRerank,
}

/// Rank every query with the frozen plan at `limit = depth`, keeping every reranked
/// candidate and its score.
pub(super) fn bases<'a>(
    engine: &Engine,
    queries: &[&'a Query],
    strategy: Strategy,
    config: &SearchConfig,
) -> Result<Vec<Base<'a>>> {
    let full = SearchConfig {
        limit: config.depth,
        ..config.clone()
    };
    eprintln!("Ranking {} dev queries with the frozen plan", queries.len());
    let mut bases = Vec::with_capacity(queries.len());
    for &query in queries {
        let result = engine.search_prepared(query, strategy, &full)?;
        let ranked = result
            .hits
            .iter()
            .map(|hit| {
                let id = engine
                    .ids
                    .binary_search(&hit.source.id)
                    .map_err(|_| anyhow::anyhow!("unknown hit {}", hit.source.id))?;
                Ok((id, hit.score))
            })
            .collect::<Result<Vec<_>>>()?;
        bases.push(Base {
            query,
            result,
            ranked,
            vector: engine.query_vector(query)?,
            weights: coverage_weights(engine, &terms(&query.text).collect())?,
            rerank: rerank_weights(strategy, config, &query.text),
        });
    }
    Ok(bases)
}

struct Outcome {
    qualities: Vec<Quality>,
    rankings: Vec<Vec<usize>>,
    overhead_ms: Vec<f64>,
    walked: Vec<usize>,
    walked_in_top: Vec<usize>,
}

pub fn walk_dev(
    engine: &mut Engine,
    queries: &[Query],
    frozen: &FrozenComparison,
) -> Result<WalkTuning> {
    let config = frozen.regional_config(engine)?.clone();
    let strategy = frozen.loci_strategy()?;
    ensure!(
        config.limit == CUTOFF && config.walk.is_none(),
        "walk tuning needs a frozen top-100 plan without a walk"
    );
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
    let baseline = run(engine, &bases, None)?;
    let supported = baseline
        .qualities
        .iter()
        .map(|quality| quality.all_evidence_at_10 == Some(1.0))
        .collect::<Vec<_>>();
    let baseline_metrics = metrics(&baseline.qualities, &supported);
    let mut trials = Vec::new();
    for variant in WalkVariant::ALL {
        for seeds in SEEDS {
            for per_seed in PER_SEED {
                for lambda in LAMBDAS {
                    for protect in PROTECT {
                        let walk = WalkConfig {
                            seeds,
                            per_seed,
                            max_walked: MAX_WALKED,
                            lambda,
                            protect,
                            incoming: false,
                            variant,
                        };
                        let outcome = run(engine, &bases, Some(&walk))?;
                        let trial = trial(walk, &outcome, &baseline, &supported);
                        eprintln!(
                            "{variant:?} M={seeds} per_seed={per_seed} lambda={lambda} P={protect}: all-support@100 {:.4} @10 {:.4} nDCG@10 {:.4} overhead p95 {:.3} ms",
                            trial.metrics.all_support_at_100,
                            trial.metrics.all_support_at_10,
                            trial.metrics.ndcg_at_10,
                            trial.overhead_p95_ms
                        );
                        trials.push(trial);
                    }
                }
            }
        }
    }
    let better = |trial: &Trial| {
        trial.metrics.all_support_at_100 > baseline_metrics.all_support_at_100
            || (trial.metrics.all_support_at_100 == baseline_metrics.all_support_at_100
                && trial.metrics.all_support_at_10 > baseline_metrics.all_support_at_10)
    };
    let pick = |variant: Option<WalkVariant>| {
        trials
            .iter()
            .filter(|trial| trial.eligible && variant.is_none_or(|v| trial.walk.variant == v))
            .min_by(|a, b| rank(a, b))
    };
    let selected = pick(None)
        .filter(|trial| better(trial))
        .map(|trial| trial.walk);
    eprintln!("Checking the selected walks through the full search");
    let mut baseline_arm = arm(
        engine, &bases, &baseline, &config, strategy, "baseline", None, &supported,
    )?;
    let mut best_by_variant = Vec::new();
    for variant in WalkVariant::ALL {
        if let Some(trial) = pick(Some(variant)) {
            best_by_variant.push(arm(
                engine,
                &bases,
                &baseline,
                &config,
                strategy,
                &format!("best {variant:?}"),
                Some(trial.walk),
                &supported,
            )?);
        }
    }
    let mut variants_at_selected = Vec::new();
    let mut incoming_ablation = None;
    if let Some(chosen) = selected {
        for variant in WalkVariant::ALL {
            variants_at_selected.push(arm(
                engine,
                &bases,
                &baseline,
                &config,
                strategy,
                &format!("{variant:?} at selected knobs"),
                Some(WalkConfig { variant, ..chosen }),
                &supported,
            )?);
        }
        incoming_ablation = Some(arm(
            engine,
            &bases,
            &baseline,
            &config,
            strategy,
            "selected + in-links",
            Some(WalkConfig {
                incoming: true,
                ..chosen
            }),
            &supported,
        )?);
    }
    eprintln!("Timing every arm, interleaved");
    {
        let mut arms = std::iter::once(&mut baseline_arm)
            .chain(best_by_variant.iter_mut())
            .chain(variants_at_selected.iter_mut())
            .chain(incoming_ablation.iter_mut())
            .collect::<Vec<_>>();
        let configs = arms
            .iter()
            .map(|arm| SearchConfig {
                walk: arm.walk,
                ..config.clone()
            })
            .collect::<Vec<_>>();
        for (arm, (p50, p95)) in arms
            .iter_mut()
            .zip(latency(engine, &bases, strategy, &configs)?)
        {
            arm.search_p50_ms = p50;
            arm.search_p95_ms = p95;
        }
    }
    Ok(WalkTuning {
        queries: bases.len(),
        selection: SELECTION,
        elasticsearch_counterpart: "skipped: no development-query Elasticsearch traces exist (every \
            saved ES trace is held-out test), and Elasticsearch is not started for tuning",
        baseline: baseline_arm,
        best_by_variant,
        variants_at_selected,
        incoming_ablation,
        trials,
        selected,
    })
}

/// Selection order: better first.
fn rank(a: &Trial, b: &Trial) -> std::cmp::Ordering {
    let cost = |trial: &Trial| trial.walk.seeds * trial.walk.per_seed;
    b.metrics
        .all_support_at_100
        .total_cmp(&a.metrics.all_support_at_100)
        .then(
            b.metrics
                .all_support_at_10
                .total_cmp(&a.metrics.all_support_at_10),
        )
        .then(b.metrics.ndcg_at_10.total_cmp(&a.metrics.ndcg_at_10))
        .then(cost(a).cmp(&cost(b)))
        .then(a.walk.lambda.total_cmp(&b.walk.lambda))
        .then(a.walk.protect.cmp(&b.walk.protect))
        .then(a.walk.variant.cmp(&b.walk.variant))
}

/// Walk and merge every base ranking in process; `None` keeps the frozen ranking.
fn run(engine: &Engine, bases: &[Base<'_>], config: Option<&WalkConfig>) -> Result<Outcome> {
    let (links, places) = engine.walk_graph().context("prepare the walk first")?;
    let mut outcome = Outcome {
        qualities: Vec::with_capacity(bases.len()),
        rankings: Vec::with_capacity(bases.len()),
        overhead_ms: Vec::with_capacity(bases.len()),
        walked: Vec::with_capacity(bases.len()),
        walked_in_top: Vec::with_capacity(bases.len()),
    };
    for base in bases {
        let started = Instant::now();
        let mut ranked = base.ranked.clone();
        let mut added = Vec::new();
        if let Some(config) = config {
            let context = walk::Context {
                engine,
                index: engine.regional_index(),
                links,
                places,
                query: &base.query.text,
                vector: &base.vector,
                weights: &base.weights,
                rerank: base.rerank,
            };
            let mut work = crate::ranking::Work::default();
            let walked = walk::walk(&context, &ranked, config, &mut work);
            added = walked.iter().map(|step| step.id).collect();
            walk::merge(
                &mut ranked,
                walked.into_iter().map(|step| (step.id, step.score)),
                config.protect,
                |&(id, score)| (score, id),
            );
        }
        ranked.truncate(CUTOFF);
        outcome.overhead_ms.push(milliseconds(started));
        let ids = ranked.iter().map(|&(id, _)| id).collect::<Vec<_>>();
        let names = ids
            .iter()
            .map(|&id| engine.ids[id].as_str())
            .collect::<Vec<_>>();
        outcome
            .qualities
            .push(quality(base.query, &names, &base.result));
        outcome.walked.push(added.len());
        outcome
            .walked_in_top
            .push(ids.iter().filter(|id| added.contains(id)).count());
        outcome.rankings.push(ids);
    }
    Ok(outcome)
}

pub(super) fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0), |(sum, count), value| (sum + value, count + 1));
    if count == 0 {
        0.0
    } else {
        sum / f64::from(count)
    }
}

fn metrics(qualities: &[Quality], supported: &[bool]) -> Metrics {
    let field = |get: fn(&Quality) -> Option<f64>| mean(qualities.iter().filter_map(get));
    Metrics {
        all_support_at_5: field(|q| q.all_evidence_at_5),
        all_support_at_10: field(|q| q.all_evidence_at_10),
        all_support_at_100: field(|q| q.all_evidence_at_100),
        ndcg_at_10: field(|q| q.ndcg_at_10),
        recall_at_100: field(|q| q.recall_at_100),
        ndcg_at_10_supported_at_10: mean(
            qualities
                .iter()
                .zip(supported)
                .filter(|(_, supported)| **supported)
                .filter_map(|(q, _)| q.ndcg_at_10),
        ),
    }
}

fn delta(walked: &[Quality], baseline: &[Quality], get: fn(&Quality) -> Option<f64>) -> Interval {
    let differences = walked
        .iter()
        .zip(baseline)
        .filter_map(|(a, b)| Some(get(a)? - get(b)?))
        .collect::<Vec<_>>();
    bootstrap(&differences).expect("development queries have judgments")
}

pub(super) fn percentile(values: &[f64], fraction: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    sorted[((sorted.len() as f64 * fraction).ceil() as usize).max(1) - 1]
}

fn trial(walk: WalkConfig, outcome: &Outcome, baseline: &Outcome, supported: &[bool]) -> Trial {
    let metrics = metrics(&outcome.qualities, supported);
    let ndcg_at_10_delta = delta(&outcome.qualities, &baseline.qualities, |q| q.ndcg_at_10);
    let overhead_p95_ms = percentile(&outcome.overhead_ms, 0.95);
    let (mut gained, mut lost) = (0, 0);
    for (a, b) in outcome.qualities.iter().zip(&baseline.qualities) {
        match (a.all_evidence_at_100, b.all_evidence_at_100) {
            (Some(1.0), Some(0.0)) => gained += 1,
            (Some(0.0), Some(1.0)) => lost += 1,
            _ => {}
        }
    }
    Trial {
        walk,
        metrics,
        ndcg_at_10_delta,
        all_support_at_100_delta: delta(&outcome.qualities, &baseline.qualities, |q| {
            q.all_evidence_at_100
        }),
        all_support_at_10_delta: delta(&outcome.qualities, &baseline.qualities, |q| {
            q.all_evidence_at_10
        }),
        gained_at_100: gained,
        lost_at_100: lost,
        walked_mean: mean(outcome.walked.iter().map(|&n| n as f64)),
        walked_in_top_100_mean: mean(outcome.walked_in_top.iter().map(|&n| n as f64)),
        overhead_p50_ms: percentile(&outcome.overhead_ms, 0.5),
        overhead_p95_ms,
        eligible: ndcg_at_10_delta.mean >= -NDCG_TOLERANCE && overhead_p95_ms <= OVERHEAD_P95_MS,
    }
}

/// Re-run `walk` through the full search and check it ranks exactly as the in-process
/// grid did; [`latency`] times it afterwards.
#[allow(clippy::too_many_arguments)]
fn arm(
    engine: &mut Engine,
    bases: &[Base<'_>],
    baseline: &Outcome,
    config: &SearchConfig,
    strategy: Strategy,
    label: &str,
    walk: Option<WalkConfig>,
    supported: &[bool],
) -> Result<Arm> {
    let grid = run(engine, bases, walk.as_ref())?;
    let config = SearchConfig {
        walk,
        ..config.clone()
    };
    engine.prepare(strategy, &config)?;
    for (base, expected) in bases.iter().zip(&grid.rankings) {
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
            "{label}: the full search ranked query {} differently from the walk grid",
            base.query.id
        );
    }
    Ok(Arm {
        label: label.to_owned(),
        walk,
        metrics: metrics(&grid.qualities, supported),
        ndcg_at_10_delta: walk
            .map(|_| delta(&grid.qualities, &baseline.qualities, |q| q.ndcg_at_10)),
        all_support_at_100_delta: walk.map(|_| {
            delta(&grid.qualities, &baseline.qualities, |q| {
                q.all_evidence_at_100
            })
        }),
        overhead_p95_ms: walk.map(|_| percentile(&grid.overhead_ms, 0.95)),
        search_p50_ms: 0.0,
        search_p95_ms: 0.0,
    })
}

/// Warm, then time every config on every query in a rotating order, `LATENCY_ROUNDS` times,
/// so no arm is favoured by running first or last. Returns p50 and p95 per config.
pub(super) fn latency(
    engine: &Engine,
    bases: &[Base<'_>],
    strategy: Strategy,
    configs: &[SearchConfig],
) -> Result<Vec<(f64, f64)>> {
    for config in configs {
        for base in bases.iter().take(32) {
            engine.search_prepared(base.query, strategy, config)?;
        }
    }
    let mut durations = vec![Vec::new(); configs.len()];
    for round in 0..LATENCY_ROUNDS {
        for (n, base) in bases.iter().enumerate() {
            for k in 0..configs.len() {
                let arm = (k + n + round) % configs.len();
                let started = Instant::now();
                engine.search_prepared(base.query, strategy, &configs[arm])?;
                durations[arm].push(milliseconds(started));
            }
        }
    }
    Ok(durations
        .iter()
        .map(|durations| (percentile(durations, 0.5), percentile(durations, 0.95)))
        .collect())
}

/// Write `frozen` (a comparison report) with `walk` set on its Loci plan.
pub fn freeze_walk(frozen: &Path, walk: &WalkConfig, out: &Path) -> Result<()> {
    let mut report: serde_json::Value = serde_json::from_slice(&std::fs::read(frozen)?)?;
    let plans = report["settings"]
        .as_array_mut()
        .context("frozen report has no settings")?;
    let plan = plans
        .iter_mut()
        .find(|plan| matches!(plan["strategy"].as_str(), Some("regional" | "hybrid")))
        .context("frozen report has no regional or hybrid plan")?;
    plan["config"]["walk"] = serde_json::to_value(walk)?;
    std::fs::write(out, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
