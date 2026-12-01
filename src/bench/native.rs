//! Elasticsearch ranking BM25 and kNN by itself, as an Elasticsearch user would run it,
//! tuned on development queries only and frozen for one held-out run.
use super::{FrozenComparison, Plan, quality};
use crate::{
    Query, elastic,
    index::Engine,
    ranking::{SearchConfig, Strategy},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::Value;
use std::time::Instant;

const SELECTION: &str = "highest dev nDCG@10, then Recall@100, then lower dev p95, then earliest";

#[derive(Debug, Serialize)]
pub struct NativeTrial {
    options: elastic::Options,
    ndcg_at_10: f64,
    recall_at_100: f64,
    all_support_at_10: Option<f64>,
    p95_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    failed: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct NativeTuning {
    queries: usize,
    selection: &'static str,
    trials: Vec<NativeTrial>,
    pub selected: elastic::Options,
}

/// The grid: summed scores at kNN boosts from 1 to 5,000 (extended past 50, then past 500,
/// each time a HotpotQA dev run selected the largest boost), the `rrf` retriever, and the
/// `linear` retriever, each at two HNSW candidate counts.
fn grid(analyzer: elastic::Analyzer, depth: usize) -> Vec<elastic::Options> {
    let window = depth.max(200);
    let mut natives = Vec::new();
    for knn_boost in [
        1.0, 5.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0,
    ] {
        natives.push(elastic::Native::Sum { knn_boost });
    }
    for rank_window_size in [window, window * 2] {
        natives.push(elastic::Native::Rrf {
            rank_constant: 60,
            rank_window_size,
        });
    }
    for knn_weight in [0.5, 0.7, 0.9] {
        natives.push(elastic::Native::Linear {
            knn_weight,
            rank_window_size: window,
        });
    }
    [256, 512]
        .into_iter()
        .flat_map(|num_candidates| {
            natives.iter().map(move |&native| elastic::Options {
                analyzer,
                num_candidates,
                native: Some(native),
            })
        })
        .collect()
}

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

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((sorted.len() as f64 * fraction).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1]
}

/// Score every grid entry on the development queries and select one by [`SELECTION`].
/// A variant Elasticsearch rejects (for example a retriever its license lacks) is recorded
/// as failed and skipped.
pub fn native_dev(
    engine: &mut Engine,
    queries: &[Query],
    frozen: &FrozenComparison,
    client: &elastic::Client,
) -> Result<NativeTuning> {
    let (config, options) = elastic_plan(frozen)?;
    let info = client.info()?;
    ensure!(
        info.documents == engine.ids.len(),
        "Elasticsearch index {} holds {} documents, the Loci index {}",
        info.index,
        info.documents,
        engine.ids.len()
    );
    ensure!(!queries.is_empty(), "no development queries");
    let mut trials = Vec::new();
    let mut best: Option<((f64, f64, f64), elastic::Options)> = None;
    for candidate in grid(options.analyzer, config.depth) {
        let plan = Plan {
            strategy: Strategy::Elasticsearch,
            config: config.clone(),
            elastic: Some(candidate),
        };
        let mut ndcg = 0.0;
        let mut recall = 0.0;
        let mut support = (0.0, 0usize);
        let mut elapsed = Vec::with_capacity(queries.len());
        let mut failed = None;
        for query in queries {
            let started = Instant::now();
            let result = match plan.search(engine, Some(client), None, query) {
                Ok(result) => result,
                Err(error) => {
                    failed = Some(format!("{error:#}"));
                    break;
                }
            };
            elapsed.push(started.elapsed().as_secs_f64() * 1000.0);
            let ranked = result
                .hits
                .iter()
                .map(|hit| hit.source.id.as_str())
                .collect::<Vec<_>>();
            let quality = quality(query, &ranked, &result);
            ndcg += quality
                .ndcg_at_10
                .with_context(|| format!("no positive dev judgment for {}", query.id))?;
            recall += quality.recall_at_100.unwrap_or_default();
            if let Some(all) = quality.all_evidence_at_10 {
                support.0 += all;
                support.1 += 1;
            }
        }
        elapsed.sort_by(f64::total_cmp);
        let count = queries.len() as f64;
        let trial = NativeTrial {
            options: candidate,
            ndcg_at_10: ndcg / count,
            recall_at_100: recall / count,
            all_support_at_10: (support.1 > 0).then(|| support.0 / support.1 as f64),
            p95_ms: percentile(&elapsed, 0.95),
            failed,
        };
        eprintln!(
            "Dev native trial {}: {:?} nDCG@10 {:.4} Recall@100 {:.4} p95 {:.2} ms{}",
            trials.len() + 1,
            candidate.native,
            trial.ndcg_at_10,
            trial.recall_at_100,
            trial.p95_ms,
            trial
                .failed
                .as_ref()
                .map(|error| format!(" FAILED: {error}"))
                .unwrap_or_default()
        );
        if trial.failed.is_none() {
            let key = (trial.ndcg_at_10, trial.recall_at_100, -trial.p95_ms);
            if best.as_ref().is_none_or(|(best_key, _)| key > *best_key) {
                best = Some((key, candidate));
            }
        }
        trials.push(trial);
    }
    let selected = best
        .context("Elasticsearch rejected every native variant")?
        .1;
    Ok(NativeTuning {
        queries: queries.len(),
        selection: SELECTION,
        trials,
        selected,
    })
}

/// Copy a frozen report with its Elasticsearch plan switched to the selected native ranking.
pub fn freeze_native(frozen: &Value, selected: elastic::Options) -> Result<Value> {
    let mut report = frozen.clone();
    let plan = report["settings"]
        .as_array_mut()
        .context("frozen report has no settings")?
        .iter_mut()
        .find(|plan| plan["strategy"] == "elasticsearch")
        .context("frozen report has no Elasticsearch plan")?;
    plan["elastic"] = serde_json::to_value(selected)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_grid_covers_every_combination_at_two_candidate_counts() {
        let grid = grid(elastic::Analyzer::English, 200);
        assert_eq!(grid.len(), 30);
        assert!(grid.iter().all(|options| options.native.is_some()));
        assert_eq!(
            grid.iter()
                .filter(|options| options.num_candidates == 512)
                .count(),
            15
        );
    }

    #[test]
    fn freezing_switches_only_the_elasticsearch_plan() -> Result<()> {
        let frozen = json!({"settings": [
            {"strategy": "hybrid", "config": {"limit": 100}},
            {"strategy": "elasticsearch", "config": {"limit": 100},
             "elastic": {"analyzer": "english", "num_candidates": 256}}
        ]});
        let selected = elastic::Options {
            analyzer: elastic::Analyzer::English,
            num_candidates: 512,
            native: Some(elastic::Native::Rrf {
                rank_constant: 60,
                rank_window_size: 200,
            }),
        };
        let report = freeze_native(&frozen, selected)?;
        assert_eq!(report["settings"][0], frozen["settings"][0]);
        assert_eq!(report["settings"][1]["elastic"]["num_candidates"], 512);
        assert_eq!(report["settings"][1]["elastic"]["native"]["combine"], "rrf");
        Ok(())
    }
}
