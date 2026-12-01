//! All-support depth: how often every required passage of a multi-hop query is in the top k.
use super::{FrozenComparison, all_evidence, validate_queries};
use crate::{Query, index::Engine, ranking::Strategy};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

/// Depths reported for every ranking.
pub const DEPTHS: [usize; 5] = [2, 5, 10, 20, 100];

#[derive(Debug, Serialize)]
pub struct Support {
    source: String,
    strategy: Strategy,
    queries: usize,
    /// Fraction of queries with every required passage in the top k, keyed by k.
    all_support_at: BTreeMap<usize, f64>,
    /// Queries missing at least one required passage from the top 10.
    misses_at_10: usize,
    /// Of those, every missing passage is ranked 11 to 100.
    misses_at_10_ranked_11_to_100: usize,
    /// Of those, at least one missing passage is outside the top 100.
    misses_at_10_outside_100: usize,
    /// Of those, no required passage is in the top 10.
    misses_at_10_with_none_in_top_10: usize,
    /// Queries whose later repeats ranked differently from repeat 0 (trace input only).
    #[serde(skip_serializing_if = "Option::is_none")]
    unstable_rankings: Option<usize>,
}

#[derive(Deserialize)]
struct TraceLine {
    repeat: usize,
    query: String,
    ranked: Vec<String>,
    result: TraceResult,
}

#[derive(Deserialize)]
struct TraceResult {
    strategy: Strategy,
}

/// Score every strategy found in a bench `traces.jsonl` against `queries`, using repeat 0.
pub fn from_traces(queries: &[Query], traces: &Path) -> Result<Vec<Support>> {
    // Keyed by strategy name: `Strategy` is not `Ord`.
    let mut rankings = BTreeMap::<String, (Strategy, BTreeMap<String, Vec<String>>)>::new();
    let mut unstable = BTreeMap::<String, usize>::new();
    let mut later = Vec::new();
    for line in BufReader::new(File::open(traces)?).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let trace = serde_json::from_str::<TraceLine>(&line)
            .with_context(|| format!("parse a trace in {}", traces.display()))?;
        if trace.repeat == 0 {
            let strategy = trace.result.strategy;
            let previous = rankings
                .entry(format!("{strategy:?}"))
                .or_insert_with(|| (strategy, BTreeMap::new()))
                .1
                .insert(trace.query, trace.ranked);
            ensure!(previous.is_none(), "duplicate repeat 0 trace");
        } else {
            later.push(trace);
        }
    }
    for trace in later {
        let first = rankings
            .get(&format!("{:?}", trace.result.strategy))
            .and_then(|(_, ranked)| ranked.get(&trace.query))
            .context("a later repeat has no repeat 0 trace")?;
        if *first != trace.ranked {
            *unstable
                .entry(format!("{:?}", trace.result.strategy))
                .or_default() += 1;
        }
    }
    let source = traces.display().to_string();
    rankings
        .into_iter()
        .map(|(name, (strategy, ranked))| {
            let mut support = score(&source, strategy, queries, &ranked)?;
            support.unstable_rankings = Some(unstable.get(&name).copied().unwrap_or(0));
            Ok(support)
        })
        .collect()
}

/// Run the frozen Loci plan in process on precomputed query vectors and score it.
pub fn live(engine: &mut Engine, queries: &[Query], frozen: &FrozenComparison) -> Result<Support> {
    let config = frozen.regional_config(engine)?.clone();
    let strategy = frozen.loci_strategy()?;
    engine.prepare(strategy, &config)?;
    validate_queries(engine, queries)?;
    let mut ranked = BTreeMap::new();
    for query in queries {
        let result = engine.search(query, strategy, &config)?;
        ranked.insert(
            query.id.clone(),
            result.hits.into_iter().map(|hit| hit.source.id).collect(),
        );
    }
    score("in-process", strategy, queries, &ranked)
}

fn score(
    source: &str,
    strategy: Strategy,
    queries: &[Query],
    rankings: &BTreeMap<String, Vec<String>>,
) -> Result<Support> {
    let mut found = [0_usize; DEPTHS.len()];
    let mut scored = 0;
    let (mut misses, mut near, mut outside, mut none) = (0, 0, 0, 0);
    for query in queries.iter().filter(|query| !query.required.is_empty()) {
        let ranked = rankings
            .get(&query.id)
            .with_context(|| format!("{strategy:?} has no ranking for query {}", query.id))?;
        let ranked = ranked.iter().map(String::as_str).collect::<Vec<_>>();
        scored += 1;
        for (count, &k) in found.iter_mut().zip(&DEPTHS) {
            *count += usize::from(all_evidence(query, &ranked, k) == Some(1.0));
        }
        let ranks = query
            .required
            .iter()
            .map(|id| ranked.iter().take(100).position(|hit| hit == id))
            .collect::<Vec<_>>();
        if ranks.iter().all(|rank| rank.is_some_and(|rank| rank < 10)) {
            continue;
        }
        misses += 1;
        if ranks.iter().any(Option::is_none) {
            outside += 1;
        } else {
            near += 1;
        }
        none += usize::from(!ranks.iter().any(|rank| rank.is_some_and(|rank| rank < 10)));
    }
    ensure!(scored > 0, "no queries have required passages");
    Ok(Support {
        source: source.into(),
        strategy,
        queries: scored,
        all_support_at: DEPTHS
            .iter()
            .zip(found)
            .map(|(&k, count)| (k, count as f64 / scored as f64))
            .collect(),
        misses_at_10: misses,
        misses_at_10_ranked_11_to_100: near,
        misses_at_10_outside_100: outside,
        misses_at_10_with_none_in_top_10: none,
        unstable_rankings: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(id: &str, required: &[&str]) -> Query {
        Query {
            id: id.into(),
            text: String::new(),
            embedding: crate::generation::minilm_embedding(),
            vector: Vec::new(),
            group: "general".into(),
            judgments: BTreeMap::new(),
            required: required.iter().map(|id| (*id).into()).collect(),
        }
    }

    #[test]
    fn misses_split_by_where_the_absent_support_ranks() {
        let queries = [
            query("hit", &["a", "b"]),
            query("near", &["a", "z"]),
            query("gone", &["a", "missing"]),
        ];
        let mut long = (0..30).map(|n| n.to_string()).collect::<Vec<_>>();
        long.insert(0, "a".into());
        long.push("z".into());
        let rankings = BTreeMap::from([
            ("hit".to_string(), vec!["b".into(), "x".into(), "a".into()]),
            ("near".to_string(), long.clone()),
            ("gone".to_string(), long),
        ]);
        let support = score("test", Strategy::Hybrid, &queries, &rankings).unwrap();
        assert_eq!(support.queries, 3);
        assert_eq!(support.all_support_at[&2], 0.0);
        assert_eq!(support.all_support_at[&5], 1.0 / 3.0);
        assert_eq!(support.all_support_at[&100], 2.0 / 3.0);
        assert_eq!(support.misses_at_10, 2);
        assert_eq!(support.misses_at_10_ranked_11_to_100, 1);
        assert_eq!(support.misses_at_10_outside_100, 1);
        assert_eq!(support.misses_at_10_with_none_in_top_10, 0);
    }
}
