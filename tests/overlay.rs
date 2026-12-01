use loci_search::{
    Embedding, Normalization, Passage, Query,
    index::{Engine, ingest},
    overlay::Overlay,
    ranking::{SearchConfig, SearchResult, Strategy},
};
use std::collections::{BTreeMap, HashSet};

const DIMENSIONS: usize = 8;

fn embedding() -> Embedding {
    Embedding {
        model_revision: "overlay-v1".into(),
        dimensions: DIMENSIONS,
        normalization: Normalization::L2,
    }
}

fn axis(hot: usize, tilt: f32) -> Vec<f32> {
    let mut vector = vec![0.0; DIMENSIONS];
    vector[hot] = 1.0;
    vector[(hot + 1) % DIMENSIONS] = tilt;
    vector
}

fn passage(document: &str, revision: &str, text: &str, vector: Vec<f32>) -> Passage {
    Passage {
        id: format!("{document}:0"),
        document: document.into(),
        revision: revision.into(),
        start: 0,
        end: text.len() as u64,
        text: text.into(),
        metadata: BTreeMap::new(),
        vector,
    }
}

/// Forty filler passages around the other axes, plus a few near the query.
fn base() -> Vec<Passage> {
    let mut passages = vec![
        passage(
            "keep",
            "1",
            "a lighthouse keeper on the northern island",
            axis(0, 0.3),
        ),
        passage(
            "stale",
            "1",
            "an outdated note about the lighthouse",
            axis(0, 0.2),
        ),
        passage("gone", "1", "the lighthouse closed long ago", axis(0, 0.1)),
    ];
    for index in 0..40 {
        passages.push(passage(
            &format!("filler-{index}"),
            "1",
            &format!("unrelated filler text number {index}"),
            axis(1 + index % 7, 0.05 * index as f32),
        ));
    }
    passages
}

fn question() -> Query {
    Query {
        id: "q".into(),
        text: "who kept the lighthouse".into(),
        embedding: embedding(),
        vector: axis(0, 0.0),
        group: "general".into(),
        judgments: BTreeMap::new(),
        required: Vec::new(),
    }
}

fn config() -> SearchConfig {
    SearchConfig {
        limit: 5,
        depth: 10,
        rescue: 3,
        graph_candidates: Some(6),
        ..SearchConfig::hybrid(5)
    }
}

fn ids(result: &SearchResult) -> Vec<&str> {
    result
        .hits
        .iter()
        .map(|hit| hit.source.id.as_str())
        .collect()
}

fn open(directory: &std::path::Path, name: &str, passages: Vec<Passage>) -> anyhow::Result<Engine> {
    let db = directory.join(name);
    ingest(&db, passages, embedding(), 16)?;
    let mut engine = Engine::open(&db)?;
    engine.prepare(Strategy::Hybrid, &config())?;
    Ok(engine)
}

#[test]
fn an_empty_overlay_returns_the_plain_search() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let engine = open(directory.path(), "base.sqlite", base())?;
    let plain = engine.search_prepared(&question(), Strategy::Hybrid, &config())?;
    let overlay = Overlay::new(Vec::new(), HashSet::new())?;
    let overlaid = engine.search_overlay(&question(), Strategy::Hybrid, &config(), &overlay)?;
    assert_eq!(ids(&overlaid), ids(&plain));
    assert_eq!(
        overlaid
            .hits
            .iter()
            .map(|hit| hit.score)
            .collect::<Vec<_>>(),
        plain.hits.iter().map(|hit| hit.score).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn an_overlay_matches_a_full_rebuild_with_the_same_changes() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let engine = open(directory.path(), "base.sqlite", base())?;
    // Add a document, rewrite one, delete one.
    let fresh = passage(
        "fresh",
        "1",
        "the lighthouse keeper was Marlowe",
        axis(0, 0.0),
    );
    let rewritten = passage(
        "stale",
        "2",
        "a corrected note on the lighthouse keeper",
        axis(0, 0.05),
    );
    let changed = ["fresh", "stale", "gone"]
        .into_iter()
        .map(String::from)
        .collect::<HashSet<_>>();
    let overlay = Overlay::new(
        vec![
            passage("fresh", "1", &fresh.text, fresh.vector.clone()),
            passage("stale", "2", &rewritten.text, rewritten.vector.clone()),
        ],
        changed,
    )?;
    let overlaid = engine.search_overlay(&question(), Strategy::Hybrid, &config(), &overlay)?;

    let mut rebuilt_passages = base()
        .into_iter()
        .filter(|passage| !matches!(passage.document.as_str(), "stale" | "gone"))
        .collect::<Vec<_>>();
    rebuilt_passages.push(fresh);
    rebuilt_passages.push(rewritten);
    let rebuilt = open(directory.path(), "rebuilt.sqlite", rebuilt_passages)?;
    let full = rebuilt.search_prepared(&question(), Strategy::Hybrid, &config())?;

    assert_eq!(ids(&overlaid), ids(&full));
    assert_eq!(overlaid.hits[0].source.document, "fresh");
    let stale = overlaid
        .hits
        .iter()
        .find(|hit| hit.source.document == "stale")
        .expect("the rewritten document is found");
    assert_eq!(stale.source.revision, "2");
    assert!(
        overlaid
            .hits
            .iter()
            .all(|hit| hit.source.document != "gone")
    );
    // Scores differ only through term statistics, which the overlay takes from the old build.
    for (a, b) in overlaid.hits.iter().zip(&full.hits) {
        assert!(
            (a.score - b.score).abs() < 0.02,
            "{a:?} vs {b:?}",
            a = a.score,
            b = b.score
        );
    }
    Ok(())
}

#[test]
fn an_overlay_passage_must_belong_to_a_changed_document() {
    let error = Overlay::new(
        vec![passage("fresh", "1", "text", axis(0, 0.0))],
        HashSet::new(),
    )
    .err()
    .expect("rejected");
    assert!(error.to_string().contains("not marked as changed"));
}

#[test]
fn extending_an_overlay_equals_building_it_from_all_changes() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let engine = open(directory.path(), "base.sqlite", base())?;
    let set = |ids: &[&str]| ids.iter().map(|id| id.to_string()).collect::<HashSet<_>>();
    // First write: add "fresh", rewrite "stale". Second write: rewrite "fresh", delete "gone".
    let first = Overlay::new(
        vec![
            passage(
                "fresh",
                "1",
                "an early draft about the lighthouse",
                axis(0, 0.4),
            ),
            passage(
                "stale",
                "2",
                "a corrected note on the lighthouse keeper",
                axis(0, 0.05),
            ),
        ],
        set(&["fresh", "stale"]),
    )?;
    // Search once so the first overlay computes its mask before it is extended.
    engine.search_overlay(&question(), Strategy::Hybrid, &config(), &first)?;
    let extended = first.extend(
        vec![passage(
            "fresh",
            "2",
            "the lighthouse keeper was Marlowe",
            axis(0, 0.0),
        )],
        set(&["fresh", "gone"]),
    )?;
    let whole = Overlay::new(
        vec![
            passage(
                "stale",
                "2",
                "a corrected note on the lighthouse keeper",
                axis(0, 0.05),
            ),
            passage(
                "fresh",
                "2",
                "the lighthouse keeper was Marlowe",
                axis(0, 0.0),
            ),
        ],
        set(&["fresh", "stale", "gone"]),
    )?;
    assert_eq!(extended.passages(), 2);
    assert_eq!(extended.removed(), 3);
    let a = engine.search_overlay(&question(), Strategy::Hybrid, &config(), &extended)?;
    let b = engine.search_overlay(&question(), Strategy::Hybrid, &config(), &whole)?;
    assert_eq!(ids(&a), ids(&b));
    assert_eq!(
        a.hits
            .iter()
            .map(|hit| (hit.score, hit.source.revision.clone()))
            .collect::<Vec<_>>(),
        b.hits
            .iter()
            .map(|hit| (hit.score, hit.source.revision.clone()))
            .collect::<Vec<_>>()
    );
    assert!(a.hits.iter().all(|hit| hit.source.document != "gone"));
    assert_eq!(a.hits[0].source.revision, "2");
    Ok(())
}

/// Times an overlay the size `loci serve` reached on a 100,000-document index during
/// sustained writes: about 9,600 changed passages, 384 dimensions. Run with
/// `cargo test --release --test overlay -- --ignored --nocapture`.
#[test]
#[ignore = "timing; run on demand in release mode"]
fn time_a_large_overlay() -> anyhow::Result<()> {
    const DIMS: usize = 384;
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let words = (0..2_000).map(|i| format!("w{i}")).collect::<Vec<_>>();
    let mut make = |document: String, revision: &str| {
        let text = (0..50)
            .map(|_| words[(next() % words.len() as u64) as usize].as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let vector = (0..DIMS)
            .map(|_| (next() % 2_000) as f32 / 1_000.0 - 1.0)
            .collect::<Vec<_>>();
        let mut metadata = BTreeMap::new();
        metadata.insert("title".to_string(), serde_json::json!(document.clone()));
        Passage {
            id: format!("{document}:0"),
            document,
            revision: revision.into(),
            start: 0,
            end: text.len() as u64,
            text,
            metadata,
            vector,
        }
    };
    let base = (0..5_000)
        .map(|i| make(format!("doc-{i}"), "1"))
        .collect::<Vec<_>>();
    // Half the overlay rewrites indexed documents; the rest are new.
    let fresh = (0..9_600)
        .map(|i| {
            let name = if i < 2_500 {
                format!("doc-{i}")
            } else {
                format!("new-{i}")
            };
            make(name, "2")
        })
        .collect::<Vec<_>>();
    let embedding = Embedding {
        model_revision: "overlay-timing".into(),
        dimensions: DIMS,
        normalization: Normalization::L2,
    };
    let directory = tempfile::tempdir()?;
    let db = directory.path().join("timing.sqlite");
    ingest(&db, base, embedding.clone(), 64)?;
    let config = SearchConfig::hybrid(10);
    let mut engine = Engine::open(&db)?;
    engine.prepare(Strategy::Hybrid, &config)?;
    let changed = fresh
        .iter()
        .map(|p| p.document.clone())
        .collect::<HashSet<_>>();
    let hidden_only = Overlay::new(Vec::new(), changed.clone())?;
    let first_overlay = Overlay::new(fresh.clone(), changed.clone())?;
    let overlay = Overlay::new(fresh, changed)?;
    let query = Query {
        id: "q".into(),
        text: "w17 w404 w1999 w3 w250".into(),
        embedding,
        vector: (0..DIMS).map(|i| (i as f32).sin()).collect(),
        group: "general".into(),
        judgments: BTreeMap::new(),
        required: Vec::new(),
    };
    let time =
        |run: &dyn Fn() -> anyhow::Result<SearchResult>| -> anyhow::Result<(f64, SearchResult)> {
            let mut result = run()?;
            let mut samples = Vec::new();
            for _ in 0..30 {
                let started = std::time::Instant::now();
                result = run()?;
                samples.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            samples.sort_by(f64::total_cmp);
            Ok((samples[samples.len() / 2], result))
        };
    let (plain_ms, _) = time(&|| engine.search_prepared(&query, Strategy::Hybrid, &config))?;
    let started = std::time::Instant::now();
    engine.search_overlay(&query, Strategy::Hybrid, &config, &hidden_only)?;
    let rows_ms = started.elapsed().as_secs_f64() * 1000.0;
    let started = std::time::Instant::now();
    engine.search_overlay(&query, Strategy::Hybrid, &config, &first_overlay)?;
    let first_ms = started.elapsed().as_secs_f64() * 1000.0;
    let (hidden_ms, _) =
        time(&|| engine.search_overlay(&query, Strategy::Hybrid, &config, &hidden_only))?;
    let (overlay_ms, result) =
        time(&|| engine.search_overlay(&query, Strategy::Hybrid, &config, &overlay))?;
    println!(
        "p50: plain search {plain_ms:.2} ms; changed documents hidden, no overlay passages \
         {hidden_ms:.2} ms; with the 9,600 overlay passages {overlay_ms:.2} ms; first search reading the index's document rows {rows_ms:.2} ms, then the first search on a new overlay {first_ms:.2} ms"
    );
    for hit in &result.hits {
        println!("  {} {:.6}", hit.source.id, hit.score);
    }
    Ok(())
}
