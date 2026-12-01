use loci_search::{
    Embedding, Normalization, Passage, Query,
    index::{Engine, ingest},
    ranking::{SearchConfig, SearchResult, Strategy},
    walk::{RouteConfig, RouteMerge, WalkConfig, WalkVariant},
};
use std::collections::BTreeMap;

const DIMENSIONS: usize = 8;

fn embedding() -> Embedding {
    Embedding {
        model_revision: "walk-v1".into(),
        dimensions: DIMENSIONS,
        normalization: Normalization::L2,
    }
}

fn passage(id: &str, text: &str, vector: Vec<f32>) -> Passage {
    Passage {
        id: id.into(),
        document: id.into(),
        revision: "1".into(),
        start: 0,
        end: 1,
        text: text.into(),
        metadata: BTreeMap::new(),
        vector,
    }
}

fn axis(hot: usize, tilt: f32) -> Vec<f32> {
    let mut vector = vec![0.0; DIMENSIONS];
    vector[hot] = 1.0;
    vector[(hot + 1) % DIMENSIONS] = tilt;
    vector
}

/// Passages near the query, one of which names a label passage far from it.
fn corpus() -> Vec<Passage> {
    let mut passages = vec![
        passage(
            "alpha",
            "Alpha Band\n\nAlpha Band signed with Beta Records in 1990.",
            axis(0, 0.0),
        ),
        passage(
            "beta",
            "Beta Records\n\nA record label founded in Oslo.",
            axis(3, 0.0),
        ),
    ];
    for index in 0..6 {
        passages.push(passage(
            &format!("near-{index}"),
            &format!("Near {index}\n\nAnother band from the alpha scene, number {index}."),
            axis(0, 0.1 * (index + 1) as f32),
        ));
    }
    for index in 0..40 {
        passages.push(passage(
            &format!("filler-{index}"),
            &format!("Filler {index}\n\nUnrelated text {index}."),
            axis(4 + index % 4, 0.05 * index as f32),
        ));
    }
    passages
}

fn question(text: &str) -> Query {
    Query {
        id: "q".into(),
        text: text.into(),
        embedding: embedding(),
        vector: axis(0, 0.0),
        group: "general".into(),
        judgments: BTreeMap::new(),
        required: Vec::new(),
    }
}

fn config(walk: Option<WalkConfig>) -> SearchConfig {
    SearchConfig {
        limit: 6,
        depth: 6,
        rescue: 1,
        graph_candidates: Some(2),
        walk,
        ..SearchConfig::hybrid(6)
    }
}

fn walk(protect: usize) -> WalkConfig {
    WalkConfig {
        seeds: 2,
        per_seed: 4,
        max_walked: 8,
        lambda: 0.1,
        protect,
        incoming: false,
        variant: WalkVariant::Links,
    }
}

fn ranking(result: &SearchResult) -> Vec<(String, u64, Option<String>)> {
    result
        .hits
        .iter()
        .map(|hit| {
            (
                hit.source.id.clone(),
                hit.score.to_bits(),
                hit.walked_from.clone(),
            )
        })
        .collect()
}

#[test]
fn without_a_walk_hybrid_results_are_bit_identical_with_or_without_links() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let db = directory.path().join("walk.sqlite");
    ingest(&db, corpus(), embedding(), 16)?;
    let query = question("which year did alpha band sign");
    let mut plain = Engine::open(&db)?;
    let before = plain.search(&query, Strategy::Hybrid, &config(None))?;
    let mut linked = Engine::open(&db)?;
    linked.build_links()?;
    let after = linked.search(&query, Strategy::Hybrid, &config(None))?;
    assert_eq!(ranking(&after), ranking(&before));
    assert_eq!(after.candidates, before.candidates);
    assert_eq!(
        serde_json::to_value(&after.work)?,
        serde_json::to_value(&before.work)?
    );
    let traced = serde_json::to_string(&after.hits)?;
    assert!(
        !traced.contains("walked_from") && !serde_json::to_string(&after.work)?.contains("walk")
    );
    assert!(!serde_json::to_string(&config(None))?.contains("walk"));
    assert!(!serde_json::to_string(&config(None))?.contains("route"));
    Ok(())
}

#[test]
fn a_walk_adds_the_linked_passage_after_the_protected_prefix() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let db = directory.path().join("walk.sqlite");
    ingest(&db, corpus(), embedding(), 16)?;
    let mut engine = Engine::open(&db)?;
    // A walk needs the saved links.
    let query = question("which year did alpha band sign");
    assert!(
        engine
            .search(&query, Strategy::Hybrid, &config(Some(walk(0))))
            .is_err()
    );
    engine.build_links()?;
    let base = engine.search(&query, Strategy::Hybrid, &config(None))?;
    assert_eq!(base.hits[0].source.id, "alpha");
    assert!(base.hits.iter().all(|hit| hit.source.id != "beta"));

    let walked = engine.search(&query, Strategy::Hybrid, &config(Some(walk(0))))?;
    let beta = walked
        .hits
        .iter()
        .find(|hit| hit.source.id == "beta")
        .expect("the walk reaches the label");
    assert_eq!(beta.walked_from.as_deref(), Some("alpha"));
    assert!(walked.candidates.contains(&"beta".to_owned()));
    assert_eq!(walked.work.walk_seeds, Some(2));
    assert!(walked.work.walk_added.is_some_and(|added| added >= 1));
    assert!(walked.work.walk_edges_read.is_some_and(|read| read >= 1));
    // Walked passages never displace the protected prefix.
    let protected = engine.search(
        &query,
        Strategy::Hybrid,
        &config(Some(walk(base.hits.len()))),
    )?;
    assert_eq!(ranking(&protected)[..base.hits.len()], ranking(&base)[..]);
    assert!(protected.work.walk_added.is_some_and(|added| added >= 1));
    // Identifier lookups are not walked.
    let identifier = engine.search(
        &question("LMP-201"),
        Strategy::Hybrid,
        &config(Some(walk(0))),
    )?;
    assert!(identifier.hits.iter().all(|hit| hit.walked_from.is_none()));
    assert_eq!(identifier.work.walk_added, Some(0));
    Ok(())
}

#[test]
fn every_walk_variant_runs_and_the_preset_round_trips() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let db = directory.path().join("walk.sqlite");
    ingest(&db, corpus(), embedding(), 16)?;
    let mut engine = Engine::open(&db)?;
    engine.build_links()?;
    let query = question("which year did alpha band sign");
    for variant in WalkVariant::ALL {
        let result = engine.search(
            &query,
            Strategy::Hybrid,
            &config(Some(WalkConfig { variant, ..walk(0) })),
        )?;
        assert!((1..=6).contains(&result.hits.len()), "{variant:?}");
        assert!(result.work.walk_edges_read.is_some(), "{variant:?}");
    }
    let preset = SearchConfig::hybrid_walk(100);
    let json = serde_json::to_string(&preset)?;
    let parsed: SearchConfig = serde_json::from_str(&json)?;
    assert_eq!(parsed.walk, preset.walk);
    assert!(preset.walk.is_some());
    Ok(())
}

fn route(link: f64, margin: f64, merge: RouteMerge, protect: usize) -> RouteConfig {
    RouteConfig {
        seeds: 2,
        partners: 1,
        residual: 0.15,
        link,
        margin,
        protect,
        merge,
        variant: WalkVariant::Links,
    }
}

fn routed(route: RouteConfig) -> SearchConfig {
    SearchConfig {
        route: Some(route),
        ..config(None)
    }
}

#[test]
fn a_strong_route_places_the_partner_behind_its_seed() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let db = directory.path().join("walk.sqlite");
    ingest(&db, corpus(), embedding(), 16)?;
    let mut engine = Engine::open(&db)?;
    let query = question("which year did alpha band sign");
    // Routes need the saved links.
    assert!(
        engine
            .search(
                &query,
                Strategy::Hybrid,
                &routed(route(1.0, 0.0, RouteMerge::Max, 0))
            )
            .is_err()
    );
    engine.build_links()?;
    let base = engine.search(&query, Strategy::Hybrid, &config(None))?;
    assert_eq!(base.hits[0].source.id, "alpha");
    assert!(base.hits.iter().all(|hit| hit.source.id != "beta"));
    for merge in [RouteMerge::Max, RouteMerge::Interleave] {
        let result = engine.search(&query, Strategy::Hybrid, &routed(route(1.0, 0.0, merge, 0)))?;
        let ids = result
            .hits
            .iter()
            .map(|hit| hit.source.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids[..2], ["alpha", "beta"], "{merge:?}");
        assert_eq!(result.hits[1].walked_from.as_deref(), Some("alpha"));
        assert!(result.candidates.contains(&"beta".to_owned()));
        assert_eq!(result.work.walk_seeds, Some(2));
        assert_eq!(result.work.walk_added, Some(1));
        assert_eq!(result.hits.len(), base.hits.len() + 1);
    }
    // A margin no route can pay leaves the ranking as it was.
    let refused = engine.search(
        &query,
        Strategy::Hybrid,
        &routed(route(0.0, 10.0, RouteMerge::Max, 0)),
    )?;
    assert_eq!(ranking(&refused), ranking(&base));
    assert_eq!(refused.work.walk_added, Some(0));
    // The protected prefix keeps its places.
    let prefix = base.hits.len();
    let protected = engine.search(
        &query,
        Strategy::Hybrid,
        &routed(route(1.0, 0.0, RouteMerge::Interleave, prefix)),
    )?;
    assert_eq!(ranking(&protected)[..prefix], ranking(&base)[..]);
    assert_eq!(protected.hits[prefix].source.id, "beta");
    // Identifier lookups take no routes.
    let identifier = engine.search(
        &question("LMP-201"),
        Strategy::Hybrid,
        &routed(route(1.0, 0.0, RouteMerge::Max, 0)),
    )?;
    assert!(identifier.hits.iter().all(|hit| hit.walked_from.is_none()));
    assert_eq!(identifier.work.walk_added, Some(0));
    Ok(())
}

#[test]
fn invalid_routes_are_rejected_and_routes_compose_with_the_walk() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let db = directory.path().join("walk.sqlite");
    ingest(&db, corpus(), embedding(), 16)?;
    let mut engine = Engine::open(&db)?;
    engine.build_links()?;
    let query = question("which year did alpha band sign");
    let valid = route(0.2, 0.05, RouteMerge::Max, 0);
    for invalid in [
        RouteConfig { seeds: 0, ..valid },
        RouteConfig {
            margin: -1.0,
            ..valid
        },
        RouteConfig {
            variant: WalkVariant::Region,
            ..valid
        },
    ] {
        assert!(
            engine
                .search(&query, Strategy::Hybrid, &routed(invalid))
                .is_err()
        );
    }
    for variant in [
        WalkVariant::Links,
        WalkVariant::Places,
        WalkVariant::Disambiguate,
    ] {
        let both = SearchConfig {
            walk: Some(WalkConfig { variant, ..walk(0) }),
            route: Some(RouteConfig { variant, ..valid }),
            ..config(None)
        };
        let result = engine.search(&query, Strategy::Hybrid, &both)?;
        assert!((1..=6).contains(&result.hits.len()), "{variant:?}");
        assert!(result.work.walk_edges_read.is_some_and(|read| read >= 1));
    }
    let json = serde_json::to_string(&routed(valid))?;
    let parsed: SearchConfig = serde_json::from_str(&json)?;
    assert_eq!(parsed.route, Some(valid));
    let preset = SearchConfig::hybrid_route(100);
    let parsed: SearchConfig = serde_json::from_str(&serde_json::to_string(&preset)?)?;
    assert_eq!(parsed.route, preset.route);
    assert_eq!(parsed.walk, preset.walk);
    assert!(preset.route.is_some() && preset.walk.is_some());
    Ok(())
}

#[test]
fn metadata_only_titles_ignore_first_lines_and_keep_title_fields() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let db = directory.path().join("titles.sqlite");
    let mut passages = corpus();
    passages[1]
        .metadata
        .insert("title".into(), serde_json::json!("Beta Records"));
    ingest(&db, passages, embedding(), 16)?;
    let mut engine = Engine::open(&db)?;
    let (_, every) = engine.build_links()?;
    let (_, metadata) = engine.build_links_with(false)?;
    assert_eq!(
        every.titled, every.passages,
        "every first line reads as a title"
    );
    assert_eq!(metadata.titled, 1, "only the title field counts");
    assert!(metadata.edges >= 1, "alpha still links to Beta Records");
    Ok(())
}
