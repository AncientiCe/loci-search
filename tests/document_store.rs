use anyhow::Result;
use loci_search::store::{
    Catalog, Document, EncodedPassage, Mutation, PreparedDocument, SearchPage, SearchRequest,
};
use loci_search::{Embedding, Normalization};
use serde_json::{Value, json};

fn doc(id: &str, revision: &str, text: &str, fields: Value, readers: &[&str]) -> Mutation {
    Mutation::Upsert {
        document: Document {
            id: id.to_owned(),
            revision: revision.to_owned(),
            text: text.to_owned(),
            fields: serde_json::from_value(fields).unwrap(),
            readers: readers.iter().map(|s| s.to_string()).collect(),
            embed: true,
        },
    }
}

fn request(value: Value) -> SearchRequest {
    serde_json::from_value(value).unwrap()
}

#[test]
fn committed_retries_and_validation_preserve_revisions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("catalog.sqlite");
    let catalog = Catalog::open(&path)?;
    let settings = json!({"mappings":{"price":"integer","tags":{"type":"keyword","array":true},"when":"date"}});
    assert!(catalog.create_index_with_settings("products", &settings)?);
    assert!(!catalog.create_index_with_settings("products", &settings)?);
    assert!(
        catalog
            .create_index_with_settings("products", &json!({}))
            .is_err()
    );
    let old = doc(
        "p",
        "1",
        "first",
        json!({"price":4,"when":1,"tags":["x"]}),
        &[],
    );
    let written = catalog.bulk_with_key("products", "request", std::slice::from_ref(&old))?;
    assert_eq!(written.generation, 1);
    let reader = catalog.snapshot("products")?;
    let conflict = doc("p", "1", "different", json!({"price":5}), &[]);
    assert!(
        catalog
            .bulk(
                "products",
                &[doc("new", "1", "new", json!({}), &[]), conflict]
            )
            .is_err()
    );
    assert!(
        catalog
            .bulk(
                "products",
                &[doc("bad", "1", "bad", json!({"price":"3"}), &[])]
            )
            .is_err()
    );
    let replaced = doc("p", "2", "second", json!({"price":8}), &[]);
    assert_eq!(catalog.bulk("products", &[replaced])?.generation, 2);
    assert_eq!(reader.document("p", &[])?.unwrap().text, "first");
    assert!(catalog.snapshot_at("products", 1).is_err());
    drop(catalog);
    let catalog = Catalog::open(&path)?;
    assert_eq!(
        catalog.bulk_with_key("products", "request", &[old])?,
        written
    );
    assert!(catalog.bulk_with_key("products", "request", &[]).is_err());
    let now = catalog.snapshot("products")?;
    assert_eq!(now.document("p", &[])?.unwrap().text, "second");
    assert!(now.document("new", &[])?.is_none());
    assert_eq!(now.search(&request(json!({"text":"first"})), &[])?.total, 0);
    Ok(())
}

#[test]
fn scoped_search_returns_full_facets_histograms_and_exact_numeric_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog"))?;
    catalog.create_index_with_settings(
        "events",
        &json!({"default_visibility":"private","mappings":{"at":"date"}}),
    )?;
    let sales = vec!["sales".to_owned()];
    catalog.bulk("events",&[
        doc("a","1","lamp",json!({"group":["green","green"],"at":"1970-01-01T01:04:59+01:00","value":9007199254740993u64}),&["sales"]),
        doc("b","1","lamp",json!({"group":"green","at":300,"value":9007199254740992u64}),&["sales"]),
        doc("c","1","lamp",json!({"group":"hidden","at":598,"value":1}),&["other"]),
        doc("d","1","lamp",json!({"group":"hidden","at":601,"value":2}),&[]),
    ])?;
    let req = request(
        json!({"text":"lamp","filter":{"op":"range","field":"at","gte":299,"lt":"1970-01-01T00:10:00Z"},
        "sort":[{"field":"value"}],"limit":1,"facets":["group"],"aggregations":{
          "time":{"kind":"date_histogram","field":"at","start":0,"end":900,"width":300},
          "max":{"kind":"max","field":"value"},"sum":{"kind":"sum","field":"value"}}}),
    );
    let page = catalog.search("events", &req, &sales)?;
    assert_eq!(page.total, 2);
    assert_eq!(page.hits[0].id, "b");
    assert_eq!(page.facets["group"][0].count, 2);
    assert_eq!(
        page.aggregations["time"],
        json!([[0, 1], [300, 1], [600, 0]])
    );
    assert_eq!(page.aggregations["max"], json!(9007199254740993u64));
    assert_eq!(page.aggregations["sum"], json!(18014398509481985u64));
    let snapshot = catalog.snapshot("events")?;
    assert!(snapshot.documents(&[])?.is_empty());
    assert!(snapshot.document("c", &sales)?.is_none());
    Ok(())
}

#[test]
fn pinned_cursor_survives_field_changes_and_rechecks_visibility() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index("records")?;
    let team = vec!["team".to_owned()];
    let other = vec!["other".to_owned()];
    let initial = [("a", 1), ("b", 2), ("c", 3)];
    catalog.bulk(
        "records",
        &initial
            .iter()
            .map(|(id, n)| doc(id, "1", "", json!({"x":n}), &["team"]))
            .collect::<Vec<_>>(),
    )?;
    let req = request(json!({"limit":1,"sort":[{"field":"x"}],"facets":["x"]}));
    let first = catalog.search("records", &req, &team)?;
    let resume = request(json!({"cursor":first.next_cursor}));
    assert!(catalog.search("records", &resume, &other).is_err());
    catalog.bulk(
        "records",
        &[
            doc("b", "2", "edited", json!({"x":10}), &["team"]),
            doc("z", "1", "new", json!({"x":0}), &["team"]),
        ],
    )?;
    let next = catalog.search("records", &resume, &team)?;
    assert_eq!(next.total, 3);
    assert_eq!(next.hits[0].revision, "1");
    assert_eq!(next.hits[0].id, "b");
    assert_eq!(
        catalog.search("records", &resume, &team)?.next_cursor,
        next.next_cursor
    );
    catalog.bulk(
        "records",
        &[doc("c", "2", "hidden", json!({"x":3}), &["other"])],
    )?;
    assert!(catalog.search("records", &resume, &team).is_err());
    Ok(())
}

#[test]
fn retrieval_combines_identifiers_synonyms_fuzzy_and_highlights() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index_with_settings("shop", &json!({"synonyms":{"torch":["lantern"]}}))?;
    catalog.bulk(
        "shop",
        &[
            doc(
                "b",
                "1",
                "Rechargeable camping lantern",
                json!({"sku":"LMP-201","title":"Camping lantern"}),
                &[],
            ),
            doc("a", "1", "LMP-201 replacement", json!({}), &[]),
            doc("private", "1", "secret aquarium", json!({}), &["other"]),
        ],
    )?;
    let s = catalog.snapshot("shop")?;
    let exact = s.search(&request(json!({"text":"LMP-201"})), &[])?;
    assert_eq!(exact.hits[0].id, "b");
    let typo = s.search(
        &request(json!({"text":"rechageable campng lantarn","fuzzy":true,"highlight":true})),
        &[],
    )?;
    assert_eq!(typo.hits[0].id, "b");
    assert_eq!(typo.highlights["b"].len(), 3);
    assert_eq!(
        s.search(&request(json!({"text":"torch"})), &[])?.hits[0].id,
        "b"
    );
    assert_eq!(s.suggest("recha", 3, &[])?, vec!["rechargeable"]);
    assert!(s.suggest("aqu", 3, &[])?.is_empty());
    Ok(())
}

#[test]
fn a_pattern_mapping_types_fields_created_by_their_first_write() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("catalog.sqlite");
    let catalog = Catalog::open(&path)?;
    let settings = json!({"mappings":{"stock.*":"integer","stock.note":"keyword"}});
    catalog.create_index_with_settings("shop", &settings)?;
    catalog.bulk(
        "shop",
        &[
            doc(
                "chair",
                "1",
                "chair",
                json!({"stock.berlin":0,"stock.paris":4}),
                &[],
            ),
            doc(
                "desk",
                "1",
                "desk",
                json!({"stock.berlin":7,"stock.note":"low"}),
                &[],
            ),
            doc("lamp", "1", "lamp", json!({"stock.berlin":2}), &[]),
        ],
    )?;
    for wrong in [json!({"stock.rome":"many"}), json!({"stock.rome":1.5})] {
        assert!(
            catalog
                .bulk("shop", &[doc("stool", "1", "stool", wrong, &[])])
                .is_err()
        );
    }
    let ids = |page: SearchPage| -> Vec<String> { page.hits.into_iter().map(|d| d.id).collect() };
    let s = catalog.snapshot("shop")?;
    let in_berlin = s.search(
        &request(json!({
            "filter":{"op":"range","field":"stock.berlin","gte":1},
            "sort":[{"field":"stock.berlin","direction":"desc"}],
        })),
        &[],
    )?;
    assert_eq!(ids(in_berlin), ["desk", "lamp"]);
    let noted = s.search(
        &request(json!({"filter":{"op":"eq","field":"stock.note","value":"low"}})),
        &[],
    )?;
    assert_eq!(ids(noted), ["desk"]);
    // The pattern's typed rows are what the filters read.
    let rows: i64 = rusqlite::Connection::open(&path)?.query_row(
        "SELECT count(*) FROM loci_field_numbers WHERE field LIKE 'stock.%'",
        [],
        |r| r.get(0),
    )?;
    assert_eq!(rows, 4);
    Ok(())
}

#[test]
fn an_identifier_the_keyword_terms_miss_is_still_found_exactly() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index("shop")?;
    catalog.bulk(
        "shop",
        &[
            // Full-text search folds the combining accent into one token, "ex", while query
            // terms split the text into "e" and "x", which no document holds.
            doc("E\u{301}X", "1", "accented code", json!({}), &[]),
            doc("tool", "1", "compiler", json!({"sku":"Q\u{301}Z"}), &[]),
            // An array sku compares as its JSON text, which no token phrase can find.
            doc("kit", "1", "set", json!({"sku":["x1"]}), &[]),
            doc(
                "hidden",
                "1",
                "secret",
                json!({"sku":"W\u{301}V"}),
                &["other"],
            ),
        ],
    )?;
    let s = catalog.snapshot("shop")?;
    let first = |text: &str| -> Result<Vec<String>> {
        let page = s.search(&request(json!({"text": text})), &[])?;
        Ok(page.hits.into_iter().map(|d| d.id).take(1).collect())
    };
    assert_eq!(first("e\u{301}x")?, vec!["E\u{301}X"]);
    assert_eq!(first("q\u{301}z")?, vec!["tool"]);
    assert_eq!(first("[\"x1\"]")?, vec!["kit"]);
    assert!(first("w\u{301}v")?.is_empty());
    Ok(())
}

#[test]
fn relevance_statistics_and_boosts_obey_the_read_scope() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog"))?;
    catalog.create_index("scope")?;
    catalog.bulk(
        "scope",
        &[
            doc("a", "1", "alpha", json!({}), &[]),
            doc("b", "1", "", json!({"tag":"beta"}), &[]),
        ],
    )?;
    let req = request(json!({"text":"alpha beta"}));
    let before = catalog.snapshot("scope")?.search(&req, &[])?;
    assert_eq!(before.hits[0].id, "a");
    let hidden = (0..25)
        .map(|i| doc(&format!("h{i}"), "1", "alpha", json!({}), &["private"]))
        .collect::<Vec<_>>();
    catalog.bulk("scope", &hidden)?;
    let s = catalog.snapshot("scope")?;
    assert_eq!(s.search(&req, &[])?.hits, before.hits);
    assert_eq!(
        s.search(
            &request(json!({"text":"alpha beta","boosts":{"tag":3}})),
            &[]
        )?
        .hits[0]
            .id,
        "b"
    );
    Ok(())
}

#[test]
fn maintenance_expires_automatic_streams_and_reclaims_cursors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("catalog.sqlite");
    let catalog = Catalog::open(&path)?;
    let policy = json!({"stream":{"timestamp":"at","rollover_seconds":10,"retention_seconds":50}});
    catalog.create_index_with_settings("logs", &policy)?;
    catalog.create_index_with_settings(
        "kept",
        &json!({"stream":{"timestamp":"at","rollover_seconds":10,"retention_seconds":50,"automatic":false}}),
    )?;
    catalog.bulk("logs", &[doc("old", "1", "gone", json!({"at":100}), &[])])?;
    catalog.bulk("kept", &[doc("old", "1", "stay", json!({"at":100}), &[])])?;
    catalog.create_index("pages")?;
    catalog.bulk(
        "pages",
        &[
            doc("a", "1", "lamp", json!({"x":1}), &[]),
            doc("b", "1", "", json!({"x":2}), &[]),
        ],
    )?;
    let page = catalog.search(
        "pages",
        &request(json!({"limit":1,"sort":[{"field":"x"}]})),
        &[],
    )?;
    let cursor = page.next_cursor.expect("page continues");
    let resume = request(json!({"cursor":cursor}));
    assert_eq!(catalog.search("pages", &resume, &[])?.hits[0].id, "b");
    let db = rusqlite::Connection::open(&path)?;
    assert_eq!(db.execute("UPDATE loci_cursor_spans SET expires=0", [])?, 1);
    catalog.maintain(160)?;
    let spans = "SELECT count(*) FROM loci_cursor_spans";
    assert_eq!(db.query_row(spans, [], |r| r.get::<_, i64>(0))?, 0);
    assert!(catalog.snapshot("logs")?.document("old", &[])?.is_none());
    assert_eq!(
        catalog
            .snapshot("kept")?
            .document("old", &[])?
            .unwrap()
            .text,
        "stay"
    );
    assert_eq!(
        catalog
            .search("pages", &request(json!({"text":"lamp"})), &[])?
            .total,
        1
    );
    Ok(())
}

#[test]
fn model_upgrade_switches_vectors_with_the_source_generation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index_with_settings("docs", &json!({"model":"lexical"}))?;
    catalog.bulk(
        "docs",
        &[
            doc("a", "1", "text", json!({}), &[]),
            doc("b", "1", "more", json!({}), &[]),
        ],
    )?;
    let generation = catalog.snapshot("docs")?.generation;
    let codec = Embedding {
        model_revision: "codec-1".into(),
        dimensions: 2,
        normalization: Normalization::L2,
    };
    let prepared = vec![
        PreparedDocument {
            id: "a".into(),
            revision: "1".into(),
            passages: vec![EncodedPassage {
                start: 0,
                end: 4,
                vector: vec![1.0, 0.0],
            }],
        },
        PreparedDocument {
            id: "b".into(),
            revision: "1".into(),
            passages: vec![EncodedPassage {
                start: 0,
                end: 4,
                vector: vec![0.0, 1.0],
            }],
        },
    ];
    assert!(generation > 0);
    assert!(
        catalog
            .publish_model(
                "docs",
                generation - 1,
                "bge-small-en-v1.5",
                &codec,
                &prepared
            )
            .is_err()
    );
    let next = catalog.publish_model("docs", generation, "bge-small-en-v1.5", &codec, &prepared)?;
    assert!(next > generation);
    let snapshot = catalog.snapshot("docs")?;
    let settings = snapshot.settings()?;
    assert_eq!(settings["model"], json!("bge-small-en-v1.5"));
    let docs = snapshot.documents(&[])?;
    let (passages, missing) = snapshot.encoded_passages(&docs, &codec)?;
    assert!(missing.is_empty());
    assert_eq!(passages.len(), 2);
    assert!(
        catalog
            .bulk_lexical("docs", &[doc("c", "1", "new", json!({}), &[])], None)
            .is_err()
    );
    let encoded = catalog.bulk_encoded(
        "docs",
        &[doc("c", "1", "note", json!({}), &[])],
        None,
        "bge-small-en-v1.5",
        &codec,
        &[PreparedDocument {
            id: "c".into(),
            revision: "1".into(),
            passages: vec![EncodedPassage {
                start: 0,
                end: 4,
                vector: vec![0.5, 0.5],
            }],
        }],
    )?;
    assert_eq!(encoded.changed, 1);
    Ok(())
}

#[test]
fn a_long_question_borrows_distinctive_terms_from_the_best_hit() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog"))?;
    catalog.create_index("knowledge")?;
    catalog.bulk(
        "knowledge",
        &[
            doc(
                "manual",
                "r2",
                "After replacing a machine, restore the encrypted vault from its backup.",
                json!({}),
                &[],
            ),
            doc(
                "release",
                "v2.4",
                "Version 2.4 requires the original recovery key before a vault can be restored.",
                json!({}),
                &[],
            ),
            doc(
                "misc",
                "r7",
                "The restore dialog reports VLC-019 when the recovery key is missing.",
                json!({}),
                &[],
            ),
            doc(
                "invoice",
                "r1",
                "Download an invoice from the payment settings panel.",
                json!({}),
                &[],
            ),
        ],
    )?;
    let page = catalog.search(
        "knowledge",
        &request(json!({
            "text": "What steps and credential do I need after replacing my machine?",
            "limit": 3
        })),
        &[],
    )?;
    let ids: Vec<_> = page
        .hits
        .iter()
        .map(|hit| hit.id.as_str())
        .collect::<Vec<_>>();
    assert!(ids.contains(&"manual"), "{ids:?}");
    assert!(ids.contains(&"release"), "{ids:?}");
    let exact = catalog.search(
        "knowledge",
        &request(json!({"text": "VLC-019", "limit": 1})),
        &[],
    )?;
    assert_eq!(exact.hits[0].id, "misc");
    Ok(())
}

#[test]
fn an_uncommitted_write_is_absent_after_reopen() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("catalog.sqlite");
    let catalog = Catalog::open(&path)?;
    catalog.create_index("docs")?;
    catalog.bulk("docs", &[doc("a", "1", "kept", json!({}), &[])])?;
    {
        let mut db = rusqlite::Connection::open(&path)?;
        let tx = db.transaction()?;
        tx.execute(
            "INSERT INTO loci_documents(idx,id,revision,body,readers) VALUES('docs','ghost','1','{\"id\":\"ghost\",\"revision\":\"1\",\"text\":\"nope\",\"fields\":{},\"readers\":[]}','[]')",
            [],
        )?;
        drop(tx);
    }
    let catalog = Catalog::open(&path)?;
    assert!(catalog.snapshot("docs")?.document("ghost", &[])?.is_none());
    assert_eq!(
        catalog.snapshot("docs")?.document("a", &[])?.unwrap().text,
        "kept"
    );
    Ok(())
}

#[test]
fn an_interrupted_compaction_keeps_the_published_generation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("catalog.sqlite");
    let catalog = Catalog::open(&path)?;
    catalog.create_index("docs")?;
    let batch = (0..12)
        .map(|n| {
            doc(
                &format!("d{n}"),
                "1",
                &format!("ledger entry {n} amber"),
                json!({}),
                &[],
            )
        })
        .collect::<Vec<_>>();
    let written = catalog.bulk("docs", &batch)?;
    let before = catalog.search("docs", &request(json!({"text": "amber", "limit": 12})), &[])?;
    assert_eq!(before.total, 12);
    assert_eq!(before.generation, written.generation);
    {
        let mut db = rusqlite::Connection::open(&path)?;
        let tx = db.transaction()?;
        tx.execute(
            "INSERT INTO loci_fts(loci_fts, rank) VALUES('merge', 32)",
            [],
        )?;
        drop(tx);
    }
    let catalog = Catalog::open(&path)?;
    let after = catalog.search("docs", &request(json!({"text": "amber", "limit": 12})), &[])?;
    assert_eq!(after.generation, written.generation);
    assert_eq!(after.total, 12);
    assert_eq!(after.hits.len(), 12);
    catalog.maintain(0)?;
    let maintained =
        catalog.search("docs", &request(json!({"text": "amber", "limit": 12})), &[])?;
    assert_eq!(maintained.generation, written.generation);
    assert_eq!(maintained.total, 12);
    Ok(())
}

#[test]
fn readers_see_one_generation_while_a_write_commits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = std::sync::Arc::new(Catalog::open(dir.path().join("catalog"))?);
    catalog.create_index("docs")?;
    catalog.bulk("docs", &[doc("a", "1", "one", json!({}), &[])])?;
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let catalog = catalog.clone();
            scope.spawn(move || {
                for _ in 0..30 {
                    let page = catalog
                        .search("docs", &request(json!({"text": "one"})), &[])
                        .unwrap();
                    assert!(page.hits.iter().all(|hit| hit.id == "a"));
                    assert!(page.generation >= 1);
                }
            });
        }
        catalog
            .bulk("docs", &[doc("a", "2", "one more", json!({}), &[])])
            .unwrap();
    });
    let current = catalog.snapshot("docs")?;
    let document = current.document("a", &[])?.unwrap();
    assert_eq!(document.revision, "2");
    assert_eq!(document.text, "one more");
    assert!(catalog.snapshot_at("docs", 1).is_err());
    Ok(())
}

#[test]
fn private_text_stays_out_of_hits_snippets_suggestions_and_totals() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog"))?;
    catalog.create_index("records")?;
    let team = vec!["team".to_owned()];
    catalog.bulk(
        "records",
        &[
            doc("open", "1", "shared lamp", json!({"price": 2}), &["team"]),
            doc(
                "secret",
                "1",
                "hidden xylophone",
                json!({"price": 9}),
                &["other"],
            ),
        ],
    )?;
    let page = catalog.search(
        "records",
        &request(json!({
            "text": "lamp xylophone",
            "highlight": true,
            "facets": ["price"],
            "aggregations": {"sum": {"kind": "sum", "field": "price"}}
        })),
        &team,
    )?;
    assert!(page.exact);
    assert_eq!(page.total, 1);
    assert_eq!(page.hits[0].id, "open");
    assert!(page.highlights["open"].is_empty() || page.highlights.contains_key("open"));
    assert!(!page.highlights.contains_key("secret"));
    let snippet = format!("{:?}", page.highlights);
    assert!(!snippet.contains("xylophone"));
    assert_eq!(page.aggregations["sum"], json!(2));
    assert!(
        catalog
            .snapshot("records")?
            .suggest("xylo", 5, &team)?
            .is_empty()
    );
    assert_eq!(
        catalog.snapshot("records")?.suggest("lamp", 5, &team)?,
        vec!["lamp".to_string()]
    );
    Ok(())
}

#[test]
fn a_match_limit_is_reported_instead_of_an_exact_total() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog"))?;
    catalog.create_index("docs")?;
    catalog.bulk(
        "docs",
        &[
            doc("a", "1", "lamp", json!({}), &[]),
            doc("b", "1", "lamp", json!({}), &[]),
        ],
    )?;
    let mut limited = request(json!({"text": "lamp", "limit": 10}));
    limited.match_limit = 1;
    let page = catalog.search("docs", &limited, &[])?;
    assert!(!page.exact);
    assert_eq!(page.limit_reason.as_deref(), Some("match_limit"));
    assert_eq!(page.total, 1);
    Ok(())
}

#[test]
fn a_failed_model_upgrade_leaves_the_previous_generation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog"))?;
    catalog.create_index_with_settings("docs", &json!({"model": "lexical"}))?;
    catalog.bulk("docs", &[doc("a", "1", "text", json!({}), &[])])?;
    let before = catalog.snapshot("docs")?;
    let generation = before.generation;
    let codec = Embedding {
        model_revision: "codec-1".into(),
        dimensions: 2,
        normalization: Normalization::L2,
    };
    let broken = vec![PreparedDocument {
        id: "a".into(),
        revision: "1".into(),
        passages: vec![EncodedPassage {
            start: 0,
            end: 4,
            vector: vec![1.0],
        }],
    }];
    assert!(
        catalog
            .publish_model("docs", generation, "bge-small-en-v1.5", &codec, &broken)
            .is_err()
    );
    let after = catalog.snapshot("docs")?;
    assert_eq!(after.generation, generation);
    assert_eq!(after.settings()?["model"], json!("lexical"));
    Ok(())
}

#[test]
fn an_interrupted_model_upgrade_keeps_the_published_model() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("catalog.sqlite");
    let catalog = Catalog::open(&path)?;
    catalog.create_index_with_settings("docs", &json!({"model": "lexical"}))?;
    catalog.bulk("docs", &[doc("a", "1", "text", json!({}), &[])])?;
    let generation = catalog.snapshot("docs")?.generation;
    let codec = Embedding {
        model_revision: "codec-1".into(),
        dimensions: 2,
        normalization: Normalization::L2,
    };
    let prepared = vec![PreparedDocument {
        id: "a".into(),
        revision: "1".into(),
        passages: vec![EncodedPassage {
            start: 0,
            end: 4,
            vector: vec![1.0, 0.0],
        }],
    }];
    let published =
        catalog.publish_model("docs", generation, "bge-small-en-v1.5", &codec, &prepared)?;
    let reader = catalog.snapshot("docs")?;
    {
        let mut db = rusqlite::Connection::open(&path)?;
        let tx = db.transaction()?;
        tx.execute("DELETE FROM loci_vectors WHERE idx='docs'", [])?;
        tx.execute(
            "UPDATE loci_indexes SET settings=json_set(settings,'$.model','multilingual-e5-small'), generation=generation+1 WHERE name='docs'",
            [],
        )?;
        let during = reader.search(&request(json!({"text": "text"})), &[])?;
        assert_eq!(during.generation, published);
        assert_eq!(during.total, 1);
        drop(tx);
    }
    assert_eq!(reader.settings()?["model"], json!("bge-small-en-v1.5"));
    let catalog = Catalog::open(&path)?;
    let after = catalog.snapshot("docs")?;
    assert_eq!(after.generation, published);
    assert_eq!(after.settings()?["model"], json!("bge-small-en-v1.5"));
    let stored = after.documents(&[])?;
    let (passages, missing) = after.encoded_passages(&stored, &codec)?;
    assert!(missing.is_empty());
    assert_eq!(passages.len(), 1);
    assert_eq!(passages[0].vector, vec![1.0, 0.0]);
    let page = catalog.search("docs", &request(json!({"text": "text"})), &[])?;
    assert_eq!(page.generation, published);
    assert_eq!(page.hits[0].id, "a");
    Ok(())
}

#[test]
fn a_skipped_document_stays_lexical_through_a_model_upgrade() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog"))?;
    catalog.create_index_with_settings("logs", &json!({"model": "lexical"}))?;
    let mut skipped = doc("trace", "1", "trace kept lexically", json!({}), &[]);
    if let Mutation::Upsert { document } = &mut skipped {
        document.embed = false;
    }
    catalog.bulk("logs", &[doc("kept", "1", "note", json!({}), &[]), skipped])?;
    let generation = catalog.snapshot("logs")?.generation;
    let codec = Embedding {
        model_revision: "codec-1".into(),
        dimensions: 2,
        normalization: Normalization::L2,
    };
    let embedded = vec![PreparedDocument {
        id: "kept".into(),
        revision: "1".into(),
        passages: vec![EncodedPassage {
            start: 0,
            end: 4,
            vector: vec![1.0, 0.0],
        }],
    }];
    let with_skipped = vec![
        PreparedDocument {
            id: "kept".into(),
            revision: "1".into(),
            passages: vec![EncodedPassage {
                start: 0,
                end: 4,
                vector: vec![1.0, 0.0],
            }],
        },
        PreparedDocument {
            id: "trace".into(),
            revision: "1".into(),
            passages: vec![EncodedPassage {
                start: 0,
                end: 4,
                vector: vec![0.0, 1.0],
            }],
        },
    ];
    assert!(
        catalog
            .publish_model(
                "logs",
                generation,
                "bge-small-en-v1.5",
                &codec,
                &with_skipped
            )
            .is_err()
    );
    assert!(
        catalog
            .publish_model("logs", generation, "bge-small-en-v1.5", &codec, &[])
            .is_err()
    );
    catalog.publish_model("logs", generation, "bge-small-en-v1.5", &codec, &embedded)?;
    let snapshot = catalog.snapshot("logs")?;
    let stored = snapshot.documents(&[])?;
    let (passages, missing) = snapshot.encoded_passages(&stored, &codec)?;
    assert!(missing.is_empty());
    assert_eq!(passages.len(), 1);
    assert_eq!(passages[0].document, "kept");
    assert!(!snapshot.document("trace", &[])?.unwrap().embed);
    drop(snapshot);
    let page = catalog.search("logs", &request(json!({"text": "lexically"})), &[])?;
    assert_eq!(page.total, 1);
    assert_eq!(page.hits[0].id, "trace");
    assert!(!page.hits[0].embed);

    let traced = "trace kept lexically";
    catalog.bulk_encoded(
        "logs",
        &[doc("trace", "2", traced, json!({}), &[])],
        None,
        "bge-small-en-v1.5",
        &codec,
        &[PreparedDocument {
            id: "trace".into(),
            revision: "2".into(),
            passages: vec![EncodedPassage {
                start: 0,
                end: traced.len() as u64,
                vector: vec![0.0, 1.0],
            }],
        }],
    )?;
    let snapshot = catalog.snapshot("logs")?;
    let stored = snapshot.documents(&[])?;
    let (passages, missing) = snapshot.encoded_passages(&stored, &codec)?;
    assert!(missing.is_empty());
    assert_eq!(passages.iter().filter(|p| p.document == "trace").count(), 1);
    drop(snapshot);

    let mut off = doc("trace", "3", traced, json!({}), &[]);
    if let Mutation::Upsert { document } = &mut off {
        document.embed = false;
    }
    catalog.bulk_encoded("logs", &[off], None, "bge-small-en-v1.5", &codec, &[])?;
    let snapshot = catalog.snapshot("logs")?;
    let stored = snapshot.documents(&[])?;
    let (passages, missing) = snapshot.encoded_passages(&stored, &codec)?;
    assert!(missing.is_empty());
    assert!(passages.iter().all(|p| p.document != "trace"));
    assert!(!snapshot.document("trace", &[])?.unwrap().embed);
    drop(snapshot);
    let page = catalog.search("logs", &request(json!({"text": "lexically"})), &[])?;
    assert_eq!(page.hits[0].id, "trace");
    Ok(())
}

#[test]
fn a_full_day_replays_under_search_and_keeps_exact_hours() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = std::sync::Arc::new(Catalog::open(dir.path().join("catalog"))?);
    catalog.create_index_with_settings(
        "logs",
        &json!({"model":"lexical","mappings":{"time":"date"},"stream":{"timestamp":"time","rollover_seconds":3600,"retention_seconds":86400,"automatic":false}}),
    )?;
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let failure = std::sync::Arc::new(std::sync::Mutex::new(None::<String>));
    std::thread::scope(|scope| {
        let reader = std::sync::Arc::clone(&catalog);
        let stop_reader = std::sync::Arc::clone(&stop);
        let failure_reader = std::sync::Arc::clone(&failure);
        scope.spawn(move || {
            let query = request(json!({"text": "replay", "limit": 1}));
            while !stop_reader.load(std::sync::atomic::Ordering::Relaxed) {
                match reader.search("logs", &query, &[]) {
                    Ok(page) if page.exact && page.total <= 1441 => {}
                    Ok(page) => {
                        *failure_reader.lock().unwrap() = Some(format!(
                            "inexact search total {} exact {}",
                            page.total, page.exact
                        ));
                        break;
                    }
                    Err(error) => {
                        *failure_reader.lock().unwrap() = Some(error.to_string());
                        break;
                    }
                }
            }
        });
        let mut batch = Vec::new();
        for minute in 0..1440 {
            batch.push(doc(
                &format!("m{minute}"),
                "1",
                "day replay",
                json!({"time": minute * 60}),
                &[],
            ));
            if batch.len() == 120 {
                catalog.bulk("logs", &batch).unwrap();
                batch.clear();
            }
        }
        catalog
            .bulk(
                "logs",
                &[doc("late", "1", "day replay", json!({"time": 600}), &[])],
            )
            .unwrap();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    if let Some(error) = failure.lock().unwrap().clone() {
        anyhow::bail!(error);
    }
    let page = catalog.search(
        "logs",
        &request(json!({
            "text": "replay",
            "limit": 1,
            "aggregations": {
                "hours": {"kind": "date_histogram", "field": "time", "start": 0, "end": 86400, "width": 3600}
            }
        })),
        &[],
    )?;
    assert!(page.exact);
    assert_eq!(page.total, 1441);
    let hours = page.aggregations["hours"].as_array().expect("hour buckets");
    assert_eq!(hours.len(), 24);
    assert_eq!(hours[0], json!([0, 61]));
    for (hour, bucket) in hours.iter().enumerate().skip(1) {
        assert_eq!(*bucket, json!([hour * 3600, 60]), "hour {hour}");
    }
    Ok(())
}

fn passage(id: &str, revision: &str, end: u64, vector: Vec<f32>) -> PreparedDocument {
    PreparedDocument {
        id: id.into(),
        revision: revision.into(),
        passages: vec![EncodedPassage {
            start: 0,
            end,
            vector,
        }],
    }
}

#[test]
fn one_document_update_replaces_its_vector_and_leaves_the_other() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog"))?;
    catalog.create_index_with_settings("docs", &json!({"model": "lexical"}))?;
    catalog.bulk(
        "docs",
        &[
            doc("left", "1", "alpha", json!({}), &[]),
            doc("right", "1", "bravo", json!({}), &[]),
        ],
    )?;
    let generation = catalog.snapshot("docs")?.generation;
    let codec = Embedding {
        model_revision: "codec-1".into(),
        dimensions: 2,
        normalization: Normalization::L2,
    };
    catalog.publish_model(
        "docs",
        generation,
        "bge-small-en-v1.5",
        &codec,
        &[
            passage("left", "1", 5, vec![1.0, 0.0]),
            passage("right", "1", 5, vec![0.0, 1.0]),
        ],
    )?;
    let reader = catalog.snapshot("docs")?;
    catalog.bulk_encoded(
        "docs",
        &[doc("left", "2", "gamma", json!({}), &[])],
        None,
        "bge-small-en-v1.5",
        &codec,
        &[passage("left", "2", 5, vec![0.5, 0.5])],
    )?;
    assert_eq!(
        reader.search(&request(json!({"text": "alpha"})), &[])?.hits[0].id,
        "left"
    );
    assert_eq!(
        catalog
            .search("docs", &request(json!({"text": "alpha"})), &[])?
            .total,
        0
    );
    assert_eq!(
        catalog
            .search("docs", &request(json!({"text": "gamma"})), &[])?
            .hits[0]
            .id,
        "left"
    );
    let snapshot = catalog.snapshot("docs")?;
    let stored = snapshot.documents(&[])?;
    let (passages, missing) = snapshot.encoded_passages(&stored, &codec)?;
    assert!(missing.is_empty());
    let vector = |id: &str| {
        passages
            .iter()
            .find(|passage| passage.document == id)
            .map(|passage| passage.vector.clone())
    };
    assert_eq!(vector("left"), Some(vec![0.5, 0.5]));
    assert_eq!(vector("right"), Some(vec![0.0, 1.0]));
    drop(snapshot);

    catalog.bulk_encoded(
        "docs",
        &[Mutation::Delete { id: "left".into() }],
        None,
        "bge-small-en-v1.5",
        &codec,
        &[],
    )?;
    assert_eq!(
        catalog
            .search("docs", &request(json!({"text": "gamma"})), &[])?
            .total,
        0
    );
    assert_eq!(
        catalog
            .search("docs", &request(json!({"text": "bravo"})), &[])?
            .hits[0]
            .id,
        "right"
    );
    let snapshot = catalog.snapshot("docs")?;
    let stored = snapshot.documents(&[])?;
    let (passages, missing) = snapshot.encoded_passages(&stored, &codec)?;
    assert!(missing.is_empty());
    assert_eq!(passages.len(), 1);
    assert_eq!(passages[0].document, "right");
    assert_eq!(passages[0].vector, vec![0.0, 1.0]);
    Ok(())
}

#[test]
fn changes_since_lists_written_documents_until_a_generation_left_no_record() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index_with_settings("docs", &json!({"model":"lexical"}))?;
    catalog.bulk(
        "docs",
        &[
            doc("a", "1", "text", json!({}), &[]),
            doc("b", "1", "more", json!({}), &["alice"]),
        ],
    )?;
    let base = catalog.snapshot("docs")?.generation;
    catalog.bulk("docs", &[doc("c", "1", "fresh", json!({}), &[])])?;
    catalog.bulk(
        "docs",
        &[
            doc("b", "2", "rewritten", json!({}), &["alice"]),
            Mutation::Delete { id: "a".into() },
        ],
    )?;
    // An identical upsert changes nothing and leaves the generation alone.
    catalog.bulk("docs", &[doc("c", "1", "fresh", json!({}), &[])])?;
    let snapshot = catalog.snapshot("docs")?;
    assert_eq!(snapshot.generation, base + 2);
    let changed = snapshot
        .changes_since(base)?
        .expect("every generation recorded");
    assert_eq!(
        changed.iter().map(String::as_str).collect::<Vec<_>>(),
        ["a", "b", "c"]
    );
    assert!(
        snapshot
            .changes_since(snapshot.generation)?
            .unwrap()
            .is_empty()
    );
    // Deleted documents drop out, and readers see only what they may read.
    let visible = |principals: &[&str]| -> Result<Vec<String>> {
        let principals = principals.iter().map(|p| p.to_string()).collect::<Vec<_>>();
        Ok(snapshot
            .eligible_among(&changed, None, &principals)?
            .into_iter()
            .map(|document| format!("{}@{}", document.id, document.revision))
            .collect())
    };
    assert_eq!(visible(&[])?, ["c@1"]);
    assert_eq!(visible(&["alice"])?, ["b@2", "c@1"]);
    drop(snapshot);
    // A model upgrade bumps the generation without listing documents.
    let generation = catalog.snapshot("docs")?.generation;
    let codec = Embedding {
        model_revision: "codec-1".into(),
        dimensions: 2,
        normalization: Normalization::L2,
    };
    let prepared = [("b", "2", 9), ("c", "1", 5)]
        .into_iter()
        .map(|(id, revision, end)| PreparedDocument {
            id: id.into(),
            revision: revision.into(),
            passages: vec![EncodedPassage {
                start: 0,
                end,
                vector: vec![1.0, 0.0],
            }],
        })
        .collect::<Vec<_>>();
    catalog.publish_model("docs", generation, "bge-small-en-v1.5", &codec, &prepared)?;
    let upgraded = catalog.snapshot("docs")?;
    assert!(upgraded.generation > generation);
    assert!(upgraded.changes_since(base)?.is_none());
    assert!(upgraded.changes_since(generation)?.is_none());
    Ok(())
}

#[test]
fn a_listing_cursor_keeps_its_pages_across_a_write() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index_with_settings("records", &json!({"mappings":{"x":"integer"}}))?;
    let team = vec!["team".to_owned()];
    let initial = [("a", 1), ("b", 2), ("c", 3), ("d", 4)];
    catalog.bulk(
        "records",
        &initial
            .iter()
            .map(|(id, n)| doc(id, "1", "", json!({"x":n}), &["team"]))
            .collect::<Vec<_>>(),
    )?;
    let req = request(json!({"limit":1,"sort":[{"field":"x","direction":"desc"}]}));
    let first = catalog.search("records", &req, &team)?;
    assert_eq!((first.total, first.hits[0].id.as_str()), (4, "d"));
    let resume = request(json!({"cursor":first.next_cursor}));
    assert!(
        catalog
            .search("records", &resume, &["other".to_owned()])
            .is_err()
    );
    // Before any write the cursor runs the listing again at its generation.
    let second = catalog.search("records", &resume, &team)?;
    assert_eq!(second.hits[0].id, "c");
    let third = request(json!({"cursor":second.next_cursor}));
    // The write stores the full result first, so the following pages do not move.
    catalog.bulk(
        "records",
        &[
            doc("b", "2", "edited", json!({"x":10}), &["team"]),
            doc("z", "1", "new", json!({"x":0}), &["team"]),
        ],
    )?;
    let page = catalog.search("records", &third, &team)?;
    assert_eq!(page.total, 4);
    assert_eq!(page.hits[0].id, "b");
    assert_eq!(page.hits[0].revision, "1");
    let last = catalog.search(
        "records",
        &request(json!({"cursor":page.next_cursor})),
        &team,
    )?;
    assert_eq!(last.hits[0].id, "a");
    assert!(last.next_cursor.is_none());
    catalog.bulk(
        "records",
        &[doc("a", "2", "hidden", json!({"x":1}), &["other"])],
    )?;
    assert!(catalog.search("records", &third, &team).is_err());
    Ok(())
}

#[test]
fn expired_events_leave_no_typed_rows_for_a_reused_row_id() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index_with_settings(
        "logs",
        &json!({"mappings":{"level":"keyword"},"stream":{"timestamp":"at","rollover_seconds":10,"retention_seconds":50,"automatic":false}}),
    )?;
    catalog.bulk(
        "logs",
        &[doc(
            "old",
            "1",
            "disk failure",
            json!({"at":0,"level":"error"}),
            &[],
        )],
    )?;
    catalog.expire_stream("logs", 1_000)?;
    // The freed row ID goes to the next document written.
    catalog.bulk(
        "logs",
        &[doc("new", "1", "", json!({"at":990,"level":"info"}), &[])],
    )?;
    let errors = catalog.search(
        "logs",
        &request(json!({"filter":{"op":"eq","field":"level","value":"error"}})),
        &[],
    )?;
    assert_eq!(errors.total, 0);
    assert_eq!(catalog.search("logs", &request(json!({})), &[])?.total, 1);
    assert_eq!(
        catalog
            .search("logs", &request(json!({"text": "failure"})), &[])?
            .total,
        0
    );
    let db = rusqlite::Connection::open(dir.path().join("catalog.sqlite"))?;
    let rows: i64 = db.query_row(
        "SELECT count(*) FROM loci_field_strings WHERE value='error'",
        [],
        |r| r.get(0),
    )?;
    assert_eq!(rows, 0);
    let postings: i64 = db.query_row(
        "SELECT count(*) FROM loci_postings WHERE term IN ('disk','failure','old')",
        [],
        |r| r.get(0),
    )?;
    assert_eq!(postings, 0);
    Ok(())
}

#[test]
fn grouped_search_returns_one_hit_per_group_with_its_variants() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index_with_settings(
        "shop",
        &json!({"mappings":{"group_id":"keyword","price":"number"}}),
    )?;
    let variant = |id: &str, group: Option<&str>, price: f64| {
        let mut fields = json!({"price": price});
        if let Some(group) = group {
            fields["group_id"] = json!(group);
        }
        doc(id, "1", &format!("lamp {id}"), fields, &[])
    };
    catalog.bulk(
        "shop",
        &[
            variant("lamp-red", Some("lamp"), 30.0),
            variant("lamp-blue", Some("lamp"), 20.0),
            variant("lamp-green", Some("lamp"), 25.0),
            variant("desk-oak", Some("desk"), 90.0),
            variant("desk-pine", Some("desk"), 70.0),
            variant("candle", None, 5.0),
            variant("vase", None, 40.0),
        ],
    )?;
    let page = catalog.search(
        "shop",
        &request(
            json!({"sort":[{"field":"price"}],"group":{"field":"group_id","size":1},"limit":3}),
        ),
        &[],
    )?;
    let ids: Vec<_> = page.hits.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["candle", "lamp-blue", "vase"]);
    assert_eq!((page.total, page.total_groups), (7, Some(4)));
    assert_eq!(page.inner_hits["lamp-blue"].len(), 1);
    assert_eq!(page.inner_hits["lamp-blue"][0].id, "lamp-green");
    assert!(page.inner_hits["candle"].is_empty());
    let rest = catalog.search("shop", &request(json!({"cursor":page.next_cursor})), &[])?;
    let ids: Vec<_> = rest.hits.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["desk-pine"]);
    assert_eq!(rest.inner_hits["desk-pine"][0].id, "desk-oak");
    assert!(rest.next_cursor.is_none());
    let text = catalog.search(
        "shop",
        &request(json!({"text":"lamp","group":{"field":"group_id"}})),
        &[],
    )?;
    assert_eq!(text.total_groups, Some(4));
    assert!(text.inner_hits.is_empty());
    assert!(
        catalog
            .search(
                "shop",
                &request(json!({"group":{"field":"group_id","size":101}})),
                &[]
            )
            .is_err()
    );
    Ok(())
}

#[test]
fn nested_attributes_match_within_one_object_and_facet_per_name() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index_with_settings(
        "shop",
        &json!({"mappings":{"attributes":{"type":"nested","properties":{"name":"keyword","value":"keyword"}}}}),
    )?;
    let item = |id: &str, pairs: &[(&str, &str)]| {
        let attributes: Vec<_> = pairs
            .iter()
            .map(|(name, value)| json!({"name": name, "value": value}))
            .collect();
        doc(id, "1", "", json!({ "attributes": attributes }), &[])
    };
    catalog.bulk(
        "shop",
        &[
            item("red-shirt", &[("color", "red"), ("size", "L")]),
            // "red" and "color" are both here, but never in the same object.
            item("blue-shirt", &[("color", "blue"), ("size", "red")]),
            item("red-cap", &[("color", "red")]),
        ],
    )?;
    let red = request(json!({
        "filter":{"op":"nested","path":"attributes","filter":{"op":"and","filters":[
            {"op":"eq","field":"name","value":"color"},
            {"op":"eq","field":"value","value":"red"}]}},
        "nested_facets":[{"path":"attributes","name":"name","value":"value"}],
    }));
    let page = catalog.search("shop", &red, &[])?;
    let ids: Vec<_> = page.hits.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["red-cap", "red-shirt"]);
    let colors = &page.nested_facets["attributes"]["color"];
    assert_eq!(
        (colors[0].value.clone(), colors[0].count),
        (json!("red"), 2)
    );
    assert_eq!(
        page.nested_facets["attributes"]["size"][0].value,
        json!("L")
    );
    let wrong = catalog.bulk(
        "shop",
        &[doc(
            "bad",
            "1",
            "",
            json!({"attributes":[{"name": 3}]}),
            &[],
        )],
    );
    assert!(wrong.unwrap_err().to_string().contains("in attributes"));
    assert!(
        catalog
            .create_index_with_settings("broken", &json!({"mappings":{"a":"nested"}}))
            .is_err()
    );
    Ok(())
}

#[test]
fn a_facet_ignores_its_own_selection_and_respects_the_others() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index_with_settings(
        "shop",
        &json!({"mappings":{"brand":"keyword","attributes":{"type":"nested","properties":{"name":"keyword","value":"keyword"}}}}),
    )?;
    let item = |id: &str, brand: &str, color: &str| {
        doc(
            id,
            "1",
            "",
            json!({"brand": brand, "attributes": [{"name": "color", "value": color}]}),
            &[],
        )
    };
    catalog.bulk(
        "shop",
        &[
            item("a", "acme", "red"),
            item("b", "acme", "blue"),
            item("c", "zeta", "red"),
            item("d", "zeta", "green"),
        ],
    )?;
    let page = catalog.search(
        "shop",
        &request(json!({
            "facets": ["brand"],
            "nested_facets": [{"path":"attributes","name":"name","value":"value"}],
            "facet_filters": {
                "brand": {"op":"eq","field":"brand","value":"acme"},
                "attributes:color": {"op":"nested","path":"attributes","filter":{"op":"and","filters":[
                    {"op":"eq","field":"name","value":"color"},
                    {"op":"eq","field":"value","value":"red"}]}},
            },
        })),
        &[],
    )?;
    let ids: Vec<_> = page.hits.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["a"]);
    // Brands among red items, whichever brand is selected.
    let brands: Vec<_> = page.facets["brand"]
        .iter()
        .map(|b| (b.value.as_str().unwrap(), b.count))
        .collect();
    assert_eq!(brands, [("acme", 1), ("zeta", 1)]);
    // Colors among acme items, whichever color is selected.
    let colors: Vec<_> = page.nested_facets["attributes"]["color"]
        .iter()
        .map(|b| (b.value.as_str().unwrap(), b.count))
        .collect();
    assert_eq!(colors, [("blue", 1), ("red", 1)]);
    Ok(())
}

#[test]
fn search_as_you_type_matches_the_last_word_as_a_prefix() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index("shop")?;
    catalog.bulk(
        "shop",
        &[
            doc(
                "lantern",
                "1",
                "Rechargeable camping lantern",
                json!({}),
                &[],
            ),
            doc("lan", "1", "Camping LAN cable", json!({}), &[]),
            doc("tent", "1", "Camping tent", json!({}), &[]),
        ],
    )?;
    let typed = |text: &str| request(json!({"text": text, "prefix": true, "highlight": true}));
    let page = catalog.search("shop", &typed("camping lan"), &[])?;
    let ids: Vec<_> = page.hits.iter().map(|d| d.id.as_str()).collect();
    // The whole word outranks the word it only begins; both outrank camping alone.
    assert_eq!(ids, ["lan", "lantern", "tent"]);
    assert_eq!(page.highlights["lantern"].len(), 2);
    // A trailing space ends the word: "lan " no longer matches lantern.
    let done = catalog.search("shop", &typed("lan "), &[])?;
    let ids: Vec<_> = done.hits.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, ["lan"]);
    let without = catalog.search("shop", &request(json!({"text": "lant"})), &[])?;
    assert_eq!(without.total, 0);
    Ok(())
}

#[test]
fn an_alias_switches_readers_to_a_rebuilt_index_at_once() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index("products-v1")?;
    catalog.create_index("products-v2")?;
    catalog.bulk("products-v1", &[doc("old", "1", "lamp", json!({}), &[])])?;
    catalog.bulk("products-v2", &[doc("new", "1", "lamp", json!({}), &[])])?;
    catalog.set_alias("products", "products-v1")?;
    let read = |catalog: &Catalog| -> Result<String> {
        let index = catalog.resolve("products")?;
        Ok(catalog
            .search(&index, &request(json!({"text":"lamp"})), &[])?
            .hits[0]
            .id
            .clone())
    };
    assert_eq!(read(&catalog)?, "old");
    catalog.set_alias("products", "products-v2")?;
    assert_eq!(read(&catalog)?, "new");
    assert_eq!(catalog.aliases()?["products"], "products-v2");
    assert_eq!(catalog.resolve("products-v1")?, "products-v1");
    assert!(catalog.set_alias("products-v1", "products-v2").is_err());
    assert!(catalog.create_index("products").is_err());
    assert!(catalog.set_alias("other", "missing").is_err());
    assert!(catalog.remove_alias("products")?);
    assert!(!catalog.remove_alias("products")?);
    assert_eq!(catalog.resolve("products")?, "products");
    Ok(())
}

#[test]
fn analyzed_fields_find_prefixes_typos_and_folded_letters() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index_with_settings(
        "shop",
        &json!({
            "analyzers": {
                "prefixes": {"filters": ["lowercase", "ascii_folding", {"edge_ngram": {"min": 1, "max": 15}}]},
                "trigrams": {"filters": ["lowercase", "ascii_folding", {"ngram": {"min": 3, "max": 3}}]},
            },
            "mappings": {
                "name": {"type": "text", "analyzer": "prefixes", "search_analyzer": "folding"},
                "brand": {"type": "keyword", "analyzer": "trigrams"},
            },
            "boosts": {"name": 3.0},
        }),
    )?;
    catalog.bulk(
        "shop",
        &[
            doc(
                "lamp",
                "1",
                "",
                json!({"name": "Crème lantern", "brand": "Lumière"}),
                &[],
            ),
            doc(
                "cable",
                "1",
                "",
                json!({"name": "LAN cable", "brand": "Netgear"}),
                &[],
            ),
            doc(
                "chair",
                "1",
                "",
                json!({"name": "Desk chair", "brand": "Steelcase"}),
                &[],
            ),
        ],
    )?;
    let ids = |text: &str| -> Result<Vec<String>> {
        Ok(catalog
            .search("shop", &request(json!({"text": text})), &[])?
            .hits
            .into_iter()
            .map(|d| d.id)
            .collect())
    };
    // Edge n-grams of the name answer a typed prefix, folded like the stored name.
    assert_eq!(ids("creme lant")?, ["lamp"]);
    assert_eq!(ids("la")?, ["cable", "lamp"]);
    // Brand trigrams tolerate a typo: most of the query's grams must match.
    assert_eq!(ids("steelcsae")?, ["chair"]);
    assert_eq!(ids("lumiere")?, ["lamp"]);
    assert!(ids("zzzz")?.is_empty());
    assert!(
        catalog
            .create_index_with_settings(
                "bad",
                &json!({"mappings":{"n":{"type":"text","analyzer":"nope"}}})
            )
            .is_err()
    );
    Ok(())
}

#[test]
fn accents_change_neither_what_matches_nor_its_score() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
    catalog.create_index_with_settings("shop", &json!({"synonyms": {"canapé": ["sofa"]}}))?;
    catalog.bulk(
        "shop",
        &[
            doc("composed", "1", "Pok\u{e9}mon cards", json!({}), &[]),
            doc("decomposed", "1", "Poke\u{301}mon cards", json!({}), &[]),
            doc("plain", "1", "POKEMON cards", json!({}), &[]),
            doc("couch", "1", "a red sofa", json!({}), &[]),
        ],
    )?;
    let search =
        |request: Value| catalog.search("shop", &serde_json::from_value(request).unwrap(), &[]);
    for text in ["pokemon", "pok\u{e9}mon", "POKE\u{301}MON"] {
        for extra in [json!({}), json!({"boosts": {"color": 2.0}})] {
            // Request boosts read every match; without them, postings answer.
            let mut request = json!({"text": text, "highlight": true});
            request
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let page = search(request)?;
            let ids: Vec<_> = page.hits.iter().map(|d| d.id.as_str()).collect();
            assert_eq!(ids, ["composed", "decomposed", "plain"], "{text} {extra}");
            assert!(page.highlights.values().all(|marks| marks.len() == 1));
        }
    }
    assert_eq!(search(json!({"text": "canape"}))?.hits[0].id, "couch");
    assert_eq!(search(json!({"text": "canap\u{e9}"}))?.hits[0].id, "couch");
    Ok(())
}
