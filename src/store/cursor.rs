use super::{Catalog, SearchPage, SearchRequest, Snapshot, connect, undo};
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension, params};

const LIFETIME_SECONDS: u64 = 300;

pub(super) fn initialize(db: &Connection) -> Result<()> {
    db.execute_batch("CREATE TABLE IF NOT EXISTS loci_cursor_results (
        result_id TEXT PRIMARY KEY, idx TEXT NOT NULL REFERENCES loci_indexes(name), principals TEXT NOT NULL,
        expires INTEGER NOT NULL, page TEXT NOT NULL, page_size INTEGER NOT NULL
    );
    CREATE TABLE IF NOT EXISTS loci_cursors (
        token TEXT PRIMARY KEY, result_id TEXT NOT NULL REFERENCES loci_cursor_results(result_id) ON DELETE CASCADE,
        next_offset INTEGER NOT NULL, UNIQUE(result_id,next_offset)
    );
    CREATE INDEX IF NOT EXISTS loci_cursors_expiry ON loci_cursor_results(expires);")?;
    // A cursor keeps its request and generation; older versions kept the whole result.
    let columns: Vec<String> = db
        .prepare("SELECT name FROM pragma_table_info('loci_cursor_results')")?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    if !columns.iter().any(|c| c == "request") {
        db.execute_batch(
            "ALTER TABLE loci_cursor_results ADD COLUMN request TEXT;
             ALTER TABLE loci_cursor_results ADD COLUMN generation INTEGER;",
        )?;
    }
    db.execute_batch(
        "CREATE INDEX IF NOT EXISTS loci_cursors_generation ON loci_cursor_results(idx, generation);
         DELETE FROM loci_cursor_results WHERE expires<=unixepoch() OR request IS NULL;",
    )?;
    Ok(())
}

impl Catalog {
    /// Stable paging uses an opaque token valid for five minutes. A change in access
    /// invalidates the page and its totals before any of it is returned.
    ///
    /// A search computes only the requested page. Its cursor keeps the request and the
    /// generation, and later pages run the request again at that generation, which
    /// [`undo`] restores when the index has changed since, so pages never shift.
    pub fn search(
        &self,
        index: &str,
        request: &SearchRequest,
        principals: &[String],
    ) -> Result<SearchPage> {
        let mut principals = principals.to_vec();
        principals.sort();
        principals.dedup();
        if let Some(token) = &request.cursor {
            return self.resume(index, token, &principals);
        }
        let snapshot = self.snapshot(index)?;
        let mut page = snapshot.search(request, &principals)?;
        drop(snapshot);
        let Some(end) = more(&page, request) else {
            return Ok(page);
        };
        let turn = self.turn()?;
        let db = connect(&self.path)?;
        let tx = db.unchecked_transaction()?;
        tx.execute(
            "DELETE FROM loci_cursor_results WHERE expires<=unixepoch()",
            [],
        )?;
        let stored = SearchRequest {
            offset: 0,
            limit: 0,
            ..request.clone()
        };
        let result: String = tx.query_row(
            "INSERT INTO loci_cursor_results(result_id,idx,principals,expires,page,page_size,request,generation)
             VALUES(lower(hex(randomblob(24))),?1,?2,unixepoch()+?3,'',?4,?5,?6) RETURNING result_id",
            params![
                index,
                serde_json::to_string(&principals)?,
                LIFETIME_SECONDS,
                request.limit,
                serde_json::to_string(&stored)?,
                page.generation
            ],
            |r| r.get(0),
        )?;
        let token = issue(&tx, &result, end)?;
        // Writes save their old documents only while a cursor is live. One that committed
        // since the page was read may not have; from now on, all do.
        let covered = undo::covered(&tx, index, page.generation)?;
        tx.commit()?;
        drop(turn);
        if covered {
            page.next_cursor = Some(token);
            return Ok(page);
        }
        let mut page = self.snapshot(index)?.search(request, &principals)?;
        if let Some(end) = more(&page, request) {
            let _turn = self.turn()?;
            db.execute(
                "UPDATE loci_cursor_results SET generation=?2 WHERE result_id=?1",
                params![result, page.generation],
            )?;
            page.next_cursor = Some(issue(&db, &result, end)?);
        }
        Ok(page)
    }

    /// The page a cursor stands for.
    fn resume(&self, index: &str, token: &str, principals: &[String]) -> Result<SearchPage> {
        let db = connect(&self.path)?;
        let (result, offset, limit, request, issued): (String, usize, usize, String, u64) = db
            .query_row(
                "SELECT r.result_id,next_offset,page_size,r.request,r.generation
                 FROM loci_cursors c JOIN loci_cursor_results r ON r.result_id=c.result_id
                 WHERE token=?1 AND idx=?2 AND principals=?3 AND expires>unixepoch()",
                params![token, index, serde_json::to_string(principals)?],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?
            .context("invalid or expired cursor")?;
        let request = SearchRequest {
            offset,
            limit,
            ..serde_json::from_str(&request)?
        };
        let snapshot = self.snapshot(index)?;
        let mut page = if snapshot.generation == issued {
            snapshot.search(&request, principals)?
        } else {
            // Reading ends here, so that the rewind can wait for the write lock.
            drop(snapshot);
            let rewound = self.rewind(index, issued, principals)?;
            for document in &rewound.hidden {
                ensure!(
                    !rewound.snapshot.may_match(document, &request)?,
                    "stale cursor: document visibility changed"
                );
            }
            rewound.snapshot.search(&request, principals)?
        };
        if let Some(end) = more(&page, &request) {
            let _turn = self.turn()?;
            page.next_cursor = Some(issue(&db, &result, end)?);
        }
        Ok(page)
    }
}

/// Where the page after `page` starts, if there is one. A grouped result pages through its
/// groups.
fn more(page: &SearchPage, request: &SearchRequest) -> Option<usize> {
    let end = request.offset.saturating_add(request.limit);
    (request.limit > 0 && end < page.total_groups.unwrap_or(page.total)).then_some(end)
}

/// The token for the page of `result` that starts at `offset`, the same one each time.
fn issue(db: &Connection, result: &str, offset: usize) -> Result<String> {
    Ok(db.query_row(
        "INSERT INTO loci_cursors(token,result_id,next_offset) VALUES(lower(hex(randomblob(24))),?1,?2)
         ON CONFLICT(result_id,next_offset) DO UPDATE SET next_offset=excluded.next_offset RETURNING token",
        params![result, offset],
        |r| r.get(0),
    )?)
}

impl Snapshot {
    /// Whether `document` may be among the matches of `request`: false only when it surely
    /// is not.
    fn may_match(&self, document: &super::Document, request: &SearchRequest) -> Result<bool> {
        let settings = self.settings()?;
        // A facet counts matches that its own facet filter leaves out, so only `filter`
        // rules a document out.
        if request
            .filter
            .as_ref()
            .is_some_and(|filter| !filter.matches(document, &settings))
        {
            return Ok(false);
        }
        super::query::may_match_text(document, request, &settings)
    }
}

#[cfg(test)]
mod tests {
    use crate::store::{Catalog, Document, Mutation, SearchPage, SearchRequest, Snapshot, undo};
    use serde_json::{Value, json};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    fn document(id: usize, revision: usize, seed: usize) -> Mutation {
        let words = ["red", "caf\u{e9}", "oak", "lamp", "desk", "sofa", "table"];
        let word = |n: usize| words[(seed / 7usize.pow(n as u32)) % 7];
        Mutation::Upsert {
            document: Document {
                id: format!("p{id}"),
                revision: revision.to_string(),
                text: format!("{} {} {}", word(0), word(1), word(2)),
                fields: serde_json::from_value(json!({
                    "title": word(3), "brand": word(0), "price": seed % 40, "free": seed % 9
                }))
                .unwrap(),
                readers: Vec::new(),
                embed: true,
            },
        }
    }

    fn rows(snapshot: &Snapshot) -> anyhow::Result<Vec<(i64, String)>> {
        let mut rows = snapshot
            .db
            .prepare("SELECT rowid, id FROM loci_documents WHERE idx='shop' ORDER BY rowid")?;
        let rows = rows.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    fn comparable(page: &SearchPage) -> Value {
        let mut page = serde_json::to_value(page).unwrap();
        page.as_object_mut().unwrap().remove("next_cursor");
        page
    }

    #[test]
    fn pages_after_writes_are_those_of_the_first_generation() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        catalog.create_index_with_settings(
            "shop",
            &json!({"mappings": {"brand": "keyword", "price": "integer"},
                "synonyms": {"sofa": ["couch"]}}),
        )?;
        catalog.create_index("other")?;
        let mut seed = 17;
        let mut next = || {
            seed = (seed * 1_103_515_245 + 12_345) % 2_147_483_648usize;
            seed >> 8
        };
        let first: Vec<_> = (0..150).map(|id| document(id, 0, next())).collect();
        catalog.bulk("shop", &first)?;
        let requests = [
            json!({"text": "red lamp", "facets": ["brand"], "highlight": true}),
            json!({"text": "cafe", "limit": 7, "offset": 3}),
            json!({"text": "red oak lamp desk sofa table cafe couch"}),
            json!({"text": "oak", "match_limit": 40}),
            json!({"text": "oak", "sort": [{"field": "price"}]}),
            json!({"text": "tables", "fuzzy": true}),
            json!({"text": "desk", "group": {"field": "brand", "size": 2}, "limit": 2}),
            json!({"sort": [{"field": "price", "direction": "desc"}], "facets": ["brand"]}),
            json!({"filter": {"op": "range", "field": "free", "gte": 4}, "limit": 30}),
        ];
        let mut revision = 0;
        for round in 0..4 {
            let mut open = Vec::new();
            let before = catalog.snapshot("shop")?.generation;
            let numbered = rows(&catalog.snapshot("shop")?)?;
            for request in &requests {
                let request: SearchRequest = serde_json::from_value(request.clone())?;
                let page = catalog.search("shop", &request, &[])?;
                let snapshot = catalog.snapshot("shop")?;
                let mut expected = Vec::new();
                loop {
                    let page = snapshot.search(
                        &SearchRequest {
                            offset: request.offset + expected.len() * request.limit,
                            ..request.clone()
                        },
                        &[],
                    )?;
                    if page.hits.is_empty() {
                        break;
                    }
                    expected.push(comparable(&page));
                }
                assert_eq!(comparable(&page), expected[0]);
                open.push((request, page.next_cursor, expected));
            }
            // Rewrite, delete and re-create documents, and take freed row IDs in between.
            for _ in 0..3 {
                revision += 1;
                let mut writes = Vec::new();
                for _ in 0..40 {
                    let id = next() % 170;
                    writes.push(if round % 2 == 1 && next() % 3 == 0 {
                        Mutation::Delete {
                            id: format!("p{id}"),
                        }
                    } else {
                        document(id, revision * 1000 + writes.len(), next())
                    });
                }
                catalog.bulk("shop", &writes)?;
                catalog.bulk("other", &[document(revision, 0, next())])?;
            }
            let after = catalog.snapshot("shop")?;
            for (request, mut cursor, expected) in open {
                // Deleting a match makes its cursors stale, so rounds that delete read the
                // restored index itself.
                if round % 2 == 1 {
                    let rewound = catalog.rewind("shop", before, &[])?;
                    assert_eq!(rows(&rewound.snapshot)?, numbered);
                    for (n, page) in expected.iter().enumerate() {
                        let request = SearchRequest {
                            offset: request.offset + n * request.limit,
                            ..request.clone()
                        };
                        let restored = rewound.snapshot.search(&request, &[])?;
                        assert_eq!(&comparable(&restored), page, "{request:?}");
                    }
                    crate::store::postings::verify(&rewound.snapshot.db, "shop")?;
                    crate::store::columns::verify(&rewound.snapshot.db, "shop")?;
                    continue;
                }
                for page in &expected[1..] {
                    let resumed = catalog.search(
                        "shop",
                        &SearchRequest {
                            cursor: cursor.take(),
                            ..Default::default()
                        },
                        &[],
                    )?;
                    assert_eq!(&comparable(&resumed), page, "{request:?}");
                    cursor = resumed.next_cursor;
                }
                assert!(cursor.is_none(), "{request:?}");
            }
            // Going back changed nothing.
            let now = catalog.snapshot("shop")?;
            assert_eq!(now.generation, after.generation);
            assert_eq!(now.documents(&[])?, after.documents(&[])?);
            crate::store::postings::verify(&now.db, "shop")?;
            crate::store::columns::verify(&now.db, "shop")?;
        }
        Ok(())
    }

    #[test]
    fn a_cursor_outlives_small_writes_but_not_a_bulk_load() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        catalog.create_index("shop")?;
        let saved = |catalog: &Catalog| -> anyhow::Result<usize> {
            let snapshot = catalog.snapshot("shop")?;
            Ok(snapshot
                .db
                .query_row("SELECT count(*) FROM loci_undo", [], |r| r.get(0))?)
        };
        let load = |revision: usize| -> Vec<_> {
            (0..=undo::MOST)
                .map(|id| document(id, revision, id + revision))
                .collect()
        };
        catalog.bulk("shop", &load(1))?;
        assert_eq!(saved(&catalog)?, 0, "no cursor is live");
        let page = catalog.search("shop", &SearchRequest::default(), &[])?;
        let resume = SearchRequest {
            cursor: page.next_cursor,
            ..Default::default()
        };
        // Writing the same documents again changes nothing and saves nothing.
        catalog.bulk("shop", &load(1))?;
        assert_eq!(saved(&catalog)?, 0);
        catalog.bulk("shop", &[document(3, 2, 5)])?;
        assert_eq!(saved(&catalog)?, 2, "the document and the marker");
        assert_eq!(catalog.search("shop", &resume, &[])?.total, undo::MOST + 1);
        catalog.bulk("shop", &load(3))?;
        assert_eq!(saved(&catalog)?, 2);
        let error = catalog.search("shop", &resume, &[]).unwrap_err();
        assert!(error.to_string().starts_with("stale cursor"), "{error}");
        // Once no cursor is live, the next write forgets the old documents.
        let snapshot = catalog.snapshot("shop")?;
        snapshot
            .db
            .execute_batch("COMMIT; UPDATE loci_cursor_results SET expires=0")?;
        drop(snapshot);
        catalog.bulk("shop", &[document(4, 4, 5)])?;
        assert_eq!(saved(&catalog)?, 0);
        Ok(())
    }

    #[test]
    fn cursors_issued_while_writes_commit_resume() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        catalog.create_index("shop")?;
        let load: Vec<_> = (0..200).map(|id| document(id, 0, 0)).collect();
        catalog.bulk("shop", &load)?;
        // Each write takes long inside its transaction, as on a slow disk, so the writer
        // holds the lock nearly all the time, and a search must not wait for its writes to
        // pause.
        crate::store::connect(&catalog.path)?.execute_batch(
            "CREATE TRIGGER slow AFTER UPDATE OF generation ON loci_indexes
             BEGIN SELECT length(hex(randomblob(10000000))); END;",
        )?;
        let done = AtomicBool::new(false);
        let written = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| -> anyhow::Result<()> {
                let mut n = 1;
                while !done.load(Ordering::Relaxed) {
                    catalog.bulk("shop", &[document(200 + n, n, 0)])?;
                    written.store(n, Ordering::Relaxed);
                    n += 1;
                }
                Ok(())
            });
            let read = (0..10).try_for_each(|_| -> anyhow::Result<()> {
                // No cursor is live when each search starts, so no write saves for it yet.
                let turn = catalog.turn()?;
                crate::store::connect(&catalog.path)?
                    .execute("UPDATE loci_cursor_results SET expires=0", [])?;
                drop(turn);
                let request = SearchRequest {
                    text: "red".into(),
                    ..Default::default()
                };
                let start = written.load(Ordering::Relaxed);
                let page = catalog.search("shop", &request, &[])?;
                let passed = written.load(Ordering::Relaxed) - start;
                // The search takes two turns and waits for one write at each. Writes that
                // do not take turns pass it by the dozen; the rest is room for a busy machine.
                // An error, not a panic, so that the writer is told to stop.
                anyhow::ensure!(passed <= 8, "{passed} writes went before a search");
                std::thread::sleep(std::time::Duration::from_millis(5));
                let resume = SearchRequest {
                    cursor: page.next_cursor,
                    ..Default::default()
                };
                let second = catalog.search("shop", &resume, &[])?;
                anyhow::ensure!(
                    (second.generation, second.total) == (page.generation, page.total),
                    "the second page is of another result"
                );
                Ok(())
            });
            done.store(true, Ordering::Relaxed);
            writer.join().unwrap()?;
            read
        })
    }

    #[test]
    fn only_a_hidden_match_makes_a_cursor_stale() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        catalog.create_index("shop")?;
        let load: Vec<_> = (0..20).map(|id| document(id, 0, id % 2)).collect();
        catalog.bulk("shop", &load)?;
        let request = SearchRequest {
            text: "caf\u{e9}".into(),
            limit: 2,
            ..Default::default()
        };
        let page = catalog.search("shop", &request, &[])?;
        let resume = SearchRequest {
            cursor: page.next_cursor,
            ..Default::default()
        };
        // Even documents have no "caf\u{e9}".
        catalog.bulk("shop", &[Mutation::Delete { id: "p4".into() }])?;
        assert_eq!(catalog.search("shop", &resume, &[])?.total, page.total);
        catalog.bulk("shop", &[Mutation::Delete { id: "p19".into() }])?;
        let error = catalog.search("shop", &resume, &[]).unwrap_err();
        assert!(error.to_string().contains("visibility changed"), "{error}");
        Ok(())
    }
}
