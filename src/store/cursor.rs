//! Cursors, which page through a result as it was at its first page.
//!
//! A cursor's token holds its request, generation and end of life, sealed with the catalog's
//! key, so a search issues one without writing. The catalog only records per index that
//! cursors are live, since which generation and until when, for writes to keep the old
//! documents that [`undo`] puts back. One such span serves every search for a while.
use super::{Catalog, SearchPage, SearchRequest, Snapshot, connect, undo};
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, ErrorCode, OptionalExtension, params};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::time::Duration;

const LIFETIME_SECONDS: i64 = 300;

/// How much longer than a cursor a span lives: how often a searched index records one.
const SPAN_SECONDS: i64 = 60;

/// How long a search waits for other writes to record a span.
const PATIENCE: Duration = Duration::from_secs(2);

/// Length of a seal in hexadecimal digits.
const SEAL: usize = 64;

pub(super) fn initialize(db: &Connection) -> Result<()> {
    // Older versions stored each cursor.
    db.execute_batch(
        "DROP TABLE IF EXISTS loci_cursors;
         DROP TABLE IF EXISTS loci_cursor_results;
         CREATE TABLE IF NOT EXISTS loci_cursor_spans (
             idx TEXT NOT NULL, generation INTEGER NOT NULL, expires INTEGER NOT NULL,
             PRIMARY KEY(idx, generation)
         ) WITHOUT ROWID;
         CREATE TABLE IF NOT EXISTS loci_cursor_key (
             one INTEGER PRIMARY KEY CHECK(one=1), key BLOB NOT NULL
         );
         INSERT OR IGNORE INTO loci_cursor_key(one, key) VALUES(1, randomblob(32));
         DELETE FROM loci_cursor_spans WHERE expires<=unixepoch();",
    )?;
    Ok(())
}

/// What a token holds. The index and principals it is for are only in its seal.
struct Cursor {
    generation: u64,
    expires: i64,
    request: SearchRequest,
}

impl Catalog {
    /// Stable paging uses an opaque token valid for five minutes. A change in access
    /// invalidates the page and its totals before any of it is returned.
    ///
    /// A search computes only the requested page. Its cursor holds the request and the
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
        let mut snapshot = self.snapshot(index)?;
        let mut page = snapshot.search(request, &principals)?;
        let Some(mut end) = more(&page, request) else {
            return Ok(page);
        };
        let expires = now(&snapshot.db)? + LIFETIME_SECONDS;
        // A span this snapshot sees began at or before its generation, so every write since
        // has kept its old documents.
        if !spanned(&snapshot.db, index, page.generation, expires)? {
            // Reading ends here, so that the span can wait for the write lock.
            drop(snapshot);
            let missed = self.span(index, page.generation, expires)?;
            snapshot = self.snapshot(index)?;
            if missed {
                // A write that committed since the page was read kept nothing. From now on,
                // all do.
                page = snapshot.search(request, &principals)?;
                let Some(next) = more(&page, request) else {
                    return Ok(page);
                };
                end = next;
            }
        }
        let cursor = Cursor {
            generation: page.generation,
            expires,
            request: request.clone(),
        };
        page.next_cursor = Some(cursor.token(&snapshot.db, index, &principals, end)?);
        Ok(page)
    }

    /// Record that cursors from `generation` on are live until `expires` and a while longer.
    /// Returns whether a write since that generation kept nothing.
    ///
    /// Records nothing when other writes take too long. The search still answers, and its
    /// cursor goes stale if the index changes before a later search records a span.
    fn span(&self, index: &str, generation: u64, expires: i64) -> Result<bool> {
        let Ok(_turn) = self.turns.take(PATIENCE) else {
            return Ok(false);
        };
        let db = connect(&self.path)?;
        db.busy_timeout(PATIENCE)?;
        match db.execute_batch("BEGIN IMMEDIATE") {
            Err(error) if error.sqlite_error_code() == Some(ErrorCode::DatabaseBusy) => {
                return Ok(false);
            }
            begun => begun?,
        }
        // Another search may have recorded one while this one waited.
        if !spanned(&db, index, generation, expires)? {
            db.execute(
                "DELETE FROM loci_cursor_spans WHERE expires<=unixepoch()",
                [],
            )?;
            db.execute(
                "INSERT INTO loci_cursor_spans(idx,generation,expires) VALUES(?1,?2,?3)
                 ON CONFLICT(idx,generation) DO UPDATE SET expires=max(expires,excluded.expires)",
                params![index, generation, expires + SPAN_SECONDS],
            )?;
        }
        let covered = undo::covered(&db, index, generation)?;
        db.execute_batch("COMMIT")?;
        Ok(!covered)
    }

    /// The page a cursor stands for.
    fn resume(&self, index: &str, token: &str, principals: &[String]) -> Result<SearchPage> {
        let snapshot = self.snapshot(index)?;
        let cursor = Cursor::open(&snapshot.db, token, index, principals)?
            .filter(|(cursor, now)| cursor.expires > *now)
            .context("invalid or expired cursor")?
            .0;
        let request = &cursor.request;
        let (page, db) = if snapshot.generation == cursor.generation {
            (snapshot.search(request, principals)?, snapshot.db)
        } else {
            // Reading ends here, so that the rewind can wait for the write lock.
            drop(snapshot);
            let rewound = self.rewind(index, cursor.generation, principals)?;
            for document in &rewound.hidden {
                ensure!(
                    !rewound.snapshot.may_match(document, request)?,
                    "stale cursor: document visibility changed"
                );
            }
            let page = rewound.snapshot.search(request, principals)?;
            drop(rewound);
            (page, self.reader()?)
        };
        let next_cursor = more(&page, request)
            .map(|end| cursor.token(&db, index, principals, end))
            .transpose()?;
        Ok(SearchPage {
            next_cursor,
            ..page
        })
    }
}

fn now(db: &Connection) -> Result<i64> {
    Ok(db.query_row("SELECT unixepoch()", [], |r| r.get(0))?)
}

/// Whether writes to `index` after `generation` keep their old documents until `expires`.
fn spanned(db: &Connection, index: &str, generation: u64, expires: i64) -> Result<bool> {
    Ok(db.query_row(
        "SELECT EXISTS (SELECT 1 FROM loci_cursor_spans
         WHERE idx=?1 AND generation<=?2 AND expires>=?3)",
        params![index, generation, expires],
        |r| r.get(0),
    )?)
}

/// Where the page after `page` starts, if there is one. A grouped result pages through its
/// groups.
fn more(page: &SearchPage, request: &SearchRequest) -> Option<usize> {
    let end = request.offset.saturating_add(request.limit);
    (request.limit > 0 && end < page.total_groups.unwrap_or(page.total)).then_some(end)
}

impl Cursor {
    /// The token for the page that starts at `offset`, the same one each time.
    fn token(
        &self,
        db: &Connection,
        index: &str,
        principals: &[String],
        offset: usize,
    ) -> Result<String> {
        let mut request = serde_json::to_value(SearchRequest {
            offset,
            ..self.request.clone()
        })?;
        // What a request leaves out is not worth carrying.
        let usual = serde_json::to_value(SearchRequest::default())?;
        if let Some(request) = request.as_object_mut() {
            request.retain(|name, value| usual[name] != *value);
        }
        let held = serde_json::to_vec(&(self.generation, self.expires, request))?;
        let seal = seal(db, &held, index, principals)?;
        Ok(crate::hex(&seal) + &crate::hex(&held))
    }

    /// The cursor in `token` and the time, if this catalog issued it for `index` and
    /// `principals`.
    fn open(
        db: &Connection,
        token: &str,
        index: &str,
        principals: &[String],
    ) -> Result<Option<(Self, i64)>> {
        let Some((given, held)) = token
            .split_at_checked(SEAL)
            .and_then(|(given, held)| Some((unhex(given)?, unhex(held)?)))
        else {
            return Ok(None);
        };
        // Compared whole, so that the time taken does not tell how much of a guess is right.
        let wrong = seal(db, &held, index, principals)?
            .iter()
            .zip(&given)
            .fold(0, |wrong, (a, b)| wrong | (a ^ b));
        if wrong != 0 {
            return Ok(None);
        }
        let (generation, expires, request): (u64, i64, Value) = serde_json::from_slice(&held)?;
        let cursor = Self {
            generation,
            expires,
            request: serde_json::from_value(request)?,
        };
        Ok(Some((cursor, now(db)?)))
    }
}

/// Proof that this catalog issued a token holding `held` for `index` and `principals`: only
/// it knows the key.
fn seal(db: &Connection, held: &[u8], index: &str, principals: &[String]) -> Result<[u8; 32]> {
    let key: Vec<u8> = db
        .query_row("SELECT key FROM loci_cursor_key", [], |r| r.get(0))
        .optional()?
        .context("the catalog has no cursor key")?;
    let inner = Sha256::new()
        .chain_update(&key)
        .chain_update(serde_json::to_vec(&(index, principals))?)
        .chain_update(held)
        .finalize();
    Ok(Sha256::new()
        .chain_update(&key)
        .chain_update(inner)
        .finalize()
        .into())
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    let digits: Vec<u8> = text
        .chars()
        .map(|digit| digit.to_digit(16).map(|digit| digit as u8))
        .collect::<Option<_>>()?;
    let (pairs, []) = digits.as_chunks::<2>() else {
        return None;
    };
    Some(pairs.iter().map(|[high, low]| high << 4 | low).collect())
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
    use super::{Cursor, SEAL, now};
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
            .execute_batch("COMMIT; UPDATE loci_cursor_spans SET expires=0")?;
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
                    .execute("UPDATE loci_cursor_spans SET expires=0", [])?;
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
    fn searches_share_a_span_and_tokens_hold_only_what_the_catalog_sealed() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        for index in ["shop", "other"] {
            catalog.create_index(index)?;
            let load: Vec<_> = (0..20).map(|id| document(id, 0, id)).collect();
            catalog.bulk(index, &load)?;
        }
        let first = catalog.search("shop", &SearchRequest::default(), &[])?;
        let db = crate::store::connect(&catalog.path)?;
        let version = || db.query_row("PRAGMA data_version", [], |r| r.get::<_, i64>(0));
        let before = version()?;
        let request = SearchRequest {
            limit: 3,
            ..Default::default()
        };
        let page = catalog.search("shop", &request, &[])?;
        let token = page.next_cursor.unwrap();
        let resume = |index: &str, token: &str| {
            let request = SearchRequest {
                cursor: Some(token.to_owned()),
                ..Default::default()
            };
            catalog.search(index, &request, &[])
        };
        assert_eq!(resume("shop", &token)?.hits, first.hits[3..6]);
        assert_eq!(version()?, before, "a search wrote to the catalog");
        // Page one more would hold, were it not for the seal.
        let digit = token.rfind("33").unwrap();
        let mut altered = token.clone();
        altered.replace_range(digit..digit + 2, "34");
        let expired = Cursor {
            generation: page.generation,
            expires: now(&db)?,
            request,
        }
        .token(&db, "shop", &[], 3)?;
        for (index, token) in [
            ("other", &*token),
            ("shop", &altered),
            ("shop", &expired),
            ("shop", &token[..SEAL]),
            ("shop", "\u{e9}"),
            ("shop", ""),
        ] {
            let error = resume(index, token).unwrap_err();
            assert_eq!(error.to_string(), "invalid or expired cursor", "{token}");
        }
        Ok(())
    }

    #[test]
    fn a_search_answers_while_another_write_holds_the_lock() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        catalog.create_index("shop")?;
        let load: Vec<_> = (0..20).map(|id| document(id, 0, id)).collect();
        catalog.bulk("shop", &load)?;
        // One held in this process, and one in another.
        let turn = catalog.turn()?;
        let page = catalog.search("shop", &SearchRequest::default(), &[])?;
        drop(turn);
        let other = crate::store::connect(&catalog.path)?;
        other.execute_batch("BEGIN IMMEDIATE")?;
        assert_eq!(
            comparable(&catalog.search("shop", &SearchRequest::default(), &[])?),
            comparable(&page)
        );
        other.execute_batch("ROLLBACK")?;
        let resume = SearchRequest {
            cursor: page.next_cursor,
            ..Default::default()
        };
        assert_eq!(catalog.search("shop", &resume, &[])?.hits.len(), 10);
        // No write knew of the cursor.
        catalog.bulk("shop", &[document(3, 1, 5)])?;
        let error = catalog.search("shop", &resume, &[]).unwrap_err();
        assert!(error.to_string().starts_with("stale cursor"), "{error}");
        Ok(())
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
