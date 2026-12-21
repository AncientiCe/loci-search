use super::{ACCESS, Catalog, SearchPage, SearchRequest, connect};
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::HashSet;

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
    // A listing's cursor keeps its request and generation instead of the whole result
    // until a write is about to change the index; see `Catalog::pin_cursors`.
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
    db.execute(
        "DELETE FROM loci_cursor_results WHERE expires<=unixepoch()",
        [],
    )?;
    Ok(())
}

impl Catalog {
    /// Store the full result of every live listing cursor on `index` that holds only its
    /// request. Call inside a write transaction before it changes the index: the snapshot
    /// opened here still reads the generation those cursors were issued at.
    pub(super) fn pin_cursors(&self, tx: &Connection, index: &str) -> Result<()> {
        let pending: Vec<(String, String, String)> = tx
            .prepare(
                "SELECT result_id, request, principals FROM loci_cursor_results
                 WHERE idx=?1 AND request IS NOT NULL AND expires>unixepoch()",
            )?
            .query_map([index], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?;
        if pending.is_empty() {
            return Ok(());
        }
        let snapshot = self.snapshot(index)?;
        for (id, request, principals) in pending {
            let request = SearchRequest {
                offset: 0,
                limit: usize::MAX,
                ..serde_json::from_str(&request)?
            };
            let principals: Vec<String> = serde_json::from_str(&principals)?;
            let page = snapshot.search(&request, &principals)?;
            tx.execute(
                "UPDATE loci_cursor_results SET page=?2, request=NULL, generation=NULL
                 WHERE result_id=?1",
                params![id, serde_json::to_string(&page)?],
            )?;
        }
        Ok(())
    }

    /// Stable paging uses an opaque token valid for five minutes. A change in access
    /// invalidates the page and its original totals before any cached data is returned.
    ///
    /// A listing the field indexes answer computes only the requested page. Its cursor
    /// keeps the request and generation, and later pages run it again at that generation;
    /// the first write to the index stores the full result first, so pages never shift.
    pub fn search(
        &self,
        index: &str,
        request: &SearchRequest,
        principals: &[String],
    ) -> Result<SearchPage> {
        let snapshot = self.snapshot(index)?;
        let mut principals = principals.to_vec();
        principals.sort();
        principals.dedup();
        let scope = serde_json::to_string(&principals)?;
        let db = connect(&self.path)?;
        let (mut page, offset, limit, result_id, pending) = if let Some(token) = &request.cursor {
            type Stored = (String, usize, usize, String, Option<String>, Option<u64>);
            let stored: Option<Stored> = db.query_row(
                "SELECT page,next_offset,page_size,r.result_id,r.request,r.generation FROM loci_cursors c JOIN loci_cursor_results r ON r.result_id=c.result_id
                 WHERE token=?1 AND idx=?2 AND principals=?3 AND expires>unixepoch()",
                params![token,index,scope], |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?,row.get(4)?,row.get(5)?)),
            ).optional()?;
            let (raw, offset, limit, id, pending, generation) =
                stored.context("invalid or expired cursor")?;
            if let Some(pending) = pending {
                ensure!(
                    generation == Some(snapshot.generation),
                    "stale cursor: the index changed before its result was stored"
                );
                let resumed = SearchRequest {
                    offset,
                    limit,
                    ..serde_json::from_str(&pending)?
                };
                let page = snapshot.search(&resumed, &principals)?;
                (page, offset, limit, Some(id), Some(pending))
            } else {
                let page: SearchPage = serde_json::from_str(&raw)?;
                if page.generation != snapshot.generation {
                    let sql = format!("SELECT d.id FROM loci_documents d WHERE d.idx=?1{ACCESS}");
                    let mut stmt = snapshot.db.prepare(&sql)?;
                    let visible: HashSet<String> = stmt
                        .query_map(params![index, scope], |r| r.get(0))?
                        .collect::<rusqlite::Result<_>>()?;
                    ensure!(
                        page.hits
                            .iter()
                            .chain(page.inner_hits.values().flatten())
                            .all(|d| visible.contains(&d.id)),
                        "stale cursor: document visibility changed"
                    );
                }
                (page, offset, limit, Some(id), None)
            }
        } else if let Some(page) = snapshot.listing(request, &principals, &snapshot.settings()?)? {
            let pending = serde_json::to_string(&SearchRequest {
                offset: 0,
                limit: 0,
                ..request.clone()
            })?;
            (page, request.offset, request.limit, None, Some(pending))
        } else {
            let full_request = SearchRequest {
                offset: 0,
                limit: usize::MAX,
                ..request.clone()
            };
            let page = snapshot.search(&full_request, &principals)?;
            (page, request.offset, request.limit, None, None)
        };
        // A grouped result pages through its groups.
        let count = page.total_groups.unwrap_or(page.total);
        let end = offset.saturating_add(limit).min(count);
        if limit > 0 && end < count {
            let tx = db.unchecked_transaction()?;
            tx.execute(
                "DELETE FROM loci_cursor_results WHERE expires<=unixepoch()",
                [],
            )?;
            let id = if let Some(id) = result_id {
                id
            } else if let Some(pending) = &pending {
                tx.query_row("INSERT INTO loci_cursor_results(result_id,idx,principals,expires,page,page_size,request,generation)
                    VALUES(lower(hex(randomblob(24))),?1,?2,unixepoch()+?3,'',?4,?5,?6) RETURNING result_id",
                    params![index,scope,LIFETIME_SECONDS,limit,pending,snapshot.generation],|r| r.get(0))?
            } else {
                tx.query_row("INSERT INTO loci_cursor_results(result_id,idx,principals,expires,page,page_size)
                    VALUES(lower(hex(randomblob(24))),?1,?2,unixepoch()+?3,?4,?5) RETURNING result_id",
                    params![index,scope,LIFETIME_SECONDS,serde_json::to_string(&page)?,limit],|r| r.get(0))?
            };
            let token: String = tx.query_row(
                "INSERT INTO loci_cursors(token,result_id,next_offset) VALUES(lower(hex(randomblob(24))),?1,?2)
                 ON CONFLICT(result_id,next_offset) DO UPDATE SET next_offset=excluded.next_offset RETURNING token",
                params![id,end], |r| r.get(0),
            )?;
            tx.commit()?;
            page.next_cursor = Some(token);
        }
        if pending.is_none() {
            page.hits = page.hits.into_iter().skip(offset).take(limit).collect();
        }
        let visible: HashSet<_> = page.hits.iter().map(|d| d.id.as_str()).collect();
        page.highlights
            .retain(|id, _| visible.contains(id.as_str()));
        page.inner_hits
            .retain(|id, _| visible.contains(id.as_str()));
        Ok(page)
    }
}
