//! The old copies of recently changed documents, so a cursor's later pages come from the
//! generation its first page did.
//!
//! While a cursor on an index is live, each write saves, under the generation it makes, the
//! documents it changes as they were, with a marker that the generation is covered. To
//! resume a cursor from an older generation, the old copies are put back in a transaction
//! that is never committed, and the page is computed there as any other.
use super::{Batch, Catalog, Document, Snapshot, connect, generation};
use anyhow::{Result, ensure};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use std::collections::BTreeMap;

/// Most changed documents a cursor survives. Putting them back holds the write lock.
pub(super) const MOST: usize = 1000;

/// The ID of the row that marks a generation as covered; no document's ID is empty.
const MARKER: &str = "";

pub(super) fn initialize(db: &Connection) -> Result<()> {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS loci_undo (
            idx TEXT NOT NULL, generation INTEGER NOT NULL, id TEXT NOT NULL,
            document INTEGER, body TEXT, PRIMARY KEY(idx, generation, id)
        );",
    )?;
    Ok(())
}

/// Each changed document's row ID and body before the write, or `None` when it was absent.
#[derive(Default)]
pub(super) struct Old(BTreeMap<String, Option<(i64, String)>>);

impl Old {
    /// Start saving a write's old documents, if a live cursor may need them. Forgets those
    /// that no live cursor needs any more.
    pub(super) fn start(db: &Connection, index: &str) -> Result<Option<Self>> {
        Ok(forget(db, index)?.then(Self::default))
    }

    /// Keep `document` as it was before this write; the first call for an ID wins.
    pub(super) fn keep(&mut self, id: &str, document: Option<(i64, String)>) {
        if !self.0.contains_key(id) {
            self.0.insert(id.to_owned(), document);
        }
    }

    /// Save the old documents under the generation the write made. A write past [`MOST`]
    /// saves nothing, which leaves its generation uncovered and older cursors stale.
    pub(super) fn save(self, db: &Connection, index: &str, generation: u64) -> Result<()> {
        if self.0.len() > MOST {
            return Ok(());
        }
        let mut insert = db.prepare_cached(
            "INSERT INTO loci_undo(idx, generation, id, document, body) VALUES(?1,?2,?3,?4,?5)",
        )?;
        insert.execute(params![
            index,
            generation,
            MARKER,
            None::<i64>,
            None::<&str>
        ])?;
        for (id, document) in self.0 {
            let (rowid, body) = document.unzip();
            insert.execute(params![index, generation, id, rowid, body])?;
        }
        Ok(())
    }
}

/// Delete the old documents that no live cursor on `index` needs; true when one is live.
pub(super) fn forget(db: &Connection, index: &str) -> Result<bool> {
    let oldest: Option<u64> = db
        .prepare_cached(
            "SELECT generation FROM loci_cursor_results
             WHERE idx=?1 AND generation IS NOT NULL AND expires>unixepoch()
             ORDER BY generation LIMIT 1",
        )?
        .query_row([index], |r| r.get(0))
        .optional()?;
    db.prepare_cached("DELETE FROM loci_undo WHERE idx=?1 AND (?2 IS NULL OR generation<=?2)")?
        .execute(params![index, oldest])?;
    Ok(oldest.is_some())
}

/// Whether every write to `index` after generation `since` saved its old documents.
pub(super) fn covered(db: &Connection, index: &str, since: u64) -> Result<bool> {
    let now = generation(db, index)?;
    let marked: u64 = db.query_row(
        "SELECT count(*) FROM loci_undo WHERE idx=?1 AND generation>?2 AND id=?3",
        params![index, since, MARKER],
        |r| r.get(0),
    )?;
    Ok(now.checked_sub(since) == Some(marked))
}

/// An index as it was at an older generation, inside a transaction that rolls back when the
/// snapshot is dropped. Until then no write can start.
pub(super) struct Rewound {
    pub(super) snapshot: Snapshot,
    /// Documents these principals could read then and cannot now.
    pub(super) hidden: Vec<Document>,
    /// Declared last, so it ends after the transaction does.
    _turn: super::turn::Turn,
}

impl Catalog {
    pub(super) fn rewind(&self, index: &str, to: u64, principals: &[String]) -> Result<Rewound> {
        let turn = self.turn()?;
        let db = connect(&self.path)?;
        db.execute_batch("BEGIN IMMEDIATE")?;
        ensure!(
            covered(&db, index, to)?,
            "stale cursor: too many documents changed since its first page"
        );
        // A document's state at generation `to` is what the first later write replaced.
        let mut old = BTreeMap::<String, Option<(i64, String)>>::new();
        {
            let mut statement = db.prepare(
                "SELECT id, document, body FROM loci_undo
                 WHERE idx=?1 AND generation>?2 AND id<>?3 ORDER BY generation",
            )?;
            let mut rows = statement.query(params![index, to, MARKER])?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let document = row.get::<_, Option<i64>>(1)?.zip(row.get(2)?);
                old.entry(id).or_insert(document);
                ensure!(
                    old.len() <= MOST,
                    "stale cursor: too many documents changed since its first page"
                );
            }
        }
        let now = Snapshot {
            db,
            index: index.to_owned(),
            generation: to,
        };
        let mut hidden = Vec::new();
        for id in old.keys() {
            if now.document(id, principals)?.is_none() {
                hidden.push(id.clone());
            }
        }
        let settings: Value = now.settings()?;
        let mut batch = Batch::new(&now.db, index, &settings, None)?;
        // Every changed document goes before any returns, so row IDs and revisions are free.
        for id in old.keys() {
            batch.delete(id)?;
        }
        for (rowid, body) in old.values().flatten() {
            batch.upsert(&serde_json::from_str(body)?, Some(*rowid))?;
        }
        batch.finish()?;
        now.db.execute(
            "UPDATE loci_indexes SET generation=?2 WHERE name=?1",
            params![index, to],
        )?;
        let hidden = hidden
            .iter()
            .filter_map(|id| now.document(id, principals).transpose())
            .collect::<Result<_>>()?;
        Ok(Rewound {
            snapshot: now,
            hidden,
            _turn: turn,
        })
    }
}
