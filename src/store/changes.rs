//! Which documents each generation changed, so a reader holding an index built at an older
//! generation can bring it up to date from the changed documents alone.
use super::{Snapshot, generation};
use anyhow::Result;
use rusqlite::{Connection, params};
use std::collections::BTreeSet;

/// Generations of change history kept per index. A reader whose index is older than this
/// rebuilds it in full.
pub(super) const KEEP_GENERATIONS: u64 = 100_000;

pub(super) fn initialize(db: &Connection) -> Result<()> {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS loci_changes (
            idx TEXT NOT NULL, generation INTEGER NOT NULL, id TEXT NOT NULL,
            PRIMARY KEY(idx, generation, id)
        ) WITHOUT ROWID;",
    )?;
    Ok(())
}

/// Record that `generation` of `index` upserted or deleted each of `ids`.
pub(super) fn record<'a>(
    db: &Connection,
    index: &str,
    generation: u64,
    ids: impl IntoIterator<Item = &'a str>,
) -> Result<()> {
    let mut insert = db
        .prepare_cached("INSERT OR IGNORE INTO loci_changes(idx,generation,id) VALUES(?1,?2,?3)")?;
    for id in ids {
        insert.execute(params![index, generation, id])?;
    }
    Ok(())
}

/// Forget change history older than [`KEEP_GENERATIONS`] behind each index's generation.
pub(super) fn prune(db: &Connection, index: &str) -> Result<()> {
    let current = generation(db, index)?;
    if let Some(oldest) = current.checked_sub(KEEP_GENERATIONS) {
        db.execute(
            "DELETE FROM loci_changes WHERE idx=?1 AND generation<=?2",
            params![index, oldest],
        )?;
    }
    Ok(())
}

impl Snapshot {
    /// IDs of the documents written after generation `base` up to this snapshot, or `None`
    /// when some generation in between left no record (a model upgrade, a settings change,
    /// or pruned history), so only a full rebuild is safe.
    pub fn changes_since(&self, base: u64) -> Result<Option<BTreeSet<String>>> {
        if base >= self.generation {
            return Ok(Some(BTreeSet::new()));
        }
        let mut statement = self.db.prepare(
            "SELECT generation, id FROM loci_changes WHERE idx=?1 AND generation>?2 AND generation<=?3",
        )?;
        let mut rows = statement.query(params![self.index, base, self.generation])?;
        let mut generations = BTreeSet::new();
        let mut ids = BTreeSet::new();
        while let Some(row) = rows.next()? {
            generations.insert(row.get::<_, u64>(0)?);
            ids.insert(row.get::<_, String>(1)?);
        }
        Ok((generations.len() as u64 == self.generation - base).then_some(ids))
    }
}
