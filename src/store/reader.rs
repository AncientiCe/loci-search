//! Connections that reads share.
//!
//! Opening a catalog parses its schema and starts with an empty page cache, which costs more
//! than many a search. A connection that has finished one read waits here for the next.
use super::connect;
use anyhow::Result;
use rusqlite::Connection;
use std::ops::Deref;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

/// Most connections kept open between reads.
const MOST: usize = 32;

#[derive(Debug, Default)]
pub(super) struct Idle(Mutex<Vec<Connection>>);

impl Idle {
    /// A connection to the catalog at `path`, outside any transaction.
    pub(super) fn reader(self: &Arc<Self>, path: &Path) -> Result<Reader> {
        let idle = self.0.lock().unwrap_or_else(PoisonError::into_inner).pop();
        let db = match idle {
            Some(db) => db,
            None => connect(path)?,
        };
        Ok(Reader {
            db: Some(db),
            idle: self.clone(),
        })
    }
}

/// A connection that goes back to wait for the next read when it is dropped.
pub(super) struct Reader {
    /// Present until the drop.
    db: Option<Connection>,
    idle: Arc<Idle>,
}

impl Deref for Reader {
    type Target = Connection;

    fn deref(&self) -> &Connection {
        self.db.as_ref().expect("taken only by the drop")
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        let Some(db) = self.db.take() else { return };
        // The transaction that pinned a snapshot, or put old documents back, ends here.
        if !db.is_autocommit() && db.execute_batch("ROLLBACK").is_err() {
            return;
        }
        let mut idle = self.idle.0.lock().unwrap_or_else(PoisonError::into_inner);
        if idle.len() < MOST {
            idle.push(db);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::store::{Catalog, SearchRequest, shorten_log};

    #[test]
    fn a_reused_connection_reads_the_latest_generation() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        catalog.create_index("shop")?;
        for id in 0..3 {
            let document = serde_json::from_value(serde_json::json!({
                "op": "upsert",
                "document": {"id": id.to_string(), "revision": "1", "text": "lamp"}
            }))?;
            catalog.bulk("shop", &[document])?;
            let old = catalog.snapshot("shop")?;
            let page = catalog.search("shop", &SearchRequest::default(), &[])?;
            assert_eq!(page.total, id + 1);
            assert_eq!(old.search(&SearchRequest::default(), &[])?.total, id + 1);
        }
        let idle = catalog.idle.0.lock().unwrap();
        assert_eq!(idle.len(), 2, "one for the snapshot and one for the search");
        assert!(idle.iter().all(|db| db.is_autocommit()));
        Ok(())
    }

    #[test]
    fn a_long_log_is_emptied_although_connections_stay_open() -> anyhow::Result<()> {
        const LIMIT: u64 = 1 << 20;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("catalog.sqlite");
        let catalog = Catalog::open(&path)?;
        catalog.create_index("shop")?;
        let log = || std::fs::metadata(dir.path().join("catalog.sqlite-wal")).map(|log| log.len());
        let reading = catalog.snapshot("shop")?;
        let db = crate::store::connect(&path)?;
        db.execute_batch(&format!(
            "CREATE TABLE filler(x); INSERT INTO filler VALUES(zeroblob({LIMIT}));"
        ))?;
        // A read begun before the write still needs what the log would replace.
        shorten_log(&db, &path, LIMIT)?;
        assert!(log()? > LIMIT);
        drop(reading);
        shorten_log(&db, &path, LIMIT)?;
        assert_eq!(log()?, 0);
        Ok(())
    }
}
