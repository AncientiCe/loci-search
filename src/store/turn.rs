//! Turns at a catalog's write lock, first come, first served.
//!
//! SQLite lets waiting connections poll for the lock, so one that commits again and again
//! can keep the others out until they give up. Within a process, everything that writes to
//! a catalog waits here first: a search saving its cursor waits for the write in progress,
//! not for a pause in the writes. Other processes still meet at SQLite's lock.
use anyhow::Result;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

/// Who holds the turn, at the front, and who waits for it, in order of arrival.
#[derive(Debug, Default)]
struct Line {
    tickets: VecDeque<u64>,
    issued: u64,
}

#[derive(Debug, Default)]
pub(super) struct Turns {
    line: Mutex<Line>,
    moved: Condvar,
}

/// A turn, which ends when it is dropped.
pub(super) struct Turn(Arc<Turns>);

impl Turns {
    /// The turns of the catalog at `path`, shared by everything in this process that has it
    /// open.
    pub(super) fn of(path: &Path) -> Result<Arc<Self>> {
        static OPEN: Mutex<Option<HashMap<PathBuf, Weak<Turns>>>> = Mutex::new(None);
        let path = path.canonicalize()?;
        let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
        let open = open.get_or_insert_default();
        open.retain(|_, turns| turns.strong_count() > 0);
        if let Some(turns) = open.get(&path).and_then(Weak::upgrade) {
            return Ok(turns);
        }
        let turns = Arc::new(Self::default());
        open.insert(path, Arc::downgrade(&turns));
        Ok(turns)
    }

    fn line(&self) -> MutexGuard<'_, Line> {
        self.line.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait for a turn, at most `patience`.
    pub(super) fn take(self: &Arc<Self>, patience: Duration) -> Result<Turn> {
        let deadline = Instant::now() + patience;
        let mut line = self.line();
        let ticket = line.issued;
        line.issued += 1;
        line.tickets.push_back(ticket);
        while line.tickets.front() != Some(&ticket) {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                line.tickets.retain(|waiting| *waiting != ticket);
                // An I/O error, as SQLite's own timeout is a storage error to callers.
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("database is locked: other writes took over {patience:?}"),
                )
                .into());
            }
            line = self
                .moved
                .wait_timeout(line, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        Ok(Turn(self.clone()))
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        self.0.line().tickets.pop_front();
        self.0.moved.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_come_in_order_and_an_impatient_waiter_leaves_the_line() {
        let folder = tempfile::tempdir().unwrap();
        let turns = Turns::of(folder.path()).unwrap();
        assert!(Arc::ptr_eq(&turns, &Turns::of(folder.path()).unwrap()));
        let first = turns.take(Duration::from_secs(5)).unwrap();
        let error = turns.take(Duration::from_millis(10)).err().unwrap();
        assert!(error.downcast_ref::<std::io::Error>().is_some());
        let order = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for n in 0..5 {
                let (turns, order) = (&turns, &order);
                scope.spawn(move || {
                    let _turn = turns.take(Duration::from_secs(5)).unwrap();
                    order.lock().unwrap().push(n);
                });
                while turns.line().tickets.len() < n + 2 {
                    std::thread::yield_now();
                }
            }
            drop(first);
        });
        assert_eq!(*order.lock().unwrap(), [0, 1, 2, 3, 4]);
        assert!(turns.line().tickets.is_empty());
    }
}
