//! Scored postings: for every word of an index, the documents holding it, each with the
//! word's weighted frequency in it, as [`super::query::word_weights`] computes it with the
//! index's boosts. Text search scores every match from them without reading a document.
//!
//! A word's documents are stored in row ID order, in blocks keyed by their last row ID. A
//! block holds each row ID as a varint delta from the previous one, doubled, plus one when
//! the weight follows as its eight bytes; otherwise the weight is a whole number and follows
//! as a varint, as most are. Writes collect their changes per word and rewrite only the
//! blocks they touch, so a bulk load mostly appends to each word's last block.
use super::Document;
use super::fields::after_prefix;
use super::query::{Edits, word_weights};
use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

/// Most documents per block.
const BLOCK: usize = 128;

/// A block starts no new document past this many bytes, so it stays under about 900 bytes:
/// SQLite keeps a row of up to about 1,000 bytes inside the table's page, and a longer one
/// spills onto an overflow page of its own.
const FULL: usize = 880;

/// Create the postings table, and when a catalog written before it opens, build the postings
/// of every document it holds.
pub(super) fn initialize(db: &Connection) -> Result<()> {
    db.execute_batch("BEGIN IMMEDIATE")?;
    let result = (|| {
        let exists: bool = db.query_row(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='loci_postings'",
            [],
            |r| r.get(0),
        )?;
        if !exists {
            db.execute_batch(
                "CREATE TABLE loci_postings (
                     idx TEXT NOT NULL, term TEXT NOT NULL, last INTEGER NOT NULL, block BLOB NOT NULL,
                     PRIMARY KEY(idx, term, last)
                 ) WITHOUT ROWID;",
            )?;
        }
        // A catalog written before titles were stored has no such row, and gets its titles.
        let marked = db.execute(
            "INSERT OR IGNORE INTO loci_postings(idx, term, last, block) VALUES(?1, '', 0, x'')",
            [TITLES],
        )?;
        if marked == 0 {
            return Ok(());
        }
        let mut indexes = db.prepare("SELECT name, settings FROM loci_indexes")?;
        let indexes: Vec<(String, String)> = indexes
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (index, settings) in indexes {
            let settings: Value = serde_json::from_str(&settings)?;
            // The unary plus has SQLite walk the documents by row ID, a chunk at a time.
            let mut chunk = db.prepare(
                "SELECT rowid, body FROM loci_documents WHERE +idx=?1 AND rowid>?2
                 ORDER BY rowid LIMIT 1000",
            )?;
            let mut last = i64::MIN;
            loop {
                let mut changes = Changes::new(&settings)?;
                let mut rows = chunk.query(params![index, last])?;
                let mut read = 0;
                while let Some(row) = rows.next()? {
                    last = row.get(0)?;
                    let document: Document = serde_json::from_str(row.get_ref(1)?.as_str()?)?;
                    changes.record(last, None, Some(&document))?;
                    read += 1;
                }
                drop(rows);
                if read == 0 {
                    break;
                }
                if exists {
                    changes.words[0].clear();
                }
                changes.apply(db, &index)?;
            }
        }
        Ok(())
    })();
    match result {
        Ok(()) => db.execute_batch("COMMIT")?,
        Err(error) => {
            db.execute_batch("ROLLBACK")?;
            return Err(error);
        }
    }
    Ok(())
}

/// The index's own boosts, which the stored weights include.
pub(super) fn boosts(settings: &Value) -> Result<BTreeMap<String, f64>> {
    Ok(settings
        .get("boosts")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default())
}

/// The words of titles are stored a second time under this name, which no index can have.
fn titles(index: &str) -> String {
    format!("{index}\u{1}title")
}

/// The `idx` of the row that says titles are stored.
const TITLES: &str = "";

fn parsed(body: &str, boosts: &BTreeMap<String, f64>) -> Result<[BTreeMap<String, f64>; 2]> {
    let document: Document = serde_json::from_str(body)?;
    Ok(word_weights(&document, boosts))
}

type Words = HashMap<String, Vec<(i64, Option<f64>)>>;

/// Per word, the documents whose weight changes, in the order recorded: `Some` holds the
/// new weight, `None` removes the document.
pub(super) struct Changes {
    boosts: BTreeMap<String, f64>,
    /// Of the whole document, and of its title alone.
    words: [Words; 2],
}

impl Changes {
    pub(super) fn new(settings: &Value) -> Result<Self> {
        Ok(Self {
            boosts: boosts(settings)?,
            words: Default::default(),
        })
    }

    /// Record that document `rowid` went from its `old` stored body to `new`; `None`
    /// stands for an absent document. A later write of the same document wins.
    pub(super) fn record(
        &mut self,
        rowid: i64,
        old: Option<&str>,
        new: Option<&Document>,
    ) -> Result<()> {
        let old = match old {
            Some(body) => parsed(body, &self.boosts)?,
            None => Default::default(),
        };
        let new = match new {
            Some(document) => word_weights(document, &self.boosts),
            None => Default::default(),
        };
        for ((words, old), new) in self.words.iter_mut().zip(old).zip(new) {
            for term in old.keys().filter(|term| !new.contains_key(*term)) {
                words.entry(term.clone()).or_default().push((rowid, None));
            }
            for (term, weight) in new {
                if old.get(&term) != Some(&weight) {
                    words.entry(term).or_default().push((rowid, Some(weight)));
                }
            }
        }
        Ok(())
    }

    /// Write the recorded changes, word by word in word order.
    pub(super) fn apply(self, db: &Connection, index: &str) -> Result<()> {
        for (words, index) in self
            .words
            .into_iter()
            .zip([index.to_owned(), titles(index)])
        {
            let mut words: Vec<_> = words.into_iter().collect();
            words.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            for (term, changes) in words {
                // Later changes of a document replace earlier ones.
                let changes: BTreeMap<i64, Option<f64>> = changes.into_iter().collect();
                apply_word(db, &index, &term, changes)?;
            }
        }
        Ok(())
    }
}

/// Rewrite the blocks of `term` that `changes` touch. A row ID belongs to the first block
/// whose last row ID is at least it, or past every block to the last one.
fn apply_word(
    db: &Connection,
    index: &str,
    term: &str,
    changes: BTreeMap<i64, Option<f64>>,
) -> Result<()> {
    let read = |row: &rusqlite::Row| Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?));
    let mut final_block = db.prepare_cached(
        "SELECT last, block FROM loci_postings WHERE idx=?1 AND term=?2 ORDER BY last DESC LIMIT 1",
    )?;
    let mut insert = db.prepare_cached(
        "INSERT INTO loci_postings(idx, term, last, block) VALUES(?1, ?2, ?3, ?4)",
    )?;
    let mut replace = db.prepare_cached(
        "UPDATE loci_postings SET last=?4, block=?5 WHERE idx=?1 AND term=?2 AND last=?3",
    )?;
    let mut delete =
        db.prepare_cached("DELETE FROM loci_postings WHERE idx=?1 AND term=?2 AND last=?3")?;
    // Write `entries` in place of the block `old`, if any, splitting them into blocks.
    let mut store = |old: Option<i64>, entries: Vec<(i64, f64)>| -> Result<()> {
        let mut blocks = encode(&entries).into_iter();
        match (old, blocks.next()) {
            (Some(old), Some((last, bytes))) => {
                replace.execute(params![index, term, old, last, bytes])?;
            }
            (Some(old), None) => {
                delete.execute(params![index, term, old])?;
            }
            (None, Some((last, bytes))) => {
                insert.execute(params![index, term, last, bytes])?;
            }
            (None, None) => {}
        }
        for (last, bytes) in blocks {
            insert.execute(params![index, term, last, bytes])?;
        }
        Ok(())
    };
    let tail = final_block
        .query_row(params![index, term], read)
        .optional()?;
    let first = *changes.keys().next().context("a change")?;
    // Most writes add documents past the word's last block: they only touch that block.
    if tail.as_ref().is_none_or(|(last, _)| first > *last) {
        let added: Vec<(i64, f64)> = changes
            .into_iter()
            .filter_map(|(rowid, change)| Some((rowid, change?)))
            .collect();
        return match tail {
            Some((last, bytes)) => {
                let mut entries = decode(&bytes)?;
                if entries.len() < BLOCK {
                    entries.extend(added);
                    store(Some(last), entries)
                } else {
                    store(None, added)
                }
            }
            None => store(None, added),
        };
    }
    let mut after = db.prepare_cached(
        "SELECT last, block FROM loci_postings WHERE idx=?1 AND term=?2 AND last>=?3
         ORDER BY last LIMIT 1",
    )?;
    let mut pending = changes.into_iter().peekable();
    while let Some(&(first, _)) = pending.peek() {
        let (block, upper) = match after
            .query_row(params![index, term, first], read)
            .optional()?
        {
            Some((last, bytes)) => (Some((last, bytes)), Some(last)),
            None => (
                final_block
                    .query_row(params![index, term], read)
                    .optional()?,
                None,
            ),
        };
        let mut entries: BTreeMap<i64, f64> = match &block {
            Some((_, bytes)) => decode(bytes)?.into_iter().collect(),
            None => BTreeMap::new(),
        };
        while let Some(&(rowid, _)) = pending.peek() {
            if upper.is_some_and(|upper| rowid > upper) {
                break;
            }
            let (rowid, change) = pending.next().context("a pending change")?;
            match change {
                Some(weight) => entries.insert(rowid, weight),
                None => entries.remove(&rowid),
            };
        }
        store(block.map(|(last, _)| last), entries.into_iter().collect())?;
    }
    Ok(())
}

pub(super) fn varint(bytes: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            bytes.push(byte);
            return;
        }
        bytes.push(byte | 0x80);
    }
}

/// Blocks of `entries`, each with its last row ID.
fn encode(entries: &[(i64, f64)]) -> Vec<(i64, Vec<u8>)> {
    let mut blocks = Vec::new();
    let mut bytes = Vec::new();
    let mut count = 0;
    let mut previous = 0;
    for &(rowid, weight) in entries {
        if count == BLOCK || bytes.len() >= FULL {
            blocks.push((previous, std::mem::take(&mut bytes)));
            count = 0;
            previous = 0;
        }
        let delta = ((rowid - previous) as u64) << 1;
        previous = rowid;
        count += 1;
        if weight >= 0.0 && weight < (1u64 << 52) as f64 && weight == (weight as u64) as f64 {
            varint(&mut bytes, delta);
            varint(&mut bytes, weight as u64);
        } else {
            varint(&mut bytes, delta | 1);
            bytes.extend_from_slice(&weight.to_le_bytes());
        }
    }
    if count > 0 {
        blocks.push((previous, bytes));
    }
    blocks
}

pub(super) fn read_varint(bytes: &[u8], at: &mut usize) -> Result<u64> {
    let mut value = 0u64;
    let mut shift = 0;
    loop {
        let byte = *bytes.get(*at).context("truncated block")?;
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
}

pub(super) fn decode(bytes: &[u8]) -> Result<Vec<(i64, f64)>> {
    let mut entries = Vec::with_capacity(bytes.len() / 2);
    decode_into(bytes, &mut entries)?;
    Ok(entries)
}

fn decode_into(bytes: &[u8], entries: &mut Vec<(i64, f64)>) -> Result<()> {
    let mut previous = 0i64;
    let mut at = 0;
    while at < bytes.len() {
        let delta = read_varint(bytes, &mut at)?;
        previous += (delta >> 1) as i64;
        let weight = if delta & 1 == 0 {
            read_varint(bytes, &mut at)? as f64
        } else {
            let raw = bytes.get(at..at + 8).context("truncated postings block")?;
            at += 8;
            f64::from_le_bytes(raw.try_into()?)
        };
        entries.push((previous, weight));
    }
    Ok(())
}

/// The documents holding `term` in `index` with their weights, in row ID order.
pub(super) fn read(db: &Connection, index: &str, term: &str) -> Result<Vec<(i64, f64)>> {
    let mut statement =
        db.prepare_cached("SELECT block FROM loci_postings WHERE idx=?1 AND term=?2")?;
    let mut rows = statement.query(params![index, term])?;
    let mut entries = Vec::new();
    while let Some(row) = rows.next()? {
        decode_into(row.get_ref(0)?.as_blob()?, &mut entries)?;
    }
    Ok(entries)
}

/// Visit every word that starts with `prefix`, in order, with its documents: the words of
/// `index`, or with `title` of its titles.
pub(super) fn starting(
    db: &Connection,
    index: &str,
    title: bool,
    prefix: &str,
    mut visit: impl FnMut(Vec<(i64, f64)>),
) -> Result<()> {
    let index = if title {
        titles(index)
    } else {
        index.to_owned()
    };
    let mut statement = db.prepare_cached(
        "SELECT term, block FROM loci_postings
         WHERE idx=?1 AND term>=?2 AND (?3 IS NULL OR term<?3) ORDER BY term, last",
    )?;
    let mut rows = statement.query(params![index, prefix, after_prefix(prefix)])?;
    let mut term = String::new();
    let mut entries = Vec::new();
    while let Some(row) = rows.next()? {
        let next = row.get_ref(0)?.as_str()?;
        if next != term {
            if !entries.is_empty() {
                visit(std::mem::take(&mut entries));
            }
            next.clone_into(&mut term);
        }
        decode_into(row.get_ref(1)?.as_blob()?, &mut entries)?;
    }
    if !entries.is_empty() {
        visit(entries);
    }
    Ok(())
}

/// The words of `index` up to `budget` edits from `query`, which is not among them, with
/// their edits. Reads a word at a time and jumps over all that start in a way no close word
/// does.
pub(super) fn near(
    db: &Connection,
    index: &str,
    query: &[char],
    budget: usize,
) -> Result<Vec<(usize, String)>> {
    let mut statement = db.prepare_cached(
        "SELECT term FROM loci_postings WHERE idx=?1 AND term>=?2 ORDER BY term LIMIT 1",
    )?;
    let mut letters = query.to_vec();
    letters.sort_unstable();
    let mut edits = Edits::new(query, budget);
    let mut found = Vec::new();
    let mut from = String::new();
    while let Some(term) = statement
        .query_row(params![index, from], |r| r.get::<_, String>(0))
        .optional()?
    {
        let shared = term
            .chars()
            .zip(edits.word())
            .take_while(|(a, b)| a == *b)
            .count();
        edits.keep(shared);
        let dead = term.chars().skip(shared).find(|c| !edits.push(*c));
        from = if let Some(letter) = dead {
            // Letters that are not in the query do no better here than this one did.
            let before: String = edits.word()[..edits.word().len() - 1].iter().collect();
            match letters.iter().find(|next| **next > letter) {
                Some(next) => format!("{before}{next}"),
                None => match after_prefix(&before) {
                    Some(next) => next,
                    None => break,
                },
            }
        } else {
            if let Some(distance) = edits.distance().filter(|distance| *distance > 0) {
                found.push((distance, term.clone()));
            }
            term + "\0"
        };
        // The letters of a dead start must be read again with the next word.
        let kept = edits.word().len() - usize::from(dead.is_some());
        edits.keep(kept);
    }
    Ok(found)
}

/// Check that the stored postings of `index` are what its documents give.
#[cfg(test)]
pub(super) fn verify(db: &Connection, index: &str) -> Result<()> {
    let settings: Value = serde_json::from_str(&db.query_row(
        "SELECT settings FROM loci_indexes WHERE name=?1",
        [index],
        |r| r.get::<_, String>(0),
    )?)?;
    let mut expected = [const { BTreeMap::<String, Vec<(i64, f64)>>::new() }; 2];
    let mut rows =
        db.prepare("SELECT rowid, body FROM loci_documents WHERE idx=?1 ORDER BY rowid")?;
    let mut rows = rows.query([index])?;
    while let Some(row) = rows.next()? {
        let rowid: i64 = row.get(0)?;
        let words = parsed(&row.get::<_, String>(1)?, &boosts(&settings)?)?;
        for (expected, words) in expected.iter_mut().zip(words) {
            for (term, weight) in words {
                expected.entry(term).or_default().push((rowid, weight));
            }
        }
    }
    for (index, expected) in [index.to_owned(), titles(index)].into_iter().zip(expected) {
        let mut stored = BTreeMap::<String, Vec<(i64, f64)>>::new();
        let mut rows =
            db.prepare("SELECT term, block FROM loci_postings WHERE idx=?1 ORDER BY term, last")?;
        let mut rows = rows.query([&index])?;
        while let Some(row) = rows.next()? {
            let entries = decode(row.get_ref(1)?.as_blob()?)?;
            anyhow::ensure!(
                !entries.is_empty()
                    && entries.len() <= BLOCK
                    && row.get_ref(1)?.as_blob()?.len() < 900,
                "a block of {}",
                entries.len()
            );
            stored.entry(row.get(0)?).or_default().extend(entries);
        }
        anyhow::ensure!(
            stored == expected,
            "stored postings differ from the documents'"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every close word is found, and the walk reads few of the others.
    #[test]
    fn near_finds_every_word_within_the_edits() -> Result<()> {
        let db = Connection::open_in_memory()?;
        db.execute_batch(
            "CREATE TABLE loci_postings (idx TEXT, term TEXT, last INTEGER, block BLOB,
                 PRIMARY KEY(idx, term, last)) WITHOUT ROWID;",
        )?;
        let mut random = 0x2545_F491_4F6C_DD1Du64;
        let mut word = |longest: u64| -> String {
            let mut next = |n: u64| {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                (random >> 20) % n
            };
            let letters = ['a', 'b', 'c', 'é', '9', '\u{10FFFF}'];
            (0..=next(longest))
                .map(|_| letters[next(6) as usize])
                .collect()
        };
        let words: std::collections::BTreeSet<String> = (0..3_000).map(|_| word(9)).collect();
        for word in &words {
            db.execute("INSERT INTO loci_postings VALUES('i', ?1, 1, x'')", [word])?;
            db.execute(
                "INSERT INTO loci_postings VALUES('j', ?1||'z', 1, x'')",
                [word],
            )?;
        }
        let mut close = 0;
        for budget in [1, 2] {
            for _ in 0..200 {
                let query: Vec<char> = word(9).chars().collect();
                let expected: Vec<(usize, String)> = words
                    .iter()
                    .filter_map(|word| {
                        let distance = distance(&query, &word.chars().collect::<Vec<_>>());
                        (1..=budget)
                            .contains(&distance)
                            .then(|| (distance, word.clone()))
                    })
                    .collect();
                close += expected.len();
                assert_eq!(near(&db, "i", &query, budget)?, expected, "{query:?}");
            }
        }
        assert!(close > 1_000);
        Ok(())
    }

    /// The textbook table of edits, with swaps of neighbours.
    fn distance(a: &[char], b: &[char]) -> usize {
        let mut table = vec![vec![0; b.len() + 1]; a.len() + 1];
        for i in 0..=a.len() {
            for j in 0..=b.len() {
                table[i][j] = if i == 0 || j == 0 {
                    i + j
                } else {
                    let mut least = (table[i - 1][j] + 1)
                        .min(table[i][j - 1] + 1)
                        .min(table[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]));
                    if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                        least = least.min(table[i - 2][j - 2] + 1);
                    }
                    least
                };
            }
        }
        table[a.len()][b.len()]
    }

    #[test]
    fn blocks_round_trip_and_changes_land_in_order() -> Result<()> {
        let entries = vec![
            (1, 2.0),
            (2, 0.5),
            (300, 4.25),
            (1 << 40, 1.0),
            (1 << 41, 0.0),
        ];
        let blocks = encode(&entries);
        assert_eq!(blocks.len(), 1);
        assert_eq!(decode(&blocks[0].1)?, entries);
        // Long runs split by count, and raw weights by size.
        let many: Vec<(i64, f64)> = (1..=1000)
            .map(|n| (n * 3, (n % 5) as f64 + 0.1 * (n % 2) as f64))
            .collect();
        let blocks = encode(&many);
        assert!(blocks.iter().all(|(_, bytes)| bytes.len() < 900));
        let mut back = Vec::new();
        for (last, bytes) in &blocks {
            let block = decode(bytes)?;
            assert!(block.len() <= BLOCK && block.last().map(|e| e.0) == Some(*last));
            back.extend(block);
        }
        assert_eq!(back, many);
        let db = Connection::open_in_memory()?;
        db.execute_batch(
            "CREATE TABLE loci_indexes(name TEXT, settings TEXT);
             CREATE TABLE loci_documents(idx TEXT, id TEXT, body TEXT, rowid INTEGER PRIMARY KEY);",
        )?;
        initialize(&db)?;
        let mut expected = BTreeMap::new();
        let mut random = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..40 {
            let mut changes = BTreeMap::new();
            for _ in 0..50 {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                let rowid = (random % 2000) as i64 + 1;
                let change = (!random.is_multiple_of(3)).then_some((random % 7) as f64);
                changes.insert(rowid, change);
                match change {
                    Some(weight) => expected.insert(rowid, weight),
                    None => expected.remove(&rowid),
                };
            }
            apply_word(&db, "i", "w", changes)?;
            assert_eq!(
                read(&db, "i", "w")?,
                expected.iter().map(|(r, w)| (*r, *w)).collect::<Vec<_>>()
            );
        }
        let blocks: Vec<usize> = db
            .prepare("SELECT block FROM loci_postings WHERE idx='i'")?
            .query_map([], |r| r.get::<_, Vec<u8>>(0))?
            .map(|bytes| Ok(decode(&bytes?)?.len()))
            .collect::<Result<_>>()?;
        assert!(blocks.iter().all(|n| (1..=BLOCK).contains(n)));
        Ok(())
    }

    /// A catalog written before titles were stored apart gets them when it opens, and keeps
    /// its other postings.
    #[test]
    fn an_older_catalog_gets_the_words_of_its_titles() -> Result<()> {
        use crate::store::{Catalog, Mutation};
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("catalog.sqlite");
        let catalog = Catalog::open(&path)?;
        catalog.create_index("shop")?;
        let mut writes = Vec::new();
        for n in 0..2_500 {
            let document = serde_json::json!({
                "id": format!("p{n}"), "revision": "1", "text": format!("lamp t{}", n % 40),
                "fields": {"title": format!("desk lamp t{}", n % 7), "brand": "oak"},
            });
            writes.push(Mutation::Upsert {
                document: serde_json::from_value(document)?,
            });
        }
        catalog.bulk("shop", &writes)?;
        drop(catalog);
        for older in ["idx='' OR idx='shop\u{1}title'", "1"] {
            let db = Connection::open(&path)?;
            db.execute(&format!("DELETE FROM loci_postings WHERE {older}"), [])?;
            assert!(verify(&db, "shop").is_err());
            if older == "1" {
                db.execute_batch("DROP TABLE loci_postings")?;
            }
            drop(db);
            let catalog = Catalog::open(&path)?;
            verify(&catalog.snapshot("shop")?.db, "shop")?;
        }
        Ok(())
    }
}
