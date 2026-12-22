//! Facet columns: each document's values of a keyword, boolean or integer field, stored by
//! row ID, so a facet over many matches reads small numbers instead of an index row per
//! document and value.
//!
//! `loci_facet_values` numbers a field's distinct values. `loci_facet_blocks` holds, for
//! every [`BLOCK`] row IDs in a row, pairs of a document's place in the block and the number
//! of a value it holds: the place as a varint delta from the previous pair's, then the
//! number as a varint. A column holds exactly the rows the field index holds for its field,
//! and [`super::fields::Changes`] writes both. A value no document holds any more is
//! dropped; its number is not used again.
use super::fields::{self, Cell};
use super::postings::{read_varint, varint};
use super::tally::{Counts, Members, cell};
use anyhow::Result;
use rusqlite::types::Value as Sql;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

/// Row IDs per block. A block of single values stays around 500 bytes, so its row fits
/// inside the table's page.
const BLOCK: i64 = 128;

/// Up to this many value numbers are counted in an array, and more in a map.
const ARRAY: u64 = 1 << 22;

/// Create the tables, and when a catalog written before them opens, build the columns from
/// its field indexes.
pub(super) fn initialize(db: &Connection) -> Result<()> {
    db.execute_batch("BEGIN IMMEDIATE")?;
    let result = (|| {
        let exists: bool = db.query_row(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='loci_facet_blocks'",
            [],
            |r| r.get(0),
        )?;
        if exists {
            return Ok(());
        }
        db.execute_batch(
            "CREATE TABLE loci_facet_fields (
                 idx TEXT NOT NULL, field TEXT NOT NULL, next INTEGER NOT NULL,
                 PRIMARY KEY(idx, field)
             ) WITHOUT ROWID;
             CREATE TABLE loci_facet_values (
                 idx TEXT NOT NULL, field TEXT NOT NULL, value NOT NULL, number INTEGER NOT NULL,
                 PRIMARY KEY(idx, field, value)
             ) WITHOUT ROWID;
             CREATE TABLE loci_facet_blocks (
                 idx TEXT NOT NULL, field TEXT NOT NULL, block INTEGER NOT NULL, pairs BLOB NOT NULL,
                 PRIMARY KEY(idx, field, block)
             ) WITHOUT ROWID;",
        )?;
        let mut indexes = db.prepare("SELECT name, settings FROM loci_indexes")?;
        let indexes: Vec<(String, String)> = indexes
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (index, settings) in indexes {
            build(db, &index, &serde_json::from_str(&settings)?)?;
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

fn build(db: &Connection, index: &str, settings: &Value) -> Result<()> {
    for table in ["loci_field_strings", "loci_field_numbers"] {
        let mut after = db.prepare(&format!(
            "SELECT field FROM {table} WHERE idx=?1 AND field>?2 ORDER BY field LIMIT 1"
        ))?;
        let mut rows = db.prepare(&format!(
            "SELECT value, doc FROM {table} WHERE idx=?1 AND field=?2 ORDER BY value, doc"
        ))?;
        let mut value = db.prepare(
            "INSERT INTO loci_facet_values(idx, field, value, number) VALUES(?1, ?2, ?3, ?4)",
        )?;
        let mut field = String::new();
        while let Some(next) = after
            .query_row([index, &field], |r| r.get::<_, String>(0))
            .optional()?
        {
            field = next;
            if !fields::has_column(settings, &field) {
                continue;
            }
            let mut pairs = Vec::new();
            let mut last: Option<Sql> = None;
            let mut number = 0u64;
            let mut found = rows.query([index, &field])?;
            while let Some(row) = found.next()? {
                if last
                    .as_ref()
                    .is_none_or(|last| row.get_ref(0).ok() != Some(last.into()))
                {
                    let new: Sql = row.get(0)?;
                    number += 1;
                    value.execute(params![index, field, new, number])?;
                    last = Some(new);
                }
                pairs.push((row.get::<_, i64>(1)?, number));
            }
            drop(found);
            pairs.sort_unstable();
            for block in pairs.chunk_by(|a, b| a.0.div_euclid(BLOCK) == b.0.div_euclid(BLOCK)) {
                store(
                    db,
                    index,
                    &field,
                    block[0].0.div_euclid(BLOCK),
                    block
                        .iter()
                        .map(|(doc, number)| (doc.rem_euclid(BLOCK) as u64, *number)),
                )?;
            }
            db.execute(
                "INSERT INTO loci_facet_fields(idx, field, next) VALUES(?1, ?2, ?3)",
                params![index, field, number + 1],
            )?;
        }
    }
    Ok(())
}

/// Write a block's pairs, in order, or delete the block when there are none.
fn store(
    db: &Connection,
    index: &str,
    field: &str,
    block: i64,
    pairs: impl Iterator<Item = (u64, u64)>,
) -> Result<()> {
    let mut bytes = Vec::new();
    let mut previous = 0;
    for (place, number) in pairs {
        varint(&mut bytes, place - previous);
        varint(&mut bytes, number);
        previous = place;
    }
    if bytes.is_empty() {
        db.prepare_cached("DELETE FROM loci_facet_blocks WHERE idx=?1 AND field=?2 AND block=?3")?
            .execute(params![index, field, block])?;
    } else {
        db.prepare_cached(
            "INSERT OR REPLACE INTO loci_facet_blocks(idx, field, block, pairs)
             VALUES(?1, ?2, ?3, ?4)",
        )?
        .execute(params![index, field, block, bytes])?;
    }
    Ok(())
}

/// Call `visit` with the place and value number of each pair of a block.
fn read(bytes: &[u8], mut visit: impl FnMut(u64, u64)) -> Result<()> {
    let (mut at, mut place) = (0, 0);
    while at < bytes.len() {
        place += read_varint(bytes, &mut at)?;
        visit(place, read_varint(bytes, &mut at)?);
    }
    Ok(())
}

/// One changed row of a field index: the field, the value, the document, and whether the
/// document now holds the value.
pub(super) type Change<'a> = (&'a str, &'a Cell, i64, bool);

/// Bring the columns up to date with `changes`, which come in field and value order and are
/// already applied to the field indexes. A change may repeat what a column already holds.
pub(super) fn apply<'a>(
    db: &Connection,
    index: &str,
    changes: impl Iterator<Item = Change<'a>>,
) -> Result<()> {
    let mut lookup = db.prepare_cached(
        "SELECT number FROM loci_facet_values WHERE idx=?1 AND field=?2 AND value=?3",
    )?;
    let mut add = db.prepare_cached(
        "INSERT INTO loci_facet_values(idx, field, value, number) VALUES(?1, ?2, ?3, ?4)",
    )?;
    let mut next = BTreeMap::<&str, u64>::new();
    let mut blocks = BTreeMap::<(&str, i64), Vec<(u64, u64, bool)>>::new();
    let mut changes = changes.peekable();
    while let Some(&(field, cell, ..)) = changes.peek() {
        let mut documents = Vec::new();
        while let Some((_, _, doc, holds)) =
            changes.next_if(|(other, value, ..)| *other == field && *value == cell)
        {
            documents.push((doc, holds));
        }
        let value = cell.sql();
        let known: Option<u64> = lookup
            .query_row(params![index, field, value], |r| r.get(0))
            .optional()?;
        let number = match known {
            Some(number) => number,
            None if documents.iter().any(|(_, holds)| *holds) => {
                let next = match next.entry(field) {
                    std::collections::btree_map::Entry::Occupied(next) => next.into_mut(),
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(numbered(db, index, field)?)
                    }
                };
                let number = *next;
                *next += 1;
                add.execute(params![index, field, value, number])?;
                number
            }
            // The value came and went within the batch.
            None => continue,
        };
        if documents.iter().any(|(_, holds)| !holds) {
            db.prepare_cached(&format!(
                "DELETE FROM loci_facet_values WHERE idx=?1 AND field=?2 AND value=?3
                 AND NOT EXISTS (SELECT 1 FROM {} WHERE idx=?1 AND field=?2 AND value=?3)",
                cell.table()
            ))?
            .execute(params![index, field, value])?;
        }
        for (doc, holds) in documents {
            blocks
                .entry((field, doc.div_euclid(BLOCK)))
                .or_default()
                .push((doc.rem_euclid(BLOCK) as u64, number, holds));
        }
    }
    for (field, next) in next {
        db.prepare_cached(
            "INSERT OR REPLACE INTO loci_facet_fields(idx, field, next) VALUES(?1, ?2, ?3)",
        )?
        .execute(params![index, field, next])?;
    }
    let mut held = db.prepare_cached(
        "SELECT pairs FROM loci_facet_blocks WHERE idx=?1 AND field=?2 AND block=?3",
    )?;
    for ((field, block), changes) in blocks {
        let mut pairs = BTreeSet::new();
        let mut rows = held.query(params![index, field, block])?;
        if let Some(row) = rows.next()? {
            read(row.get_ref(0)?.as_blob()?, |place, number| {
                pairs.insert((place, number));
            })?;
        }
        drop(rows);
        for (place, number, holds) in changes {
            if holds {
                pairs.insert((place, number));
            } else {
                pairs.remove(&(place, number));
            }
        }
        store(db, index, field, block, pairs.into_iter())?;
    }
    Ok(())
}

/// One past the highest value number `field` has used; at least its number of values.
pub(super) fn numbered(db: &Connection, index: &str, field: &str) -> Result<u64> {
    Ok(db
        .prepare_cached("SELECT next FROM loci_facet_fields WHERE idx=?1 AND field=?2")?
        .query_row([index, field], |r| r.get(0))
        .optional()?
        .unwrap_or(1))
}

/// How many of `members`, or of all documents, hold each value of `field`, in value order.
pub(super) fn tally(
    db: &Connection,
    index: &str,
    field: &str,
    members: Option<&Members>,
) -> Result<Counts> {
    let next = numbered(db, index, field)?;
    let mut array = vec![0u32; if next <= ARRAY { next as usize } else { 0 }];
    let mut map = HashMap::<u64, u32>::new();
    let mut blocks = db.prepare_cached(
        "SELECT block, pairs FROM loci_facet_blocks WHERE idx=?1 AND field=?2 ORDER BY block",
    )?;
    let mut rows = blocks.query([index, field])?;
    while let Some(row) = rows.next()? {
        let first = row.get::<_, i64>(0)? * BLOCK;
        read(row.get_ref(1)?.as_blob()?, |place, number| {
            if members.is_none_or(|members| members.contains(first + place as i64)) {
                match array.get_mut(number as usize) {
                    Some(count) => *count += 1,
                    None => *map.entry(number).or_default() += 1,
                }
            }
        })?;
    }
    let mut counts = Counts::new();
    let name: Rc<str> = field.into();
    let mut values = db.prepare_cached(
        "SELECT number, value FROM loci_facet_values WHERE idx=?1 AND field=?2 ORDER BY value",
    )?;
    let mut rows = values.query([index, field])?;
    while let Some(row) = rows.next()? {
        let number: u64 = row.get(0)?;
        let count = match array.get(number as usize) {
            Some(count) => *count,
            None => map.get(&number).copied().unwrap_or(0),
        };
        if count > 0 {
            counts.push((name.clone(), cell(row.get_ref(1)?)?, count as usize));
        }
    }
    Ok(counts)
}

/// Check that the columns of `index` hold what its field indexes hold, and no other value.
#[cfg(test)]
pub(super) fn verify(db: &Connection, index: &str) -> Result<()> {
    let settings: String = db.query_row(
        "SELECT settings FROM loci_indexes WHERE name=?1",
        [index],
        |r| r.get(0),
    )?;
    let settings: Value = serde_json::from_str(&settings)?;
    let mut expected = BTreeSet::new();
    for table in ["loci_field_strings", "loci_field_numbers"] {
        let mut rows = db.prepare(&format!(
            "SELECT field, value, doc FROM {table} WHERE idx=?1"
        ))?;
        let mut rows = rows.query([index])?;
        while let Some(row) = rows.next()? {
            let field: String = row.get(0)?;
            if fields::has_column(&settings, &field) {
                expected.insert((field, cell(row.get_ref(1)?)?, row.get::<_, i64>(2)?));
            }
        }
    }
    let mut values = HashMap::new();
    let mut rows = db.prepare("SELECT field, number, value FROM loci_facet_values WHERE idx=?1")?;
    let mut rows = rows.query([index])?;
    while let Some(row) = rows.next()? {
        let key = (row.get::<_, String>(0)?, row.get::<_, u64>(1)?);
        anyhow::ensure!(
            key.1 < numbered(db, index, &key.0)?,
            "number past the next one"
        );
        anyhow::ensure!(
            values.insert(key, cell(row.get_ref(2)?)?).is_none(),
            "two values share a number"
        );
    }
    let mut stored = BTreeSet::new();
    let mut rows = db.prepare("SELECT field, block, pairs FROM loci_facet_blocks WHERE idx=?1")?;
    let mut rows = rows.query([index])?;
    while let Some(row) = rows.next()? {
        let (field, block): (String, i64) = (row.get(0)?, row.get(1)?);
        let mut pairs = Vec::new();
        read(row.get_ref(2)?.as_blob()?, |place, number| {
            pairs.push((place, number))
        })?;
        anyhow::ensure!(!pairs.is_empty(), "empty block");
        for (place, number) in pairs {
            let value = values[&(field.clone(), number)].clone();
            anyhow::ensure!(
                stored.insert((field.clone(), value, block * BLOCK + place as i64)),
                "repeated pair"
            );
        }
    }
    anyhow::ensure!(stored == expected, "columns differ from the field indexes");
    let used: BTreeSet<_> = expected
        .iter()
        .map(|(field, value, _)| (field, value))
        .collect();
    anyhow::ensure!(values.len() == used.len(), "a value no document holds");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{Catalog, Document, Mutation, SearchRequest};
    use serde_json::json;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    fn mutation(random: &mut Random, revision: usize) -> Mutation {
        let id = format!("d{:03}", random.below(400));
        if random.below(4) == 0 {
            return Mutation::Delete { id };
        }
        let mut fields = json!({
            // Mostly distinct, so values keep coming and going.
            "brand": format!("brand {}", random.below(2000)),
            "tags": (0..random.below(4)).map(|_| random.below(5).to_string()).collect::<Vec<_>>(),
            "stock.berlin": random.below(9) as i64 - 4,
            "sold": random.below(2) == 0,
            "title": "a text field has no column",
        });
        for name in ["brand", "tags", "stock.berlin", "sold"] {
            if random.below(3) == 0 {
                fields.as_object_mut().unwrap().remove(name);
            }
        }
        Mutation::Upsert {
            document: Document {
                id,
                revision: format!("{revision}-{}", random.below(u64::MAX)),
                text: String::new(),
                fields: serde_json::from_value(fields).unwrap(),
                readers: Vec::new(),
                embed: true,
            },
        }
    }

    /// The columns of both indexes are right, and so are the facets counted from them.
    fn check(catalog: &Catalog) -> Result<()> {
        for index in ["items", "others"] {
            let snapshot = catalog.snapshot(index)?;
            verify(&snapshot.db, index)?;
            for filter in [json!(null), json!({"op":"eq","field":"sold","value":true})] {
                let request: SearchRequest = serde_json::from_value(json!({
                    "limit": 1, "filter": filter,
                    "facets": ["brand", "tags", "stock.berlin", "sold", "title"],
                }))?;
                assert_eq!(
                    serde_json::to_value(snapshot.search(&request, &[])?.facets)?,
                    serde_json::to_value(snapshot.search_by_scan(&request, &[])?.facets)?,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn columns_follow_every_write_and_an_older_catalog_builds_them() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("catalog.sqlite");
        let mut catalog = Catalog::open(&path)?;
        let settings = json!({"mappings": {
            "brand": "keyword", "tags": "keyword[]", "stock.*": "integer", "sold": "boolean",
            "title": "text",
        }});
        for index in ["items", "others"] {
            catalog.create_index_with_settings(index, &settings)?;
        }
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        for round in 0..60 {
            let size = random.below(80) + 1;
            let batch: Vec<_> = (0..size).map(|_| mutation(&mut random, round)).collect();
            catalog.bulk(if round % 3 == 0 { "others" } else { "items" }, &batch)?;
            check(&catalog)?;
            let db = Connection::open(&path)?;
            match round {
                // A catalog from before columns, and one from before field indexes too.
                20 | 30 => {
                    db.execute_batch(
                        "DROP TABLE loci_facet_fields; DROP TABLE loci_facet_values;
                         DROP TABLE loci_facet_blocks;",
                    )?;
                    if round == 30 {
                        db.execute_batch(
                            "DROP TABLE loci_field_strings; DROP TABLE loci_field_numbers;",
                        )?;
                    }
                    catalog = Catalog::open(&path)?;
                    check(&catalog)?;
                }
                // More values have come and gone than an array should count.
                40 => {
                    db.execute("UPDATE loci_facet_fields SET next=next+?1", [1i64 << 40])?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}
