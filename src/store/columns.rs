//! Facet columns: each document's values of a keyword, boolean or integer field, stored by
//! row ID, so a facet over many matches reads small numbers instead of an index row per
//! document and value.
//!
//! `loci_facet_values` numbers a field's distinct values. `loci_facet_blocks` holds, for
//! every [`BLOCK`] row IDs in a row, pairs of a document's place in the block and the number
//! of a value it holds: the place as a varint delta from the previous pair's, then the
//! number as a varint.
//!
//! A nested facet has one column for all its names, whose values start with the name
//! ([`fields::Column`]): one pass over it counts every name's values. A column holds exactly the rows the field index holds for its fields,
//! and [`super::fields::Changes`] writes both. A value no document holds any more is
//! dropped; its number is not used again.
use super::fields::{self, Cell, Column, after_prefix};
use super::postings::{read_varint, varint};
use super::tally::{Counts, Matches, cell};
use anyhow::{Context, Result};
use rusqlite::types::{Value as Sql, ValueRef};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

/// Row IDs per block. A block of single values stays around 500 bytes, so its row fits
/// inside the table's page.
const BLOCK: i64 = 128;

/// Up to this many value numbers are counted in an array, and more in a map.
const ARRAY: u64 = 1 << 22;

/// Looking up a block costs about as much as reading this many in order.
const BLOCKS_PER_LOOKUP: usize = 6;

/// Looking up a value by its number costs about as much as reading this many in order.
const VALUES_PER_LOOKUP: usize = 60;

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
        let numbers = "CREATE INDEX IF NOT EXISTS loci_facet_numbers
             ON loci_facet_values(idx, field, number)";
        if exists {
            // Columns written before values were looked up by number have no such index.
            db.execute_batch(numbers)?;
            // Nor do older ones have nested columns, which a row under no index marks.
            let nested: bool = db.query_row(
                "SELECT count(*) FROM loci_facet_fields WHERE idx='' AND field='nested'",
                [],
                |r| r.get(0),
            )?;
            if nested {
                return Ok(());
            }
            return build_all(db, true);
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
        build_all(db, false)?;
        db.execute_batch(numbers)?;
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

/// Build the columns of every index from its field indexes, or only the nested ones.
fn build_all(db: &Connection, nested: bool) -> Result<()> {
    let mut indexes = db.prepare("SELECT name, settings FROM loci_indexes")?;
    let indexes: Vec<(String, String)> = indexes
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (index, settings) in indexes {
        build(db, &index, &serde_json::from_str(&settings)?, nested)?;
    }
    db.execute(
        "INSERT INTO loci_facet_fields(idx, field, next) VALUES('', 'nested', 1)",
        [],
    )?;
    Ok(())
}

fn build(db: &Connection, index: &str, settings: &Value, nested: bool) -> Result<()> {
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
        // Each nested column gathers the rows of many fields.
        let mut gathered = BTreeMap::<String, (u64, Vec<(i64, u64)>)>::new();
        let mut field = String::new();
        while let Some(next) = after
            .query_row([index, &field], |r| r.get::<_, String>(0))
            .optional()?
        {
            field = next;
            let Some(column) = fields::column(settings, &field) else {
                continue;
            };
            // A nested column's own name is also its field for an empty label.
            let own = !column.nested();
            if own && nested {
                continue;
            }
            let (number, pairs) = gathered.entry(column.name.clone()).or_default();
            let mut last: Option<Sql> = None;
            let mut found = rows.query([index, &field])?;
            while let Some(row) = found.next()? {
                if last
                    .as_ref()
                    .is_none_or(|last| row.get_ref(0).ok() != Some(last.into()))
                {
                    *number += 1;
                    let new = column.value(&cell(row.get_ref(0)?)?);
                    value.execute(params![index, column.name, new, *number])?;
                    last = Some(row.get(0)?);
                }
                pairs.push((row.get::<_, i64>(1)?, *number));
            }
            drop(found);
            if own && let Some((number, pairs)) = gathered.remove(&field) {
                finish(db, index, &field, number, pairs)?;
            }
        }
        for (name, (number, pairs)) in gathered {
            finish(db, index, &name, number, pairs)?;
        }
    }
    Ok(())
}

/// Write a built column's blocks and how many numbers its values use.
fn finish(
    db: &Connection,
    index: &str,
    name: &str,
    number: u64,
    mut pairs: Vec<(i64, u64)>,
) -> Result<()> {
    pairs.sort_unstable();
    for block in pairs.chunk_by(|a, b| a.0.div_euclid(BLOCK) == b.0.div_euclid(BLOCK)) {
        store(
            db,
            index,
            name,
            block[0].0.div_euclid(BLOCK),
            block
                .iter()
                .map(|(doc, number)| (doc.rem_euclid(BLOCK) as u64, *number)),
        )?;
    }
    db.execute(
        "INSERT INTO loci_facet_fields(idx, field, next) VALUES(?1, ?2, ?3)",
        params![index, name, number + 1],
    )?;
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

/// One changed row of a field index: its column, the field, the value, the document, and
/// whether the document now holds the value.
pub(super) type Change<'a> = (&'a Column, &'a str, &'a Cell, i64, bool);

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
    while let Some(&(column, stored, cell, ..)) = changes.peek() {
        let field = column.name.as_str();
        let mut documents = Vec::new();
        while let Some((.., doc, holds)) =
            changes.next_if(|(_, other, value, ..)| *other == stored && *value == cell)
        {
            documents.push((doc, holds));
        }
        let value = column.value(cell);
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
                 AND NOT EXISTS (SELECT 1 FROM {} WHERE idx=?1 AND field=?4 AND value=?5)",
                cell.table()
            ))?
            .execute(params![index, field, value, stored, cell.sql()])?;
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

/// How a nested column's values are read back as the rows of its fields.
pub(super) struct Labels<'a> {
    /// What the stored names of the fields start with, before a name, and end with after it.
    pub(super) around: (&'a str, &'a str),
    /// Count the values of this name only.
    pub(super) only: Option<&'a str>,
    pub(super) numbers: bool,
}

/// How many of `matches`, or of all documents, hold each value of `field`, ordered by stored
/// field name, then value.
pub(super) fn tally(
    db: &Connection,
    index: &str,
    field: &str,
    matches: Option<&Matches>,
    labels: Option<&Labels>,
) -> Result<Counts> {
    let next = numbered(db, index, field)?;
    let mut array = vec![0u32; if next <= ARRAY { next as usize } else { 0 }];
    let mut map = HashMap::<u64, u32>::new();
    let mut count = |number: u64| match array.get_mut(number as usize) {
        Some(count) => *count += 1,
        None => *map.entry(number).or_default() += 1,
    };
    // The blocks that hold matches, each with a bit for every place that does.
    let wanted = matches.map(|matches| {
        let mut wanted = Vec::<(i64, u128)>::new();
        for rowid in matches.rowids() {
            let (block, bit) = (rowid.div_euclid(BLOCK), 1 << rowid.rem_euclid(BLOCK));
            match wanted.last_mut() {
                Some((last, bits)) if *last == block => *bits |= bit,
                _ => wanted.push((block, bit)),
            }
        }
        wanted
    });
    let few = wanted.as_ref().filter(|wanted| {
        let span = match (wanted.first(), wanted.last()) {
            (Some((first, _)), Some((last, _))) => last.abs_diff(*first) as usize + 1,
            _ => return true,
        };
        wanted.len() * BLOCKS_PER_LOOKUP < span
    });
    if let Some(wanted) = few {
        let mut lookup = db.prepare_cached(
            "SELECT pairs FROM loci_facet_blocks WHERE idx=?1 AND field=?2 AND block=?3",
        )?;
        for (block, bits) in wanted {
            let mut rows = lookup.query(params![index, field, block])?;
            if let Some(row) = rows.next()? {
                read(row.get_ref(0)?.as_blob()?, |place, number| {
                    if bits >> place & 1 == 1 {
                        count(number);
                    }
                })?;
            }
        }
    } else {
        let mut wanted = wanted.as_ref().map(|wanted| wanted.iter().peekable());
        let mut blocks = db.prepare_cached(
            "SELECT block, pairs FROM loci_facet_blocks WHERE idx=?1 AND field=?2 ORDER BY block",
        )?;
        let mut rows = blocks.query([index, field])?;
        while let Some(row) = rows.next()? {
            let block: i64 = row.get(0)?;
            let bits = match &mut wanted {
                None => u128::MAX,
                Some(wanted) => {
                    while wanted.next_if(|(other, _)| *other < block).is_some() {}
                    match wanted.next_if(|(other, _)| *other == block) {
                        Some((_, bits)) => *bits,
                        None => continue,
                    }
                }
            };
            let pairs = row.get_ref(1)?.as_blob()?;
            if bits == u128::MAX {
                read(pairs, |_, number| count(number))?;
            } else {
                read(pairs, |place, number| {
                    if bits >> place & 1 == 1 {
                        count(number);
                    }
                })?;
            }
        }
    }
    let count = |number: u64| match array.get(number as usize) {
        Some(count) => *count as usize,
        None => map.get(&number).map_or(0, |count| *count as usize),
    };
    let mut counts = Counts::new();
    let mut name: Rc<str> = field.into();
    let mut label = None;
    let mut push = |value: ValueRef, count: usize| -> Result<()> {
        let Some(labels) = labels else {
            counts.push((name.clone(), cell(value)?, count));
            return Ok(());
        };
        let (own, cell) =
            fields::unlabelled(value.as_str()?, labels.numbers).context("nested facet value")?;
        // Values come grouped by name.
        if label.as_deref() != Some(own) {
            name = format!("{}{own}{}", labels.around.0, labels.around.1).into();
            label = Some(own.to_owned());
        }
        counts.push((name.clone(), cell, count));
        Ok(())
    };
    let only = labels.and_then(|labels| labels.only).map(fields::labelled);
    let found: Vec<u64> = (0u64..)
        .zip(&array)
        .filter(|(_, count)| **count > 0)
        .map(|(number, _)| number)
        .chain(map.keys().copied())
        .collect();
    if only.is_none() && (found.len() * VALUES_PER_LOOKUP) as u64 <= next {
        let mut value = db.prepare_cached(
            "SELECT value FROM loci_facet_values WHERE idx=?1 AND field=?2 AND number=?3",
        )?;
        for number in found {
            value.query_row(params![index, field, number], |r| {
                Ok(push(r.get_ref(0)?, count(number)))
            })??;
        }
        counts.sort_unstable();
        return Ok(counts);
    }
    let mut values = db.prepare_cached(
        "SELECT number, value FROM loci_facet_values WHERE idx=?1 AND field=?2
         AND (?3 IS NULL OR (value>=?3 AND value<?4)) ORDER BY value",
    )?;
    let end = only.as_deref().and_then(after_prefix);
    let mut rows = values.query(params![index, field, only, end])?;
    while let Some(row) = rows.next()? {
        let count = count(row.get(0)?);
        if count > 0 {
            push(row.get_ref(1)?, count)?;
        }
    }
    drop(rows);
    if labels.is_some() {
        counts.sort_unstable();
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
            if let Some(column) = fields::column(&settings, &field) {
                let value = column.value(&cell(row.get_ref(1)?)?);
                expected.insert((column.name, cell((&value).into())?, row.get::<_, i64>(2)?));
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
            // One name starts with another, with a digit or the separator after it.
            "attributes": (0..random.below(4)).map(|_| json!({
                "name": (["a", "a1", "a\u{1}", "", "é"][random.below(5) as usize]),
                "value": (["", "1", "x", "\u{1}x"][random.below(4) as usize]),
                "rank": random.below(5) as i64 - 2,
            })).collect::<Vec<_>>(),
        });
        for name in ["brand", "tags", "stock.berlin", "sold", "attributes"] {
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
            for (filter, rank) in [
                (json!(null), "value"),
                (json!({"op":"eq","field":"sold","value":true}), "value"),
                (json!({"op":"eq","field":"sold","value":true}), "rank"),
            ] {
                let request: SearchRequest = serde_json::from_value(json!({
                    "limit": 1, "filter": filter,
                    "facets": ["brand", "tags", "stock.berlin", "sold", "title"],
                    "nested_facets": [{"path": "attributes", "name": "name", "value": rank}],
                    "facet_filters": {"attributes:a": {"op":"eq","field":"tags","value":"1"}},
                }))?;
                let fast = snapshot.search(&request, &[])?;
                let scan = snapshot.search_by_scan(&request, &[])?;
                assert_eq!(
                    serde_json::to_value((fast.facets, fast.nested_facets))?,
                    serde_json::to_value((scan.facets, scan.nested_facets))?,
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
            "attributes": {"type": "nested", "properties":
                {"name": "keyword", "value": "keyword", "rank": "integer"}},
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
                // One from before nested columns.
                35 => {
                    db.execute_batch(
                        "DELETE FROM loci_facet_fields WHERE idx='' OR instr(field, char(1));
                         DELETE FROM loci_facet_values WHERE instr(field, char(1));
                         DELETE FROM loci_facet_blocks WHERE instr(field, char(1));",
                    )?;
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
