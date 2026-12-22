//! Facet counts over a set of matches, read whichever way touches less.
//!
//! A field with a column is counted from it ([`columns`]), and so is a nested facet. A
//! facet over a text field has none: a small set of matches is then counted from its own documents,
//! decoding only the faceted field, and a larger one by walking every row of the field
//! index. All give the same counts, because all hold what [`fields::stored`] makes of each
//! document.
use super::columns;
use super::fields::{self, Cell};
use super::{Document, Snapshot};
use anyhow::Result;
use rusqlite::types::ValueRef;
use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

/// Reading a document costs about as much as walking this many index rows.
const ROWS_PER_DOCUMENT: usize = 64;

/// Row IDs of matching documents, in ascending order.
pub(super) struct Matches(Vec<i64>);

impl Matches {
    pub(super) fn new(mut rowids: Vec<i64>) -> Self {
        rowids.sort_unstable();
        Self(rowids)
    }

    pub(super) fn rowids(&self) -> &[i64] {
        &self.0
    }

    pub(super) fn members(&self) -> Members {
        let (Some(first), Some(last)) = (self.0.first(), self.0.last()) else {
            return Members::Few(HashSet::new());
        };
        let span = last.abs_diff(*first) as usize;
        // A bit per row ID, unless the matches are spread so thin that a set is smaller.
        if span / 8192 > self.0.len() {
            return Members::Few(self.0.iter().copied().collect());
        }
        let mut bits = vec![0u64; span / 64 + 1];
        for rowid in &self.0 {
            let at = rowid.abs_diff(*first) as usize;
            bits[at / 64] |= 1 << (at % 64);
        }
        Members::Many(*first, bits)
    }
}

pub(super) enum Members {
    Few(HashSet<i64>),
    /// The first row ID, and a bit for it and every one after it.
    Many(i64, Vec<u64>),
}

impl Members {
    pub(super) fn contains(&self, rowid: i64) -> bool {
        match self {
            Self::Few(set) => set.contains(&rowid),
            Self::Many(first, bits) => {
                rowid >= *first && {
                    let at = rowid.abs_diff(*first) as usize;
                    bits.get(at / 64)
                        .is_some_and(|word| word >> (at % 64) & 1 == 1)
                }
            }
        }
    }
}

/// The stored rows a facet counts.
pub(super) struct Facet<'a> {
    pub(super) table: &'static str,
    /// The document field the rows come from.
    pub(super) source: &'a str,
    /// The stored field names counted: from the first up to, not including, the second, or
    /// only the first.
    pub(super) names: (&'a str, Option<&'a str>),
    /// The column of a nested facet, which holds those of the fields that end as it says.
    pub(super) nested: Option<(String, columns::Labels<'a>)>,
}

/// How many documents hold each value, ordered by stored field name, then value.
pub(super) type Counts = Vec<(Rc<str>, Cell, usize)>;

impl Snapshot {
    /// The number of `matches`, or of all the index's documents, holding each value.
    pub(super) fn tally(
        &self,
        facet: &Facet,
        settings: &Value,
        matches: Option<&Matches>,
    ) -> Result<Counts> {
        let name = facet.names.0;
        let column =
            facet.nested.is_some() || facet.names.1.is_none() && fields::has_column(settings, name);
        let from_column = || match &facet.nested {
            Some((column, labels)) => {
                columns::tally(&self.db, &self.index, column, matches, Some(labels))
            }
            None => columns::tally(&self.db, &self.index, name, matches, None),
        };
        #[cfg(all(test, debug_assertions))]
        {
            let walked = self.tally_index(facet, matches)?;
            if column {
                let mut own = walked.clone();
                if let Some((_, labels)) = &facet.nested {
                    let (low, suffix) = labels.around;
                    own.retain(|(name, ..)| {
                        name.ends_with(suffix)
                            // The walk also passes names that start with the wanted one.
                            && labels
                                .only
                                .is_none_or(|only| **name == format!("{low}{only}{suffix}"))
                    });
                }
                assert_eq!(from_column()?, own);
            }
            if let Some(matches) = matches {
                assert_eq!(self.tally_documents(facet, settings, matches)?, walked);
            }
        }
        if column {
            return from_column();
        }
        if let Some(matches) = matches {
            let documents: usize = self.db.query_row(
                "SELECT documents FROM loci_indexes WHERE name=?1",
                [&self.index],
                |r| r.get(0),
            )?;
            if matches.0.len() < documents / ROWS_PER_DOCUMENT {
                return self.tally_documents(facet, settings, matches);
            }
        }
        self.tally_index(facet, matches)
    }

    fn tally_documents(
        &self,
        facet: &Facet,
        settings: &Value,
        matches: &Matches,
    ) -> Result<Counts> {
        let (low, high) = facet.names;
        let mut counts = HashMap::<(String, Cell), usize>::new();
        let mut statement = self
            .db
            .prepare_cached("SELECT body FROM loci_documents WHERE rowid=?1")?;
        for rowid in &matches.0 {
            let mut rows = statement.query([rowid])?;
            let Some(row) = rows.next()? else { continue };
            let document = partial(row.get_ref(0)?.as_str()?, &[facet.source])?;
            let Some(value) = document.fields.get(facet.source) else {
                continue;
            };
            for (name, cell) in fields::stored(settings, facet.source, value) {
                let numeric = matches!(cell, Cell::Number(_));
                if numeric == (facet.table == "loci_field_numbers")
                    && high.map_or(name == low, |high| (low..high).contains(&name.as_str()))
                {
                    *counts.entry((name, cell)).or_default() += 1;
                }
            }
        }
        let mut counts: Counts = counts
            .into_iter()
            .map(|((name, cell), count)| (name.into(), cell, count))
            .collect();
        counts.sort_unstable();
        Ok(counts)
    }

    fn tally_index(&self, facet: &Facet, matches: Option<&Matches>) -> Result<Counts> {
        let Facet { table, names, .. } = facet;
        let (low, high) = names;
        let within = if high.is_some() {
            "f.field>=?2 AND f.field<?3"
        } else {
            "f.field=?2 AND ?3 IS NULL"
        };
        let mut counts = Counts::new();
        let mut current: Rc<str> = Rc::from(*low);
        // Rows are unique per document and value, so a row count is a document count.
        let Some(matches) = matches else {
            // One field's rows are grouped by value alone, which SQLite does faster.
            let name = if high.is_some() { "f.field, " } else { "" };
            let mut statement = self.db.prepare(&format!(
                "SELECT f.value, count(*), {name}1 FROM {table} f
                 WHERE f.idx=?1 AND {within} GROUP BY {name}f.value ORDER BY {name}f.value"
            ))?;
            let mut rows = statement.query((&self.index, low, high))?;
            while let Some(row) = rows.next()? {
                if high.is_some() && *current != *row.get_ref(2)?.as_str()? {
                    current = row.get_ref(2)?.as_str()?.into();
                }
                counts.push((current.clone(), cell(row.get_ref(0)?)?, row.get(1)?));
            }
            return Ok(counts);
        };
        // Rows come in value order, and a value is read only for a match. Probing a
        // temporary table for each row, as SQL would, takes twice as long.
        let members = matches.members();
        let mut statement = self.db.prepare(&format!(
            "SELECT f.doc, f.value, f.field FROM {table} f
             WHERE f.idx=?1 AND {within} ORDER BY f.field, f.value"
        ))?;
        let mut rows = statement.query((&self.index, low, high))?;
        while let Some(row) = rows.next()? {
            if !members.contains(row.get(0)?) {
                continue;
            }
            let value = row.get_ref(1)?;
            if high.is_some() && *current != *row.get_ref(2)?.as_str()? {
                current = row.get_ref(2)?.as_str()?.into();
            }
            match counts.last_mut() {
                Some((last, cell, count)) if *last == current && same(cell, value) => *count += 1,
                _ => counts.push((current.clone(), cell(value)?, 1)),
            }
        }
        Ok(counts)
    }
}

pub(super) fn cell(value: ValueRef) -> Result<Cell> {
    Ok(match value {
        ValueRef::Real(number) => Cell::number(number),
        other => Cell::Text(other.as_str()?.to_owned()),
    })
}

fn same(cell: &Cell, value: ValueRef) -> bool {
    match (cell, value) {
        (Cell::Text(text), ValueRef::Text(bytes)) => text.as_bytes() == bytes,
        (Cell::Number(_), ValueRef::Real(number)) => *cell == Cell::number(number),
        _ => false,
    }
}

/// The ID and the fields called `names` of a stored document. Its other parts are skipped,
/// not decoded, and left empty.
pub(super) fn partial(body: &str, names: &[&str]) -> Result<Document> {
    let mut document = Document {
        id: String::new(),
        revision: String::new(),
        text: String::new(),
        fields: BTreeMap::new(),
        readers: Vec::new(),
        embed: true,
    };
    let mut json = serde_json::Deserializer::from_str(body);
    (Parts {
        document: &mut document,
        names,
    })
    .deserialize(&mut json)?;
    Ok(document)
}

struct Parts<'a> {
    document: &'a mut Document,
    names: &'a [&'a str],
}

impl<'de> DeserializeSeed<'de> for Parts<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, json: D) -> Result<(), D::Error> {
        json.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for Parts<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a stored document")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "id" => self.document.id = map.next_value()?,
                "fields" => map.next_value_seed(Named {
                    fields: &mut self.document.fields,
                    names: self.names,
                })?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(())
    }
}

struct Named<'a> {
    fields: &'a mut BTreeMap<String, Value>,
    names: &'a [&'a str],
}

impl<'de> DeserializeSeed<'de> for Named<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, json: D) -> Result<(), D::Error> {
        json.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for Named<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a document's fields")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            if self.names.contains(&key.as_str()) {
                let value = map.next_value()?;
                self.fields.insert(key, value);
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thin_and_dense_matches_hold_the_same_members() {
        for rowids in [
            vec![],
            vec![7],
            vec![64, 1, 63, 65, 128],
            vec![1, 9_000_000],
        ] {
            let members = Matches::new(rowids.clone()).members();
            for rowid in [0, 1, 2, 7, 8, 63, 64, 65, 127, 128, 129, 192, 9_000_000] {
                assert_eq!(
                    members.contains(rowid),
                    rowids.contains(&rowid),
                    "{rowid} in {rowids:?}"
                );
            }
        }
    }

    #[test]
    fn a_partial_document_holds_its_id_and_the_named_fields() {
        let body = r#"{"id":"a\"b","revision":"1","text":"long","fields":
            {"x":1,"stock.berlin":[2,{"y":3}],"é":"ü"},"readers":["r"],"embed":false}"#;
        let document = partial(body, &["stock.berlin", "é", "missing"]).unwrap();
        assert_eq!(document.id, "a\"b");
        assert_eq!(
            serde_json::to_value(&document.fields).unwrap(),
            serde_json::json!({"stock.berlin": [2, {"y": 3}], "é": "ü"})
        );
        assert_eq!(document.text, "");
    }
}
