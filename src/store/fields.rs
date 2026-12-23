//! Typed copies of mapped fields, so filters on them select candidate rows from an index
//! instead of decoding every document's JSON.
//!
//! The index only narrows: every candidate is still checked by [`Filter::matches`], so a
//! filter returns the same documents with or without it. Each lookup must therefore
//! return a superset of the true matches. Numbers are stored as `f64` and dates as whole
//! seconds; both conversions are monotone, so a bound converted the same way never
//! excludes a value that satisfies the exact comparison. Date strings are also stored as
//! text, for equality with the original string and for prefixes.
use super::collation;
use super::mapping;
use super::query::Filter;
use anyhow::Result;
use rusqlite::types::Value as Sql;
use rusqlite::{Connection, params};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn initialize(db: &Connection) -> Result<()> {
    db.execute_batch("BEGIN IMMEDIATE")?;
    let result = (|| {
        let exists: bool = db.query_row(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='loci_field_numbers'",
            [],
            |r| r.get(0),
        )?;
        if exists {
            return Ok(());
        }
        db.execute_batch(
            "CREATE TABLE loci_field_numbers (
                 idx TEXT NOT NULL, field TEXT NOT NULL, value REAL NOT NULL, doc INTEGER NOT NULL,
                 PRIMARY KEY(idx, field, value, doc)
             ) WITHOUT ROWID;
             CREATE TABLE loci_field_strings (
                 idx TEXT NOT NULL, field TEXT NOT NULL, value TEXT NOT NULL, doc INTEGER NOT NULL,
                 PRIMARY KEY(idx, field, value, doc)
             ) WITHOUT ROWID;",
        )?;
        // A catalog written before these tables existed: index what it already holds.
        let mut indexes = db.prepare("SELECT name, settings FROM loci_indexes")?;
        let indexes: Vec<(String, String)> = indexes
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (index, settings) in indexes {
            let settings: Value = serde_json::from_str(&settings)?;
            if !has_mappings(&settings) {
                continue;
            }
            let mut rows = db.prepare("SELECT rowid, body FROM loci_documents WHERE idx=?1")?;
            let rows: Vec<(i64, String)> = rows
                .query_map([&index], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<rusqlite::Result<_>>()?;
            let mut changes = Changes::default();
            for (rowid, body) in rows {
                changes.record(&settings, rowid, None, Some(&body))?;
            }
            // The columns are built from these rows afterwards.
            changes.apply_rows(db, &index)?;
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    String,
    Number,
    Boolean,
    Date,
}

fn kind(declaration: &Value) -> Option<Kind> {
    let (kind, _) = mapping::kind(declaration).ok()?;
    Some(match kind {
        "keyword" | "text" => Kind::String,
        "number" | "integer" => Kind::Number,
        "boolean" => Kind::Boolean,
        "date" => Kind::Date,
        _ => return None,
    })
}

fn mapped(settings: &Value, field: &str) -> Option<Kind> {
    kind(mapping::declaration(settings, field)?)
}

fn has_mappings(settings: &Value) -> bool {
    settings
        .get("mappings")
        .and_then(Value::as_object)
        .is_some_and(|m| !m.is_empty())
}

/// The mapped field a filter key reads, unless the key names a document property.
fn resolve(settings: &Value, key: &str) -> Option<(String, Kind)> {
    if matches!(key, "id" | "revision" | "text") {
        return None;
    }
    let name = key.strip_prefix("fields.").unwrap_or(key);
    Some((name.to_owned(), mapped(settings, name)?))
}

fn seconds(value: &Value) -> Option<i64> {
    if let Some(s) = value.as_str() {
        return s.parse::<jiff::Timestamp>().ok().map(|t| t.as_second());
    }
    jiff::Timestamp::from_second(value.as_i64()?)
        .ok()
        .map(|t| t.as_second())
}

/// The seconds of a date that falls on a whole second.
fn whole_second(value: &Value) -> Option<i64> {
    let whole = match value.as_str() {
        Some(text) => text.parse::<jiff::Timestamp>().ok()?.subsec_nanosecond() == 0,
        None => true,
    };
    seconds(value).filter(|_| whole)
}

/// The number a value of a mapped field is stored and looked up as.
fn number(kind: Kind, value: &Value) -> Option<f64> {
    let number = match kind {
        Kind::Number => value.as_f64(),
        Kind::Boolean => value.as_bool().map(f64::from),
        Kind::Date => seconds(value).map(|s| s as f64),
        Kind::String => None,
    }?;
    // SQLite treats -0.0 and 0.0 as one key; one bit pattern keeps row sets in step.
    Some(if number == 0.0 { 0.0 } else { number })
}

/// One stored value. A number is kept as bits that sort in numeric order, so rows can be
/// deduplicated and written in the order of the table's key.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Cell {
    Number(u64),
    Text(String),
}

impl Cell {
    pub(super) fn number(number: f64) -> Self {
        Self::Number(sortable(number))
    }

    /// The field index table that holds such cells.
    pub(super) fn table(&self) -> &'static str {
        match self {
            Self::Number(_) => "loci_field_numbers",
            Self::Text(_) => "loci_field_strings",
        }
    }

    /// The cell as SQLite stores it.
    pub(super) fn sql(&self) -> Sql {
        match self {
            Self::Number(key) => Sql::Real(unsortable(*key)),
            Self::Text(text) => Sql::Text(text.clone()),
        }
    }

    /// The facet value this cell stands for.
    pub(super) fn facet_value(self, values: FacetValues) -> Result<Value> {
        Ok(match (values, self) {
            (FacetValues::Text | FacetValues::Date, Self::Text(text)) => Value::String(text),
            (FacetValues::Boolean, Self::Number(key)) => Value::Bool(unsortable(key) != 0.0),
            (FacetValues::Integer, Self::Number(key)) => Value::from(unsortable(key) as i64),
            (FacetValues::Number, Self::Number(key)) => facet_number(unsortable(key)),
            (_, other) => anyhow::bail!("unexpected facet value {other:?}"),
        })
    }
}

fn sortable(number: f64) -> u64 {
    let bits = number.to_bits();
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | 1 << 63
    }
}

fn unsortable(key: u64) -> f64 {
    f64::from_bits(if key >> 63 == 1 {
        key & !(1 << 63)
    } else {
        !key
    })
}

fn rows(settings: &Value, body: Option<&str>) -> Result<BTreeSet<(String, Cell)>> {
    let mut rows = BTreeSet::new();
    let Some(body) = body else {
        return Ok(rows);
    };
    if !has_mappings(settings) {
        return Ok(rows);
    }
    let document: super::Document = serde_json::from_str(body)?;
    for (field, value) in &document.fields {
        rows.append(&mut stored(settings, field, value));
    }
    Ok(rows)
}

/// The rows, by stored field name, of a document whose `field` holds `value`.
pub(super) fn stored(settings: &Value, field: &str, value: &Value) -> BTreeSet<(String, Cell)> {
    let mut rows = BTreeSet::new();
    if let Some(properties) = mapping::declaration(settings, field).and_then(mapping::nested) {
        nested_rows(&mut rows, field, properties, value);
    } else if let Some(kind) = mapped(settings, field) {
        cells(&mut rows, field, kind, value);
        if let (Some(locale), Some(text)) = (collation::locale(settings, field), value.as_str()) {
            let key = collation::sort_key(locale, text);
            rows.insert((collation::key_field(field), Cell::Text(key)));
        }
    }
    rows
}

/// The rows of one typed value, or of each value in an array.
fn cells(rows: &mut BTreeSet<(String, Cell)>, name: &str, kind: Kind, value: &Value) {
    let values = value
        .as_array()
        .map_or(std::slice::from_ref(value), Vec::as_slice);
    for value in values {
        if let Some(n) = number(kind, value) {
            rows.insert((name.to_owned(), Cell::number(n)));
        }
        if let Some(text) = value.as_str()
            && matches!(kind, Kind::String | Kind::Date)
        {
            rows.insert((name.to_owned(), Cell::Text(text.to_owned())));
        }
    }
}

/// The field name of the rows that pair a nested object's string property `name`, equal to
/// `value`, with its property `other`. They keep two properties of one object together, so
/// "name is color and value is red" is answered within an object, and facets count values
/// per name.
pub(super) fn pair_field(path: &str, name: &str, value: &str, other: &str) -> String {
    let p = mapping::PAIR;
    format!("{path}{p}{name}{p}{value}{p}{other}")
}

/// Rows of a nested field: each typed property of each object under `path.property`, and
/// the pair rows of [`pair_field`].
fn nested_rows(
    rows: &mut BTreeSet<(String, Cell)>,
    path: &str,
    properties: &serde_json::Map<String, Value>,
    value: &Value,
) {
    let objects = value.as_array().map_or(&[][..], Vec::as_slice);
    for object in objects.iter().filter_map(Value::as_object) {
        for (property, declaration) in properties {
            let (Some(kind), Some(value)) = (kind(declaration), object.get(property)) else {
                continue;
            };
            cells(rows, &format!("{path}.{property}"), kind, value);
            let Some(text) = value.as_str().filter(|_| kind == Kind::String) else {
                continue;
            };
            for (other, declaration) in properties {
                if other == property {
                    continue;
                }
                if let (Some(other_kind), Some(value)) =
                    (self::kind(declaration), object.get(other))
                {
                    cells(
                        rows,
                        &pair_field(path, property, text, other),
                        other_kind,
                        value,
                    );
                }
            }
        }
    }
}

/// The typed rows one write batch adds and removes. Rows are applied together in key
/// order: written one document at a time they land all over the table, which cost more
/// than the document writes themselves.
#[derive(Default)]
pub(super) struct Changes {
    rows: BTreeMap<(String, Cell, i64), bool>,
    /// The changed fields that are kept in a facet column, with their columns.
    columns: BTreeMap<String, Column>,
}

impl Changes {
    /// Record that document `rowid` went from its `old` body to its `new` one; `None`
    /// stands for an absent document. Only values that changed become row changes.
    pub(super) fn record(
        &mut self,
        settings: &Value,
        rowid: i64,
        old: Option<&str>,
        new: Option<&str>,
    ) -> Result<()> {
        let old = rows(settings, old)?;
        let new = rows(settings, new)?;
        let removed = old.difference(&new).map(|row| (row, false));
        let added = new.difference(&old).map(|row| (row, true));
        for ((field, cell), insert) in removed.chain(added) {
            if !self.columns.contains_key(field)
                && let Some(column) = column(settings, field)
            {
                self.columns.insert(field.clone(), column);
            }
            // A later write of the same document decides the row's final state.
            self.rows
                .insert((field.clone(), cell.clone(), rowid), insert);
        }
        Ok(())
    }

    /// Write the changes to the field indexes and the facet columns.
    pub(super) fn apply(self, db: &Connection, index: &str) -> Result<()> {
        self.apply_rows(db, index)?;
        if self.columns.is_empty() {
            return Ok(());
        }
        let changed = self
            .rows
            .iter()
            .filter_map(|((field, cell, rowid), insert)| {
                let column = self.columns.get(field)?;
                Some((column, field.as_str(), cell, *rowid, *insert))
            });
        super::columns::apply(db, index, changed)
    }

    fn apply_rows(&self, db: &Connection, index: &str) -> Result<()> {
        for ((field, cell, rowid), insert) in &self.rows {
            let table = cell.table();
            let sql = if *insert {
                format!("INSERT OR IGNORE INTO {table}(idx,field,value,doc) VALUES(?1,?2,?3,?4)")
            } else {
                format!("DELETE FROM {table} WHERE idx=?1 AND field=?2 AND value=?3 AND doc=?4")
            };
            db.prepare_cached(&sql)?
                .execute(params![index, field, cell.sql(), rowid])?;
        }
        Ok(())
    }
}

/// SQLite applies compound operators left to right, so each operand gets its own scope.
fn nested(sql: String) -> String {
    format!("SELECT doc FROM ({sql})")
}

/// The smallest string greater than every string that starts with `prefix`, if any.
pub(super) fn after_prefix(prefix: &str) -> Option<String> {
    let mut chars: Vec<char> = prefix.chars().collect();
    while let Some(last) = chars.pop() {
        let mut next = u32::from(last) + 1;
        if next == 0xD800 {
            next = 0xE000;
        }
        if let Some(c) = char::from_u32(next) {
            chars.push(c);
            return Some(chars.into_iter().collect());
        }
    }
    None
}

/// A SQL query selecting `doc` row IDs that include every document `filter` matches, or
/// `None` when the filter needs a field the index does not hold, or matches so much that
/// reading every document is as good. Parameters are numbered from `params.len() + 1`; `?1`
/// must be the index name.
pub(super) fn candidates(
    filter: &Filter,
    settings: &Value,
    params: &mut Vec<Sql>,
) -> Option<String> {
    select(filter, settings, params, false)
}

/// A SQL query selecting the `doc` row IDs of exactly the documents that an [`exact`]
/// `filter` matches, or `None` when that is every document of the index.
pub(super) fn matching(filter: &Filter, settings: &Value, params: &mut Vec<Sql>) -> Option<String> {
    select(filter, settings, params, true)
}

fn select(
    filter: &Filter,
    settings: &Value,
    params: &mut Vec<Sql>,
    exactly: bool,
) -> Option<String> {
    let start = params.len();
    let sql = lookup(filter, settings, params, exactly);
    if sql.as_deref().is_none_or(|sql| sql == NONE) {
        // A branch that binds nothing keeps later parameter numbers in step.
        params.truncate(start);
    }
    sql
}

const NONE: &str = "SELECT doc FROM loci_field_numbers WHERE 0";

/// Every document of the index, listed from its narrowest index.
const EVERY: &str = "SELECT rowid AS doc FROM loci_documents WHERE idx=?1";

fn numbers(name: &str) -> String {
    format!("SELECT doc FROM loci_field_numbers WHERE idx=?1 AND field={name}")
}

fn strings(name: &str) -> String {
    format!("SELECT doc FROM loci_field_strings WHERE idx=?1 AND field={name}")
}

fn lookup(
    filter: &Filter,
    settings: &Value,
    params: &mut Vec<Sql>,
    exactly: bool,
) -> Option<String> {
    let mut bind = |value: Sql| {
        params.push(value);
        format!("?{}", params.len())
    };
    match filter {
        Filter::Eq { field, value } => {
            let (name, kind) = resolve(settings, field)?;
            let name = bind(Sql::Text(name));
            let mut options = Vec::new();
            if let Some(text) = value.as_str()
                && matches!(kind, Kind::String | Kind::Date)
            {
                let text = bind(Sql::Text(text.into()));
                options.push(format!("{} AND value={text}", strings(&name)));
            }
            if let Some(n) = number(kind, value) {
                let n = bind(Sql::Real(n));
                options.push(format!("{} AND value={n}", numbers(&name)));
            }
            Some(if options.is_empty() {
                NONE.into()
            } else {
                options.join(" UNION ")
            })
        }
        // Most documents carry most fields, so reading every candidate by row ID would cost
        // more than the scan it replaces.
        Filter::Exists { .. } if !exactly => None,
        Filter::Exists { field } => {
            let (name, kind) = resolve(settings, field)?;
            let name = bind(Sql::Text(name));
            Some(if kind == Kind::String {
                strings(&name)
            } else {
                numbers(&name)
            })
        }
        Filter::Prefix { field, value } => {
            let (name, kind) = resolve(settings, field)?;
            if !matches!(kind, Kind::String | Kind::Date) {
                // Numbers and booleans never start with a prefix.
                return Some(NONE.into());
            }
            let name = bind(Sql::Text(name));
            let low = bind(Sql::Text(value.clone()));
            let mut sql = format!("{} AND value>={low}", strings(&name));
            if let Some(high) = after_prefix(value) {
                sql.push_str(&format!(" AND value<{}", bind(Sql::Text(high))));
            }
            Some(sql)
        }
        Filter::Range {
            field,
            gt,
            gte,
            lt,
            lte,
        } => {
            let (name, kind) = resolve(settings, field)?;
            if kind == Kind::Boolean {
                // Range filters compare numbers and strings only.
                return Some(NONE.into());
            }
            let name = bind(Sql::Text(name));
            let mut sql = if kind == Kind::String {
                strings(&name)
            } else {
                numbers(&name)
            };
            for (bound, strict, loose) in [
                (gt, ">", ">="),
                (gte, ">=", ">="),
                (lt, "<", "<="),
                (lte, "<=", "<="),
            ] {
                let Some(bound) = bound else { continue };
                let value = match kind {
                    Kind::String => bound.as_str().map(|s| Sql::Text(s.into())),
                    _ => number(kind, bound).map(Sql::Real),
                };
                let Some(value) = value else {
                    return Some(NONE.into());
                };
                // A strict bound is only safe where the stored value compares like the
                // original: strings, and numbers next to a bound that f64 holds exactly.
                let operator = if exact_bound(kind, bound, matches!(strict, ">" | "<=")) {
                    strict
                } else {
                    loose
                };
                sql.push_str(&format!(" AND value{operator}{}", bind(value)));
            }
            Some(sql)
        }
        Filter::And { filters } => {
            let parts: Vec<_> = filters
                .iter()
                .filter(|f| !(exactly && matches!(f, Filter::Not { .. })))
                .filter_map(|f| select(f, settings, params, exactly))
                .map(nested)
                .collect();
            let mut sql = (!parts.is_empty()).then(|| parts.join(" INTERSECT "));
            if exactly {
                // What the others match, less what each `not` leaves out.
                for filter in filters {
                    let Filter::Not { filter } = filter else {
                        continue;
                    };
                    let Some(out) = select(filter, settings, params, true) else {
                        return Some(NONE.into());
                    };
                    let from = sql.unwrap_or_else(|| EVERY.into());
                    sql = Some(format!("{from} EXCEPT {}", nested(out)));
                }
            }
            sql
        }
        Filter::Or { filters } => {
            let parts = filters
                .iter()
                .map(|f| select(f, settings, params, exactly).map(nested))
                .collect::<Option<Vec<_>>>()?;
            Some(if parts.is_empty() {
                NONE.into()
            } else {
                parts.join(" UNION ")
            })
        }
        Filter::Not { .. } if !exactly => None,
        Filter::Not { filter } => Some(match select(filter, settings, params, true) {
            Some(out) => format!("{EVERY} EXCEPT {}", nested(out)),
            None => NONE.into(),
        }),
        Filter::Nested { path, filter } => {
            if let Some((inner, settings)) = pair_lookup(settings, path, filter) {
                return lookup(&inner, &settings, params, true);
            }
            // Rows of a nested property are stored under `path.property`, without the
            // object they came from, so this selects a superset: every candidate is checked.
            let (inner, settings) = nested_lookup(settings, path, filter)?;
            lookup(&inner, &settings, params, exactly)
        }
    }
}

/// A nested filter of the form "string property `name` equals a value, and a condition on
/// one other property", rewritten over that pair's rows, with settings that type them.
fn pair_lookup(settings: &Value, path: &str, filter: &Filter) -> Option<(Filter, Value)> {
    let properties = mapping::nested(mapping::declaration(settings, path)?)?;
    let Filter::And { filters } = filter else {
        return None;
    };
    let [first, second] = filters.as_slice() else {
        return None;
    };
    let string = |name: &str| {
        properties
            .get(name)
            .and_then(kind)
            .is_some_and(|k| k == Kind::String)
    };
    let pick = |equal: &Filter, other: &Filter| -> Option<(Filter, Value)> {
        let Filter::Eq { field, value } = equal else {
            return None;
        };
        let text = value.as_str()?;
        if !string(field) || field.contains(mapping::PAIR) {
            return None;
        }
        let other_field = match other {
            Filter::Eq { field, .. }
            | Filter::Prefix { field, .. }
            | Filter::Range { field, .. }
            | Filter::Exists { field } => field,
            _ => return None,
        };
        if other_field == field {
            return None;
        }
        let declaration = properties.get(other_field)?;
        if matches!(other, Filter::Exists { .. }) && !single(declaration) {
            return None;
        }
        let name = pair_field(path, field, text, other_field);
        let rewritten = rename(other, &name);
        Some((
            rewritten,
            serde_json::json!({ "mappings": { name: declaration } }),
        ))
    };
    pick(first, second).or_else(|| pick(second, first))
}

/// A leaf filter on another field name.
fn rename(filter: &Filter, name: &str) -> Filter {
    match filter {
        Filter::Eq { value, .. } => Filter::Eq {
            field: name.to_owned(),
            value: value.clone(),
        },
        Filter::Prefix { value, .. } => Filter::Prefix {
            field: name.to_owned(),
            value: value.clone(),
        },
        Filter::Range {
            gt, gte, lt, lte, ..
        } => Filter::Range {
            field: name.to_owned(),
            gt: gt.clone(),
            gte: gte.clone(),
            lt: lt.clone(),
            lte: lte.clone(),
        },
        Filter::Exists { .. } => Filter::Exists {
            field: name.to_owned(),
        },
        other => other.clone(),
    }
}

/// A nested filter rewritten over the `path.property` rows, with settings that type them.
fn nested_lookup(settings: &Value, path: &str, filter: &Filter) -> Option<(Filter, Value)> {
    let properties = mapping::nested(mapping::declaration(settings, path)?)?;
    let mappings: serde_json::Map<String, Value> = properties
        .iter()
        .map(|(name, declaration)| (format!("{path}.{name}"), declaration.clone()))
        .collect();
    Some((
        prefixed(filter, path),
        serde_json::json!({ "mappings": mappings }),
    ))
}

/// `filter` with every field it names moved under `path.`.
fn prefixed(filter: &Filter, path: &str) -> Filter {
    let name = |field: &str| format!("{path}.{field}");
    match filter {
        Filter::Eq { field, value } => Filter::Eq {
            field: name(field),
            value: value.clone(),
        },
        Filter::Exists { field } => Filter::Exists { field: name(field) },
        Filter::Prefix { field, value } => Filter::Prefix {
            field: name(field),
            value: value.clone(),
        },
        Filter::Range {
            field,
            gt,
            gte,
            lt,
            lte,
        } => Filter::Range {
            field: name(field),
            gt: gt.clone(),
            gte: gte.clone(),
            lt: lt.clone(),
            lte: lte.clone(),
        },
        Filter::And { filters } => Filter::And {
            filters: filters.iter().map(|f| prefixed(f, path)).collect(),
        },
        Filter::Or { filters } => Filter::Or {
            filters: filters.iter().map(|f| prefixed(f, path)).collect(),
        },
        Filter::Not { filter } => Filter::Not {
            filter: Box::new(prefixed(filter, path)),
        },
        Filter::Nested { .. } => filter.clone(),
    }
}

/// Integers up to 2^53 are the numbers an `f64` holds exactly, with every neighbour.
const EXACT_INTEGER: f64 = 9_007_199_254_740_992.0;

/// Whether comparing stored values with `bound` gives the answer [`Filter::matches`] gives;
/// `within` tells that the comparison separates values equal to the bound from later ones.
/// Mappings type every value on write, so a stored number came from a JSON number, and
/// below 2^53 its `f64` orders against `bound` as the number itself does.
fn exact_bound(kind: Kind, bound: &Value, within: bool) -> bool {
    match kind {
        Kind::String | Kind::Boolean => true,
        Kind::Number => bound.as_f64().is_some_and(|n| n.abs() < EXACT_INTEGER),
        // The index keeps whole seconds, cut towards 1970, so a whole second after it
        // separates the stored values as it does the dates, but not `within` that second.
        Kind::Date => !within && whole_second(bound).is_some_and(|second| second > 0),
    }
}

/// Whether a field holds one value, so that a document has it exactly when a row does: an
/// empty list exists and has no row.
fn single(declaration: &Value) -> bool {
    mapping::kind(declaration).is_ok_and(|(_, array)| !array)
}

/// Whether [`candidates`] for `filter` holds exactly the documents it matches, so counts
/// and listings can read the index without checking each document's body. Mappings check
/// every value's type on write, which is what makes a stored row stand for a match.
pub(super) fn exact(filter: &Filter, settings: &Value) -> bool {
    match filter {
        Filter::Eq { field, value } => resolve(settings, field).is_some_and(|(_, kind)| {
            match kind {
                Kind::String | Kind::Boolean => true,
                // A value of another type matches nothing, and the lookup selects nothing.
                Kind::Number => !value.is_number() || exact_bound(kind, value, true),
                Kind::Date => false,
            }
        }),
        Filter::Prefix { field, .. } => resolve(settings, field).is_some(),
        Filter::Range {
            field,
            gt,
            gte,
            lt,
            lte,
        } => resolve(settings, field).is_some_and(|(_, kind)| {
            [(gt, true), (gte, false), (lt, false), (lte, true)]
                .into_iter()
                .filter_map(|(bound, within)| Some((bound.as_ref()?, within)))
                .all(|(bound, within)| {
                    // A bound of another type matches nothing.
                    exact_bound(kind, bound, within)
                        || match kind {
                            Kind::Date => number(kind, bound).is_none(),
                            _ => !bound.is_number(),
                        }
                })
        }),
        Filter::Exists { field } => resolve(settings, field)
            .and_then(|(name, _)| mapping::declaration(settings, &name))
            .is_some_and(single),
        Filter::Not { filter } => exact(filter, settings),
        Filter::And { filters } | Filter::Or { filters } => {
            filters.iter().all(|f| exact(f, settings))
        }
        Filter::Nested { path, filter } => {
            // One condition needs no object identity; a pair is answered within an object.
            if let Some((inner, settings)) = pair_lookup(settings, path, filter) {
                return exact(&inner, &settings);
            }
            matches!(
                filter.as_ref(),
                Filter::Eq { .. }
                    | Filter::Prefix { .. }
                    | Filter::Range { .. }
                    | Filter::Exists { .. }
            ) && nested_lookup(settings, path, filter)
                .is_some_and(|(inner, settings)| exact(&inner, &settings))
        }
    }
}

/// How a facet reads its buckets from the index.
#[derive(Clone, Copy)]
pub(super) enum FacetValues {
    Text,
    Boolean,
    /// Stored as `f64`, exact while every value stays below 2^53.
    Integer,
    /// Like an integer, but may have a fraction; see [`one_number`].
    Number,
    /// Strings as they were written, beside whole seconds. A date given as a number has no
    /// string.
    Date,
}

/// The number that a facet counts `value` under: `2` and `2.0` are one, `2`. A number too
/// large for `f64` to hold exactly stays as it is written.
pub(super) fn one_number(value: &Value) -> Value {
    match value.as_f64() {
        Some(number) if number.abs() < EXACT_INTEGER => facet_number(number),
        _ => value.clone(),
    }
}

fn facet_number(number: f64) -> Value {
    if number.fract() == 0.0 {
        Value::from(number as i64)
    } else {
        Value::from(number)
    }
}

/// Whether a facet on `key` counts numbers by value, not by how they are written.
pub(super) fn counts_numbers(settings: &Value, key: &str) -> bool {
    facet_table(settings, key).is_some_and(|(.., values)| matches!(values, FacetValues::Number))
}

/// The table and stored field name that hold `key`'s facet values, when stored rows give
/// the buckets the scan gives. A list of dates may hold two spellings of one second, so its
/// rows do not tell whether every date has a string.
pub(super) fn facet_table(
    settings: &Value,
    key: &str,
) -> Option<(String, &'static str, FacetValues)> {
    let (name, kind) = resolve(settings, key)?;
    let (declared, array) = mapping::kind(mapping::declaration(settings, &name)?).ok()?;
    Some(match (kind, declared) {
        (Kind::String, _) => (name, "loci_field_strings", FacetValues::Text),
        (Kind::Boolean, _) => (name, "loci_field_numbers", FacetValues::Boolean),
        (Kind::Number, "integer") => (name, "loci_field_numbers", FacetValues::Integer),
        (Kind::Number, _) => (name, "loci_field_numbers", FacetValues::Number),
        (Kind::Date, _) if !array => (name, "loci_field_strings", FacetValues::Date),
        (Kind::Date, _) => return None,
    })
}

/// The facet column that holds the rows of a stored field.
pub(super) struct Column {
    pub(super) name: String,
    /// Which of a nested column's names the rows count values of.
    label: Option<String>,
}

impl Column {
    /// Whether the rows of many fields share the column.
    pub(super) fn nested(&self) -> bool {
        self.label.is_some()
    }

    /// A cell of the field as the column stores it.
    pub(super) fn value(&self, cell: &Cell) -> Sql {
        let Some(label) = &self.label else {
            return cell.sql();
        };
        let mut value = labelled(label);
        match cell {
            Cell::Text(text) => value.push_str(text),
            Cell::Number(key) => value.push_str(&format!("{key:016x}")),
        }
        Sql::Text(value)
    }
}

/// How a nested column's values for the name `label` start. The length keeps a name from
/// being taken for the start of a longer one.
pub(super) fn labelled(label: &str) -> String {
    format!("{}{}{label}", label.len(), mapping::PAIR)
}

/// The name and the cell that a value of a nested column stands for.
pub(super) fn unlabelled(value: &str, numbers: bool) -> Option<(&str, Cell)> {
    let (length, rest) = value.split_once(mapping::PAIR)?;
    let (label, cell) = rest.split_at_checked(length.parse().ok()?)?;
    Some((
        label,
        if numbers {
            Cell::Number(u64::from_str_radix(cell, 16).ok()?)
        } else {
            Cell::Text(cell.to_owned())
        },
    ))
}

/// The name of the column with the values of property `value` per value of property `name`.
pub(super) fn nested_column(path: &str, name: &str, value: &str) -> String {
    let p = mapping::PAIR;
    format!("{path}{p}{name}{p}{p}{value}")
}

/// The facet column of the stored field `field`, if it has one: its own, or for the rows of
/// [`pair_field`] the one all names share.
pub(super) fn column(settings: &Value, field: &str) -> Option<Column> {
    if has_column(settings, field) {
        return Some(Column {
            name: field.to_owned(),
            label: None,
        });
    }
    let (path, rest) = field.split_once(mapping::PAIR)?;
    let (name, rest) = rest.split_once(mapping::PAIR)?;
    let (label, value) = rest.rsplit_once(mapping::PAIR)?;
    nested_facet_table(settings, path, name, value)?;
    Some(Column {
        name: nested_column(path, name, value),
        label: Some(label.to_owned()),
    })
}

/// Whether the values stored under the name `field` also have a facet column. Text fields
/// have none: their values are long and mostly distinct.
pub(super) fn has_column(settings: &Value, field: &str) -> bool {
    // A pattern may match the name of rows derived from a field, which no facet reads.
    !field.contains(mapping::PAIR)
        && mapping::declaration(settings, field)
            .and_then(|declaration| mapping::kind(declaration).ok())
            .is_some_and(|(kind, _)| matches!(kind, "keyword" | "boolean" | "integer"))
}

/// The facet table of `key` when every document holds at most one value there, so its
/// stored rows also identify each document's group. Groups tell `2` from `2.0`, which the
/// rows of a number do not, and dates by their spelling.
pub(super) fn group_table(
    settings: &Value,
    key: &str,
) -> Option<(String, &'static str, FacetValues)> {
    let found = facet_table(settings, key)?;
    let (_, array) = mapping::kind(mapping::declaration(settings, &found.0)?).ok()?;
    (!array && !matches!(found.2, FacetValues::Number | FacetValues::Date)).then_some(found)
}

/// The table holding a nested facet's pair rows, how to read their values, and the field
/// name range they occupy: from `path␁name␁` up to, not including, `path␁name␂`. A row
/// belongs to the facet when its field name also ends in `␁value`.
pub(super) fn nested_facet_table(
    settings: &Value,
    path: &str,
    name: &str,
    value: &str,
) -> Option<(&'static str, FacetValues, String, String, String)> {
    let properties = mapping::nested(mapping::declaration(settings, path)?)?;
    if kind(properties.get(name)?)? != Kind::String || name == value {
        return None;
    }
    let declaration = properties.get(value)?;
    let (declared, _) = mapping::kind(declaration).ok()?;
    let (table, values) = match (kind(declaration)?, declared) {
        (Kind::String, _) => ("loci_field_strings", FacetValues::Text),
        (Kind::Boolean, _) => ("loci_field_numbers", FacetValues::Boolean),
        (Kind::Number, "integer") => ("loci_field_numbers", FacetValues::Integer),
        _ => return None,
    };
    let p = mapping::PAIR;
    Some((
        table,
        values,
        format!("{path}{p}{name}{p}"),
        format!("{path}{p}{name}\u{2}"),
        format!("{p}{value}"),
    ))
}

/// The bound beyond which a stored integer may stand for more than one value.
pub(super) const FACET_INTEGER_LIMIT: f64 = EXACT_INTEGER;

/// Whether documents that share the stored sort key `key` of `field` compare equal by it:
/// a date keeps whole seconds and a large number loses digits.
pub(super) fn tied(settings: &Value, field: &str, key: &Sql) -> bool {
    let Sql::Real(number) = key else {
        return true;
    };
    number.abs() < EXACT_INTEGER
        && resolve(settings, field).is_some_and(|(_, kind)| kind != Kind::Date)
}

/// The table that orders a sort on `key`, and the field name its rows carry, when every
/// document holds at most one typed value there. A collated field is ordered by the rows of
/// its sort keys. Arrays and unmapped fields return `None`.
pub(super) fn sort_table(settings: &Value, key: &str) -> Option<(String, &'static str)> {
    let (name, kind) = resolve(settings, key)?;
    let (_, array) = mapping::kind(mapping::declaration(settings, &name)?).ok()?;
    if array {
        return None;
    }
    let name = match collation::locale(settings, &name) {
        Some(_) => collation::key_field(&name),
        None => name,
    };
    Some((
        name,
        if kind == Kind::String {
            "loci_field_strings"
        } else {
            "loci_field_numbers"
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::{Cell, after_prefix, rows};
    use crate::store::{Catalog, Document, Filter, Mutation};
    use serde_json::{Value, json};
    use std::collections::BTreeSet;

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn one_in(&mut self, n: u64) -> bool {
            self.next().is_multiple_of(n)
        }

        fn pick<T: Clone>(&mut self, items: &[T]) -> T {
            items[(self.next() % items.len() as u64) as usize].clone()
        }
    }

    fn numbers() -> Vec<Value> {
        vec![
            json!(0),
            json!(-0.0),
            json!(1),
            json!(-1),
            json!(0.5),
            json!(2.0),
            json!(9007199254740993u64),
            json!(9007199254740992u64),
            json!(u64::MAX),
            json!(i64::MIN),
            json!(1e300),
        ]
    }

    fn dates() -> Vec<Value> {
        vec![
            json!(0),
            json!(1),
            json!(-1),
            json!("1970-01-01T00:00:00Z"),
            json!("1970-01-01T00:00:00.5Z"),
            json!("1970-01-01T00:00:01.5Z"),
            json!("1969-12-31T23:59:59.5Z"),
            json!("2026-12-08T10:00:00+02:00"),
            json!(1_796_724_000),
        ]
    }

    fn words() -> Vec<Value> {
        [
            "",
            "a",
            "ab",
            "abc",
            "b",
            "B",
            "é",
            "\u{10FFFF}",
            "a\u{10FFFF}",
        ]
        .into_iter()
        .map(Value::from)
        .collect()
    }

    fn filter(random: &mut Random, depth: u32) -> Filter {
        let fields = [
            "price",
            "fields.price",
            "tags",
            "when",
            "open",
            "loose",
            "id",
            "stock.a",
            "fields.stock.b",
            "stock",
        ];
        let field = random.pick(&fields).to_string();
        // Mostly values of the field's own type, so bounds land next to stored values.
        let own = match field.as_str() {
            "price" | "fields.price" | "stock.a" | "fields.stock.b" => 0,
            "when" => 1,
            "open" => 3,
            _ => 2,
        };
        let any = |random: &mut Random| match if random.one_in(4) {
            random.next() % 4
        } else {
            own
        } {
            0 => random.pick(&numbers()),
            1 => random.pick(&dates()),
            2 => random.pick(&words()),
            _ => Value::Bool(random.one_in(2)),
        };
        let bound = |random: &mut Random| (random.one_in(2)).then(|| any(random));
        match random.next() % if depth == 0 { 4 } else { 7 } {
            0 => Filter::Eq {
                value: any(random),
                field,
            },
            1 => Filter::Exists { field },
            2 => Filter::Prefix {
                value: random.pick(&words()).as_str().unwrap().to_owned(),
                field,
            },
            3 => Filter::Range {
                field,
                gt: bound(random),
                gte: bound(random),
                lt: bound(random),
                lte: bound(random),
            },
            4 => Filter::And {
                filters: (0..random.next() % 3)
                    .map(|_| filter(random, depth - 1))
                    .collect(),
            },
            5 => Filter::Or {
                filters: (0..random.next() % 3)
                    .map(|_| filter(random, depth - 1))
                    .collect(),
            },
            _ => Filter::Not {
                filter: Box::new(filter(random, depth - 1)),
            },
        }
    }

    type Rows = BTreeSet<(i64, String, Cell)>;

    /// Every typed row the catalog holds.
    fn stored(path: &std::path::Path) -> anyhow::Result<Rows> {
        let db = rusqlite::Connection::open(path)?;
        crate::store::columns::verify(&db, "items")?;
        let mut rows = Rows::new();
        let mut numbers = db.prepare("SELECT doc, field, value FROM loci_field_numbers")?;
        for row in numbers.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, f64>(2)?)))? {
            let (doc, field, value) = row?;
            rows.insert((doc, field, Cell::Number(super::sortable(value))));
        }
        let mut strings = db.prepare("SELECT doc, field, value FROM loci_field_strings")?;
        for row in strings.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))? {
            let (doc, field, value) = row?;
            rows.insert((doc, field, Cell::Text(value)));
        }
        Ok(rows)
    }

    /// The typed rows the current documents call for.
    fn rebuilt(path: &std::path::Path, settings: &Value) -> anyhow::Result<Rows> {
        let db = rusqlite::Connection::open(path)?;
        let mut documents = db.prepare("SELECT rowid, body FROM loci_documents")?;
        let mut expected = Rows::new();
        for row in documents.query_map([], |r| Ok((r.get(0)?, r.get::<_, String>(1)?)))? {
            let (doc, body) = row?;
            for (field, cell) in rows(settings, Some(&body))? {
                expected.insert((doc, field, cell));
            }
        }
        Ok(expected)
    }

    #[test]
    fn indexed_filters_return_what_a_full_scan_returns() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("catalog.sqlite");
        let catalog = Catalog::open(&path)?;
        let settings = json!({"mappings":{
            "price":"number",
            "tags":"keyword[]",
            "when":"date",
            "open":"boolean",
            "stock.*":"number",
        }});
        catalog.create_index_with_settings("items", &settings)?;
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        // The second round rewrites a third of the documents and deletes a tenth, so rows
        // are diffed against an earlier body instead of written fresh.
        let mut exact_checked = 0;
        for round in 1..=2 {
            let mut mutations = Vec::new();
            for n in 0..300 {
                let id = format!("d{n:03}");
                if round == 2 && random.one_in(10) {
                    mutations.push(Mutation::Delete { id });
                    continue;
                }
                if round == 2 && !random.one_in(3) {
                    continue;
                }
                let mut fields = serde_json::Map::new();
                if !random.one_in(5) {
                    fields.insert("price".into(), random.pick(&numbers()));
                }
                if !random.one_in(5) {
                    let tags = (0..random.next() % 3)
                        .map(|_| random.pick(&words()))
                        .collect();
                    fields.insert("tags".into(), Value::Array(tags));
                }
                if !random.one_in(5) {
                    fields.insert("when".into(), random.pick(&dates()));
                }
                if !random.one_in(5) {
                    fields.insert("open".into(), Value::Bool(random.one_in(2)));
                }
                // Typed only by the `stock.*` pattern.
                for location in ["stock.a", "stock.b"] {
                    if !random.one_in(3) {
                        fields.insert(location.into(), random.pick(&numbers()));
                    }
                }
                if !random.one_in(2) {
                    fields.insert("loose".into(), random.pick(&words()));
                }
                mutations.push(Mutation::Upsert {
                    document: Document {
                        id,
                        revision: round.to_string(),
                        text: String::new(),
                        fields: fields.into_iter().collect(),
                        readers: Vec::new(),
                        embed: true,
                    },
                });
            }
            catalog.bulk("items", &mutations)?;
            assert_eq!(stored(&path)?, rebuilt(&path, &settings)?);
            let snapshot = catalog.snapshot("items")?;
            let counter = rusqlite::Connection::open(&path)?;
            let mut documents = Vec::new();
            snapshot.visit_documents(&[], |d| {
                documents.push(d);
                Ok(())
            })?;
            for _ in 0..2000 {
                let filter = filter(&mut random, 2);
                let indexed: Vec<_> = snapshot
                    .eligible(Some(&filter), &[])?
                    .into_iter()
                    .map(|d| d.id)
                    .collect();
                let scanned: Vec<_> = documents
                    .iter()
                    .filter(|d| filter.matches(d, &settings))
                    .map(|d| d.id.clone())
                    .collect();
                assert_eq!(indexed, scanned, "{}", serde_json::to_string(&filter)?);
                if super::exact(&filter, &settings) {
                    let mut params = vec![rusqlite::types::Value::Text("items".into())];
                    if let Some(sql) = super::matching(&filter, &settings, &mut params) {
                        let count: usize = counter.query_row(
                            &format!(
                                "SELECT count(DISTINCT doc) FROM ({sql}) WHERE ?1 IS NOT NULL"
                            ),
                            rusqlite::params_from_iter(&params),
                            |r| r.get(0),
                        )?;
                        exact_checked += 1;
                        assert_eq!(
                            count,
                            scanned.len(),
                            "exact {}",
                            serde_json::to_string(&filter)?
                        );
                    }
                }
            }
        }
        assert!(
            exact_checked > 500,
            "only {exact_checked} exact filters checked"
        );
        Ok(())
    }

    #[test]
    fn candidates_hold_only_matching_rows_for_indexable_filters() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("catalog.sqlite");
        let catalog = Catalog::open(&path)?;
        let settings = json!({"mappings":{"price":"integer","tags":"keyword[]"}});
        catalog.create_index_with_settings("items", &settings)?;
        let rows = [
            json!({"price":1,"tags":["a"]}),
            json!({"price":5,"tags":["a","b"]}),
            json!({"price":9,"tags":[]}),
            json!({"tags":["b"]}),
        ];
        let mutations: Vec<_> = rows
            .into_iter()
            .enumerate()
            .map(|(n, fields)| Mutation::Upsert {
                document: Document {
                    id: format!("d{n}"),
                    revision: "1".into(),
                    text: String::new(),
                    fields: serde_json::from_value(fields).unwrap(),
                    readers: Vec::new(),
                    embed: true,
                },
            })
            .collect();
        catalog.bulk("items", &mutations)?;
        let db = rusqlite::Connection::open(&path)?;
        let count = |filter: Value| -> anyhow::Result<Option<i64>> {
            let filter: Filter = serde_json::from_value(filter)?;
            let mut params = vec![rusqlite::types::Value::Text("items".into())];
            let Some(sql) = super::candidates(&filter, &settings, &mut params) else {
                return Ok(None);
            };
            let sql = format!("SELECT count(DISTINCT doc) FROM ({sql})");
            Ok(Some(db.query_row(
                &sql,
                rusqlite::params_from_iter(params),
                |r| r.get(0),
            )?))
        };
        let tag = |t: &str| json!({"op":"eq","field":"tags","value":t});
        let cheap = json!({"op":"range","field":"price","gte":2,"lte":9});
        assert_eq!(count(tag("a"))?, Some(2));
        assert_eq!(count(cheap.clone())?, Some(2));
        assert_eq!(count(json!({"op":"exists","field":"price"}))?, None);
        assert_eq!(
            count(json!({"op":"prefix","field":"tags","value":"b"}))?,
            Some(2)
        );
        assert_eq!(
            count(json!({"op":"and","filters":[tag("a"), cheap.clone()]}))?,
            Some(1)
        );
        assert_eq!(
            count(
                json!({"op":"or","filters":[tag("b"), {"op":"and","filters":[tag("a"), cheap]}]})
            )?,
            Some(2)
        );
        assert_eq!(count(json!({"op":"not","filter":tag("a")}))?, None);
        assert_eq!(count(json!({"op":"eq","field":"loose","value":"a"}))?, None);
        Ok(())
    }

    #[test]
    fn a_batch_that_writes_a_document_twice_keeps_the_last_version() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("catalog.sqlite");
        let catalog = Catalog::open(&path)?;
        let settings = json!({"mappings":{"tags":"keyword[]"}});
        catalog.create_index_with_settings("items", &settings)?;
        let version = |id: &str, revision: &str, tags: Value| Mutation::Upsert {
            document: Document {
                id: id.into(),
                revision: revision.into(),
                text: String::new(),
                fields: [("tags".to_owned(), tags)].into_iter().collect(),
                readers: Vec::new(),
                embed: true,
            },
        };
        catalog.bulk(
            "items",
            &[
                version("a", "1", json!(["x"])),
                version("b", "1", json!(["x"])),
            ],
        )?;
        catalog.bulk(
            "items",
            &[
                version("a", "2", json!(["y"])),
                version("a", "3", json!(["x", "z"])),
                Mutation::Delete { id: "b".into() },
                version("b", "2", json!(["y"])),
            ],
        )?;
        assert_eq!(stored(&path)?, rebuilt(&path, &settings)?);
        assert_eq!(stored(&path)?.len(), 3);
        Ok(())
    }

    #[test]
    fn opening_an_older_catalog_indexes_the_documents_it_holds() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("catalog.sqlite");
        let catalog = Catalog::open(&path)?;
        catalog.create_index_with_settings("items", &json!({"mappings":{"sku":"keyword"}}))?;
        let document = Document {
            id: "a".into(),
            revision: "1".into(),
            text: String::new(),
            fields: [("sku".to_owned(), json!("X-1"))].into_iter().collect(),
            readers: Vec::new(),
            embed: true,
        };
        catalog.bulk("items", &[Mutation::Upsert { document }])?;
        rusqlite::Connection::open(&path)?
            .execute_batch("DROP TABLE loci_field_numbers; DROP TABLE loci_field_strings;")?;
        let catalog = Catalog::open(&path)?;
        let rows: i64 = rusqlite::Connection::open(&path)?.query_row(
            "SELECT count(*) FROM loci_field_strings WHERE value='X-1'",
            [],
            |r| r.get(0),
        )?;
        assert_eq!(rows, 1);
        let filter = Filter::Eq {
            field: "sku".into(),
            value: json!("X-1"),
        };
        let found = catalog.snapshot("items")?.eligible(Some(&filter), &[])?;
        assert_eq!(found.len(), 1);
        Ok(())
    }

    #[test]
    fn sortable_numbers_keep_numeric_order_and_round_trip() {
        let numbers = [
            f64::MIN,
            -1e300,
            -2.0,
            -0.5,
            0.0,
            1e-300,
            0.5,
            2.0,
            f64::MAX,
        ];
        for pair in numbers.windows(2) {
            assert!(super::sortable(pair[0]) < super::sortable(pair[1]));
        }
        for n in numbers {
            assert_eq!(super::unsortable(super::sortable(n)).to_bits(), n.to_bits());
        }
    }

    #[test]
    fn the_prefix_bound_follows_every_extension() {
        assert_eq!(after_prefix("ab").as_deref(), Some("ac"));
        assert_eq!(after_prefix("a\u{10FFFF}").as_deref(), Some("b"));
        assert_eq!(after_prefix("\u{D7FF}").as_deref(), Some("\u{E000}"));
        assert_eq!(after_prefix(""), None);
        assert_eq!(after_prefix("\u{10FFFF}"), None);
    }
}
