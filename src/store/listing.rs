//! Listings answered from the typed field indexes: a search with no text whose filter the
//! indexes answer exactly ([`fields::exact`]). The total is a count over index rows, and a
//! page walks the sort field's index in value order, or the documents' names in ID order,
//! and decodes only the documents on the page. Everything else falls back to the scan in
//! [`Snapshot::search`].
//!
//! The index keeps numbers as `f64` and dates as whole seconds, so two documents can share
//! a stored key yet differ in the original value. The walk therefore groups rows by stored
//! key, which orders groups correctly because both conversions are monotone, and orders each
//! group with the same comparator as the scan.
use super::columns::Labels;
use super::fields;
use super::fields::FacetValues;
use super::query::{
    Bucket, Direction, Filter, Group, NestedFacet, SearchPage, SearchRequest, Sort, bucket_order,
    compare_hits, group_key, group_page,
};
use super::tally::{Facet, Matches, Members, partial};
use super::{Document, Snapshot};
use anyhow::{Result, ensure};
use rusqlite::params_from_iter;
use rusqlite::types::Value as Sql;
use serde_json::Value;
use std::collections::BTreeMap;
use std::ops::Range;

/// How a listing orders its documents.
enum Order {
    /// By document ID.
    Id(Direction),
    /// By the first sort key's index table, then the full comparator within equal keys.
    Field { name: String, table: &'static str },
}

/// The parts of a request the index path can answer, or `None` to scan instead.
struct Plan {
    order: Order,
}

/// `filter` and every facet filter but `except`'s, as one filter, or `None` for none.
fn combined(request: &SearchRequest, except: Option<&str>) -> Option<Filter> {
    let filters: Vec<Filter> = request
        .filter
        .iter()
        .chain(
            request
                .facet_filters
                .iter()
                .filter(|(key, _)| Some(key.as_str()) != except)
                .map(|(_, filter)| filter),
        )
        .cloned()
        .collect();
    match filters.len() {
        0 => None,
        1 => filters.into_iter().next(),
        _ => Some(Filter::And { filters }),
    }
}

/// The readable matches of one filter: the SQL that lists their row IDs (`None` for every
/// document of an open index), how a query on `d` keeps to them, and their count.
pub(super) struct Selection {
    pub(super) candidates: Option<String>,
    restrict: String,
    scope: &'static str,
    access: &'static str,
    pub(super) params: Vec<Sql>,
    pub(super) total: usize,
}

fn plan(request: &SearchRequest, settings: &Value) -> Result<Option<Plan>> {
    if !request.text.trim().is_empty()
        || request.cursor.is_some()
        || request.nested_facets.iter().any(|spec| {
            fields::nested_facet_table(settings, &spec.path, &spec.name, &spec.value).is_none()
        })
        || request
            .group
            .as_ref()
            .is_some_and(|g| fields::group_table(settings, &g.field).is_none())
        || !request.aggregations.is_empty()
        || request
            .facets
            .iter()
            .any(|key| fields::facet_table(settings, key).is_none())
    {
        return Ok(None);
    }
    if request
        .filter
        .iter()
        .chain(request.facet_filters.values())
        .any(|filter| !fields::exact(filter, settings))
    {
        return Ok(None);
    }
    let order = match request.sort.as_slice() {
        [] => Order::Id(Direction::Asc),
        // IDs are unique, so later keys never decide.
        [first, ..] if first.field == "id" => Order::Id(first.direction),
        [first, ..] => match fields::sort_table(settings, &first.field) {
            Some((name, table)) => Order::Field { name, table },
            None => return Ok(None),
        },
    };
    Ok(Some(Plan { order }))
}

/// A grouped page: hits, their inner hits, and the number of groups.
type GroupedPage = (Vec<Document>, BTreeMap<String, Vec<Document>>, usize);

/// The readable matches of a listing and how queries select them.
#[derive(Clone, Copy)]
struct Rows<'a> {
    candidates: Option<&'a str>,
    restrict: &'a str,
    scope: &'a str,
    access: &'a str,
    params: &'a [Sql],
    total: usize,
}

/// A request's field name as stored in `fields`.
fn name_of(key: &str) -> String {
    key.strip_prefix("fields.").unwrap_or(key).to_owned()
}

/// What a walk through a sort index found.
struct Walked {
    /// Row IDs of the matches that share a stored key, with the position of each group's
    /// first match; only the groups that reach into the page.
    groups: Vec<(Sql, usize, Vec<i64>)>,
    /// How many matches the walk passed.
    seen: usize,
}

/// Up to this many matches can be read and sorted when walking the sort index takes too
/// long; few in tests, so that they also reach the walks used beyond it.
const SMALL: usize = if cfg!(test) { 100 } else { 3_000 };

/// A walk is given up after this many index rows per match without filling the page. Reading
/// a match's sort fields costs about ten times that, so a failed walk adds little.
const ROWS_PER_MATCH: usize = 4;

/// The same for a walk in ID order, since reading a match's ID costs less.
const ROWS_PER_ID: usize = 2;

/// A walk that filled the page may take this many times longer to finish the group of equal
/// keys the page ends in.
const PATIENCE: usize = 4;

/// Reading a document's sort fields costs about as much as walking this many index rows.
const ROWS_PER_DOCUMENT: usize = 64;

/// The same rule as [`super::ACCESS`], with the index's default visibility resolved once
/// instead of per row. Reader lists are stored sorted, so an empty one is exactly `[]`.
fn public(settings: &Value) -> bool {
    settings.get("default_visibility").and_then(Value::as_str) != Some("private")
}

fn access(settings: &Value, principals: &[String]) -> &'static str {
    match (public(settings), principals.is_empty()) {
        (true, true) => " AND d.readers='[]' AND ?2 IS NOT NULL",
        (true, false) => {
            " AND (d.readers='[]' OR EXISTS (SELECT 1 FROM json_each(d.readers) AS grantee
                JOIN json_each(?2) AS principal ON principal.value=grantee.value))"
        }
        // ?2 stays bound, so every variant takes the same parameters.
        (false, true) => " AND ?2 IS NULL",
        (false, false) => {
            " AND EXISTS (SELECT 1 FROM json_each(d.readers) AS grantee
                JOIN json_each(?2) AS principal ON principal.value=grantee.value)"
        }
    }
}

/// Decodes as much of a document as a sort compares.
struct SortKeys<'a> {
    names: Vec<&'a str>,
    /// The sort compares a part that [`partial`] leaves out.
    whole: bool,
}

impl<'a> SortKeys<'a> {
    fn new(sort: &'a [Sort]) -> Self {
        Self {
            names: sort
                .iter()
                .map(|key| key.field.strip_prefix("fields.").unwrap_or(&key.field))
                .collect(),
            whole: sort
                .iter()
                .any(|key| matches!(key.field.as_str(), "revision" | "text")),
        }
    }

    fn decode(&self, body: &str) -> Result<Document> {
        if self.whole {
            Ok(serde_json::from_str(body)?)
        } else {
            partial(body, &self.names)
        }
    }
}

/// The row IDs of `documents` in the order of `sort`.
fn in_order(mut documents: Vec<(i64, Document)>, sort: &[Sort], settings: &Value) -> Vec<i64> {
    documents.sort_by(|(_, a), (_, b)| compare_hits(a, b, sort, settings));
    documents.into_iter().map(|(rowid, _)| rowid).collect()
}

impl Snapshot {
    /// Whether every document is readable by everyone: the index is public and no document
    /// names readers. Then counts and the sort walk never need the documents table.
    pub(super) fn open(&self, settings: &Value) -> Result<bool> {
        Ok(public(settings)
            && self.db.query_row(
                // Two ranges instead of `<>`, so the readers index is probed, not
                // scanned. A stored list that names a reader sorts below `[]`.
                "SELECT NOT EXISTS (SELECT 1 FROM loci_documents WHERE idx=?1 AND readers<'[]')
                    AND NOT EXISTS (SELECT 1 FROM loci_documents WHERE idx=?1 AND readers>'[]')",
                [&self.index],
                |r| r.get::<_, bool>(0),
            )?)
    }

    /// The page for `request` from the field indexes, or `None` when it needs the scan.
    pub(super) fn listing(
        &self,
        request: &SearchRequest,
        principals: &[String],
        settings: &Value,
    ) -> Result<Option<SearchPage>> {
        let Some(Plan { order }) = plan(request, settings)? else {
            return Ok(None);
        };
        let readers = principals;
        let principals = Sql::Text(serde_json::to_string(principals)?);
        // Every document is readable by everyone: the index is public and no document
        // names readers. Then counts and the sort walk never need the documents table.
        let open = self.open(settings)?;
        let Some(hits) = self.select(
            "loci_listing",
            combined(request, None).as_ref(),
            settings,
            (readers, &principals),
            open,
        )?
        else {
            return Ok(None);
        };
        let Selection {
            candidates,
            restrict,
            scope,
            access,
            params,
            total,
        } = self.reuse(&hits);
        let counted = !request.facets.is_empty() || !request.nested_facets.is_empty();
        let matches = if counted { self.matches(&hits)? } else { None };
        let mut facets = BTreeMap::new();
        for key in &request.facets {
            let own;
            let matches = if request.facet_filters.contains_key(key) {
                let Some(selection) = self.select(
                    "loci_facet",
                    combined(request, Some(key)).as_ref(),
                    settings,
                    (readers, &principals),
                    open,
                )?
                else {
                    return Ok(None);
                };
                own = self.matches(&selection)?;
                own.as_ref()
            } else {
                matches.as_ref()
            };
            let Some(buckets) = self.facet(key, settings, matches)? else {
                return Ok(None);
            };
            facets.insert(key.clone(), buckets);
        }
        let mut nested_facets = BTreeMap::new();
        for spec in &request.nested_facets {
            ensure!(
                !nested_facets.contains_key(&spec.path),
                "one nested facet per path"
            );
            let Some(mut names) = self.nested_facet(spec, settings, matches.as_ref(), None)? else {
                return Ok(None);
            };
            for key in request.facet_filters.keys() {
                let Some(name) = key
                    .strip_prefix(&spec.path)
                    .and_then(|rest| rest.strip_prefix(':'))
                else {
                    continue;
                };
                let Some(selection) = self.select(
                    "loci_facet",
                    combined(request, Some(key)).as_ref(),
                    settings,
                    (readers, &principals),
                    open,
                )?
                else {
                    return Ok(None);
                };
                let Some(mut one) = self.nested_facet(
                    spec,
                    settings,
                    self.matches(&selection)?.as_ref(),
                    Some(name),
                )?
                else {
                    return Ok(None);
                };
                match one.remove(name) {
                    Some(buckets) => names.insert(name.to_owned(), buckets),
                    None => names.remove(name),
                };
            }
            nested_facets.insert(spec.path.clone(), names);
        }
        if let Some(group) = &request.group {
            let Some(page) = self.grouped(
                request,
                group,
                settings,
                &order,
                Rows {
                    candidates: candidates.as_deref(),
                    restrict: &restrict,
                    scope,
                    access,
                    params: &params,
                    total,
                },
            )?
            else {
                return Ok(None);
            };
            let (hits, inner_hits, total_groups) = page;
            return Ok(Some(SearchPage {
                generation: self.generation,
                total,
                highlights: if request.highlight {
                    hits.iter().map(|d| (d.id.clone(), Vec::new())).collect()
                } else {
                    BTreeMap::new()
                },
                hits,
                facets,
                aggregations: BTreeMap::new(),
                next_cursor: None,
                exact: true,
                limit_reason: None,
                total_groups: Some(total_groups),
                inner_hits,
                nested_facets,
            }));
        }
        let start = request.offset.min(total);
        let end = start.saturating_add(request.limit).min(total);
        let hits = if start == end {
            Vec::new()
        } else {
            let rows = Rows {
                candidates: candidates.as_deref(),
                restrict: &restrict,
                scope,
                access,
                params: &params,
                total,
            };
            self.page(request, settings, &order, &rows, matches, start..end)?
        };
        let highlights = if request.highlight {
            hits.iter().map(|d| (d.id.clone(), Vec::new())).collect()
        } else {
            BTreeMap::new()
        };
        Ok(Some(SearchPage {
            generation: self.generation,
            total,
            hits,
            facets,
            aggregations: BTreeMap::new(),
            highlights,
            next_cursor: None,
            exact: true,
            limit_reason: None,
            total_groups: None,
            inner_hits: BTreeMap::new(),
            nested_facets,
        }))
    }

    /// A grouped page: the groups' first hits in sort order, each with its others, and the
    /// number of groups. Heads are found by reading matches in order until the page's last
    /// group starts; each page group's other members are then read through the index.
    fn grouped(
        &self,
        request: &SearchRequest,
        group: &Group,
        settings: &Value,
        order: &Order,
        rows: Rows,
    ) -> Result<Option<GroupedPage>> {
        ensure!(group.size <= 100, "group size must be at most 100");
        let Some((name, table, values)) = fields::group_table(settings, &group.field) else {
            return Ok(None);
        };
        let mut params = rows.params.to_vec();
        params.push(Sql::Text(name));
        let field = params.len();
        if let FacetValues::Integer = values
            && !self.integers_fit(table, field, &params)?
        {
            return Ok(None);
        }
        // The unary plus keeps SQLite from starting with the candidates, for each of which
        // it would walk the whole field.
        let only = rows
            .candidates
            .map_or(String::new(), |sql| format!(" AND +f.doc IN ({sql})"));
        // A document without the field is a group of its own.
        let (distinct, valued): (usize, usize) = self.db.query_row(
            &format!(
                "SELECT count(DISTINCT f.value), count(*) FROM {table} f
                 WHERE f.idx=?1 AND f.field=?{field}{only} AND ?2 IS NOT NULL"
            ),
            params_from_iter(&params),
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let total_groups = distinct + (rows.total - valued);
        let wanted = request
            .offset
            .saturating_add(request.limit)
            .min(total_groups);
        let mut heads = Vec::new();
        let mut seen = std::collections::HashSet::new();
        if wanted > 0 {
            let name = name_of(&group.field);
            let mut body = self
                .db
                .prepare_cached("SELECT body FROM loci_documents WHERE rowid=?1")?;
            self.in_order(request, settings, order, &rows, |rowid| {
                let document =
                    body.query_row([rowid], |r| Ok(partial(r.get_ref(0)?.as_str()?, &[&name])))??;
                let repeat = group_key(&document, &group.field).is_some_and(|k| !seen.insert(k));
                if !repeat {
                    heads.push(rowid);
                }
                Ok(heads.len() < wanted)
            })?;
        }
        let heads = self.by_rowid(&heads[request.offset.min(heads.len())..])?;
        let mut groups = Vec::new();
        for head in heads {
            let mut others = Vec::new();
            if group.size > 0
                && let Some(value) = head.fields.get(&name_of(&group.field)).cloned()
            {
                let key = match (values, &value) {
                    (FacetValues::Text, Value::String(text)) => Sql::Text(text.clone()),
                    (FacetValues::Boolean, Value::Bool(b)) => Sql::Real(f64::from(*b)),
                    (FacetValues::Integer, Value::Number(n)) => {
                        Sql::Real(n.as_f64().unwrap_or_default())
                    }
                    _ => anyhow::bail!("group value of an unexpected type"),
                };
                let mut lookup = params.clone();
                lookup.push(key);
                let ids: Vec<i64> = self
                    .db
                    .prepare(&format!(
                        "SELECT f.doc FROM {table} f WHERE f.idx=?1 AND f.field=?{field}
                         AND f.value=?{}{only} AND ?2 IS NOT NULL",
                        lookup.len()
                    ))?
                    .query_map(params_from_iter(&lookup), |r| r.get(0))?
                    .collect::<rusqlite::Result<_>>()?;
                let mut members = self.by_rowid(&ids)?;
                members.sort_by(|a, b| compare_hits(a, b, &request.sort, settings));
                others = members
                    .into_iter()
                    .filter(|d| d.id != head.id)
                    .take(group.size)
                    .collect();
            }
            groups.push((head, others));
        }
        let (hits, inner) = group_page(groups, 0, request.limit, group.size);
        Ok(Some((hits, inner, total_groups)))
    }

    /// Visit the matches' row IDs in sort order until `visit` returns false.
    fn in_order(
        &self,
        request: &SearchRequest,
        settings: &Value,
        order: &Order,
        rows: &Rows,
        mut visit: impl FnMut(i64) -> Result<bool>,
    ) -> Result<()> {
        let Rows {
            candidates,
            restrict,
            scope,
            access,
            params,
            total,
        } = *rows;
        let mut every = |rowids: Vec<i64>| {
            for rowid in rowids {
                if !visit(rowid)? {
                    return Ok(false);
                }
            }
            Ok::<_, anyhow::Error>(true)
        };
        if total <= SMALL {
            let all = self
                .db
                .prepare(&format!(
                    "SELECT d.rowid FROM loci_documents d WHERE {scope}{restrict}{access}"
                ))?
                .query_map(params_from_iter(params), |r| r.get(0))?
                .collect::<rusqlite::Result<Vec<i64>>>()?;
            let page = 0..all.len();
            every(self.arrange(all, &request.sort, settings, page)?)?;
            return Ok(());
        }
        match order {
            Order::Id(direction) => {
                let direction = match direction {
                    Direction::Asc => "ASC",
                    Direction::Desc => "DESC",
                };
                let mut statement = self.db.prepare(&format!(
                    "SELECT d.rowid FROM loci_documents d WHERE d.idx=?1{restrict}{access}
                     ORDER BY d.id {direction}"
                ))?;
                let mut found = statement.query(params_from_iter(params))?;
                while let Some(row) = found.next()? {
                    if !visit(row.get(0)?)? {
                        break;
                    }
                }
            }
            Order::Field { name, table } => {
                let direction = match request.sort[0].direction {
                    Direction::Asc => "ASC",
                    Direction::Desc => "DESC",
                };
                let mut params = params.to_vec();
                params.push(Sql::Text(name.clone()));
                let field = params.len();
                let only =
                    candidates.map_or(String::new(), |sql| format!(" AND +f.doc IN ({sql})"));
                let mut statement = self.db.prepare(&format!(
                    "SELECT f.value, f.doc FROM {table} f
                     WHERE f.idx=?1 AND f.field=?{field}{only} AND ?2 IS NOT NULL
                     ORDER BY f.value {direction}"
                ))?;
                let mut keyed = statement.query(params_from_iter(&params))?;
                let mut current: Option<(Sql, Vec<i64>)> = None;
                while let Some(row) = keyed.next()? {
                    let key: Sql = row.get(0)?;
                    let doc: i64 = row.get(1)?;
                    if current.as_ref().is_some_and(|(k, _)| *k != key)
                        && let Some((key, ids)) = current.take()
                    {
                        let page = 0..ids.len();
                        if !every(self.same_key(&key, ids, &request.sort, settings, page)?)? {
                            return Ok(());
                        }
                    }
                    current.get_or_insert_with(|| (key, Vec::new())).1.push(doc);
                }
                drop(keyed);
                if let Some((key, ids)) = current {
                    let page = 0..ids.len();
                    if !every(self.same_key(&key, ids, &request.sort, settings, page)?)? {
                        return Ok(());
                    }
                }
                let rest = self.without(rows, name, table)?;
                let page = 0..rest.len();
                every(self.arrange(rest, &request.sort[1..], settings, page)?)?;
            }
        }
        Ok(())
    }

    /// The row IDs of the matches that have no row for the field `name`.
    fn without(&self, rows: &Rows, name: &str, table: &str) -> Result<Vec<i64>> {
        let Rows {
            restrict,
            scope,
            access,
            params,
            ..
        } = *rows;
        let mut all = self.db.prepare(&format!(
            "SELECT d.rowid FROM loci_documents d WHERE {scope}{restrict}{access}"
        ))?;
        let all = all
            .query_map(params_from_iter(params), |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let mut holders = self.db.prepare(&format!(
            "SELECT doc FROM {table} WHERE idx=?1 AND field=?2"
        ))?;
        let holders = holders
            .query_map([&self.index, name], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let holders = Matches::new(holders).members();
        let mut rest = Matches::new(all).rowids().to_vec();
        rest.retain(|rowid| !holders.contains(*rowid));
        Ok(rest)
    }

    /// Matches `page` of `rowids`, which share the stored key `key` of the first sort key.
    fn same_key(
        &self,
        key: &Sql,
        rowids: Vec<i64>,
        sort: &[Sort],
        settings: &Value,
        page: Range<usize>,
    ) -> Result<Vec<i64>> {
        if rowids.len() == 1 {
            return Ok(rowids);
        }
        if fields::tied(settings, &sort[0].field, key) {
            self.arrange(rowids, &sort[1..], settings, page)
        } else {
            Ok(self.sorted(&rowids, sort, settings)?[page].to_vec())
        }
    }

    /// Matches `page` of `rowids` in the order of `sort`. Many are ordered by walking the
    /// sort keys' indexes, and only the equal keys that reach into the page go on to the
    /// next key.
    fn arrange(
        &self,
        rowids: Vec<i64>,
        sort: &[Sort],
        settings: &Value,
        page: Range<usize>,
    ) -> Result<Vec<i64>> {
        if page.is_empty() {
            return Ok(Vec::new());
        }
        let first = match sort {
            [first, ..] if first.field != "id" => first,
            _ => {
                let mut id = self
                    .db
                    .prepare_cached("SELECT id FROM loci_documents WHERE rowid=?1")?;
                let mut ids = rowids
                    .into_iter()
                    .map(|rowid| Ok((id.query_row([rowid], |r| r.get(0))?, rowid)))
                    .collect::<Result<Vec<(String, i64)>>>()?;
                ids.sort_unstable();
                if let Some(Direction::Desc) = sort.first().map(|key| key.direction) {
                    ids.reverse();
                }
                return Ok(ids[page].iter().map(|(_, rowid)| *rowid).collect());
            }
        };
        let walked = fields::sort_table(settings, &first.field);
        let documents: usize = self.db.query_row(
            "SELECT documents FROM loci_indexes WHERE name=?1",
            [&self.index],
            |r| r.get(0),
        )?;
        let Some((name, table)) = walked.filter(|_| rowids.len() > documents / ROWS_PER_DOCUMENT)
        else {
            return Ok(self.sorted(&rowids, sort, settings)?[page].to_vec());
        };
        let direction = match first.direction {
            Direction::Asc => "ASC",
            Direction::Desc => "DESC",
        };
        let all = Matches::new(rowids);
        let members = all.members();
        let mut found = Vec::with_capacity(all.rowids().len());
        let mut groups: Vec<(Option<Sql>, usize)> = Vec::new();
        let mut statement = self.db.prepare_cached(&format!(
            "SELECT value, doc FROM {table} WHERE idx=?1 AND field=?2 ORDER BY value {direction}"
        ))?;
        let mut rows = statement.query([&self.index, &name])?;
        while let Some(row) = rows.next()? {
            let rowid = row.get(1)?;
            if !members.contains(rowid) {
                continue;
            }
            let key = row.get_ref(0)?;
            if groups
                .last()
                .is_none_or(|(last, _)| last.as_ref().is_none_or(|last| key != last.into()))
            {
                if found.len() >= page.end {
                    break;
                }
                groups.push((Some(key.try_into()?), found.len()));
            }
            found.push(rowid);
        }
        drop(rows);
        if found.len() < page.end {
            // Documents without the field come last.
            let holders = Matches::new(found.clone()).members();
            groups.push((None, found.len()));
            found.extend(all.rowids().iter().filter(|id| !holders.contains(**id)));
        }
        let ends: Vec<usize> = groups
            .iter()
            .skip(1)
            .map(|(_, start)| *start)
            .chain([found.len()])
            .collect();
        let mut arranged = Vec::with_capacity(page.len());
        for ((key, start), end) in groups.into_iter().zip(ends) {
            let within = page.start.max(start)..page.end.min(end);
            if within.is_empty() {
                continue;
            }
            let group = found[start..end].to_vec();
            let within = within.start - start..within.end - start;
            arranged.extend(match key {
                Some(key) => self.same_key(&key, group, sort, settings, within)?,
                None => self.arrange(group, &sort[1..], settings, within)?,
            });
        }
        Ok(arranged)
    }

    /// Whether every date of the single-valued field `name` was given as a string.
    fn dates_written(&self, name: &str) -> Result<bool> {
        Ok(self.db.query_row(
            "SELECT (SELECT count(*) FROM loci_field_numbers WHERE idx=?1 AND field=?2)
                  = (SELECT count(*) FROM loci_field_strings WHERE idx=?1 AND field=?2)",
            [&self.index, name],
            |r| r.get(0),
        )?)
    }

    /// Whether every stored value of the field at parameter `field` is an integer that its
    /// `f64` holds exactly.
    fn integers_fit(&self, table: &str, field: usize, params: &[Sql]) -> Result<bool> {
        let limit = fields::FACET_INTEGER_LIMIT;
        let large: bool = self.db.query_row(
            &format!(
                "SELECT EXISTS (SELECT 1 FROM {table} WHERE idx=?1 AND field=?{field} AND value>={limit})
                     OR EXISTS (SELECT 1 FROM {table} WHERE idx=?1 AND field=?{field} AND value<=-{limit})
                     OR ?2 IS NULL"
            ),
            params_from_iter(params),
            |r| r.get(0),
        )?;
        Ok(!large)
    }

    /// The readable matches of `filter`, stored in the temporary table `table` unless the
    /// index is open and there is no filter. `None` when the filter has no candidates.
    pub(super) fn select(
        &self,
        table: &str,
        filter: Option<&Filter>,
        settings: &Value,
        (readers, principals): (&[String], &Sql),
        open: bool,
    ) -> Result<Option<Selection>> {
        let mut params = vec![Sql::Text(self.index.clone()), principals.clone()];
        // An `and` of nothing matches everything and lists no candidates.
        let candidates = filter.and_then(|f| fields::matching(f, settings, &mut params));
        let check = access(settings, readers);
        if candidates.is_none() && open {
            // Every document is readable, so the count kept with the index is the total.
            let total = self.db.query_row(
                "SELECT documents FROM loci_indexes WHERE name=?1 AND ?2 IS NOT NULL",
                params_from_iter(&params[..2]),
                |r| r.get(0),
            )?;
            return Ok(Some(Selection {
                candidates: None,
                restrict: String::new(),
                scope: "d.idx=?1",
                access: check,
                params: params[..2].to_vec(),
                total,
            }));
        }
        // The unary plus on `d.idx` keeps SQLite from walking the whole index by name and
        // testing each row against the candidates.
        let source = match &candidates {
            Some(sql) if open => format!("SELECT doc FROM ({sql}) WHERE ?2 IS NOT NULL"),
            Some(sql) => format!(
                "SELECT d.rowid FROM loci_documents d WHERE +d.idx=?1 AND d.rowid IN ({sql}){check}"
            ),
            None => format!("SELECT d.rowid FROM loci_documents d WHERE d.idx=?1{check}"),
        };
        // The readable matches are stored once, keyed by row ID; counts, facets and the
        // sort walk then read them instead of each rebuilding the candidates.
        self.db.execute_batch(&format!(
            "CREATE TEMP TABLE IF NOT EXISTS {table}(doc INTEGER PRIMARY KEY);
             DELETE FROM temp.{table};"
        ))?;
        let total = self.db.execute(
            &format!("INSERT OR IGNORE INTO temp.{table}(doc) {source}"),
            params_from_iter(&params),
        )?;
        Ok(Some(Selection {
            candidates: Some(format!("SELECT doc FROM temp.{table}")),
            restrict: format!(" AND d.rowid IN temp.{table}"),
            scope: "+d.idx=?1",
            access: " AND ?2 IS NOT NULL",
            params: params[..2].to_vec(),
            total,
        }))
    }

    /// The row IDs of a selection, or `None` for every document of the index.
    fn matches(&self, selection: &Selection) -> Result<Option<Matches>> {
        let Some(sql) = &selection.candidates else {
            return Ok(None);
        };
        Ok(Some(self.rowids(sql)?))
    }

    fn rowids(&self, sql: &str) -> Result<Matches> {
        let rowids = self
            .db
            .prepare(sql)?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(Matches::new(rowids))
    }

    fn reuse(&self, selection: &Selection) -> Selection {
        Selection {
            candidates: selection.candidates.clone(),
            restrict: selection.restrict.clone(),
            scope: selection.scope,
            access: selection.access,
            params: selection.params.clone(),
            total: selection.total,
        }
    }

    /// A nested facet counted from its column, or `None` when an integer value is too large
    /// for its stored `f64` to stand for it alone.
    fn nested_facet(
        &self,
        spec: &NestedFacet,
        settings: &Value,
        matches: Option<&Matches>,
        only: Option<&str>,
    ) -> Result<Option<BTreeMap<String, Vec<Bucket>>>> {
        let Some((table, values, low, high, suffix)) =
            fields::nested_facet_table(settings, &spec.path, &spec.name, &spec.value)
        else {
            return Ok(None);
        };
        // One name's rows start with `low`, the name and a separator.
        let (from, to) = match only {
            Some(name) => (
                format!("{low}{name}{}", super::mapping::PAIR),
                format!("{low}{name}\u{2}"),
            ),
            None => (low.clone(), high),
        };
        if let FacetValues::Integer = values {
            let limit = fields::FACET_INTEGER_LIMIT;
            let large: bool = self.db.query_row(
                &format!(
                    "SELECT EXISTS (SELECT 1 FROM {table} WHERE idx=?1 AND field>=?2 AND field<?3
                         AND (value>={limit} OR value<=-{limit}))"
                ),
                [&self.index, &from, &to],
                |r| r.get(0),
            )?;
            if large {
                return Ok(None);
            }
        }
        let facet = Facet {
            table,
            source: &spec.path,
            names: (&from, Some(&to)),
            nested: Some((
                fields::nested_column(&spec.path, &spec.name, &spec.value),
                Labels {
                    around: (&low, &suffix),
                    only,
                    numbers: table == "loci_field_numbers",
                },
            )),
        };
        let mut names = BTreeMap::<String, Vec<Bucket>>::new();
        for (field, cell, count) in self.tally(&facet, settings, matches)? {
            let Some(name) = field
                .strip_prefix(&low)
                .and_then(|rest| rest.strip_suffix(&suffix))
            else {
                continue;
            };
            names.entry(name.to_owned()).or_default().push(Bucket {
                value: cell.facet_value(values)?,
                count,
            });
        }
        for buckets in names.values_mut() {
            buckets.sort_by(bucket_order);
        }
        Ok(Some(names))
    }

    /// Buckets for `key` counted from its index rows, ordered as the scan orders them, or
    /// `None` when an integer is too large for its stored `f64` to stand for it alone.
    pub(super) fn facet(
        &self,
        key: &str,
        settings: &Value,
        matches: Option<&Matches>,
    ) -> Result<Option<Vec<Bucket>>> {
        let Some((name, table, values)) = fields::facet_table(settings, key) else {
            return Ok(None);
        };
        let counted = match values {
            FacetValues::Integer | FacetValues::Number => {
                let params = [&self.index, "", &name].map(|text| Sql::Text(text.to_owned()));
                self.integers_fit(table, 3, &params)?
            }
            FacetValues::Date => self.dates_written(&name)?,
            FacetValues::Text | FacetValues::Boolean => true,
        };
        if !counted {
            return Ok(None);
        }
        let facet = Facet {
            table,
            source: &name,
            names: (&name, None),
            nested: None,
        };
        let mut buckets = self
            .tally(&facet, settings, matches)?
            .into_iter()
            .map(|(_, cell, count)| {
                Ok(Bucket {
                    value: cell.facet_value(values)?,
                    count,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // They come in value order, which this sort keeps among equal counts.
        buckets.sort_by_key(|bucket| std::cmp::Reverse(bucket.count));
        Ok(Some(buckets))
    }

    /// The row IDs of `rowids` in the order of `sort`.
    fn sorted(&self, rowids: &[i64], sort: &[Sort], settings: &Value) -> Result<Vec<i64>> {
        let decoder = SortKeys::new(sort);
        let mut statement = self
            .db
            .prepare_cached("SELECT body FROM loci_documents WHERE rowid=?1")?;
        let mut keys = Vec::with_capacity(rowids.len());
        for rowid in rowids {
            let key =
                statement.query_row([rowid], |r| Ok(decoder.decode(r.get_ref(0)?.as_str()?)))??;
            keys.push((*rowid, key));
        }
        Ok(in_order(keys, sort, settings))
    }

    /// Documents `page` of the matches in sort order. Few matches are read and sorted when
    /// that costs less than walking the sort index to the end of the page.
    fn page(
        &self,
        request: &SearchRequest,
        settings: &Value,
        order: &Order,
        rows: &Rows,
        matches: Option<Matches>,
        page: Range<usize>,
    ) -> Result<Vec<Document>> {
        let Rows {
            candidates,
            params,
            total,
            ..
        } = *rows;
        let limit = if total <= SMALL {
            let documents: usize = self.db.query_row(
                "SELECT documents FROM loci_indexes WHERE name=?1",
                [&self.index],
                |r| r.get(0),
            )?;
            let limit = total
                * match order {
                    Order::Id(_) => ROWS_PER_ID,
                    Order::Field { .. } => ROWS_PER_MATCH,
                };
            // Where matches spread evenly through the index end the page.
            let expected = documents.saturating_mul(page.end) / total;
            Some(if expected <= limit { limit } else { 0 })
        } else {
            None
        };
        let matches = match (matches, candidates) {
            (None, Some(sql)) if limit.is_some_and(|limit| limit > 0) => Some(self.rowids(sql)?),
            (matches, _) => matches,
        };
        // Matches already in memory are tested there, others in SQL.
        let members = matches.as_ref().map(Matches::members);
        let probed = candidates.filter(|_| members.is_none());
        let mut params = params.to_vec();
        let direction = match order {
            Order::Id(direction) => *direction,
            Order::Field { .. } => request.sort[0].direction,
        };
        let direction = match direction {
            Direction::Asc => "ASC",
            Direction::Desc => "DESC",
        };
        let sql = match order {
            Order::Id(_) => {
                let only = probed.map_or(String::new(), |sql| format!(" AND d.rowid IN ({sql})"));
                format!(
                    "SELECT d.id, d.rowid FROM loci_documents d
                     WHERE d.idx=?1{only} AND ?2 IS NOT NULL ORDER BY d.id {direction}"
                )
            }
            Order::Field { name, table } => {
                params.push(Sql::Text(name.clone()));
                let only = probed.map_or(String::new(), |sql| format!(" AND +f.doc IN ({sql})"));
                format!(
                    "SELECT f.value, f.doc FROM {table} f
                     WHERE f.idx=?1 AND f.field=?3{only} AND ?2 IS NOT NULL
                     ORDER BY f.value {direction}"
                )
            }
        };
        let walked = match limit {
            Some(0) => None,
            _ => self.walk(&sql, &params, members.as_ref(), &page, limit)?,
        };
        let Some(Walked { groups, seen }) = walked else {
            let (what, by) = match order {
                Order::Id(_) => ("d.id", "INDEXED BY loci_documents_ids"),
                Order::Field { .. } => ("d.body", ""),
            };
            // The candidates are readable already. Without them every document is.
            let found = match candidates {
                Some(sql) => format!(
                    "SELECT d.rowid, {what} FROM ({sql}) m
                     CROSS JOIN loci_documents d {by} ON d.rowid=m.doc WHERE ?1 IS NOT NULL AND ?2 IS NOT NULL"
                ),
                None => format!(
                    "SELECT d.rowid, {what} FROM loci_documents d WHERE d.idx=?1 AND ?2 IS NOT NULL"
                ),
            };
            let mut statement = self.db.prepare(&found)?;
            let mut found = statement.query(params_from_iter(&params[..2]))?;
            let rowids = if let Order::Id(direction) = order {
                let mut ids = Vec::with_capacity(total);
                while let Some(row) = found.next()? {
                    ids.push((row.get::<_, String>(1)?, row.get(0)?));
                }
                ids.sort_unstable();
                if let Direction::Desc = direction {
                    ids.reverse();
                }
                ids.into_iter().map(|(_, rowid)| rowid).collect()
            } else {
                let sort = SortKeys::new(&request.sort);
                let mut keys = Vec::with_capacity(total);
                while let Some(row) = found.next()? {
                    keys.push((row.get(0)?, sort.decode(row.get_ref(1)?.as_str()?)?));
                }
                in_order(keys, &request.sort, settings)
            };
            return self.by_rowid(&rowids[page]);
        };
        let mut rowids = Vec::with_capacity(page.len());
        for (key, first, group) in groups {
            let within = page.start.saturating_sub(first)..group.len().min(page.end - first);
            rowids.extend(self.same_key(&key, group, &request.sort, settings, within)?);
        }
        if let Order::Field { name, table } = order
            && page.end > seen
        {
            // Documents without the field come last, ordered by the remaining keys.
            let rest = self.without(rows, name, table)?;
            let within = page.start.saturating_sub(seen)..page.end - seen;
            rowids.extend(self.arrange(rest, &request.sort[1..], settings, within)?);
        }
        self.by_rowid(&rowids)
    }

    /// Walk the keys and row IDs `sql` lists in key order until the page, and the group of
    /// equal keys it ends in, are complete. `None` when `limit` rows did not fill the page, or [`PATIENCE`] times
    /// as many did not complete the group.
    fn walk(
        &self,
        sql: &str,
        params: &[Sql],
        members: Option<&Members>,
        page: &Range<usize>,
        limit: Option<usize>,
    ) -> Result<Option<Walked>> {
        let mut statement = self.db.prepare(sql)?;
        let mut rows = statement.query(params_from_iter(params))?;
        let mut groups = Vec::new();
        let mut current: Option<(Sql, usize, Vec<i64>)> = None;
        let mut seen = 0;
        let mut passed = 0;
        while let Some(row) = rows.next()? {
            if limit.is_some_and(|limit| {
                passed >= limit && (seen < page.end || passed >= limit * PATIENCE)
            }) {
                return Ok(None);
            }
            passed += 1;
            let rowid: i64 = row.get(1)?;
            let member = members.is_none_or(|members| members.contains(rowid));
            if !member && seen < page.end {
                continue;
            }
            let key = row.get_ref(0)?;
            if current.as_ref().is_none_or(|(k, ..)| key != k.into()) {
                if seen >= page.end {
                    break;
                }
                groups.extend(current.take());
                current = Some((key.try_into()?, seen, Vec::new()));
            }
            if member && let Some((_, first, group)) = current.as_mut() {
                group.push(rowid);
                seen = *first + group.len();
            }
        }
        groups.extend(current);
        groups.retain(|(_, first, group)| first + group.len() > page.start);
        Ok(Some(Walked { groups, seen }))
    }

    pub(super) fn by_rowid(&self, ids: &[i64]) -> Result<Vec<Document>> {
        let mut documents = Vec::with_capacity(ids.len());
        let mut statement = self
            .db
            .prepare_cached("SELECT body FROM loci_documents WHERE rowid=?1")?;
        for id in ids {
            let body: String = statement.query_row([id], |r| r.get(0))?;
            documents.push(serde_json::from_str(&body)?);
        }
        Ok(documents)
    }
}

#[cfg(test)]
mod tests {
    use crate::store::{Catalog, Document, Mutation, SearchRequest};
    use serde_json::{Value, json};

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        fn pick<T: Clone>(&mut self, items: &[T]) -> T {
            items[self.below(items.len() as u64) as usize].clone()
        }
    }

    fn value(random: &mut Random, field: &str) -> Value {
        match field {
            "cost" => random.pick(&[
                json!(0),
                json!(-0.0),
                json!(1.5),
                json!(2),
                json!(2.0),
                json!(-3),
            ]),
            "made" => random.pick(&[
                json!("1970-01-01T00:00:00Z"),
                json!("1970-01-01T01:00:00+01:00"),
                json!("1970-01-01T00:00:00.5Z"),
                json!("2025-06-01T00:00:00Z"),
            ]),
            "price" => random.pick(&[
                json!(0),
                json!(-0.0),
                json!(1.5),
                json!(2),
                json!(9007199254740993u64),
                json!(9007199254740992u64),
                json!(-3),
            ]),
            "qty" | "stock.a" | "stock.b" => json!(random.below(4) as i64 - 1),
            "name" => random.pick(&[json!("a"), json!("B"), json!("ab"), json!("é"), json!("")]),
            // Two spellings of one "é", which a collation orders alike.
            "label.a" => {
                random.pick(&["a", "B", "ab", "é", "e\u{301}", "E", "z", "Ö", ""].map(|s| json!(s)))
            }
            "tags" => Value::Array(
                (0..random.below(3))
                    .map(|_| random.pick(&[json!("x"), json!("y")]))
                    .collect(),
            ),
            "when" => random.pick(&[
                json!(0),
                json!("1970-01-01T00:00:00Z"),
                json!("1970-01-01T00:00:00.5Z"),
                json!("1969-12-31T23:59:59.5Z"),
                json!(86400),
                json!("1970-01-02T00:00:00.5Z"),
            ]),
            _ => json!(random.below(2) == 0),
        }
    }

    const FIELDS: [&str; 11] = [
        "cost", "made", "price", "qty", "name", "tags", "when", "open", "stock.a", "stock.b",
        "label.a",
    ];

    fn filter(random: &mut Random, depth: u32) -> Value {
        let field = random.pick(&FIELDS);
        let sample = value(random, field);
        let sample = sample
            .as_array()
            .and_then(|a| a.first().cloned())
            .unwrap_or(sample);
        if random.below(8) == 0 {
            return json!({"op":"exists","field":field});
        }
        match random.below(if depth == 0 { 5 } else { 8 }) {
            // At depth 0 a 4 is always nested: the `and` below needs a level to spend.
            4 | 7 if depth == 0 || random.below(2) == 0 => {
                json!({"op":"nested","path":"attributes","filter":inner(random, 1)})
            }
            0 | 1 => json!({"op":"eq","field":field,"value":sample}),
            2 => json!({"op":"prefix","field":field,"value":random.pick(&["", "a", "x"])}),
            3 => {
                let mut range = json!({"op":"range","field":field});
                for bound in ["gt", "gte", "lt", "lte"] {
                    if random.below(3) == 0 {
                        range[bound] = value(random, field);
                    }
                }
                range
            }
            4 => {
                json!({"op":"and","filters":(0..random.below(3)).map(|_| filter(random, depth - 1)).collect::<Vec<_>>()})
            }
            5 => {
                json!({"op":"or","filters":(0..random.below(3)).map(|_| filter(random, depth - 1)).collect::<Vec<_>>()})
            }
            _ => json!({"op":"not","filter":filter(random, depth - 1)}),
        }
    }

    fn attribute(random: &mut Random, property: &str) -> Value {
        match property {
            "name" => random.pick(&[json!("color"), json!("size"), json!("")]),
            "value" => random.pick(&[json!("red"), json!("blue"), json!("L"), json!("")]),
            "rank" => json!(random.below(3) as i64),
            _ => json!(random.below(2) == 0),
        }
    }

    fn attributes(random: &mut Random) -> Value {
        Value::Array(
            (0..random.below(4))
                .map(|_| {
                    let mut object = serde_json::Map::new();
                    for property in ["name", "value", "rank", "on"] {
                        if random.below(5) != 0 {
                            object.insert(property.into(), attribute(random, property));
                        }
                    }
                    Value::Object(object)
                })
                .collect(),
        )
    }

    /// A condition inside one `attributes` object.
    fn inner(random: &mut Random, depth: u32) -> Value {
        let property = random.pick(&["name", "value", "rank", "on"]);
        match random.below(if depth == 0 { 4 } else { 7 }) {
            3 => json!({"op":"exists","field":property}),
            0 => json!({"op":"eq","field":property,"value":attribute(random, property)}),
            1 => json!({"op":"prefix","field":property,"value":random.pick(&["", "r", "s"])}),
            2 => {
                let mut range = json!({"op":"range","field":property});
                for bound in ["gt", "gte", "lte"] {
                    if random.below(3) == 0 {
                        range[bound] = attribute(random, property);
                    }
                }
                range
            }
            4 | 5 => json!({"op":"and","filters":[
                {"op":"eq","field":"name","value":attribute(random, "name")},
                inner(random, 0),
            ]}),
            _ => json!({"op":"or","filters":[inner(random, depth - 1), inner(random, depth - 1)]}),
        }
    }

    #[test]
    fn index_listings_return_what_the_scan_returns() -> anyhow::Result<()> {
        compare_with_scan(true)
    }

    /// Without readers every document is open to everyone, which takes the shorter queries.
    #[test]
    fn open_index_listings_return_what_the_scan_returns() -> anyhow::Result<()> {
        compare_with_scan(false)
    }

    fn compare_with_scan(restricted: bool) -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        let settings = json!({"mappings":{
            "price":"number", "qty":"integer", "name":"keyword", "tags":"keyword[]",
            "when":"date", "made":"date", "cost":"number", "open":"boolean", "stock.*":"integer",
            "label.*":{"type":"keyword","collation":"de"},
            "attributes":{"type":"nested","properties":{
                "name":"keyword","value":"keyword","rank":"integer","on":"boolean"}},
        }});
        catalog.create_index_with_settings("items", &settings)?;
        let mut random = Random(0x2545_F491_4F6C_DD1D);
        let mut mutations = Vec::new();
        for n in 0..240 {
            let mut fields = serde_json::Map::new();
            for field in FIELDS {
                if random.below(4) != 0 {
                    fields.insert(field.into(), value(&mut random, field));
                }
            }
            if random.below(4) != 0 {
                fields.insert("attributes".into(), attributes(&mut random));
            }
            let readers = match random.below(5) {
                0 if restricted => vec!["team".to_owned()],
                1 if restricted => vec!["other".to_owned()],
                _ => Vec::new(),
            };
            mutations.push(Mutation::Upsert {
                document: Document {
                    id: format!("d{:03}", (n * 37) % 240),
                    revision: (n % 7).to_string(),
                    text: String::new(),
                    fields: fields.into_iter().collect(),
                    readers,
                    embed: true,
                },
            });
        }
        catalog.bulk("items", &mutations)?;
        let snapshot = catalog.snapshot("items")?;
        let mut indexed = 0;
        let mut faceted = 0;
        let mut measured = [0; 2];
        let mut grouped = 0;
        let mut nested = 0;
        let mut multi = 0;
        let mut nested_filters = 0;
        for _ in 0..3000 {
            let mut request = json!({
                "offset": random.pick(&[0, 0, 1, 7, 100, 230]),
                "limit": random.pick(&[1, 3, 10, 50, 1000]),
            });
            if random.below(4) != 0 {
                request["filter"] = filter(&mut random, 2);
            }
            let keys = random.below(3);
            let sort: Vec<_> = (0..keys)
                .map(|_| {
                    json!({"field": random.pick(&["price","qty","name","when","open","stock.a","label.a","fields.label.a","id","tags","fields.qty","revision"]),
                           "direction": random.pick(&["asc","desc"])})
                })
                .collect();
            request["sort"] = json!(sort);
            let facets: Vec<_> = (0..random.below(3))
                .map(|_| {
                    random.pick(&[
                        "name",
                        "tags",
                        "open",
                        "qty",
                        "stock.a",
                        "fields.tags",
                        "label.a",
                        "price",
                        "when",
                        "cost",
                        "made",
                    ])
                })
                .collect();
            request["facets"] = json!(facets);
            if random.below(3) == 0 {
                request["nested_facets"] = json!([{
                    "path": "attributes",
                    "name": random.pick(&["name", "name", "value"]),
                    "value": random.pick(&["value", "rank", "on", "name"]),
                }]);
            }
            if random.below(3) == 0 {
                let mut chosen = serde_json::Map::new();
                for _ in 0..random.below(3) + 1 {
                    let key = random.pick(&[
                        "name",
                        "tags",
                        "open",
                        "qty",
                        "attributes:color",
                        "attributes:size",
                    ]);
                    let filter = if let Some(name) = key.strip_prefix("attributes:") {
                        json!({"op":"nested","path":"attributes","filter":{"op":"and","filters":[
                            {"op":"eq","field":"name","value":name},
                            inner(&mut random, 0)]}})
                    } else {
                        let sample = value(&mut random, key);
                        let sample = sample
                            .as_array()
                            .and_then(|a| a.first().cloned())
                            .unwrap_or(sample);
                        match random.below(3) {
                            0 => json!({"op":"eq","field":key,"value":sample}),
                            1 => json!({"op":"or","filters":[
                                {"op":"eq","field":key,"value":sample},
                                {"op":"eq","field":key,"value":value(&mut random, key)}]}),
                            _ => json!({"op":"range","field":key,"gte":sample}),
                        }
                    };
                    chosen.insert(key.into(), filter);
                }
                request["facet_filters"] = Value::Object(chosen);
            }
            if random.below(3) == 0 {
                request["group"] = json!({
                    "field": random.pick(&["name", "qty", "open", "stock.a", "fields.name", "tags", "price", "cost", "made"]),
                    "size": random.below(4),
                });
            }
            let request: SearchRequest = serde_json::from_value(request)?;
            let principals = random.pick(&[vec![], vec!["team".to_owned()]]);
            let scanned = snapshot.search_by_scan(&request, &principals)?;
            let Some(listed) = snapshot.listing(&request, &principals, &settings)? else {
                continue;
            };
            indexed += 1;
            let ids = |page: &crate::store::SearchPage| {
                page.hits.iter().map(|d| d.id.clone()).collect::<Vec<_>>()
            };
            let context = serde_json::to_string(&request)?;
            assert_eq!(listed.total, scanned.total, "{context}");
            assert_eq!(ids(&listed), ids(&scanned), "{context}");
            assert_eq!(
                serde_json::to_value(&listed.facets)?,
                serde_json::to_value(&scanned.facets)?,
                "{context}"
            );
            if !listed.facets.is_empty() {
                faceted += 1;
            }
            for (key, found) in ["cost", "made"].iter().zip(&mut measured) {
                *found += usize::from(listed.facets.contains_key(*key));
            }
            assert_eq!(listed.total_groups, scanned.total_groups, "{context}");
            assert_eq!(
                serde_json::to_value(&listed.nested_facets)?,
                serde_json::to_value(&scanned.nested_facets)?,
                "{context}"
            );
            if !listed.nested_facets.is_empty() {
                nested += 1;
            }
            if !request.facet_filters.is_empty() {
                multi += 1;
            }
            if context.contains("\"nested\"") {
                nested_filters += 1;
            }
            let inner = |page: &crate::store::SearchPage| {
                page.inner_hits
                    .iter()
                    .map(|(id, others)| {
                        (
                            id.clone(),
                            others.iter().map(|d| d.id.clone()).collect::<Vec<_>>(),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(inner(&listed), inner(&scanned), "{context}");
            if listed.total_groups.is_some() {
                grouped += 1;
            }
        }
        assert!(indexed > 700, "only {indexed} requests took the index path");
        assert!(
            grouped > 200,
            "only {grouped} grouped requests took the index path"
        );
        assert!(
            nested > 150,
            "only {nested} nested facets took the index path"
        );
        assert!(
            multi > 150,
            "only {multi} requests with facet filters took the index path"
        );
        assert!(
            nested_filters > 100,
            "only {nested_filters} nested filters took the index path"
        );
        assert!(
            measured.iter().all(|found| *found > 50),
            "only {measured:?} facets on numbers and dates took the index path"
        );
        assert!(
            faceted > 300,
            "only {faceted} faceted requests took the index path"
        );
        Ok(())
    }

    /// Few matches, far apart or late in the sort order, are read in place of a long walk.
    /// The index is named like an empty reader list, which queries bind beside it.
    #[test]
    fn small_listings_return_what_the_scan_returns() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        let settings = json!({"mappings":{
            "brand":"keyword", "price":"number", "tag":"keyword", "stock":"integer"}});
        catalog.create_index_with_settings("[]", &settings)?;
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        let mutations: Vec<_> = (0..4_000)
            .map(|n| {
                // "rare" has three products, far apart, and "late" holds the last IDs and prices.
                let late = n % 40 == 0;
                let brand = random.below(400);
                let mut fields = json!({
                    "brand": if n % 1_500 == 7 { "rare".into() } else if late { "late".into() } else { format!("b{}", brand * brand / 400) },
                    "price": if late { 900 } else { random.below(90) },
                    "tag": format!("t{}", random.below(3_000)),
                    "stock": random.below(5),
                });
                if random.below(5) == 0 {
                    fields.as_object_mut().unwrap().remove("price");
                }
                Mutation::Upsert {
                    document: Document {
                        id: format!("{}{:04}", if late { "z" } else { "d" }, (n * 37) % 4_000),
                        revision: "1".into(),
                        text: String::new(),
                        fields: serde_json::from_value(fields).unwrap(),
                        readers: Vec::new(),
                        embed: true,
                    },
                }
            })
            .collect();
        catalog.bulk("[]", &mutations)?;
        let snapshot = catalog.snapshot("[]")?;
        for _ in 0..150 {
            let brand = random.pick(&["late", "rare", "b0", "b7", "b200", "b390", "none"]);
            let request: SearchRequest = serde_json::from_value(json!({
                "filter": {"op":"eq","field":"brand","value":brand},
                "sort": random.pick(&[
                    json!([]),
                    json!([{"field":"id","direction":"desc"}]),
                    json!([{"field":"price"}]),
                    json!([{"field":"price","direction":"desc"},{"field":"stock"}]),
                    json!([{"field":"tag"}]),
                ]),
                "offset": random.pick(&[0, 0, 5, 60]),
                "limit": random.pick(&[1, 5, 20]),
                "facets": random.pick(&[json!([]), json!(["tag", "stock"])]),
            }))?;
            let listed = snapshot.listing(&request, &[], &settings)?.unwrap();
            let scanned = snapshot.search_by_scan(&request, &[])?;
            assert_eq!(
                serde_json::to_value(&listed)?,
                serde_json::to_value(&scanned)?,
                "{}",
                serde_json::to_string(&request)?
            );
        }
        Ok(())
    }

    /// `cargo test --release --lib -- --ignored --nocapture time_catalog_listings`
    #[test]
    #[ignore = "timing; run on demand in release mode"]
    fn time_catalog_listings() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        let settings = json!({"mappings":{
            "brand":"keyword", "price":"number", "name":"keyword", "stock.*":"integer",
            "group":"keyword",
        }});
        catalog.create_index_with_settings("items", &settings)?;
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        for batch in 0..10 {
            let mutations: Vec<_> = (0..10_000)
                .map(|n| {
                    let id = batch * 10_000 + n;
                    let fields = json!({
                        "brand": format!("brand-{}", random.below(200)),
                        "price": random.below(100_000) as f64 / 100.0,
                        "name": format!("item {}", random.below(1_000_000)),
                        "stock.berlin": random.below(20) as i64,
                        "group": format!("g{}", id / 3),
                    });
                    Mutation::Upsert {
                        document: Document {
                            id: format!("p{id:06}"),
                            revision: "1".into(),
                            text: format!("product {id}"),
                            fields: serde_json::from_value(fields).unwrap(),
                            readers: Vec::new(),
                            embed: true,
                        },
                    }
                })
                .collect();
            catalog.bulk("items", &mutations)?;
        }
        let snapshot = catalog.snapshot("items")?;
        let cases = [
            (
                "all, by price",
                json!({"limit":24,"sort":[{"field":"price"}]}),
            ),
            (
                "one brand, by price",
                json!({"limit":24,"sort":[{"field":"price"}],
                "filter":{"op":"eq","field":"brand","value":"brand-7"}}),
            ),
            (
                "40% price range, by name",
                json!({"limit":24,"sort":[{"field":"name"}],
                "filter":{"op":"range","field":"price","gte":100,"lt":500}}),
            ),
            (
                "in stock, newest id first",
                json!({"limit":24,"sort":[{"field":"id","direction":"desc"}],
                "filter":{"op":"range","field":"stock.berlin","gte":1}}),
            ),
            (
                "page at offset 50,000, by price",
                json!({"offset":50000,"limit":24,"sort":[{"field":"price"}]}),
            ),
            (
                "grouped by product, by price",
                json!({"limit":24,"sort":[{"field":"price"}],"group":{"field":"group","size":2}}),
            ),
            (
                "brand facet, all",
                json!({"limit":24,"sort":[{"field":"price"}],"facets":["brand"]}),
            ),
            (
                "brand and stock facets, 40% price range",
                json!({"limit":24,"sort":[{"field":"price"}],"facets":["brand","stock.berlin"],
                    "filter":{"op":"range","field":"price","gte":100,"lt":500}}),
            ),
        ];
        let time = |run: &dyn Fn() -> anyhow::Result<usize>| -> anyhow::Result<(f64, usize)> {
            let mut samples = Vec::new();
            let mut total = 0;
            for _ in 0..5 {
                let started = std::time::Instant::now();
                total = run()?;
                samples.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            samples.sort_by(f64::total_cmp);
            Ok((samples[2], total))
        };
        for (name, request) in cases {
            let request: SearchRequest = serde_json::from_value(request)?;
            let (indexed, total) = time(&|| Ok(snapshot.search(&request, &[])?.total))?;
            let (scanned, scan_total) =
                time(&|| Ok(snapshot.search_by_scan(&request, &[])?.total))?;
            assert_eq!(total, scan_total, "{name}");
            println!("{name}: {indexed:.2} ms index, {scanned:.2} ms scan, total {total}");
        }
        let typed: SearchRequest =
            serde_json::from_value(json!({"text":"424","prefix":true,"limit":24}))?;
        let (took, total) = time(&|| Ok(snapshot.search(&typed, &[])?.total))?;
        println!("prefix of one product number: {took:.2} ms, total {total}");
        Ok(())
    }
}
