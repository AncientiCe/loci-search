use super::fields;
use super::{ACCESS, Document, Snapshot};
use anyhow::{Result, ensure};
use rusqlite::types::Value as SqlValue;
use rusqlite::{OptionalExtension, params, params_from_iter};
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Filter {
    #[serde(alias = "term")]
    Eq {
        field: String,
        value: Value,
    },
    Exists {
        field: String,
    },
    Prefix {
        field: String,
        value: String,
    },
    Range {
        field: String,
        gt: Option<Value>,
        gte: Option<Value>,
        lt: Option<Value>,
        lte: Option<Value>,
    },
    And {
        filters: Vec<Filter>,
    },
    Or {
        filters: Vec<Filter>,
    },
    Not {
        filter: Box<Filter>,
    },
    /// Matches when one object of the nested field `path` matches `filter`, whose fields
    /// name that object's properties.
    Nested {
        path: String,
        filter: Box<Filter>,
    },
}

/// The objects of a nested field, each as a document whose fields are its properties.
pub(super) fn nested_objects(document: &Document, path: &str) -> Vec<Document> {
    let Some(value) = field(document, path) else {
        return Vec::new();
    };
    field_values(&value)
        .iter()
        .filter_map(Value::as_object)
        .map(|object| Document {
            id: document.id.clone(),
            revision: document.revision.clone(),
            text: String::new(),
            fields: object.clone().into_iter().collect(),
            readers: Vec::new(),
            embed: true,
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    #[default]
    Asc,
    Desc,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sort {
    pub field: String,
    #[serde(default, alias = "order")]
    pub direction: Direction,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    Count,
    Min,
    Max,
    Sum,
    Avg,
    DateHistogram,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metric {
    pub field: String,
    #[serde(alias = "op")]
    pub kind: MetricKind,
    pub start: Option<i64>,
    pub end: Option<i64>,
    pub width: Option<i64>,
}

/// Counts of `value` per `name` across the objects of the nested field `path`, such as
/// colors and sizes among a catalog's `attributes`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NestedFacet {
    pub path: String,
    pub name: String,
    pub value: String,
}

/// Collapse hits that share a field value into one group, like Elasticsearch `collapse`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub field: String,
    /// How many other matches of each group to return with its first hit, at most 100.
    #[serde(default)]
    pub size: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SearchRequest {
    pub text: String,
    pub filter: Option<Filter>,
    pub sort: Vec<Sort>,
    pub offset: usize,
    pub limit: usize,
    pub facets: Vec<String>,
    pub aggregations: BTreeMap<String, Metric>,
    pub highlight: bool,
    pub fuzzy: bool,
    pub synonyms: BTreeMap<String, Vec<String>>,
    pub boosts: BTreeMap<String, f64>,
    pub cursor: Option<String>,
    /// Stop scanning once this many authorized matches are in hand.
    pub match_limit: usize,
    /// One hit per value of a field; `offset` and `limit` then count groups.
    pub group: Option<Group>,
    pub nested_facets: Vec<NestedFacet>,
    /// Filters on hits that a facet of the same key ignores, for multi-select facets. A key
    /// is a facet field, or `path:name` for one name of a nested facet. Hits match `filter`
    /// and every facet filter; each facet counts the matches of `filter` and of every other
    /// facet filter. Like Elasticsearch's `post_filter`, they leave text ranking alone.
    pub facet_filters: BTreeMap<String, Filter>,
    /// Search as you type: the last word of `text` also matches the words it begins, which
    /// rank at half weight below whole-word matches.
    pub prefix: bool,
}

impl Default for SearchRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            filter: None,
            sort: Vec::new(),
            offset: 0,
            limit: 10,
            facets: Vec::new(),
            aggregations: BTreeMap::new(),
            highlight: false,
            fuzzy: false,
            synonyms: BTreeMap::new(),
            boosts: BTreeMap::new(),
            cursor: None,
            match_limit: 100_000,
            group: None,
            nested_facets: Vec::new(),
            facet_filters: BTreeMap::new(),
            prefix: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bucket {
    pub value: Value,
    pub count: usize,
}

/// UTF-8 byte offsets into the original, unescaped source text.
#[derive(Debug, Serialize, Deserialize)]
pub struct Highlight {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SearchPage {
    pub generation: u64,
    pub total: usize,
    pub hits: Vec<Document>,
    pub facets: BTreeMap<String, Vec<Bucket>>,
    pub aggregations: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub highlights: BTreeMap<String, Vec<Highlight>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    /// False when `match_limit` stopped the scan before every authorized match was read.
    #[serde(default = "exact_answer", skip_serializing_if = "is_exact")]
    pub exact: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_reason: Option<String>,
    /// With `group`, the number of groups among the matches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_groups: Option<usize>,
    /// With `group` and a `size`, the other matches of each hit's group, in sort order.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inner_hits: BTreeMap<String, Vec<Document>>,
    /// For each requested nested facet's path: per name, the documents counted per value.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nested_facets: BTreeMap<String, BTreeMap<String, Vec<Bucket>>>,
}

pub(super) fn bucket_order(a: &Bucket, b: &Bucket) -> Ordering {
    b.count.cmp(&a.count).then_with(|| {
        compare(&a.value, &b.value).unwrap_or_else(|| order_key(&a.value).cmp(&order_key(&b.value)))
    })
}

/// Nested facets over decoded matches. A document counts once per name and value, however
/// many of its objects hold them; an object whose name is not a string is left out.
fn nested_facets(
    matches: &[(Document, f64)],
    specs: &[NestedFacet],
) -> Result<BTreeMap<String, BTreeMap<String, Vec<Bucket>>>> {
    let mut result = BTreeMap::new();
    for spec in specs {
        ensure!(
            !result.contains_key(&spec.path),
            "one nested facet per path"
        );
        let mut counts = BTreeMap::<String, BTreeMap<String, Bucket>>::new();
        for (doc, _) in matches {
            let mut seen = BTreeSet::new();
            for object in nested_objects(doc, &spec.path) {
                let Some(name) = object.fields.get(&spec.name).and_then(Value::as_str) else {
                    continue;
                };
                let Some(value) = object.fields.get(&spec.value) else {
                    continue;
                };
                for item in field_values(value)
                    .iter()
                    .filter(|x| !x.is_null() && !x.is_object() && !x.is_array())
                {
                    let identity = item.to_string();
                    if seen.insert((name.to_owned(), identity.clone())) {
                        counts
                            .entry(name.to_owned())
                            .or_default()
                            .entry(identity)
                            .or_insert_with(|| Bucket {
                                value: item.clone(),
                                count: 0,
                            })
                            .count += 1;
                    }
                }
            }
        }
        let names = counts
            .into_iter()
            .map(|(name, buckets)| {
                let mut buckets: Vec<_> = buckets.into_values().collect();
                buckets.sort_by(bucket_order);
                (name, buckets)
            })
            .collect();
        result.insert(spec.path.clone(), names);
    }
    Ok(result)
}

/// The identity of a document's group: its field value, or `None` to stand alone.
pub(super) fn group_key(document: &Document, field_name: &str) -> Option<String> {
    field(document, field_name)
        .filter(|value| !value.is_null())
        .map(|value| value.to_string())
}

/// Ordered documents collapsed to their groups' first hits, each with up to `size` others.
pub(super) fn collapse(
    documents: impl IntoIterator<Item = Document>,
    group: &Group,
) -> Vec<(Document, Vec<Document>)> {
    let mut groups: Vec<(Document, Vec<Document>)> = Vec::new();
    let mut seen = std::collections::HashMap::new();
    for document in documents {
        match group_key(&document, &group.field) {
            Some(key) => {
                if let Some(&at) = seen.get(&key) {
                    let (_, others): &mut (Document, Vec<Document>) = &mut groups[at];
                    if others.len() < group.size {
                        others.push(document);
                    }
                } else {
                    seen.insert(key, groups.len());
                    groups.push((document, Vec::new()));
                }
            }
            None => groups.push((document, Vec::new())),
        }
    }
    groups
}

/// The page of `groups` from `offset`, as hits and their inner hits.
pub(super) fn group_page(
    groups: Vec<(Document, Vec<Document>)>,
    offset: usize,
    limit: usize,
    size: usize,
) -> (Vec<Document>, BTreeMap<String, Vec<Document>>) {
    let mut hits = Vec::new();
    let mut inner = BTreeMap::new();
    for (first, others) in groups.into_iter().skip(offset).take(limit) {
        if size > 0 {
            inner.insert(first.id.clone(), others);
        }
        hits.push(first);
    }
    (hits, inner)
}

fn exact_answer() -> bool {
    true
}

fn is_exact(value: &bool) -> bool {
    *value
}

fn field<'a>(document: &'a Document, key: &str) -> Option<Cow<'a, Value>> {
    match key {
        "id" => Some(Cow::Owned(Value::String(document.id.clone()))),
        "revision" => Some(Cow::Owned(Value::String(document.revision.clone()))),
        "text" => Some(Cow::Owned(Value::String(document.text.clone()))),
        key => document
            .fields
            .get(key.strip_prefix("fields.").unwrap_or(key))
            .map(Cow::Borrowed),
    }
}

fn unsigned_float_cmp(integer: u64, float: f64) -> Ordering {
    if float < 0.0 {
        return Ordering::Greater;
    }
    if float >= 2.0f64.powi(64) {
        return Ordering::Less;
    }
    integer.cmp(&(float as u64)).then_with(|| {
        if float.fract() > 0.0 {
            Ordering::Less
        } else {
            Ordering::Equal
        }
    })
}

fn numeric_cmp(a: &Number, b: &Number) -> Ordering {
    if let Some(x) = a.as_u64() {
        if let Some(y) = b.as_u64() {
            return x.cmp(&y);
        }
        if b.as_i64().is_some() {
            return Ordering::Greater;
        }
        return unsigned_float_cmp(x, b.as_f64().expect("JSON number"));
    }
    if let Some(x) = a.as_i64() {
        if let Some(y) = b.as_i64() {
            return x.cmp(&y);
        }
        if b.as_u64().is_some() {
            return Ordering::Less;
        }
        let y = b.as_f64().expect("JSON number");
        if y >= 0.0 {
            return Ordering::Less;
        }
        return unsigned_float_cmp(x.unsigned_abs(), -y).reverse();
    }
    if b.is_i64() || b.is_u64() {
        return numeric_cmp(b, a).reverse();
    }
    a.as_f64()
        .partial_cmp(&b.as_f64())
        .unwrap_or(Ordering::Equal)
}

pub(super) fn compare(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => Some(numeric_cmp(a, b)),
        (Value::String(a), Value::String(b)) => Some(a.cmp(b)),
        (Value::Bool(a), Value::Bool(b)) => Some(a.cmp(b)),
        (Value::Null, Value::Null) => Some(Ordering::Equal),
        _ => None,
    }
}

fn mapped_date(settings: &Value, key: &str) -> bool {
    let key = key.strip_prefix("fields.").unwrap_or(key);
    let Some(def) = super::mapping::declaration(settings, key) else {
        return false;
    };
    let kind = def
        .as_str()
        .or_else(|| def.get("type").and_then(Value::as_str));
    matches!(kind, Some("date" | "date[]"))
}

fn date_value(v: &Value) -> Option<jiff::Timestamp> {
    if let Some(s) = v.as_str() {
        return s.parse().ok();
    }
    jiff::Timestamp::from_second(v.as_i64()?).ok()
}

fn compare_typed(a: &Value, b: &Value, date: bool) -> Option<Ordering> {
    if date {
        return Some(date_value(a)?.cmp(&date_value(b)?));
    }
    compare(a, b)
}

fn any_value(value: &Value, predicate: impl Fn(&Value) -> bool) -> bool {
    match value {
        Value::Array(items) => items.iter().any(predicate),
        value => predicate(value),
    }
}

impl Filter {
    pub(super) fn matches(&self, doc: &Document, settings: &Value) -> bool {
        match self {
            Self::Eq { field: key, value } => field(doc, key).is_some_and(|v| {
                any_value(&v, |x| {
                    x == value
                        || compare_typed(x, value, mapped_date(settings, key))
                            == Some(Ordering::Equal)
                })
            }),
            Self::Exists { field: key } => field(doc, key).is_some_and(|v| !v.is_null()),
            Self::Prefix { field: key, value } => field(doc, key).is_some_and(|v| {
                any_value(&v, |x| x.as_str().is_some_and(|s| s.starts_with(value)))
            }),
            Self::Range {
                field: key,
                gt,
                gte,
                lt,
                lte,
            } => field(doc, key).is_some_and(|v| {
                any_value(&v, |x| {
                    (x.is_number() || x.is_string())
                        && gt.as_ref().is_none_or(|b| {
                            compare_typed(x, b, mapped_date(settings, key))
                                == Some(Ordering::Greater)
                        })
                        && gte.as_ref().is_none_or(|b| {
                            compare_typed(x, b, mapped_date(settings, key))
                                .is_some_and(|c| c != Ordering::Less)
                        })
                        && lt.as_ref().is_none_or(|b| {
                            compare_typed(x, b, mapped_date(settings, key)) == Some(Ordering::Less)
                        })
                        && lte.as_ref().is_none_or(|b| {
                            compare_typed(x, b, mapped_date(settings, key))
                                .is_some_and(|c| c != Ordering::Greater)
                        })
                })
            }),
            Self::And { filters } => filters.iter().all(|f| f.matches(doc, settings)),
            Self::Or { filters } => filters.iter().any(|f| f.matches(doc, settings)),
            Self::Not { filter } => !filter.matches(doc, settings),
            Self::Nested { path, filter } => {
                let inner = super::mapping::nested_settings(settings, path)
                    .unwrap_or_else(|| serde_json::json!({}));
                nested_objects(doc, path)
                    .iter()
                    .any(|object| filter.matches(object, &inner))
            }
        }
    }
}

fn order_key(value: &Value) -> u8 {
    match value {
        Value::Bool(_) => 0,
        Value::Number(_) => 1,
        Value::String(_) => 2,
        Value::Array(_) => 3,
        Value::Object(_) => 4,
        Value::Null => 5,
    }
}

fn compare_field(left: &Document, right: &Document, sort: &Sort, settings: &Value) -> Ordering {
    let a = field(left, &sort.field);
    let b = field(right, &sort.field);
    match (
        a.as_deref().filter(|x| !x.is_null()),
        b.as_deref().filter(|x| !x.is_null()),
    ) {
        (Some(a), Some(b)) => {
            let collated = || {
                let name = sort.field.strip_prefix("fields.").unwrap_or(&sort.field);
                let locale = super::collation::locale(settings, name)?;
                Some(super::collation::compare(locale, a.as_str()?, b.as_str()?))
            };
            let order = collated()
                .or_else(|| compare_typed(a, b, mapped_date(settings, &sort.field)))
                .unwrap_or_else(|| {
                    order_key(a)
                        .cmp(&order_key(b))
                        .then_with(|| a.to_string().cmp(&b.to_string()))
                });
            match sort.direction {
                Direction::Asc => order,
                Direction::Desc => order.reverse(),
            }
        }
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

/// The scan's order for hits with no search text: each sort key in turn, then the ID.
pub(super) fn compare_hits(
    left: &Document,
    right: &Document,
    sorts: &[Sort],
    settings: &Value,
) -> Ordering {
    sorts
        .iter()
        .map(|sort| compare_field(left, right, sort, settings))
        .find(|order| *order != Ordering::Equal)
        .unwrap_or_else(|| left.id.cmp(&right.id))
}

pub(super) fn exact_identifier(doc: &Document, text: &str) -> bool {
    doc.id.eq_ignore_ascii_case(text)
        || doc
            .fields
            .get("sku")
            .and_then(Value::as_str)
            .is_some_and(|sku| sku.eq_ignore_ascii_case(text))
}

/// How many edits a query word may be from a catalog word that stands in for it: none for
/// up to two letters or a length nobody types, one up to five letters, then two.
pub(super) fn edits(word: &[char]) -> usize {
    match word.len() {
        3..=5 => 1,
        6..=64 => 2,
        _ => 0,
    }
}

/// How many times as many documents must hold a close word for a query word to be taken
/// for a misspelling of it.
pub(super) const RARER: usize = 50;

/// The catalog words that stand in for a query word that few or no documents hold.
pub(super) struct StandIns {
    word: String,
    /// Each with the share of the query word's weight it earns.
    pub(super) near: Vec<(String, f64)>,
}

impl StandIns {
    /// Choose from `near`, the `(edits, documents, word)` of every close word, for a query
    /// word of `length` letters that `own` documents hold: the eight closest, those in most
    /// documents first. A word in `words` already counts for itself. `None` when the word
    /// is common enough to be meant as it is.
    pub(super) fn choose(
        word: &str,
        length: usize,
        own: usize,
        mut near: Vec<(usize, usize, String)>,
        words: &BTreeSet<String>,
    ) -> Option<Self> {
        near.retain(|(_, documents, _)| *documents > 0);
        let most = near.iter().map(|(_, documents, _)| *documents).max()?;
        if own * RARER >= most {
            return None;
        }
        near.sort_unstable_by(|a, b| {
            (a.0, std::cmp::Reverse(a.1), &a.2).cmp(&(b.0, std::cmp::Reverse(b.1), &b.2))
        });
        let near = near
            .into_iter()
            .take(8)
            .filter(|(_, _, near)| !words.contains(near))
            .map(|(edits, _, near)| {
                let shorter = length.min(near.chars().count()).max(1);
                // Each edit costs twice its share of the word's letters.
                let share = 1.0 - 2.0 * edits as f64 / shorter as f64;
                (near, share.max(0.1))
            })
            .collect();
        Some(Self {
            word: word.to_owned(),
            near,
        })
    }
}

/// What each of `words` adds to a score at most, before saturation, and what the word being
/// typed adds, given how many of `population` documents hold a word, and `typed` ones begin
/// like the word being typed. A query word and its stand-ins count as one word, as common as
/// the most common of them, so a rare misspelling in the catalog does not outweigh the word
/// that was meant. The word being typed counts only through what it begins.
pub(super) fn word_parts<'a>(
    words: impl Iterator<Item = &'a String>,
    stand_ins: &[StandIns],
    holding: impl Fn(&str) -> usize,
    (typing, typed): (Option<&str>, usize),
    population: usize,
) -> (Vec<f64>, f64) {
    let mut grouped = BTreeMap::<&str, f64>::new();
    let mut part = idf(population, typed);
    for group in stand_ins {
        let typed = if typing == Some(&group.word) {
            typed
        } else {
            0
        };
        let documents = group
            .near
            .iter()
            .map(|(word, _)| holding(word))
            .fold(holding(&group.word).max(typed), usize::max);
        let whole = idf(population, documents);
        if typing == Some(&group.word) {
            part = whole;
        }
        grouped.insert(&group.word, whole);
        for (word, share) in &group.near {
            let own = grouped.entry(word).or_default();
            *own = own.max(share * whole);
        }
    }
    let parts = words
        .map(|word| match grouped.get(word.as_str()) {
            _ if typing == Some(word) => 0.0,
            Some(part) => *part,
            None => idf(population, holding(word)),
        })
        .collect();
    (parts, part)
}

/// The frequency of the word being typed in a document whose words that begin like it weigh
/// `all` together, and `title` in its title. What a product is called says best what is
/// being typed, so a title's word counts ten times and more what another does.
pub(super) fn typed_frequency(all: f64, title: f64) -> f64 {
    all * 0.1 + title * 0.5
}

/// The edits between a query and a catalog word, read one letter of the word at a time: a
/// letter added, dropped, changed or swapped with the next is one edit.
pub(super) struct Edits<'a> {
    query: &'a [char],
    budget: usize,
    word: Vec<char>,
    /// After each letter of the word, the edits to every start of the query.
    rows: Vec<Vec<usize>>,
}

impl<'a> Edits<'a> {
    pub(super) fn new(query: &'a [char], budget: usize) -> Self {
        Self {
            query,
            budget,
            word: Vec::new(),
            rows: vec![(0..=query.len()).collect()],
        }
    }

    /// Forget all but the first `length` letters.
    pub(super) fn keep(&mut self, length: usize) {
        self.word.truncate(length);
        self.rows.truncate(length + 1);
    }

    pub(super) fn word(&self) -> &[char] {
        &self.word
    }

    /// Add a letter. False when no word starting with these letters is within the budget.
    pub(super) fn push(&mut self, letter: char) -> bool {
        let length = self.word.len() + 1;
        let previous = &self.rows[length - 1];
        let mut row = Vec::with_capacity(self.query.len() + 1);
        row.push(length);
        for (i, a) in self.query.iter().enumerate() {
            let mut edits = (previous[i + 1] + 1)
                .min(row[i] + 1)
                .min(previous[i] + usize::from(*a != letter));
            if i > 0 && length > 1 && self.query[i - 1] == letter && *a == self.word[length - 2] {
                edits = edits.min(self.rows[length - 2][i - 1] + 1);
            }
            row.push(edits);
        }
        let least = |row: &[usize]| row.iter().min().is_some_and(|least| *least <= self.budget);
        // The next letter may still swap with this one.
        let alive = least(&row) || previous.iter().any(|edits| *edits < self.budget);
        self.word.push(letter);
        self.rows.push(row);
        alive
    }

    /// The edits to the whole query, when within the budget.
    pub(super) fn distance(&self) -> Option<usize> {
        let edits = self.rows[self.word.len()][self.query.len()];
        (edits <= self.budget).then_some(edits)
    }
}

fn edit_distance(query: &[char], word: &str, budget: usize) -> Option<usize> {
    let mut edits = Edits::new(query, budget);
    word.chars()
        .all(|letter| edits.push(letter))
        .then(|| edits.distance())?
}

fn field_values(value: &Value) -> &[Value] {
    match value {
        Value::Array(values) => values,
        scalar => std::slice::from_ref(scalar),
    }
}

fn facets(
    matches: &[(Document, f64)],
    keys: &[String],
    settings: &Value,
) -> BTreeMap<String, Vec<Bucket>> {
    let mut result = BTreeMap::new();
    for key in keys {
        let numbers = fields::counts_numbers(settings, key);
        let mut counts = BTreeMap::<String, Bucket>::new();
        for (doc, _) in matches {
            if let Some(value) = field(doc, key) {
                let mut seen = BTreeSet::new();
                for item in field_values(&value)
                    .iter()
                    .filter(|x| !x.is_null() && !x.is_object() && !x.is_array())
                {
                    let item = if numbers {
                        &fields::one_number(item)
                    } else {
                        item
                    };
                    let identity = item.to_string();
                    if seen.insert(identity.clone()) {
                        counts
                            .entry(identity)
                            .or_insert_with(|| Bucket {
                                value: item.clone(),
                                count: 0,
                            })
                            .count += 1;
                    }
                }
            }
        }
        let mut buckets: Vec<_> = counts.into_values().collect();
        buckets.sort_by(bucket_order);
        result.insert(key.clone(), buckets);
    }
    result
}

fn metric(matches: &[(Document, f64)], spec: &Metric) -> Result<Value> {
    if matches!(spec.kind, MetricKind::DateHistogram) {
        let (Some(start), Some(end), Some(width)) = (spec.start, spec.end, spec.width) else {
            anyhow::bail!("date_histogram requires start, end, width in seconds");
        };
        ensure!(width > 0 && end > start, "invalid histogram range or width");
        let n = (i128::from(end) - i128::from(start) + i128::from(width) - 1) / i128::from(width);
        ensure!(n <= 10_000, "histogram exceeds 10000 buckets");
        let mut buckets = vec![0u64; n as usize];
        for (doc, _) in matches {
            let Some(v) = field(doc, &spec.field) else {
                continue;
            };
            let mut seen = BTreeSet::new();
            for value in field_values(&v) {
                let t = super::stream::timestamp(value)?;
                if t >= start && t < end {
                    seen.insert(((i128::from(t) - i128::from(start)) / i128::from(width)) as usize);
                }
            }
            for bucket in seen {
                buckets[bucket] += 1;
            }
        }
        return Ok(Value::Array(
            buckets
                .into_iter()
                .enumerate()
                .map(|(i, count)| {
                    let time = (i128::from(start) + i as i128 * i128::from(width)) as i64;
                    serde_json::json!([time, count])
                })
                .collect(),
        ));
    }
    let mut present = 0u64;
    let mut numbers = 0u64;
    let mut sum = 0.0;
    let mut integer_sum = Some(0i128);
    let mut extreme: Option<Value> = None;
    for (doc, _) in matches {
        let Some(value) = field(doc, &spec.field) else {
            continue;
        };
        for v in field_values(&value).iter().filter(|v| !v.is_null()) {
            present += 1;
            if let Some(x) = v.as_f64() {
                numbers += 1;
                match spec.kind {
                    MetricKind::Min | MetricKind::Max => {
                        let desired = if matches!(spec.kind, MetricKind::Min) {
                            Ordering::Less
                        } else {
                            Ordering::Greater
                        };
                        if extreme
                            .as_ref()
                            .is_none_or(|old| compare(v, old) == Some(desired))
                        {
                            extreme = Some(v.clone());
                        }
                    }
                    MetricKind::Sum | MetricKind::Avg => {
                        sum += x;
                        ensure!(sum.is_finite(), "aggregation overflow");
                        let integer = v
                            .as_i64()
                            .map(i128::from)
                            .or_else(|| v.as_u64().map(i128::from));
                        integer_sum = integer_sum.zip(integer).map(|(a, b)| a + b);
                    }
                    MetricKind::Count | MetricKind::DateHistogram => {}
                }
            }
        }
    }
    Ok(match spec.kind {
        MetricKind::Count => Value::from(present),
        MetricKind::Min | MetricKind::Max => extreme.unwrap_or(Value::Null),
        MetricKind::Sum if integer_sum.is_some() => serde_json::to_value(integer_sum)?,
        MetricKind::Sum => Value::from(sum),
        MetricKind::Avg if numbers > 0 => {
            Value::from(integer_sum.map_or(sum, |n| n as f64) / numbers as f64)
        }
        MetricKind::Avg => Value::Null,
        MetricKind::DateHistogram => unreachable!(),
    })
}

pub(super) fn offsets(text: &str, terms: &BTreeSet<String>, prefixes: &[String]) -> Vec<Highlight> {
    super::words::spans(text)
        .filter(|(_, _, word)| {
            terms.contains(word) || prefixes.iter().any(|p| word.starts_with(p.as_str()))
        })
        .map(|(start, end, _)| Highlight { start, end })
        .collect()
}

// Score within the authorized query scope. SQLite's shared FTS table supplies
// candidate IDs, but its corpus statistics also cover other indexes and readers.
// BM25 uses k1=1.2 and b=0 here; field weights are applied to term frequencies.
/// Terms from the best hit that can pull a second document into a long question.
/// Short queries stay exact: a SKU or an identifier must not grow a new candidate set.
pub(super) fn evidence_terms(top: &Document, query: &BTreeSet<String>) -> Vec<String> {
    let mut terms: Vec<String> = super::words::words(&top.text)
        .filter(|term| term.chars().count() >= 5 && !query.contains(term))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    terms.sort_by(|left, right| right.len().cmp(&left.len()).then(left.cmp(right)));
    terms.truncate(4);
    terms
}

/// Every word of a document's ID, text and string fields with the weight of the field it
/// came from: the field's boost, else 4 for the ID and `sku`, 2 for `title` and 1 for the
/// rest. The full-text index keeps a title or SKU only as a string, so only a string one
/// counts. `visit` is also told whether the word is in the title.
fn visit_words(
    doc: &Document,
    boosts: &BTreeMap<String, f64>,
    mut visit: impl FnMut(String, f64, bool),
) {
    let mut add = |name: &str, text: &str, default: f64| {
        let weight = boosts.get(name).copied().unwrap_or(default);
        for term in super::words::words(text) {
            visit(term, weight, name == "title");
        }
    };
    add("id", &doc.id, 4.0);
    add("text", &doc.text, 1.0);
    for (key, value) in &doc.fields {
        let default = match key.as_str() {
            "sku" | "title" if !value.is_string() => continue,
            "sku" => 4.0,
            "title" => 2.0,
            _ => 1.0,
        };
        for v in field_values(value).iter().filter_map(Value::as_str) {
            add(key, v, default);
        }
    }
}

/// Every word of a document with its weighted frequency, and the same of its title alone:
/// what [`frequency`] gives a word the query names, summed in the same order, so scores
/// built from it are the same.
pub(super) fn word_weights(
    doc: &Document,
    boosts: &BTreeMap<String, f64>,
) -> [BTreeMap<String, f64>; 2] {
    let mut weights = [BTreeMap::new(), BTreeMap::new()];
    visit_words(doc, boosts, |term, weight, title| {
        if title {
            *weights[1].entry(term.clone()).or_default() += weight;
        }
        *weights[0].entry(term).or_default() += weight;
    });
    weights
}

/// A document's weighted frequency of each query word, and of the word being typed, if any
/// of its words begin like it; analyzed fields count under their own words.
fn frequency(
    doc: &Document,
    words: &BTreeSet<String>,
    typing: Option<&str>,
    analyzed: &[super::analysis::Query],
    boosts: &BTreeMap<String, f64>,
) -> (BTreeMap<String, f64>, Option<f64>) {
    let mut frequency = BTreeMap::<String, f64>::new();
    let mut begun = BTreeMap::<String, [f64; 2]>::new();
    visit_words(doc, boosts, |term, weight, title| {
        if typing.is_some_and(|start| term.starts_with(start)) {
            let begun = begun.entry(term.clone()).or_default();
            begun[0] += weight;
            begun[1] += if title { weight } else { 0.0 };
        }
        if words.contains(&term) {
            *frequency.entry(term).or_default() += weight;
        }
    });
    let typed = (!begun.is_empty()).then(|| {
        let sum = |at: usize| begun.values().fold(0.0, |sum, weights| sum + weights[at]);
        typed_frequency(sum(0), sum(1))
    });
    // An analyzed field's tokens count under their own stored words, so a token never
    // shares document frequency with a plain term of the same spelling.
    for query in analyzed {
        let Some(value) = doc.fields.get(&query.field) else {
            continue;
        };
        let weight = boosts.get(&query.field).copied().unwrap_or(1.0);
        for text in field_values(value).iter().filter_map(Value::as_str) {
            for token in query.index.analyze(text) {
                if query.tokens.contains(&token) {
                    *frequency
                        .entry(super::analysis::word(&query.field, &token))
                        .or_default() += weight;
                }
            }
        }
    }
    (frequency, typed)
}

/// The weight of a word that `df` of `population` documents hold.
pub(super) fn idf(population: usize, df: usize) -> f64 {
    let df = df as f64;
    ((population as f64 - df + 0.5) / (df + 0.5)).ln_1p()
}

/// A word's weighted frequency in a document, saturated below [`SATURATION`].
pub(super) fn saturate(weight: f64) -> f64 {
    (weight * SATURATION) / (weight + 1.2)
}

/// What [`saturate`] approaches and never reaches.
pub(super) const SATURATION: f64 = 2.2;

/// What a text search looks for.
pub(super) struct Asked<'a> {
    pub(super) words: &'a BTreeSet<String>,
    /// The word being typed, if any.
    pub(super) prefixes: &'a [String],
    pub(super) fuzzy: bool,
    pub(super) question: bool,
}

/// Add the words that the index's and the request's synonyms give each query word.
fn add_synonyms(
    words: &mut BTreeSet<String>,
    request: &SearchRequest,
    settings: &Value,
) -> Result<()> {
    let mut synonyms: BTreeMap<String, Vec<String>> = settings
        .get("synonyms")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    synonyms.extend(request.synonyms.clone());
    // Query words have no accents, so the words synonyms are listed under lose theirs.
    let synonyms: BTreeMap<String, Vec<String>> = synonyms
        .into_iter()
        .map(|(word, alternatives)| {
            let mut folded = super::words::words(&word);
            match (folded.next(), folded.next()) {
                (Some(only), None) => (only, alternatives),
                _ => (word.clone(), alternatives),
            }
        })
        .collect();
    for origin in words.clone() {
        if let Some(alternatives) = synonyms.get(&origin) {
            for alternative in alternatives {
                words.extend(super::words::words(alternative));
            }
        }
    }
    Ok(())
}

/// Whether `document` may match the text of `request`: false only when it surely does not.
/// Text that matches more than its own words may match any document.
pub(super) fn may_match_text(
    document: &Document,
    request: &SearchRequest,
    settings: &Value,
) -> Result<bool> {
    let text = request.text.trim();
    let mut words: BTreeSet<String> = super::words::words(text).collect();
    if words.is_empty()
        || words.len() >= 8
        || request.prefix
        || request.fuzzy
        || settings.get("fuzzy").and_then(Value::as_bool) == Some(true)
        || !super::analysis::query(settings, text)?.is_empty()
    {
        return Ok(true);
    }
    add_synonyms(&mut words, request, settings)?;
    let mut found = exact_identifier(document, text);
    visit_words(document, &BTreeMap::new(), |word, _, _| {
        found |= words.contains(&word)
    });
    Ok(found)
}

/// Add every match's score among `population` documents.
fn rank_candidates(
    matches: &mut [(Document, f64)],
    words: &BTreeSet<String>,
    typing: Option<&str>,
    stand_ins: &[StandIns],
    analyzed: &[super::analysis::Query],
    boosts: &BTreeMap<String, f64>,
    population: usize,
) {
    let frequencies: Vec<_> = matches
        .iter()
        .map(|(doc, _)| frequency(doc, words, typing, analyzed, boosts))
        .collect();
    let mut documents = BTreeMap::<&String, usize>::new();
    let mut begun = 0;
    for (frequency, typed) in &frequencies {
        for term in frequency.keys() {
            *documents.entry(term).or_default() += 1;
        }
        begun += usize::from(typed.is_some());
    }
    let (parts, typed_part) = word_parts(
        documents.keys().copied(),
        stand_ins,
        |word| documents.get(&word.to_owned()).copied().unwrap_or(0),
        (typing, begun),
        population,
    );
    let parts: BTreeMap<&String, f64> = documents.keys().copied().zip(parts).collect();
    for ((_, score), (frequency, typed)) in matches.iter_mut().zip(&frequencies) {
        for (term, weight) in frequency {
            *score += parts[term] * saturate(*weight);
        }
        if let Some(typed) = typed {
            *score += typed_part * saturate(*typed);
        }
    }
}

impl Snapshot {
    pub fn eligible(
        &self,
        filter: Option<&Filter>,
        principals: &[String],
    ) -> Result<Vec<Document>> {
        let mut documents = Vec::new();
        let settings = self.settings()?;
        self.visit_filtered(filter, &settings, principals, |document| {
            documents.push(document);
            Ok(())
        })?;
        Ok(documents)
    }

    /// Visit, in ID order, the readable documents that match `filter`. Filters on mapped
    /// fields select candidates from the typed field index before any body is decoded.
    fn visit_filtered(
        &self,
        filter: Option<&Filter>,
        settings: &Value,
        principals: &[String],
        mut visit: impl FnMut(Document) -> Result<()>,
    ) -> Result<()> {
        let mut bound = vec![
            SqlValue::Text(self.index.clone()),
            SqlValue::Text(serde_json::to_string(principals)?),
        ];
        let Some(candidates) =
            filter.and_then(|f| super::fields::candidates(f, settings, &mut bound))
        else {
            return self.visit_documents(principals, |document| {
                if filter.is_none_or(|f| f.matches(&document, settings)) {
                    visit(document)?;
                }
                Ok(())
            });
        };
        // The unary plus keeps SQLite from walking the whole index by name; it reads the
        // candidate rows by row ID, in row ID order, instead.
        let sql = format!(
            "SELECT d.body FROM loci_documents d
             WHERE d.rowid IN ({candidates}) AND +d.idx=?1{ACCESS}"
        );
        let mut statement = self.db.prepare(&sql)?;
        let mut rows = statement.query(params_from_iter(bound))?;
        let mut documents = Vec::new();
        while let Some(row) = rows.next()? {
            let document: Document = serde_json::from_str(&row.get::<_, String>(0)?)?;
            if filter.is_none_or(|f| f.matches(&document, settings)) {
                documents.push(document);
            }
        }
        // Sorting decoded documents is cheaper than having SQLite sort their bodies.
        documents.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        documents.into_iter().try_for_each(visit)
    }

    /// The documents among `ids` that still exist, that `principals` may read, and that
    /// match `filter`, in ID order.
    pub fn eligible_among(
        &self,
        ids: &BTreeSet<String>,
        filter: Option<&Filter>,
        principals: &[String],
    ) -> Result<Vec<Document>> {
        let settings = self.settings()?;
        let mut documents = Vec::new();
        for id in ids {
            if let Some(document) = self.document(id, principals)?
                && filter.is_none_or(|f| f.matches(&document, &settings))
            {
                documents.push(document);
            }
        }
        Ok(documents)
    }

    pub fn search(&self, request: &SearchRequest, principals: &[String]) -> Result<SearchPage> {
        self.search_with(request, principals, true)
    }

    /// The same search without the index-backed listing path, to check one against the other.
    #[cfg(test)]
    pub(crate) fn search_by_scan(
        &self,
        request: &SearchRequest,
        principals: &[String],
    ) -> Result<SearchPage> {
        self.search_with(request, principals, false)
    }

    fn search_with(
        &self,
        request: &SearchRequest,
        principals: &[String],
        listing: bool,
    ) -> Result<SearchPage> {
        ensure!(
            request.cursor.is_none(),
            "use Catalog::search to resume a cursor"
        );
        let text = request.text.trim();
        let mut words: BTreeSet<_> = super::words::words(text).collect();
        // The word being typed: the last one, unless the text already ends with a space.
        let prefixes: Vec<String> =
            if request.prefix && !request.text.ends_with(char::is_whitespace) {
                super::words::words(text).last().into_iter().collect()
            } else {
                Vec::new()
            };
        let question = words.len() >= 8;
        ensure!(words.len() <= 128, "at most 128 query terms");
        let settings = self.settings()?;
        if listing && let Some(page) = self.listing(request, principals, &settings)? {
            return Ok(page);
        }
        let analyzed = super::analysis::query(&settings, text)?;
        let mut boosts: BTreeMap<String, f64> = settings
            .get("boosts")
            .cloned()
            .map(serde_json::from_value)
            .transpose()?
            .unwrap_or_default();
        boosts.extend(request.boosts.clone());
        ensure!(
            boosts
                .values()
                .all(|x| x.is_finite() && *x > 0.0 && *x <= 100.0),
            "invalid field boost"
        );
        add_synonyms(&mut words, request, &settings)?;
        let fuzzy = request.fuzzy || settings.get("fuzzy").and_then(Value::as_bool) == Some(true);
        if listing
            && !text.is_empty()
            && analyzed.is_empty()
            && let Some(page) = self.ranked(
                request,
                principals,
                &settings,
                Asked {
                    words: &words,
                    prefixes: &prefixes,
                    fuzzy,
                    question,
                },
            )?
        {
            return Ok(page);
        }
        let typing = prefixes.first().map(String::as_str);
        let mut stand_ins = Vec::new();
        if !words.is_empty() && fuzzy {
            let mut vocabulary = BTreeMap::<String, usize>::new();
            let mut begun = 0;
            self.visit_filtered(request.filter.as_ref(), &settings, principals, |doc| {
                let mut own = BTreeSet::new();
                visit_words(&doc, &BTreeMap::new(), |word, _, _| {
                    own.insert(word);
                });
                begun += usize::from(
                    typing.is_some_and(|start| own.iter().any(|word| word.starts_with(start))),
                );
                for word in own {
                    *vocabulary.entry(word).or_default() += 1;
                }
                Ok(())
            })?;
            for origin in &words {
                let chars: Vec<_> = origin.chars().collect();
                let budget = edits(&chars);
                if budget == 0 {
                    continue;
                }
                let near = vocabulary
                    .iter()
                    .filter_map(|(word, documents)| {
                        let distance = edit_distance(&chars, word, budget)?;
                        (distance > 0).then(|| (distance, *documents, word.clone()))
                    })
                    .collect();
                let own = if typing == Some(origin) {
                    begun
                } else {
                    vocabulary.get(origin).copied().unwrap_or(0)
                };
                stand_ins.extend(StandIns::choose(origin, chars.len(), own, near, &words));
            }
            for group in &stand_ins {
                words.extend(group.near.iter().map(|(word, _)| word.clone()));
            }
        }
        ensure!(words.len() <= 512, "at most 512 expanded query terms");
        let mut matches: Vec<(Document, f64)> = Vec::new();
        if text.is_empty() {
            matches = self
                .eligible(request.filter.as_ref(), principals)?
                .into_iter()
                .map(|d| (d, 0.0))
                .collect();
        } else {
            // Quote individual tokens so user text is always literal FTS input.
            let expression = words
                .iter()
                .map(|t| format!("\"{t}\""))
                .chain(prefixes.iter().map(|p| format!("\"{p}\"*")))
                .collect::<Vec<_>>()
                .join(" OR ");
            let full_text = if expression.is_empty() {
                "SELECT rowid FROM loci_fts WHERE 0 AND ?3 IS NULL"
            } else {
                "SELECT rowid FROM loci_fts WHERE loci_fts MATCH ?3"
            };
            // An ID or string sku equal to the text ignoring ASCII case tokenizes like the
            // text, so the phrase on the identifiers column finds it without reading every
            // document. The scan stays for text that may not form a token (it needs a cased
            // letter or a digit, which survive diacritic folding) and for text shaped like the
            // JSON of an array or object sku, which the column does not hold.
            let phrase_safe = text
                .chars()
                .any(|c| c.is_numeric() || c.is_lowercase() || c.is_uppercase())
                && !text.starts_with(['[', '{']);
            let identifiers = if phrase_safe {
                "d.rowid IN (SELECT rowid FROM loci_fts WHERE loci_fts MATCH ?5)
                 AND +d.idx=?1"
            } else {
                "d.idx=?1 AND ?5 IS NOT NULL"
            };
            let phrase = format!("identifiers : \"{}\"", text.replace('"', "\"\""));
            let sql = format!("WITH matched AS MATERIALIZED ({full_text})
                SELECT d.body FROM matched m JOIN loci_documents d ON d.rowid=m.rowid
                WHERE d.idx=?1{ACCESS}
                UNION ALL SELECT d.body FROM loci_documents d WHERE {identifiers}{ACCESS}
                AND (d.id=?4 COLLATE NOCASE OR json_extract(d.body,'$.fields.sku')=?4 COLLATE NOCASE)
                AND NOT EXISTS(SELECT 1 FROM matched m WHERE m.rowid=d.rowid)");
            let mut stmt = self.db.prepare(&sql)?;
            let mut rows = stmt.query(params![
                self.index,
                serde_json::to_string(principals)?,
                expression,
                text,
                phrase
            ])?;
            while let Some(row) = rows.next()? {
                let body: String = row.get(0)?;
                let doc = serde_json::from_str(&body)?;
                if request
                    .filter
                    .as_ref()
                    .is_none_or(|f| f.matches(&doc, &settings))
                {
                    matches.push((doc, 0.0));
                }
            }
            drop(rows);
            drop(stmt);
            // Fields with an analyzer match through their stored words. An n-gram field needs
            // half of the query's grams, counted per row ID before any document is read.
            let mut seen: BTreeSet<String> = matches.iter().map(|(d, _)| d.id.clone()).collect();
            for query in &analyzed {
                let mut counts = std::collections::HashMap::<i64, usize>::new();
                let mut postings = self.db.prepare_cached(
                    "SELECT rowid FROM loci_analyzed WHERE loci_analyzed MATCH ?1",
                )?;
                for token in &query.tokens {
                    let word = super::analysis::word(&query.field, token);
                    let mut rows = postings.query([format!("\"{word}\"")])?;
                    while let Some(row) = rows.next()? {
                        *counts.entry(row.get(0)?).or_default() += 1;
                    }
                }
                let needed = query.needed();
                let mut found: Vec<i64> = counts
                    .into_iter()
                    .filter(|(_, n)| *n >= needed)
                    .map(|(rowid, _)| rowid)
                    .collect();
                found.sort_unstable();
                let mut body = self.db.prepare_cached(&format!(
                    "SELECT d.body FROM loci_documents d WHERE d.rowid=?3 AND d.idx=?1{ACCESS}"
                ))?;
                let principals = serde_json::to_string(principals)?;
                for rowid in found {
                    let Some(text) = body
                        .query_row(params![self.index, principals, rowid], |r| {
                            r.get::<_, String>(0)
                        })
                        .optional()?
                    else {
                        continue;
                    };
                    let doc: Document = serde_json::from_str(&text)?;
                    if !seen.contains(&doc.id)
                        && request
                            .filter
                            .as_ref()
                            .is_none_or(|f| f.matches(&doc, &settings))
                    {
                        seen.insert(doc.id.clone());
                        matches.push((doc, 0.0));
                    }
                }
            }
            if request.sort.is_empty() && matches.len() > 1 {
                let population = if let Some(filter) = &request.filter {
                    let mut count = 0;
                    self.visit_filtered(Some(filter), &settings, principals, |_| {
                        count += 1;
                        Ok(())
                    })?;
                    count
                } else {
                    let sql =
                        format!("SELECT count(*) FROM loci_documents d WHERE d.idx=?1{ACCESS}");
                    self.db.query_row(
                        &sql,
                        params![self.index, serde_json::to_string(principals)?],
                        |r| r.get(0),
                    )?
                };
                rank_candidates(
                    &mut matches,
                    &words,
                    typing,
                    &stand_ins,
                    &analyzed,
                    &boosts,
                    population,
                );
            }
            if question && request.sort.is_empty() && !matches.is_empty() {
                let top = matches
                    .iter()
                    .max_by(|left, right| {
                        left.1
                            .total_cmp(&right.1)
                            .then_with(|| right.0.id.cmp(&left.0.id))
                    })
                    .map(|(doc, _)| doc.clone());
                if let Some(top) = top {
                    let extra = evidence_terms(&top, &words);
                    if !extra.is_empty() {
                        let expression = extra
                            .iter()
                            .map(|term| format!("\"{term}\""))
                            .collect::<Vec<_>>()
                            .join(" OR ");
                        let sql = format!(
                            "SELECT d.body FROM loci_fts
                             JOIN loci_documents d ON d.rowid = loci_fts.rowid
                             WHERE loci_fts MATCH ?3 AND d.idx=?1{ACCESS}
                             LIMIT 24"
                        );
                        let mut seen: BTreeSet<_> =
                            matches.iter().map(|(doc, _)| doc.id.clone()).collect();
                        let mut stmt = self.db.prepare(&sql)?;
                        let mut rows = stmt.query(params![
                            self.index,
                            serde_json::to_string(principals)?,
                            expression
                        ])?;
                        while let Some(row) = rows.next()? {
                            let doc: Document = serde_json::from_str(&row.get::<_, String>(0)?)?;
                            if seen.insert(doc.id.clone())
                                && request
                                    .filter
                                    .as_ref()
                                    .is_none_or(|filter| filter.matches(&doc, &settings))
                            {
                                matches.push((doc, 0.0));
                            }
                        }
                        words.extend(extra);
                        let population = matches.len().max(1);
                        for (_, score) in &mut matches {
                            *score = 0.0;
                        }
                        rank_candidates(
                            &mut matches,
                            &words,
                            typing,
                            &stand_ins,
                            &analyzed,
                            &boosts,
                            population,
                        );
                    }
                }
            }
        }
        matches.sort_by(|(a, sa), (b, sb)| {
            for sort in &request.sort {
                let order = compare_field(a, b, sort, &settings);
                if order != Ordering::Equal {
                    return order;
                }
            }
            if !text.is_empty() && request.sort.is_empty() {
                exact_identifier(b, text)
                    .cmp(&exact_identifier(a, text))
                    .then_with(|| sb.total_cmp(sa))
                    .then_with(|| a.id.cmp(&b.id))
            } else {
                a.id.cmp(&b.id)
            }
        });
        // With facet filters, `matches` holds what `filter` matches; hits pass every facet
        // filter as well, and each facet with its own filter counts what passes the others.
        let keys: Vec<&String> = request.facet_filters.keys().collect();
        let passes: Vec<Vec<bool>> = matches
            .iter()
            .map(|(doc, _)| {
                request
                    .facet_filters
                    .values()
                    .map(|filter| filter.matches(doc, &settings))
                    .collect()
            })
            .collect();
        let without = |key: Option<&String>| -> Vec<(Document, f64)> {
            matches
                .iter()
                .zip(&passes)
                .filter(|(_, pass)| pass.iter().zip(&keys).all(|(ok, k)| *ok || Some(*k) == key))
                .map(|(m, _)| m.clone())
                .collect()
        };
        let mut facet_sets = BTreeMap::new();
        for key in request
            .facets
            .iter()
            .filter(|k| request.facet_filters.contains_key(*k))
        {
            facet_sets.insert(
                key.clone(),
                facets(&without(Some(key)), std::slice::from_ref(key), &settings),
            );
        }
        let mut name_sets = Vec::new();
        for spec in &request.nested_facets {
            for key in keys.iter().copied() {
                if let Some(name) = key
                    .strip_prefix(&spec.path)
                    .and_then(|rest| rest.strip_prefix(':'))
                {
                    let counted = nested_facets(&without(Some(key)), std::slice::from_ref(spec))?;
                    let buckets = counted
                        .get(&spec.path)
                        .and_then(|names| names.get(name))
                        .cloned();
                    name_sets.push((spec.path.clone(), name.to_owned(), buckets));
                }
            }
        }
        if !keys.is_empty() {
            matches = without(None);
        }
        let cap = request.match_limit.clamp(1, 100_000);
        let (exact, limit_reason) = if matches.len() > cap {
            matches.truncate(cap);
            (false, Some("match_limit".to_string()))
        } else {
            (true, None)
        };
        let mut facets = facets(&matches, &request.facets, &settings);
        facets.extend(facet_sets.into_values().flatten());
        let mut nested_facets = nested_facets(&matches, &request.nested_facets)?;
        for (path, name, buckets) in name_sets {
            let names = nested_facets.entry(path).or_default();
            match buckets {
                Some(buckets) => names.insert(name, buckets),
                None => names.remove(&name),
            };
        }
        let aggregations = request
            .aggregations
            .iter()
            .map(|(key, spec)| Ok((key.clone(), metric(&matches, spec)?)))
            .collect::<Result<_>>()?;
        let total = matches.len();
        let (hits, inner_hits, total_groups) = if let Some(group) = &request.group {
            ensure!(group.size <= 100, "group size must be at most 100");
            let groups = collapse(matches.into_iter().map(|(d, _)| d), group);
            let count = groups.len();
            let (hits, inner) = group_page(groups, request.offset, request.limit, group.size);
            (hits, inner, Some(count))
        } else {
            let hits: Vec<_> = matches
                .into_iter()
                .skip(request.offset)
                .take(request.limit)
                .map(|(d, _)| d)
                .collect();
            (hits, BTreeMap::new(), None)
        };
        let highlights = if request.highlight {
            hits.iter()
                .map(|doc| (doc.id.clone(), offsets(&doc.text, &words, &prefixes)))
                .collect()
        } else {
            BTreeMap::new()
        };
        Ok(SearchPage {
            generation: self.generation,
            total,
            hits,
            facets,
            aggregations,
            highlights,
            next_cursor: None,
            exact,
            limit_reason,
            total_groups,
            inner_hits,
            nested_facets,
        })
    }

    pub fn suggest(
        &self,
        prefix: &str,
        limit: usize,
        principals: &[String],
    ) -> Result<Vec<String>> {
        let prefix = prefix.trim().to_lowercase();
        if prefix.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut counts = BTreeMap::<String, usize>::new();
        self.visit_documents(principals, |doc| {
            let mut values: BTreeSet<_> = crate::terms(&doc.text).collect();
            values.insert(doc.id);
            for name in ["title", "sku"] {
                if let Some(s) = doc.fields.get(name).and_then(Value::as_str) {
                    values.insert(s.to_owned());
                }
            }
            for value in values
                .into_iter()
                .filter(|s| s.to_lowercase().starts_with(&prefix))
            {
                *counts.entry(value).or_default() += 1;
            }
            Ok(())
        })?;
        let mut ranked: Vec<_> = counts.into_iter().collect();
        ranked.sort_by(|(a, x), (b, y)| y.cmp(x).then_with(|| a.cmp(b)));
        Ok(ranked.into_iter().take(limit).map(|(s, _)| s).collect())
    }
}
