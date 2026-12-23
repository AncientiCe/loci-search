//! A whole catalog on Loci and Elasticsearch: listings generated from the products
//! themselves, which must return the same answer on both, and the relevance of
//! half-typed and misspelled queries.
//!
//! The products of [`super::catalog`] gain what a shop adds to them. Attributes come from
//! the data. Variant groups, prices, listing dates and the stock of a few shops are not in
//! any public set, so they are made up from a fixed seed.
use super::catalog::{
    Dataset, Elastic, Judged, Kind, Latency, Product, hit_ids, load, milliseconds, ndcg10,
    summarize,
};
use super::{Interval, bootstrap};
use crate::store::{Catalog, Filter, SearchPage, SearchRequest, Snapshot};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Instant;

pub struct Settings<'a> {
    pub dataset: &'a std::path::Path,
    pub db: &'a std::path::Path,
    pub elastic_url: &'a str,
    /// Generated listings.
    pub listings: usize,
}

#[derive(Debug, Serialize)]
pub struct CompareReport {
    dataset: &'static str,
    documents: usize,
    elastic_version: String,
    loci_load_seconds: Option<f64>,
    elastic_load_seconds: Option<f64>,
    #[serde(flatten)]
    listed: Listed,
    typing: BTreeMap<String, Relevance>,
    recall_100: Recall,
}

#[derive(Debug, Serialize)]
pub struct SortsReport {
    dataset: &'static str,
    documents: usize,
    elastic_version: String,
    /// Products whose title has a letter outside ASCII, counted when they are loaded.
    foreign_titles: Option<usize>,
    #[serde(flatten)]
    listed: Listed,
}

/// Generated listings asked of both engines, by class.
#[derive(Debug, Serialize)]
struct Listed {
    listings: BTreeMap<&'static str, Class>,
    /// The first listings that differ, with what differs.
    differences: Vec<Difference>,
    /// Loci's slowest listings, in milliseconds.
    slowest: Vec<(f64, Value)>,
    /// The first listing of each class, as each engine was asked.
    examples: BTreeMap<&'static str, Example>,
}

#[derive(Debug, Serialize)]
struct Example {
    loci: Value,
    elastic: Value,
}

#[derive(Debug, Default, Serialize)]
struct Class {
    listings: usize,
    /// Listings whose IDs, order, totals, groups and facet counts are all the same.
    identical: usize,
    /// Listings whose number of groups Elasticsearch estimated wrongly, and that were
    /// compared with its exact count instead.
    recounted_groups: usize,
    loci: Latency,
    elastic: Latency,
}

#[derive(Debug, Serialize)]
struct Difference {
    what: &'static str,
    loci: Value,
    elastic: Value,
    request: Value,
}

#[derive(Debug, Serialize)]
struct Relevance {
    queries: usize,
    loci_ndcg10: f64,
    elastic_ndcg10: f64,
    /// Loci minus Elasticsearch, paired by query.
    difference: Option<Interval>,
    loci: Latency,
    elastic: Latency,
}

/// The share of a query's best-judged products (WANDS Exact, ESCI E) in the first 100, over
/// the queries that have any.
#[derive(Debug, Serialize)]
struct Recall {
    queries: usize,
    loci: f64,
    elastic: f64,
    /// Loci minus Elasticsearch, paired by query.
    difference: Option<Interval>,
}

pub(super) struct Random(u64);

impl Random {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    /// Seeded by a product's ID, so its made-up fields do not depend on the load order.
    fn of(id: &str) -> Self {
        let seed = id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        let mut random = Self::new(seed);
        random.below(1);
        random
    }

    pub(super) fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n
    }

    pub(super) fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

pub(super) const SHOPS: [&str; 4] = ["berlin", "paris", "cluj", "oslo"];

/// The keyword fields each set has of its own.
fn keywords(kind: Kind) -> [&'static str; 2] {
    match kind {
        Kind::Wands => ["class", "category"],
        Kind::Esci => ["brand", "color"],
    }
}

/// Add what a shop adds to product number `number`.
pub(super) fn enrich(kind: Kind, number: usize, product: &mut Product) {
    let fields = &mut product.document.fields;
    let mut random = Random::of(&product.document.id);
    let mut attributes = Vec::new();
    match kind {
        Kind::Wands => {
            let features = fields.get("features").and_then(Value::as_str);
            for (name, value) in features
                .unwrap_or_default()
                .split('|')
                .filter_map(|feature| feature.split_once(':'))
                .map(|(name, value)| (name.trim(), value.trim()))
                .filter(|(name, value)| !name.is_empty() && !value.is_empty())
            {
                attributes.push(json!({"name": name, "value": value}));
            }
        }
        Kind::Esci => {
            for name in keywords(kind) {
                if let Some(value) = fields.get(name) {
                    attributes.push(json!({"name": name, "value": value}));
                }
            }
        }
    }
    let mut add = |name: &str, value: Value| {
        product.elastic[name] = value.clone();
        fields.insert(name.to_owned(), value);
    };
    if !attributes.is_empty() {
        add("attributes", Value::Array(attributes));
    }
    // Three neighbouring products stand for the variants of one.
    add("group", json!(format!("g{}", number / 3)));
    if random.below(10) != 0 {
        add("price", json!(random.below(50_000) as f64 / 100.0));
    }
    let day = random.below(365);
    let listed = jiff::civil::date(2025, 1, 1) + jiff::Span::new().days(day as i64);
    add("listed", json!(format!("{listed}T00:00:00Z")));
    for shop in SHOPS {
        if random.below(5) != 0 {
            add(&format!("stock.{shop}"), json!(random.below(20)));
        }
    }
    product.elastic["product_id"] = json!(product.document.id);
}

pub(super) fn loci_settings(dataset: &Dataset) -> Value {
    let mut settings = dataset.loci_settings();
    let mappings = &mut settings["mappings"];
    mappings["attributes"] = json!({"type": "nested", "properties":
        {"name": "keyword", "value": "keyword"}});
    mappings["group"] = json!("keyword");
    mappings["price"] = json!("number");
    mappings["listed"] = json!("date");
    mappings["stock.*"] = json!("integer");
    settings
}

/// The Elasticsearch index with the same fields, analyzers and pattern.
pub(super) fn elastic_index(dataset: &Dataset) -> Value {
    let mut properties = dataset.elastic_properties();
    properties["title"]["fields"]["starts"] =
        json!({"type": "text", "analyzer": "starts", "search_analyzer": "folding"});
    properties["product_id"] = json!({"type": "keyword"});
    properties["attributes"] = json!({"type": "nested", "properties":
        {"name": {"type": "keyword"}, "value": {"type": "keyword"}}});
    properties["group"] = json!({"type": "keyword"});
    properties["price"] = json!({"type": "double"});
    properties["listed"] = json!({"type": "date"});
    properties["stock"] = json!({"type": "object", "dynamic": true});
    json!({
        "settings": {
            "number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1",
            "max_result_window": 2_000_000, "max_inner_result_window": 200,
            "analysis": {
                "filter": {"starts": {"type": "edge_ngram", "min_gram": 1, "max_gram": 15}},
                "analyzer": {
                    "starts": {"tokenizer": "standard",
                        "filter": ["lowercase", "asciifolding", "starts"]},
                    "folding": {"tokenizer": "standard", "filter": ["lowercase", "asciifolding"]}
                }
            }
        },
        "mappings": {
            "dynamic": "strict", "properties": properties,
            "dynamic_templates": [{"stock":
                {"path_match": "stock.*", "mapping": {"type": "integer"}}}]
        }
    })
}

/// The Elasticsearch field that holds the values of the Loci field `name` as they are.
fn raw(name: &str) -> String {
    match name {
        "id" => "product_id".into(),
        "class" | "category" | "brand" | "color" => format!("{name}.raw"),
        _ => name.to_owned(),
    }
}

fn elastic_filter(filter: &Filter, path: &str) -> Value {
    let field = |name: &str| {
        if path.is_empty() {
            raw(name)
        } else {
            format!("{path}.{name}")
        }
    };
    let all = |filters: &[Filter]| -> Vec<Value> {
        filters.iter().map(|f| elastic_filter(f, path)).collect()
    };
    match filter {
        Filter::Eq { field: name, value } => json!({"term": {field(name): value}}),
        Filter::Exists { field: name } => json!({"exists": {"field": field(name)}}),
        Filter::Prefix { field: name, value } => json!({"prefix": {field(name): value}}),
        Filter::Range {
            field: name,
            gt,
            gte,
            lt,
            lte,
        } => {
            let bounds: serde_json::Map<String, Value> =
                [("gt", gt), ("gte", gte), ("lt", lt), ("lte", lte)]
                    .into_iter()
                    .filter_map(|(op, bound)| Some((op.to_owned(), bound.clone()?)))
                    .collect();
            json!({"range": {field(name): bounds}})
        }
        Filter::And { filters } => json!({"bool": {"filter": all(filters)}}),
        Filter::Or { filters } => {
            json!({"bool": {"should": all(filters), "minimum_should_match": 1}})
        }
        Filter::Not { filter } => json!({"bool": {"must_not": [elastic_filter(filter, path)]}}),
        Filter::Nested { path, filter } => {
            json!({"nested": {"path": path, "query": elastic_filter(filter, path)}})
        }
    }
}

/// Nested facets are compared for these names only: a set can hold thousands of them.
type Names = Vec<String>;

/// The Elasticsearch request that asks what a listing request asks.
pub(super) fn elastic_request(request: &SearchRequest, names: &Names) -> Value {
    let mut body = json!({"size": request.limit, "from": request.offset, "_source": false,
        "track_total_hits": true,
        "query": {"bool": {"filter": request.filter.iter()
            .map(|f| elastic_filter(f, "")).collect::<Vec<_>>()}}});
    let mut sort: Vec<Value> = request
        .sort
        .iter()
        .map(|sort| json!({raw(&sort.field): {"order": sort.direction, "missing": "_last"}}))
        .collect();
    sort.push(json!({"product_id": "asc"}));
    body["sort"] = json!(sort);
    if !request.facet_filters.is_empty() {
        body["post_filter"] = json!({"bool": {"filter": request.facet_filters.values()
            .map(|f| elastic_filter(f, "")).collect::<Vec<_>>()}});
    }
    // Every facet counts what the other facets' filters leave.
    let others = |own: &str| {
        json!({"bool": {"filter": request.facet_filters.iter()
            .filter(|(key, _)| *key != own)
            .map(|(_, f)| elastic_filter(f, "")).collect::<Vec<_>>()}})
    };
    let mut aggregations = serde_json::Map::new();
    for facet in &request.facets {
        aggregations.insert(
            format!("facet:{facet}"),
            json!({"filter": others(facet),
                "aggs": {"values": {"terms": {"field": raw(facet), "size": BUCKETS}}}}),
        );
    }
    for facet in &request.nested_facets {
        for name in names {
            let path = &facet.path;
            aggregations.insert(
                format!("nested:{name}"),
                json!({"filter": others(&format!("{path}:{name}")), "aggs": {"objects": {
                    "nested": {"path": path}, "aggs": {"named": {
                        "filter": {"term": {format!("{path}.{}", facet.name): name}},
                        "aggs": {"values": {
                            "terms": {"field": format!("{path}.{}", facet.value), "size": BUCKETS,
                                "order": [{"documents": "desc"}, {"_key": "asc"}]},
                            "aggs": {"documents": {"reverse_nested": {}}}
                        }}
                    }}
                }}}),
            );
        }
    }
    if let Some(group) = &request.group {
        body["collapse"] = json!({"field": raw(&group.field)});
        if group.size > 0 {
            // Its inner hits include the first, which Loci returns as the hit itself.
            body["collapse"]["inner_hits"] = json!({"name": "others", "size": group.size + 1,
                "sort": body["sort"], "_source": false});
        }
        aggregations.insert(
            "groups".into(),
            json!({"filter": others(""), "aggs": {"count":
                {"cardinality": {"field": raw(&group.field), "precision_threshold": 40_000}}}}),
        );
    }
    if !aggregations.is_empty() {
        body["aggs"] = Value::Object(aggregations);
    }
    body
}

/// Facet values compared per facet, in the order both engines share: count, then value.
const BUCKETS: usize = 100;

/// The number of groups is compared when it is small enough for Elasticsearch's
/// cardinality, an estimate, to be close to exact.
const COUNTED_GROUPS: usize = 5_000;

/// What a listing answered, in one form for both engines.
fn loci_answer(page: &SearchPage, request: &SearchRequest, names: &Names) -> Vec<Value> {
    let buckets = |buckets: Option<&Vec<crate::store::Bucket>>| -> Value {
        buckets
            .into_iter()
            .flatten()
            .take(BUCKETS)
            .map(|b| json!([b.value, b.count]))
            .collect()
    };
    let ids: Vec<&str> = page.hits.iter().map(|d| d.id.as_str()).collect();
    let inner: Vec<Vec<&str>> = ids
        .iter()
        .filter_map(|id| page.inner_hits.get(*id))
        .map(|others| others.iter().map(|d| d.id.as_str()).collect())
        .collect();
    vec![
        json!(page.total),
        json!(ids),
        request
            .facets
            .iter()
            .map(|facet| buckets(page.facets.get(facet)))
            .collect(),
        request
            .nested_facets
            .iter()
            .flat_map(|facet| names.iter().map(|name| (&facet.path, name)))
            .map(|(path, name)| buckets(page.nested_facets.get(path).and_then(|n| n.get(name))))
            .collect(),
        json!(page.total_groups.filter(|groups| *groups <= COUNTED_GROUPS)),
        json!(inner),
    ]
}

const PARTS: [&str; 6] = [
    "total",
    "hits",
    "facets",
    "nested facets",
    "groups",
    "inner hits",
];

/// Where [`PARTS`] has the number of groups.
const GROUPS: usize = 4;

/// The number of groups of a listing, counted from one bucket per group.
fn exact_groups(elastic: &Elastic, body: &Value, field: &str) -> Result<usize> {
    let mut filters = vec![body["query"].clone()];
    filters.extend(body.get("post_filter").cloned());
    // One more than are compared, so a larger number still differs.
    let response = elastic.search(&json!({"size": 0, "query": {"bool": {"filter": filters}},
        "aggs": {"groups": {"terms": {"field": raw(field), "size": COUNTED_GROUPS + 1}}}}))?;
    let buckets = response["aggregations"]["groups"]["buckets"].as_array();
    Ok(buckets.context("missing groups")?.len())
}

fn elastic_answer(
    response: &Value,
    request: &SearchRequest,
    names: &Names,
    loci_groups: Option<usize>,
) -> Result<Vec<Value>> {
    let hits = response["hits"]["hits"]
        .as_array()
        .context("missing Elasticsearch hits")?;
    let aggregations = &response["aggregations"];
    let buckets = |found: &Value, nested: bool| -> Value {
        found["buckets"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|b| {
                let count = if nested { &b["documents"] } else { b };
                json!([b["key"], count["doc_count"]])
            })
            .collect()
    };
    let grouped = request.group.as_ref().is_some_and(|group| group.size > 0);
    let inner: Vec<Vec<&str>> = hits
        .iter()
        .filter(|_| grouped)
        .map(|hit| {
            hit["inner_hits"]["others"]["hits"]["hits"]
                .as_array()
                .into_iter()
                .flatten()
                .skip(1)
                .filter_map(|other| other["_id"].as_str())
                .collect()
        })
        .collect();
    let groups = aggregations["groups"]["count"]["value"].as_u64();
    Ok(vec![
        response["hits"]["total"]["value"].clone(),
        json!(hit_ids(response)?),
        request
            .facets
            .iter()
            .map(|facet| buckets(&aggregations[format!("facet:{facet}")]["values"], false))
            .collect(),
        request
            .nested_facets
            .iter()
            .flat_map(|_| names)
            .map(|name| {
                let named = &aggregations[format!("nested:{name}")]["objects"]["named"];
                buckets(&named["values"], true)
            })
            .collect(),
        // Compared under the same condition as Loci's.
        json!(groups.filter(|_| loci_groups.is_some_and(|groups| groups <= COUNTED_GROUPS))),
        json!(inner),
    ])
}

/// Products drawn at random, whose values make filters that match something.
pub(super) struct Samples {
    products: Vec<BTreeMap<String, Value>>,
    keywords: [&'static str; 2],
    pub(super) names: Names,
}

impl Samples {
    pub(super) fn draw(
        snapshot: &Snapshot,
        kind: Kind,
        documents: usize,
        random: &mut Random,
    ) -> Result<Self> {
        let mut products = Vec::new();
        for _ in 0..200 {
            let request = SearchRequest {
                offset: random.below(documents),
                limit: 1,
                ..SearchRequest::default()
            };
            let page = snapshot.search(&request, &[])?;
            products.extend(page.hits.into_iter().map(|d| d.fields));
        }
        let mut names = Names::new();
        for _ in 0..1000 {
            let product: &BTreeMap<String, Value> = random.pick(&products);
            if let Some(attributes) = product.get("attributes").and_then(Value::as_array)
                && let Some(name) = random.pick(attributes)["name"].as_str()
                && !names.iter().any(|n| n == name)
                && names.len() < 8
            {
                names.push(name.to_owned());
            }
        }
        Ok(Self {
            products,
            keywords: keywords(kind),
            names,
        })
    }

    /// A random product's value of `field`.
    fn value(&self, random: &mut Random, field: &str) -> Value {
        for _ in 0..1000 {
            if let Some(value) = random.pick(&self.products).get(field) {
                return value.clone();
            }
        }
        Value::Null
    }

    fn filter(&self, random: &mut Random, depth: usize) -> Value {
        let keyword = *random.pick(&self.keywords);
        let shop = format!("stock.{}", random.pick(&SHOPS));
        match random.below(if depth == 0 { 7 } else { 10 }) {
            0 | 1 => json!({"op": "eq", "field": keyword, "value": self.value(random, keyword)}),
            2 => {
                let value = self.value(random, keyword);
                let length = random.below(3) + 1;
                let start: String = value
                    .as_str()
                    .unwrap_or_default()
                    .chars()
                    .take(length)
                    .collect();
                json!({"op": "prefix", "field": keyword, "value": start})
            }
            3 => {
                let low = random.below(400);
                json!({"op": "range", "field": "price", "gte": low, "lt": low + random.below(200)})
            }
            4 => json!({"op": "range", "field": shop, "gte": 1 + random.below(18)}),
            5 => {
                let attributes = self.value(random, "attributes");
                let Some(attribute) = attributes.as_array().map(|all| random.pick(all)) else {
                    return json!({"op": "exists", "field": "price"});
                };
                json!({"op": "nested", "path": "attributes", "filter": {"op": "and", "filters": [
                    {"op": "eq", "field": "name", "value": attribute["name"]},
                    {"op": "eq", "field": "value", "value": attribute["value"]}]}})
            }
            6 => match random.below(3) {
                0 => json!({"op": "exists", "field": random.pick(&["price", &shop, keyword])}),
                1 => json!({"op": "eq", "field": shop, "value": random.below(20)}),
                _ => json!({"op": "range", "field": "listed", "gte": self.value(random, "listed")}),
            },
            7 | 8 => {
                let op = *random.pick(&["and", "and", "or"]);
                let filters: Vec<Value> = (0..2 + random.below(2))
                    .map(|_| self.filter(random, depth - 1))
                    .collect();
                json!({"op": op, "filters": filters})
            }
            _ => json!({"op": "not", "filter": self.filter(random, depth - 1)}),
        }
    }

    /// A random listing, and the class it is reported under.
    pub(super) fn listing(
        &self,
        random: &mut Random,
        documents: usize,
    ) -> Result<(&'static str, SearchRequest)> {
        let class = *random.pick(&[
            "filtered",
            "faceted",
            "multi-select facets",
            "nested facets",
            "grouped",
            "deep page",
        ]);
        let mut request = json!({"limit": 1 + random.below(48)});
        if class != "deep page" || random.below(2) == 0 {
            request["filter"] = self.filter(random, 2);
        }
        let shop = format!("stock.{}", random.pick(&SHOPS));
        let sorts: Vec<Value> = (0..random.below(3))
            .map(|_| {
                let field = *random.pick(&["price", "listed", "id", &shop, self.keywords[0]]);
                json!({"field": field, "direction": random.pick(&["asc", "desc"])})
            })
            .collect();
        request["sort"] = json!(sorts);
        let mut facets = || -> Vec<&str> {
            let mut facets = self.keywords.to_vec();
            facets.push(&shop);
            facets.remove(random.below(3));
            facets
        };
        match class {
            "faceted" => request["facets"] = json!(facets()),
            "multi-select facets" => {
                request["facets"] = json!(facets());
                let first = self.keywords[random.below(2)];
                let mut chosen = json!({first:
                    {"op": "eq", "field": first, "value": self.value(random, first)}});
                chosen[&shop] = json!({"op": "range", "field": shop, "gte": random.below(15)});
                request["facet_filters"] = chosen;
            }
            "nested facets" => {
                request["nested_facets"] =
                    json!([{"path": "attributes", "name": "name", "value": "value"}]);
            }
            "grouped" => {
                request["group"] = json!({"field": "group", "size": random.below(4)});
                request["offset"] = json!(random.pick(&[0, 0, 40]));
            }
            "deep page" => request["offset"] = json!(random.below(documents / 4)),
            _ => {}
        }
        let request = serde_json::from_value(request.clone())
            .with_context(|| format!("generated request {request}"))?;
        Ok((class, request))
    }
}

/// `query` with `edits` random edits: a letter dropped, doubled, replaced or swapped with
/// the next, inside words of four letters or more. `None` when it has no such word.
pub(super) fn misspell(query: &str, edits: usize, random: &mut Random) -> Option<String> {
    let mut letters: Vec<char> = query.chars().collect();
    for _ in 0..edits {
        let word = |at: usize, letters: &[char]| letters[at].is_alphabetic();
        let places: Vec<usize> = (1..letters.len().saturating_sub(2))
            .filter(|at| (at - 1..at + 3).all(|near| word(near, &letters)))
            .collect();
        if places.is_empty() {
            return None;
        }
        let at = *random.pick(&places);
        match random.below(4) {
            0 => {
                letters.remove(at);
            }
            1 => letters.insert(at, letters[at]),
            2 => letters[at] = char::from(b'a' + random.below(26) as u8),
            _ => letters.swap(at, at + 1),
        }
    }
    let typo: String = letters.into_iter().collect();
    (typo != query).then_some(typo)
}

pub fn run(settings: &Settings) -> Result<CompareReport> {
    let dataset = Dataset::open(settings.dataset)?;
    let kind = dataset.kind;
    let index = format!("{}-full", dataset.index());
    let catalog = Catalog::open(settings.db)?;
    let elastic = Elastic::new(settings.elastic_url, &index)?;
    let (documents, build) = load(
        &dataset,
        &catalog,
        &elastic,
        (&index, &loci_settings(&dataset), &elastic_index(&dataset)),
        &mut |number, product| {
            enrich(kind, number, product);
            true
        },
    )?;
    eprintln!("{}: {documents} products in both engines", dataset.name());
    let snapshot = catalog.snapshot(&index)?;
    let mut random = Random::new(0x9E37_79B9_7F4A_7C15);
    let samples = Samples::draw(&snapshot, kind, documents, &mut random)?;

    let listed = compare_listings(
        &catalog,
        &index,
        &elastic,
        &samples,
        settings.listings,
        &mut || samples.listing(&mut random, documents),
    )?;

    let judged = dataset.judged()?;
    // The same queries for every measure.
    let step = judged.len().div_ceil(TYPED);
    let judged: Vec<&Judged> = judged.iter().step_by(step).collect();
    let typing = typing(&dataset, &catalog, &index, &elastic, &judged, &mut random)?;
    let recall_100 = recall(&dataset, &snapshot, &elastic, &judged)?;
    Ok(CompareReport {
        dataset: dataset.name(),
        documents,
        elastic_version: elastic.version()?,
        loci_load_seconds: build.loci_seconds,
        elastic_load_seconds: build.elastic_seconds,
        listed,
        typing,
        recall_100,
    })
}

/// Ask both engines for `count` listings from `next`, and compare and time the answers.
fn compare_listings(
    catalog: &Catalog,
    index: &str,
    elastic: &Elastic,
    samples: &Samples,
    count: usize,
    next: &mut dyn FnMut() -> Result<(&'static str, SearchRequest)>,
) -> Result<Listed> {
    let mut listings = BTreeMap::<&'static str, Class>::new();
    let mut times = BTreeMap::<&'static str, [Vec<f64>; 3]>::new();
    let mut differences = Vec::new();
    let mut slowest = Vec::new();
    let mut examples = BTreeMap::new();
    for _ in 0..count {
        let (class, request) = next()?;
        let body = elastic_request(&request, &samples.names);
        // The first answer of each warms its caches and is compared; the second is timed.
        let page = catalog.snapshot(index)?.search(&request, &[])?;
        let response = elastic.search(&body)?;
        let ours = loci_answer(&page, &request, &samples.names);
        let mut theirs = elastic_answer(&response, &request, &samples.names, page.total_groups)?;
        if !examples.contains_key(class) {
            let loci = serde_json::to_value(&request)?;
            let elastic = body.clone();
            examples.insert(class, Example { loci, elastic });
        }
        let [loci, wall, took] = times.entry(class).or_default();
        let started = Instant::now();
        catalog.snapshot(index)?.search(&request, &[])?;
        let elapsed = milliseconds(started);
        loci.push(elapsed);
        slowest.push((elapsed, serde_json::to_value(&request)?));
        slowest.sort_by(|a, b| b.0.total_cmp(&a.0));
        slowest.truncate(10);
        let started = Instant::now();
        let again = elastic.search(&body)?;
        wall.push(milliseconds(started));
        took.extend(again["took"].as_f64());
        let class = listings.entry(class).or_default();
        class.listings += 1;
        if ours[GROUPS] != theirs[GROUPS]
            && let Some(group) = &request.group
        {
            theirs[GROUPS] = json!(exact_groups(elastic, &body, &group.field)?);
            class.recounted_groups += 1;
        }
        match ours.iter().zip(&theirs).position(|(a, b)| a != b) {
            None => class.identical += 1,
            Some(part) if differences.len() < 20 => differences.push(Difference {
                what: PARTS[part],
                loci: ours[part].clone(),
                elastic: theirs[part].clone(),
                request: serde_json::to_value(&request)?,
            }),
            Some(_) => {}
        }
    }
    for (class, [loci, wall, took]) in times {
        let class = listings.entry(class).or_default();
        class.loci = summarize(loci, Vec::new());
        class.elastic = summarize(wall, took);
    }
    Ok(Listed {
        listings,
        differences,
        slowest,
        examples,
    })
}

/// Locales a title is sorted by, and what makes Elasticsearch's `icu_collation_keyword`
/// follow the same rules.
fn locales() -> [(&'static str, Value); 7] {
    [
        ("da", json!({"language": "da"})),
        ("de", json!({"language": "de"})),
        (
            "de-u-co-phonebk",
            json!({"language": "de", "country": "DE", "variant": "@collation=phonebook"}),
        ),
        ("en-u-kn", json!({"language": "en", "numeric": true})),
        ("es", json!({"language": "es"})),
        ("ja", json!({"language": "ja"})),
        ("sv", json!({"language": "sv"})),
    ]
}

/// `text` with its curly quotes made straight. Unicode's sort order changed for them in
/// CLDR 43, which Loci follows: they sort as straight ones do. The plugin of Elasticsearch 8
/// still has the order of CLDR 38, where each kind has a place of its own.
fn straight_quotes(text: &str) -> String {
    text.chars()
        .map(|letter| match letter {
            '\u{2018}'..='\u{201b}' => '\'',
            '\u{201c}'..='\u{201f}' => '"',
            letter => letter,
        })
        .collect()
}

/// Compare listings sorted by the rules of several languages. Elasticsearch needs its
/// `analysis-icu` plugin. Products whose title has a letter outside ASCII are all kept, and
/// of the others in ESCI one in twenty.
pub fn sorts(settings: &Settings) -> Result<SortsReport> {
    let dataset = Dataset::open(settings.dataset)?;
    let kind = dataset.kind;
    let index = format!("{}-sorts", dataset.index());
    let catalog = Catalog::open(settings.db)?;
    let elastic = Elastic::new(settings.elastic_url, &index)?;
    let mut ours = loci_settings(&dataset);
    let mut theirs = elastic_index(&dataset);
    for (locale, rules) in locales() {
        ours["mappings"][format!("sorted.{locale}")] =
            json!({"type": "keyword", "collation": locale});
        let field = &mut theirs["mappings"]["properties"]["sorted"]["properties"][locale];
        *field = rules;
        field["type"] = json!("icu_collation_keyword");
    }
    let foreign = |product: &Product| {
        let title = product.document.fields.get("title").and_then(Value::as_str);
        title.is_some_and(|title| !title.is_ascii())
    };
    let mut foreign_titles = 0;
    let (documents, _) = load(
        &dataset,
        &catalog,
        &elastic,
        (&index, &ours, &theirs),
        &mut |number, product| {
            if foreign(product) {
                foreign_titles += 1;
            } else if kind == Kind::Esci && !number.is_multiple_of(20) {
                return false;
            }
            enrich(kind, number, product);
            let title = product.document.fields.get("title").and_then(Value::as_str);
            if let Some(title) = title.map(straight_quotes) {
                for (locale, _) in locales() {
                    let name = format!("sorted.{locale}");
                    product.elastic[&name] = json!(title);
                    product.document.fields.insert(name, json!(title));
                }
            }
            true
        },
    )?;
    eprintln!("{}: {documents} products in both engines", dataset.name());
    let snapshot = catalog.snapshot(&index)?;
    let mut random = Random::new(0x9E37_79B9_7F4A_7C15);
    let samples = Samples::draw(&snapshot, kind, documents, &mut random)?;
    let locales = locales().map(|(locale, _)| locale);
    let listed = compare_listings(
        &catalog,
        &index,
        &elastic,
        &samples,
        settings.listings,
        &mut || {
            let (_, mut request) = samples.listing(&mut random, documents)?;
            if random.below(2) == 0 {
                // A long stretch from anywhere in the whole order.
                request = SearchRequest {
                    offset: random.below(documents),
                    limit: 1_000,
                    ..SearchRequest::default()
                };
            }
            let locale = *random.pick(&locales);
            let sort = json!({"field": format!("sorted.{locale}"),
            "direction": random.pick(&["asc", "desc"])});
            request.sort.insert(0, serde_json::from_value(sort)?);
            Ok((locale, request))
        },
    )?;
    Ok(SortsReport {
        dataset: dataset.name(),
        documents,
        elastic_version: elastic.version()?,
        foreign_titles: (foreign_titles > 0).then_some(foreign_titles),
        listed,
    })
}

/// The Elasticsearch search for `text`; one being typed also matches the starts of words in
/// the title.
pub(super) fn typing_query(dataset: &Dataset, text: &str, typed: bool) -> Value {
    let mut fields = dataset.searched().to_vec();
    if typed {
        fields.push("title.starts");
    }
    json!({"size": 10, "track_total_hits": true, "query":
        {"multi_match": {"query": text, "type": "most_fields", "fields": fields}}})
}

fn recall(
    dataset: &Dataset,
    snapshot: &Snapshot,
    elastic: &Elastic,
    judged: &[&Judged],
) -> Result<Recall> {
    let (mut ours, mut theirs) = (Vec::new(), Vec::new());
    for judged in judged {
        let best = judged.gains.values().filter(|gain| **gain == 1.0).count();
        if best == 0 {
            continue;
        }
        let share = |ids: &[String]| {
            let found = |id: &&String| judged.gains.get(*id) == Some(&1.0);
            ids.iter().filter(found).count() as f64 / best as f64
        };
        let request = SearchRequest {
            text: judged.query.clone(),
            limit: 100,
            ..SearchRequest::default()
        };
        let page = snapshot.search(&request, &[])?;
        let ids: Vec<String> = page.hits.into_iter().map(|d| d.id).collect();
        ours.push(share(&ids));
        let mut body = typing_query(dataset, &judged.query, false);
        body["size"] = json!(100);
        theirs.push(share(&hit_ids(&elastic.search(&body)?)?));
    }
    ensure!(!ours.is_empty(), "no query has a best-judged product");
    let queries = ours.len();
    let mean = |shares: &[f64]| shares.iter().sum::<f64>() / queries as f64;
    let paired: Vec<f64> = ours.iter().zip(&theirs).map(|(a, b)| a - b).collect();
    Ok(Recall {
        queries,
        loci: mean(&ours),
        elastic: mean(&theirs),
        difference: bootstrap(&paired),
    })
}

/// Judged queries typed in part or misspelled, scored against the labels of the whole
/// query. At most this many of each kind.
const TYPED: usize = 1_000;

fn typing(
    dataset: &Dataset,
    catalog: &Catalog,
    index: &str,
    elastic: &Elastic,
    judged: &[&Judged],
    random: &mut Random,
) -> Result<BTreeMap<String, Relevance>> {
    let mut report = BTreeMap::new();
    let mut score = |name: String,
                     queries: &[(String, &Judged)],
                     loci: &dyn Fn(&str) -> SearchRequest,
                     theirs: &dyn Fn(&str) -> Value|
     -> Result<()> {
        ensure!(!queries.is_empty(), "no queries for {name}");
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let (mut ours, mut wall, mut took) = (Vec::new(), Vec::new(), Vec::new());
        for (query, judged) in queries {
            let started = Instant::now();
            let page = catalog.snapshot(index)?.search(&loci(query), &[])?;
            ours.push(milliseconds(started));
            let ids: Vec<String> = page.hits.into_iter().map(|d| d.id).collect();
            a.push(ndcg10(&ids, &judged.gains));
            let started = Instant::now();
            let response = elastic.search(&theirs(query))?;
            wall.push(milliseconds(started));
            took.extend(response["took"].as_f64());
            b.push(ndcg10(&hit_ids(&response)?, &judged.gains));
        }
        let n = queries.len() as f64;
        let paired: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a - b).collect();
        eprintln!("{name}: {} queries", queries.len());
        report.insert(
            name,
            Relevance {
                queries: queries.len(),
                loci_ndcg10: a.iter().sum::<f64>() / n,
                elastic_ndcg10: b.iter().sum::<f64>() / n,
                difference: bootstrap(&paired),
                loci: summarize(ours, Vec::new()),
                elastic: summarize(wall, took),
            },
        );
        Ok(())
    };
    let plain = |query: &str| SearchRequest {
        text: query.to_owned(),
        limit: 10,
        ..SearchRequest::default()
    };
    let whole: Vec<(String, &Judged)> = judged.iter().map(|j| (j.query.clone(), *j)).collect();
    score("whole queries".into(), &whole, &plain, &|q| {
        typing_query(dataset, q, false)
    })?;
    for length in 1..=6 {
        let typed: Vec<(String, &Judged)> = judged
            .iter()
            .filter(|j| j.query.chars().count() > length)
            .map(|j| (j.query.chars().take(length).collect(), *j))
            .filter(|(typed, _): &(String, _)| !typed.ends_with(' '))
            .collect();
        score(
            format!("first {length} letters"),
            &typed,
            &|q| SearchRequest {
                prefix: true,
                ..plain(q)
            },
            &|q| typing_query(dataset, q, true),
        )?;
    }
    for edits in 1..=2 {
        let typos: Vec<(String, &Judged)> = judged
            .iter()
            .filter_map(|j| Some((misspell(&j.query, edits, random)?, *j)))
            .collect();
        score(
            format!("{edits} typos"),
            &typos,
            &|q| SearchRequest {
                fuzzy: true,
                ..plain(q)
            },
            &|q| {
                let mut body = typing_query(dataset, q, false);
                body["query"]["multi_match"]["fuzziness"] = json!("AUTO");
                body
            },
        )?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listings_translate_to_elasticsearch() {
        let request: SearchRequest = serde_json::from_value(json!({
            "limit": 5, "offset": 10, "sort": [{"field": "price", "direction": "desc"}],
            "filter": {"op": "nested", "path": "attributes",
                "filter": {"op": "eq", "field": "name", "value": "color"}},
            "facets": ["brand"],
            "facet_filters": {
                "brand": {"op": "eq", "field": "brand", "value": "A"},
                "stock.oslo": {"op": "range", "field": "stock.oslo", "gte": 1}},
        }))
        .unwrap();
        let body = elastic_request(&request, &Vec::new());
        assert_eq!(
            body["query"],
            json!({"bool": {"filter": [{"nested": {"path": "attributes",
                "query": {"term": {"attributes.name": "color"}}}}]}})
        );
        assert_eq!(
            body["sort"],
            json!([{"price": {"order": "desc", "missing": "_last"}}, {"product_id": "asc"}])
        );
        // The brand facet ignores the brand filter and keeps the other.
        assert_eq!(
            body["aggs"]["facet:brand"]["filter"],
            json!({"bool": {"filter": [{"range": {"stock.oslo": {"gte": 1}}}]}})
        );
    }

    #[test]
    fn curly_quotes_become_straight() {
        assert_eq!(straight_quotes("6\u{201d} \u{2018}é\u{2019}"), "6\" 'é'");
    }

    #[test]
    fn a_misspelled_query_changes_only_inside_long_words() {
        let mut random = Random::new(7);
        for _ in 0..200 {
            let typo = misspell("red velvet sofa", 1, &mut random);
            assert!(typo.is_none_or(|typo| typo.starts_with("red ") && typo != "red velvet sofa"));
        }
        assert_eq!(misspell("tv bed", 1, &mut random), None);
    }
}
