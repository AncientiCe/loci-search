//! Catalog search against Elasticsearch on public product sets: graded relevance on their
//! judged queries, and the latency of text search and of filtered, sorted, faceted listings.
//!
//! [WANDS](https://github.com/wayfair/WANDS) is Wayfair's set of 42,994 products and 480
//! queries. [ESCI](https://github.com/amazon-science/esci-data) is Amazon's shopping queries
//! set; the benchmark takes its English products and the English test queries of its small
//! version, the set its ranking task scores.
use super::{Interval, bootstrap, parquet};
use crate::store::{Catalog, Direction, Document, Filter, Mutation, SearchRequest, Sort};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use ureq::{Agent, http::Uri};

/// Products written to each engine per request.
const BATCH: usize = 1000;

/// Facet buckets compared between the engines, in their shared order: count, then value.
const COMPARED_BUCKETS: usize = 100;

pub struct Settings<'a> {
    pub dataset: &'a Path,
    pub db: &'a Path,
    pub elastic_url: &'a str,
    /// The Elasticsearch index; the dataset's own name when unset.
    pub elastic_index: Option<&'a str>,
    pub rounds: usize,
}

#[derive(Debug, Serialize)]
pub struct CatalogReport {
    dataset: &'static str,
    documents: usize,
    queries: usize,
    elastic_version: String,
    build: Build,
    quality: BTreeMap<&'static str, Quality>,
    /// Loci minus Elasticsearch nDCG@10, paired by query.
    ndcg10_difference: Option<Interval>,
    text_latency: BTreeMap<&'static str, Latency>,
    /// Per engine, the five queries with the highest median time.
    slowest_queries: BTreeMap<&'static str, Vec<(String, f64)>>,
    listings: Vec<Listing>,
}

#[derive(Debug, Serialize)]
pub(super) struct Build {
    pub(super) loci_seconds: Option<f64>,
    pub(super) elastic_seconds: Option<f64>,
}

#[derive(Debug, Serialize)]
struct Quality {
    ndcg10: f64,
    /// Share of the top 10 with the highest grade: Exact in WANDS, E in ESCI.
    exact_precision10: f64,
    /// Share of the top 10 with no judgement at all.
    unjudged10: f64,
}

#[derive(Debug, Default, Serialize)]
pub(super) struct Latency {
    requests: usize,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    /// Elasticsearch's own `took`, which leaves out HTTP and JSON on the client.
    #[serde(skip_serializing_if = "Option::is_none")]
    took_p50_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    took_p95_ms: Option<f64>,
}

#[derive(Debug, Serialize)]
struct Listing {
    name: &'static str,
    description: &'static str,
    loci_total: usize,
    elastic_total: usize,
    /// Whether the first [`COMPARED_BUCKETS`] facet buckets are the same on both engines.
    facets_agree: bool,
    loci: Latency,
    elastic: Latency,
}

pub(super) struct Product {
    pub(super) document: Document,
    pub(super) elastic: Value,
}

pub(super) struct Judged {
    pub(super) query: String,
    pub(super) gains: HashMap<String, f64>,
}

/// One listing request expressed for both engines.
struct Scenario {
    name: &'static str,
    description: &'static str,
    loci: SearchRequest,
    elastic: Value,
    facet: &'static str,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Kind {
    Wands,
    Esci,
}

/// A product set in a folder, recognized by its files.
pub(super) struct Dataset {
    pub(super) kind: Kind,
    pub(super) folder: PathBuf,
}

impl Dataset {
    pub(super) fn open(folder: &Path) -> Result<Self> {
        let kind = if folder.join("product.csv").is_file() {
            Kind::Wands
        } else if folder
            .join("shopping_queries_dataset_products.parquet")
            .is_file()
        {
            Kind::Esci
        } else {
            bail!(
                "{} holds neither WANDS product.csv nor ESCI shopping_queries_dataset_products.parquet",
                folder.display()
            );
        };
        Ok(Self {
            kind,
            folder: folder.to_owned(),
        })
    }

    pub(super) fn name(&self) -> &'static str {
        match self.kind {
            Kind::Wands => "WANDS",
            Kind::Esci => "ESCI",
        }
    }

    /// The Loci index, and the default Elasticsearch index.
    pub(super) fn index(&self) -> &'static str {
        match self.kind {
            Kind::Wands => "wands",
            Kind::Esci => "esci",
        }
    }

    /// Fields searched by text on Elasticsearch, with the product name counted twice as Loci
    /// counts `title`.
    pub(super) fn searched(&self) -> &'static [&'static str] {
        match self.kind {
            Kind::Wands => &["title^2", "description", "features", "class", "category"],
            Kind::Esci => &["title^2", "description", "bullets", "brand", "color"],
        }
    }

    pub(super) fn loci_settings(&self) -> Value {
        match self.kind {
            Kind::Wands => json!({"mappings": {
                "title": "text", "features": "text", "class": "keyword", "category": "keyword",
                "rating_count": "number", "average_rating": "number", "review_count": "number"
            }}),
            Kind::Esci => json!({"mappings": {
                "title": "text", "bullets": "text", "brand": "keyword", "color": "keyword"
            }}),
        }
    }

    pub(super) fn elastic_properties(&self) -> Value {
        let searchable = json!({"type": "text", "fields": {"raw": {"type": "keyword"}}});
        match self.kind {
            Kind::Wands => json!({
                "title": {"type": "text"}, "description": {"type": "text"},
                "features": {"type": "text"}, "class": searchable, "category": searchable,
                "rating_count": {"type": "double"}, "average_rating": {"type": "double"},
                "review_count": {"type": "double"}
            }),
            Kind::Esci => json!({
                "product_id": {"type": "keyword"}, "title": {"type": "text"},
                "description": {"type": "text"}, "bullets": {"type": "text"},
                "brand": searchable, "color": searchable
            }),
        }
    }

    pub(super) fn judged(&self) -> Result<Vec<Judged>> {
        match self.kind {
            Kind::Wands => wands_judgements(
                &self.folder.join("query.csv"),
                &self.folder.join("label.csv"),
            ),
            Kind::Esci => esci_judgements(
                &self
                    .folder
                    .join("shopping_queries_dataset_examples.parquet"),
            ),
        }
    }

    pub(super) fn products(&self, visit: &mut dyn FnMut(Product) -> Result<()>) -> Result<()> {
        match self.kind {
            Kind::Wands => wands_products(&self.folder.join("product.csv"), visit),
            Kind::Esci => esci_products(
                &self
                    .folder
                    .join("shopping_queries_dataset_products.parquet"),
                visit,
            ),
        }
    }

    fn scenarios(&self) -> Vec<Scenario> {
        match self.kind {
            Kind::Wands => wands_scenarios(),
            Kind::Esci => esci_scenarios(),
        }
    }
}

pub fn run(settings: &Settings) -> Result<CatalogReport> {
    let dataset = Dataset::open(settings.dataset)?;
    let judged = dataset.judged()?;
    eprintln!("{}: {} judged queries", dataset.name(), judged.len());
    let catalog = Catalog::open(settings.db)?;
    let elastic = Elastic::new(
        settings.elastic_url,
        settings.elastic_index.unwrap_or(dataset.index()),
    )?;
    let index = dataset.index();
    let elastic_index = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"},
        "mappings": {"dynamic": "strict", "properties": dataset.elastic_properties()}
    });
    let (documents, build) = load(
        &dataset,
        &catalog,
        &elastic,
        (index, &dataset.loci_settings(), &elastic_index),
        &mut |_, _| true,
    )?;
    eprintln!("{}: {documents} products in both engines", dataset.name());

    let mut quality = BTreeMap::new();
    let mut per_query = BTreeMap::<&'static str, Vec<f64>>::new();
    let mut latency = BTreeMap::<&'static str, (Vec<f64>, Vec<f64>)>::new();
    let mut slowest_queries = BTreeMap::new();
    for engine in ["loci", "elasticsearch"] {
        let mut ndcg = Vec::new();
        let mut exact = 0.0;
        let mut unjudged = 0.0;
        let (wall, took) = latency.entry(engine).or_default();
        let mut times = vec![Vec::new(); judged.len()];
        for round in 0..=settings.rounds {
            for (number, judged) in judged.iter().enumerate() {
                let started = Instant::now();
                let (ids, server) = if engine == "loci" {
                    let request = SearchRequest {
                        text: judged.query.clone(),
                        limit: 10,
                        ..SearchRequest::default()
                    };
                    let page = catalog.snapshot(index)?.search(&request, &[])?;
                    (page.hits.into_iter().map(|d| d.id).collect(), None)
                } else {
                    let response =
                        elastic.search(&text_query(dataset.searched(), &judged.query, 10))?;
                    (hit_ids(&response)?, response["took"].as_f64())
                };
                let elapsed = milliseconds(started);
                // Round zero warms caches and is the one scored.
                if round == 0 {
                    ndcg.push(ndcg10(&ids, &judged.gains));
                    exact += ids
                        .iter()
                        .filter(|id| judged.gains.get(*id) == Some(&1.0))
                        .count() as f64
                        / 10.0;
                    unjudged += ids
                        .iter()
                        .filter(|id| !judged.gains.contains_key(*id))
                        .count() as f64
                        / 10.0;
                } else {
                    wall.push(elapsed);
                    times[number].push(elapsed);
                    took.extend(server);
                }
            }
        }
        let n = judged.len() as f64;
        quality.insert(
            engine,
            Quality {
                ndcg10: ndcg.iter().sum::<f64>() / n,
                exact_precision10: exact / n,
                unjudged10: unjudged / n,
            },
        );
        per_query.insert(engine, ndcg);
        let mut medians: Vec<(String, f64)> = judged
            .iter()
            .zip(&mut times)
            .filter(|(_, times)| !times.is_empty())
            .map(|(judged, times)| (judged.query.clone(), percentile(times, 0.5)))
            .collect();
        medians.sort_by(|a, b| b.1.total_cmp(&a.1));
        medians.truncate(5);
        slowest_queries.insert(engine, medians);
    }
    let differences = per_query["loci"]
        .iter()
        .zip(&per_query["elasticsearch"])
        .map(|(a, b)| a - b)
        .collect::<Vec<_>>();
    let text_latency = latency
        .into_iter()
        .map(|(engine, (wall, took))| (engine, summarize(wall, took)))
        .collect();

    let mut listings = Vec::new();
    for scenario in dataset.scenarios() {
        let snapshot = catalog.snapshot(index)?;
        let page = snapshot.search(&scenario.loci, &[])?;
        let response = elastic.search(&scenario.elastic)?;
        let elastic_total = response["hits"]["total"]["value"]
            .as_u64()
            .context("missing Elasticsearch total")? as usize;
        let loci_facet: Vec<(String, usize)> = page
            .facets
            .get(scenario.facet)
            .map(|buckets| {
                buckets
                    .iter()
                    .take(COMPARED_BUCKETS)
                    .map(|b| (b.value.as_str().unwrap_or_default().to_owned(), b.count))
                    .collect()
            })
            .unwrap_or_default();
        let elastic_facet: Vec<(String, usize)> = response["aggregations"]["facet"]["buckets"]
            .as_array()
            .context("missing Elasticsearch facet")?
            .iter()
            .take(COMPARED_BUCKETS)
            .map(|b| {
                (
                    b["key"].as_str().unwrap_or_default().to_owned(),
                    b["doc_count"].as_u64().unwrap_or_default() as usize,
                )
            })
            .collect();
        let (mut loci_wall, mut elastic_wall, mut took) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..settings.rounds * 20 {
            let started = Instant::now();
            catalog.snapshot(index)?.search(&scenario.loci, &[])?;
            loci_wall.push(milliseconds(started));
            let started = Instant::now();
            let response = elastic.search(&scenario.elastic)?;
            elastic_wall.push(milliseconds(started));
            took.extend(response["took"].as_f64());
        }
        listings.push(Listing {
            name: scenario.name,
            description: scenario.description,
            loci_total: page.total,
            elastic_total,
            facets_agree: loci_facet == elastic_facet,
            loci: summarize(loci_wall, Vec::new()),
            elastic: summarize(elastic_wall, took),
        });
    }

    Ok(CatalogReport {
        dataset: dataset.name(),
        documents,
        queries: judged.len(),
        elastic_version: elastic.version()?,
        build,
        quality,
        ndcg10_difference: bootstrap(&differences),
        text_latency,
        slowest_queries,
        listings,
    })
}

/// Load the products into whichever engine lacks them, reading the dataset once, then check
/// both engines hold the same number.
///
/// `target` names the Loci index and holds its settings and the Elasticsearch index to
/// create. `change` edits each product, by its number, before either engine gets it,
/// and returns whether to load it.
pub(super) fn load(
    dataset: &Dataset,
    catalog: &Catalog,
    elastic: &Elastic,
    target: (&str, &Value, &Value),
    change: &mut dyn FnMut(usize, &mut Product) -> bool,
) -> Result<(usize, Build)> {
    let (index, settings, elastic_index) = target;
    let loci_held = if catalog.list_indexes()?.iter().any(|name| name == index) {
        Some(documents(catalog, index)?)
    } else {
        None
    };
    let elastic_held = elastic.count()?;
    if let (Some(loci), Some(held)) = (loci_held, elastic_held) {
        ensure!(
            loci == held,
            "Loci holds {loci} products and Elasticsearch {held}; remove one to reload it"
        );
        return Ok((
            loci,
            Build {
                loci_seconds: None,
                elastic_seconds: None,
            },
        ));
    }
    if loci_held.is_none() {
        catalog.create_index_with_settings(index, settings)?;
    }
    if elastic_held.is_none() {
        elastic.create(elastic_index)?;
    }
    let (mut loci_time, mut elastic_time) = (Duration::ZERO, Duration::ZERO);
    let (mut read, mut kept) = (0, 0);
    let mut batch = Vec::with_capacity(BATCH);
    let mut flush = |batch: &mut Vec<Product>| -> Result<()> {
        if loci_held.is_none() {
            let started = Instant::now();
            let mutations: Vec<Mutation> = batch
                .iter()
                .map(|p| Mutation::Upsert {
                    document: p.document.clone(),
                })
                .collect();
            catalog.bulk(index, &mutations)?;
            loci_time += started.elapsed();
        }
        if elastic_held.is_none() {
            let started = Instant::now();
            elastic.bulk(batch)?;
            elastic_time += started.elapsed();
        }
        batch.clear();
        Ok(())
    };
    dataset.products(&mut |mut product| {
        let keep = change(read, &mut product);
        read += 1;
        if !keep {
            return Ok(());
        }
        batch.push(product);
        kept += 1;
        if batch.len() == BATCH {
            flush(&mut batch)?;
            if kept % 100_000 == 0 {
                eprintln!("Loaded {kept} products");
            }
        }
        Ok(())
    })?;
    flush(&mut batch)?;
    if elastic_held.is_none() {
        let started = Instant::now();
        elastic.finish()?;
        elastic_time += started.elapsed();
    }
    let loci = documents(catalog, index)?;
    let held = elastic.count()?.context("missing Elasticsearch index")?;
    ensure!(
        loci == kept && held == kept,
        "read {kept} products, but Loci holds {loci} and Elasticsearch {held}"
    );
    let seconds = |time: Duration, loaded: bool| loaded.then_some(time.as_secs_f64());
    Ok((
        kept,
        Build {
            loci_seconds: seconds(loci_time, loci_held.is_none()),
            elastic_seconds: seconds(elastic_time, elastic_held.is_none()),
        },
    ))
}

fn documents(catalog: &Catalog, index: &str) -> Result<usize> {
    let everything = SearchRequest {
        limit: 0,
        ..SearchRequest::default()
    };
    Ok(catalog.snapshot(index)?.search(&everything, &[])?.total)
}

/// Products from WANDS `product.csv`: tab-separated, one product per line, with a header.
fn wands_products(path: &Path, visit: &mut dyn FnMut(Product) -> Result<()>) -> Result<()> {
    let raw = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut lines = raw.lines();
    let header = lines.next().context("empty product file")?;
    ensure!(
        header
            == "product_id\tproduct_name\tproduct_class\tcategory hierarchy\tproduct_description\t\
                product_features\trating_count\taverage_rating\treview_count",
        "unexpected WANDS product header"
    );
    for line in lines {
        let columns: Vec<&str> = line.split('\t').collect();
        ensure!(columns.len() == 9, "a WANDS product row needs 9 columns");
        let mut fields = BTreeMap::new();
        for (name, value) in [
            ("title", columns[1]),
            ("class", columns[2]),
            ("category", columns[3]),
            ("features", columns[5]),
        ] {
            if !value.trim().is_empty() {
                fields.insert(name.to_owned(), json!(value.trim()));
            }
        }
        for (name, value) in [
            ("rating_count", columns[6]),
            ("average_rating", columns[7]),
            ("review_count", columns[8]),
        ] {
            if !value.trim().is_empty() {
                let number: f64 = value.trim().parse().context("WANDS number")?;
                fields.insert(name.to_owned(), json!(number));
            }
        }
        visit(product(columns[0], columns[4].trim(), fields, false))?;
    }
    Ok(())
}

/// A product for both engines: the description is Loci's document text and Elasticsearch's
/// `description` field. ESCI products also carry their ID as a keyword to sort by.
fn product(id: &str, description: &str, fields: BTreeMap<String, Value>, keyed: bool) -> Product {
    let mut elastic = Value::Object(fields.clone().into_iter().collect());
    elastic["description"] = json!(description);
    if keyed {
        elastic["product_id"] = json!(id);
    }
    Product {
        document: Document {
            id: id.to_owned(),
            revision: "1".into(),
            text: description.to_owned(),
            fields,
            readers: Vec::new(),
            embed: false,
        },
        elastic,
    }
}

/// Queries and their graded labels: Exact counts 1, Partial 0.5 and Irrelevant 0, the
/// gains the WANDS authors use for nDCG.
fn wands_judgements(queries: &Path, labels: &Path) -> Result<Vec<Judged>> {
    let mut text = BTreeMap::new();
    for line in fs::read_to_string(queries)?.lines().skip(1) {
        let mut columns = line.split('\t');
        let id = columns.next().context("query id")?.to_owned();
        let query = columns.next().context("query text")?.trim().to_owned();
        text.insert(id, query);
    }
    let mut gains = BTreeMap::<String, HashMap<String, f64>>::new();
    for line in fs::read_to_string(labels)?.lines().skip(1) {
        let columns: Vec<&str> = line.split('\t').collect();
        ensure!(columns.len() == 4, "a WANDS label row needs 4 columns");
        let gain = match columns[3] {
            "Exact" => 1.0,
            "Partial" => 0.5,
            "Irrelevant" => 0.0,
            other => bail!("unknown WANDS label {other}"),
        };
        gains
            .entry(columns[1].to_owned())
            .or_default()
            .insert(columns[2].to_owned(), gain);
    }
    Ok(text
        .into_iter()
        .map(|(id, query)| Judged {
            query,
            gains: gains.remove(&id).unwrap_or_default(),
        })
        .collect())
}

/// The English test queries of ESCI's small version with their graded labels. Gains follow
/// the ESCI ranking task: E (exact) 1, S (substitute) 0.1, C (complement) 0.01 and
/// I (irrelevant) 0.
fn esci_judgements(path: &Path) -> Result<Vec<Judged>> {
    let mut queries = BTreeMap::<i64, Judged>::new();
    parquet::rows(
        path,
        &[
            "example_id",
            "query",
            "query_id",
            "product_id",
            "product_locale",
            "esci_label",
            "small_version",
            "large_version",
            "split",
        ],
        &mut |row| {
            if row.string(4)? != Some("us")
                || row.number(6)? != Some(1)
                || row.string(8)? != Some("test")
            {
                return Ok(());
            }
            let gain = match row.string(5)? {
                Some("E") => 1.0,
                Some("S") => 0.1,
                Some("C") => 0.01,
                Some("I") => 0.0,
                other => bail!("unknown ESCI label {other:?}"),
            };
            let query = row.string(1)?.unwrap_or_default();
            let judged = queries
                .entry(row.number(2)?.context("ESCI query ID")?)
                .or_insert_with(|| Judged {
                    query: query.trim().to_owned(),
                    gains: HashMap::new(),
                });
            judged
                .gains
                .insert(row.string(3)?.context("ESCI product ID")?.to_owned(), gain);
            Ok(())
        },
    )?;
    Ok(queries.into_values().collect())
}

/// ESCI's English products. The title, bullet points, brand and color are fields; the
/// description is the document text.
fn esci_products(path: &Path, visit: &mut dyn FnMut(Product) -> Result<()>) -> Result<()> {
    parquet::rows(
        path,
        &[
            "product_id",
            "product_title",
            "product_description",
            "product_bullet_point",
            "product_brand",
            "product_color",
            "product_locale",
        ],
        &mut |row| {
            if row.string(6)? != Some("us") {
                return Ok(());
            }
            let mut fields = BTreeMap::new();
            for (name, column) in [("title", 1), ("bullets", 3), ("brand", 4), ("color", 5)] {
                if let Some(value) = row.string(column)?.map(str::trim)
                    && !value.is_empty()
                {
                    fields.insert(name.to_owned(), json!(value));
                }
            }
            let id = row.string(0)?.context("ESCI product ID")?;
            let description = row.string(2)?.unwrap_or_default().trim();
            visit(product(id, description, fields, true))
        },
    )
}

pub(super) fn ndcg10(ids: &[String], gains: &HashMap<String, f64>) -> f64 {
    let discounted = |gain: f64, rank: usize| gain / ((rank + 2) as f64).log2();
    let dcg: f64 = ids
        .iter()
        .take(10)
        .enumerate()
        .map(|(rank, id)| discounted(gains.get(id).copied().unwrap_or(0.0), rank))
        .sum();
    let mut ideal: Vec<f64> = gains.values().copied().collect();
    ideal.sort_unstable_by(|a, b| b.total_cmp(a));
    let best: f64 = ideal
        .iter()
        .take(10)
        .enumerate()
        .map(|(rank, gain)| discounted(*gain, rank))
        .sum();
    if best == 0.0 { 0.0 } else { dcg / best }
}

fn text_query(searched: &[&str], text: &str, size: usize) -> Value {
    json!({"size": size, "_source": false, "track_total_hits": true,
        "query": {"multi_match": {"query": text, "type": "most_fields", "fields": searched}}})
}

pub(super) fn hit_ids(response: &Value) -> Result<Vec<String>> {
    response["hits"]["hits"]
        .as_array()
        .context("missing Elasticsearch hits")?
        .iter()
        .map(|hit| {
            hit["_id"]
                .as_str()
                .map(str::to_owned)
                .context("missing Elasticsearch hit id")
        })
        .collect()
}

fn terms(facet: &str) -> Value {
    json!({"facet": {"terms": {"field": format!("{facet}.raw"), "size": 10_000}}})
}

fn descending(field: &str) -> Vec<Sort> {
    vec![Sort {
        field: field.into(),
        direction: Direction::Desc,
    }]
}

fn wands_scenarios() -> Vec<Scenario> {
    let searched = Dataset {
        kind: Kind::Wands,
        folder: PathBuf::new(),
    }
    .searched();
    vec![
        Scenario {
            name: "class-by-rating",
            description: "Area Rugs sorted by average rating, top 20, category facet",
            loci: SearchRequest {
                filter: Some(Filter::Eq {
                    field: "class".into(),
                    value: json!("Area Rugs"),
                }),
                sort: descending("average_rating"),
                limit: 20,
                facets: vec!["category".into()],
                ..SearchRequest::default()
            },
            elastic: json!({"size": 20, "_source": false, "track_total_hits": true,
                "query": {"bool": {"filter": [{"term": {"class.raw": "Area Rugs"}}]}},
                "sort": [{"average_rating": {"order": "desc"}}],
                "aggs": terms("category")}),
            facet: "category",
        },
        Scenario {
            name: "rated-by-reviews",
            description: "average rating at least 4.5 sorted by review count, top 20, class facet",
            loci: SearchRequest {
                filter: Some(Filter::Range {
                    field: "average_rating".into(),
                    gt: None,
                    gte: Some(json!(4.5)),
                    lt: None,
                    lte: None,
                }),
                sort: descending("review_count"),
                limit: 20,
                facets: vec!["class".into()],
                ..SearchRequest::default()
            },
            elastic: json!({"size": 20, "_source": false, "track_total_hits": true,
                "query": {"bool": {"filter": [{"range": {"average_rating": {"gte": 4.5}}}]}},
                "sort": [{"review_count": {"order": "desc"}}],
                "aggs": terms("class")}),
            facet: "class",
        },
        Scenario {
            name: "deep-page",
            description: "every product sorted by rating count, 20 from offset 5,000, class facet",
            loci: SearchRequest {
                sort: descending("rating_count"),
                offset: 5000,
                limit: 20,
                facets: vec!["class".into()],
                ..SearchRequest::default()
            },
            elastic: json!({"size": 20, "from": 5000, "_source": false,
                "track_total_hits": true, "query": {"match_all": {}},
                "sort": [{"rating_count": {"order": "desc"}}],
                "aggs": terms("class")}),
            facet: "class",
        },
        Scenario {
            name: "text-with-facet",
            description: "text search \"wood coffee table\", top 20, class facet over all matches",
            loci: SearchRequest {
                text: "wood coffee table".into(),
                limit: 20,
                facets: vec!["class".into()],
                ..SearchRequest::default()
            },
            elastic: {
                let mut body = text_query(searched, "wood coffee table", 20);
                body["aggs"] = terms("class");
                body
            },
            facet: "class",
        },
    ]
}

fn esci_scenarios() -> Vec<Scenario> {
    let searched = Dataset {
        kind: Kind::Esci,
        folder: PathBuf::new(),
    }
    .searched();
    let by_id = vec![Sort {
        field: "id".into(),
        direction: Direction::Asc,
    }];
    vec![
        Scenario {
            name: "brand-by-id",
            description: "Amazon Basics products sorted by ID, top 20, color facet",
            loci: SearchRequest {
                filter: Some(Filter::Eq {
                    field: "brand".into(),
                    value: json!("Amazon Basics"),
                }),
                sort: by_id.clone(),
                limit: 20,
                facets: vec!["color".into()],
                ..SearchRequest::default()
            },
            elastic: json!({"size": 20, "_source": false, "track_total_hits": true,
                "query": {"bool": {"filter": [{"term": {"brand.raw": "Amazon Basics"}}]}},
                "sort": [{"product_id": {"order": "asc"}}],
                "aggs": terms("color")}),
            facet: "color",
        },
        Scenario {
            name: "deep-page",
            description: "every product sorted by ID, 20 from offset 5,000, brand facet",
            loci: SearchRequest {
                sort: by_id,
                offset: 5000,
                limit: 20,
                facets: vec!["brand".into()],
                ..SearchRequest::default()
            },
            elastic: json!({"size": 20, "from": 5000, "_source": false,
                "track_total_hits": true, "query": {"match_all": {}},
                "sort": [{"product_id": {"order": "asc"}}],
                "aggs": terms("brand")}),
            facet: "brand",
        },
        Scenario {
            name: "text-with-facet",
            description: "text search \"usb c cable\", top 20, brand facet over all matches",
            loci: SearchRequest {
                text: "usb c cable".into(),
                limit: 20,
                facets: vec!["brand".into()],
                ..SearchRequest::default()
            },
            elastic: {
                let mut body = text_query(searched, "usb c cable", 20);
                body["aggs"] = terms("brand");
                body
            },
            facet: "brand",
        },
    ]
}

pub(super) fn summarize(mut wall: Vec<f64>, mut took: Vec<f64>) -> Latency {
    if wall.is_empty() {
        return Latency::default();
    }
    let mean = wall.iter().sum::<f64>() / wall.len() as f64;
    let (took_p50_ms, took_p95_ms) = if took.is_empty() {
        (None, None)
    } else {
        (
            Some(percentile(&mut took, 0.50)),
            Some(percentile(&mut took, 0.95)),
        )
    };
    Latency {
        requests: wall.len(),
        mean_ms: mean,
        p50_ms: percentile(&mut wall, 0.50),
        p95_ms: percentile(&mut wall, 0.95),
        p99_ms: percentile(&mut wall, 0.99),
        took_p50_ms,
        took_p95_ms,
    }
}

fn percentile(values: &mut [f64], fraction: f64) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[((values.len() as f64 * fraction).ceil() as usize).max(1) - 1]
}

pub(super) fn milliseconds(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

pub(super) struct Elastic {
    agent: Agent,
    index: String,
}

impl Elastic {
    pub(super) fn new(base: &str, index: &str) -> Result<Self> {
        let uri: Uri = base.parse()?;
        ensure!(
            uri.scheme_str() == Some("http")
                && matches!(uri.host(), Some("127.0.0.1" | "localhost" | "[::1]"))
                && uri.path() == "/"
                && uri.query().is_none(),
            "the benchmark requires an HTTP Elasticsearch endpoint on loopback"
        );
        ensure!(
            !index.is_empty()
                && index
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'),
            "invalid Elasticsearch index name"
        );
        let agent = Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(1800)))
            .proxy(None)
            .http_status_as_error(false)
            .build()
            .into();
        Ok(Self {
            agent,
            index: format!("{}/{index}", base.trim_end_matches('/')),
        })
    }

    pub(super) fn version(&self) -> Result<String> {
        let root = self.index.rsplit_once('/').context("Elasticsearch URL")?.0;
        let info: Value = self.agent.get(root).call()?.body_mut().read_json()?;
        info["version"]["number"]
            .as_str()
            .map(str::to_owned)
            .context("missing Elasticsearch version")
    }

    pub(super) fn search(&self, body: &Value) -> Result<Value> {
        let mut response = self
            .agent
            .post(format!("{}/_search", self.index))
            .send_json(body)?;
        let status = response.status();
        let value: Value = response.body_mut().read_json()?;
        ensure!(status.is_success(), "Elasticsearch search failed: {value}");
        Ok(value)
    }

    /// The documents the index holds, or `None` when there is no index.
    fn count(&self) -> Result<Option<usize>> {
        let count: Value = self
            .agent
            .get(format!("{}/_count", self.index))
            .call()?
            .body_mut()
            .read_json()?;
        Ok(count["count"].as_u64().map(|n| n as usize))
    }

    /// Create the index, which should not refresh until [`Elastic::finish`].
    fn create(&self, index: &Value) -> Result<()> {
        let mut response = self.agent.put(&self.index).send_json(index)?;
        ensure!(
            response.status().is_success(),
            "create Elasticsearch index: {}",
            response.body_mut().read_to_string()?
        );
        Ok(())
    }

    fn bulk(&self, products: &[Product]) -> Result<()> {
        let mut body = Vec::new();
        for product in products {
            serde_json::to_writer(&mut body, &json!({"index": {"_id": product.document.id}}))?;
            body.push(b'\n');
            serde_json::to_writer(&mut body, &product.elastic)?;
            body.push(b'\n');
        }
        let result: Value = self
            .agent
            .post(format!("{}/_bulk", self.index))
            .header("Content-Type", "application/x-ndjson")
            .send(&body[..])?
            .body_mut()
            .read_json()?;
        ensure!(
            result["errors"] == Value::Bool(false),
            "Elasticsearch bulk failed: {}",
            result["items"]
                .as_array()
                .and_then(|items| items.iter().find(|i| i["index"]["error"].is_object()))
                .unwrap_or(&Value::Null)
        );
        Ok(())
    }

    /// Refresh, merge to one segment as the Loci comparisons do, and turn refresh back on.
    fn finish(&self) -> Result<()> {
        self.agent
            .post(format!("{}/_refresh", self.index))
            .send_empty()?;
        self.agent
            .post(format!("{}/_forcemerge?max_num_segments=1", self.index))
            .send_empty()?;
        self.agent
            .put(format!("{}/_settings", self.index))
            .send_json(json!({"index": {"refresh_interval": "1s"}}))?;
        self.agent
            .post(format!("{}/_refresh", self.index))
            .send_empty()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ndcg_rewards_exact_products_ranked_first() {
        let gains: HashMap<String, f64> = [("a", 1.0), ("b", 0.5), ("c", 0.0)]
            .into_iter()
            .map(|(id, gain)| (id.to_owned(), gain))
            .collect();
        let ids = |list: &[&str]| list.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>();
        assert!((ndcg10(&ids(&["a", "b"]), &gains) - 1.0).abs() < 1e-12);
        let swapped = ndcg10(&ids(&["b", "a"]), &gains);
        assert!(swapped < 1.0 && swapped > 0.8);
        assert_eq!(ndcg10(&ids(&["c", "x"]), &gains), 0.0);
        assert_eq!(ndcg10(&ids(&["a"]), &HashMap::new()), 0.0);
    }
}
