//! Catalog search against Elasticsearch on the WANDS product set: graded relevance on its
//! judged queries, and the latency of text search and of filtered, sorted, faceted listings.
use super::{Interval, bootstrap};
use crate::store::{Catalog, Document, Filter, Mutation, SearchRequest, Sort};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::Path,
    time::{Duration, Instant},
};
use ureq::{Agent, http::Uri};

/// The Loci index and the Elasticsearch index the benchmark builds and searches.
const INDEX: &str = "wands";
/// Fields searched by text on both engines, with the product name counted twice.
const SEARCHED: [&str; 5] = ["title^2", "description", "features", "class", "category"];

pub struct Settings<'a> {
    pub dataset: &'a Path,
    pub db: &'a Path,
    pub elastic_url: &'a str,
    pub elastic_index: &'a str,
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
struct Build {
    loci_seconds: Option<f64>,
    elastic_seconds: Option<f64>,
}

#[derive(Debug, Serialize)]
struct Quality {
    ndcg10: f64,
    /// Share of the top 10 judged Exact.
    exact_precision10: f64,
    /// Share of the top 10 with no judgement at all.
    unjudged10: f64,
}

#[derive(Debug, Default, Serialize)]
struct Latency {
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
    facets_agree: bool,
    loci: Latency,
    elastic: Latency,
}

struct Product {
    document: Document,
    elastic: Value,
}

struct Judged {
    query: String,
    gains: HashMap<String, f64>,
}

/// One listing request expressed for both engines.
struct Scenario {
    name: &'static str,
    description: &'static str,
    loci: SearchRequest,
    elastic: Value,
    facet: &'static str,
}

pub fn run(settings: &Settings) -> Result<CatalogReport> {
    let products = read_products(&settings.dataset.join("product.csv"))?;
    let judged = read_judgements(
        &settings.dataset.join("query.csv"),
        &settings.dataset.join("label.csv"),
    )?;
    eprintln!(
        "WANDS: {} products, {} judged queries",
        products.len(),
        judged.len()
    );
    let catalog = Catalog::open(settings.db)?;
    let loci_seconds = load_loci(&catalog, &products)?;
    let elastic = Elastic::new(settings.elastic_url, settings.elastic_index)?;
    let elastic_seconds = elastic.load(&products)?;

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
                    let page = catalog.snapshot(INDEX)?.search(&request, &[])?;
                    (page.hits.into_iter().map(|d| d.id).collect(), None)
                } else {
                    let response = elastic.search(&text_query(&judged.query, 10))?;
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
    for scenario in scenarios() {
        let snapshot = catalog.snapshot(INDEX)?;
        let page = snapshot.search(&scenario.loci, &[])?;
        let response = elastic.search(&scenario.elastic)?;
        let elastic_total = response["hits"]["total"]["value"]
            .as_u64()
            .context("missing Elasticsearch total")? as usize;
        let loci_facet = page
            .facets
            .get(scenario.facet)
            .map(|buckets| {
                buckets
                    .iter()
                    .map(|b| (b.value.as_str().unwrap_or_default().to_owned(), b.count))
                    .collect::<BTreeMap<_, _>>()
            })
            .unwrap_or_default();
        let elastic_facet = response["aggregations"]["facet"]["buckets"]
            .as_array()
            .context("missing Elasticsearch facet")?
            .iter()
            .map(|b| {
                (
                    b["key"].as_str().unwrap_or_default().to_owned(),
                    b["doc_count"].as_u64().unwrap_or_default() as usize,
                )
            })
            .collect::<BTreeMap<_, _>>();
        let (mut loci_wall, mut elastic_wall, mut took) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..settings.rounds * 20 {
            let started = Instant::now();
            catalog.snapshot(INDEX)?.search(&scenario.loci, &[])?;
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
        dataset: "WANDS",
        documents: products.len(),
        queries: judged.len(),
        elastic_version: elastic.version()?,
        build: Build {
            loci_seconds,
            elastic_seconds,
        },
        quality,
        ndcg10_difference: bootstrap(&differences),
        text_latency,
        slowest_queries,
        listings,
    })
}

/// Products from WANDS `product.csv`: tab-separated, one product per line, with a header.
fn read_products(path: &Path) -> Result<Vec<Product>> {
    let raw = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut lines = raw.lines();
    let header = lines.next().context("empty product file")?;
    ensure!(
        header
            == "product_id\tproduct_name\tproduct_class\tcategory hierarchy\tproduct_description\t\
                product_features\trating_count\taverage_rating\treview_count",
        "unexpected WANDS product header"
    );
    lines
        .map(|line| {
            let columns: Vec<&str> = line.split('\t').collect();
            ensure!(columns.len() == 9, "a WANDS product row needs 9 columns");
            let id = columns[0].to_owned();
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
            let description = columns[4].trim().to_owned();
            let mut elastic = Value::Object(fields.clone().into_iter().collect());
            elastic["description"] = json!(description);
            Ok(Product {
                document: Document {
                    id,
                    revision: "1".into(),
                    text: description,
                    fields,
                    readers: Vec::new(),
                    embed: false,
                },
                elastic,
            })
        })
        .collect()
}

/// Queries and their graded labels: Exact counts 1, Partial 0.5 and Irrelevant 0, the
/// gains the WANDS authors use for nDCG.
fn read_judgements(queries: &Path, labels: &Path) -> Result<Vec<Judged>> {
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

fn ndcg10(ids: &[String], gains: &HashMap<String, f64>) -> f64 {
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

/// Load the products into a fresh Loci index unless it already holds all of them.
fn load_loci(catalog: &Catalog, products: &[Product]) -> Result<Option<f64>> {
    if catalog.list_indexes()?.iter().any(|name| name == INDEX) {
        let held = catalog.snapshot(INDEX)?.documents(&[])?.len();
        ensure!(
            held == products.len(),
            "the Loci index {INDEX} holds {held} products, not {}; remove the database to reload",
            products.len()
        );
        return Ok(None);
    }
    let started = Instant::now();
    catalog.create_index_with_settings(
        INDEX,
        &json!({"mappings": {
            "title": "text", "features": "text", "class": "keyword", "category": "keyword",
            "rating_count": "number", "average_rating": "number", "review_count": "number"
        }}),
    )?;
    for chunk in products.chunks(1000) {
        let mutations = chunk
            .iter()
            .map(|p| Mutation::Upsert {
                document: p.document.clone(),
            })
            .collect::<Vec<_>>();
        catalog.bulk(INDEX, &mutations)?;
    }
    let seconds = started.elapsed().as_secs_f64();
    eprintln!("Loaded Loci in {seconds:.1} s");
    Ok(Some(seconds))
}

fn text_query(text: &str, size: usize) -> Value {
    json!({"size": size, "_source": false, "track_total_hits": true,
        "query": {"multi_match": {"query": text, "type": "most_fields", "fields": SEARCHED}}})
}

fn hit_ids(response: &Value) -> Result<Vec<String>> {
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

fn scenarios() -> Vec<Scenario> {
    let terms = |facet: &str| json!({"facet": {"terms": {"field": format!("{facet}.raw"), "size": 10_000}}});
    let sort = |field: &str| {
        vec![Sort {
            field: field.into(),
            direction: crate::store::Direction::Desc,
        }]
    };
    vec![
        Scenario {
            name: "class-by-rating",
            description: "Area Rugs sorted by average rating, top 20, category facet",
            loci: SearchRequest {
                filter: Some(Filter::Eq {
                    field: "class".into(),
                    value: json!("Area Rugs"),
                }),
                sort: sort("average_rating"),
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
                sort: sort("review_count"),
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
                sort: sort("rating_count"),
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
                let mut body = text_query("wood coffee table", 20);
                body["aggs"] = terms("class");
                body
            },
            facet: "class",
        },
    ]
}

fn summarize(mut wall: Vec<f64>, mut took: Vec<f64>) -> Latency {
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

fn milliseconds(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

struct Elastic {
    agent: Agent,
    index: String,
}

impl Elastic {
    fn new(base: &str, index: &str) -> Result<Self> {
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
            .timeout_global(Some(Duration::from_secs(600)))
            .proxy(None)
            .http_status_as_error(false)
            .build()
            .into();
        Ok(Self {
            agent,
            index: format!("{}/{index}", base.trim_end_matches('/')),
        })
    }

    fn version(&self) -> Result<String> {
        let root = self.index.rsplit_once('/').context("Elasticsearch URL")?.0;
        let info: Value = self.agent.get(root).call()?.body_mut().read_json()?;
        info["version"]["number"]
            .as_str()
            .map(str::to_owned)
            .context("missing Elasticsearch version")
    }

    fn search(&self, body: &Value) -> Result<Value> {
        let mut response = self
            .agent
            .post(format!("{}/_search", self.index))
            .send_json(body)?;
        let status = response.status();
        let value: Value = response.body_mut().read_json()?;
        ensure!(status.is_success(), "Elasticsearch search failed: {value}");
        Ok(value)
    }

    /// Create the index with the products unless it already holds all of them, then merge it
    /// to one segment as the Loci comparisons do.
    fn load(&self, products: &[Product]) -> Result<Option<f64>> {
        let count = self
            .agent
            .get(format!("{}/_count", self.index))
            .call()?
            .body_mut()
            .read_json::<Value>()?;
        if let Some(held) = count["count"].as_u64() {
            ensure!(
                held as usize == products.len(),
                "the Elasticsearch index holds {held} products, not {}; delete it to reload",
                products.len()
            );
            return Ok(None);
        }
        let started = Instant::now();
        let searchable = json!({"type": "text", "fields": {"raw": {"type": "keyword"}}});
        let mut response = self.agent.put(&self.index).send_json(json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": 0,
                "refresh_interval": "-1"},
            "mappings": {"dynamic": "strict", "properties": {
                "title": {"type": "text"}, "description": {"type": "text"},
                "features": {"type": "text"}, "class": searchable, "category": searchable,
                "rating_count": {"type": "double"}, "average_rating": {"type": "double"},
                "review_count": {"type": "double"}
            }}
        }))?;
        ensure!(
            response.status().is_success(),
            "create Elasticsearch index: {}",
            response.body_mut().read_to_string()?
        );
        for chunk in products.chunks(1000) {
            let mut body = Vec::new();
            for product in chunk {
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
        }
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
        let seconds = started.elapsed().as_secs_f64();
        eprintln!("Loaded Elasticsearch in {seconds:.1} s");
        Ok(Some(seconds))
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
