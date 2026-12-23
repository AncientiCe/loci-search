//! Many clients at once on Loci and Elasticsearch, both over HTTP: latency and throughput
//! per kind of query with and without steady writes, how soon a stock change shows in a
//! listing, and a full rebuild behind an alias while clients keep searching.
//!
//! It runs on the products [`super::compare`] loaded, served by `loci serve`. Writes change
//! prices and stock, and are put back at the end.
use super::catalog::{Dataset, Latency, Product, summarize};
use super::compare::{
    Random, SHOPS, Samples, elastic_index, elastic_request, enrich, loci_settings, misspell,
    typing_query,
};
use crate::store::{Catalog, Document, SearchRequest};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use ureq::Agent;

pub struct Settings<'a> {
    pub dataset: &'a Path,
    /// The catalog `loci_url` serves, read to choose filters and documents to change.
    pub db: &'a Path,
    pub loci_url: &'a str,
    pub elastic_url: &'a str,
    /// Length of each measurement.
    pub seconds: f64,
    /// Also rebuild the whole index.
    pub rebuild: bool,
}

#[derive(Debug, Serialize)]
pub struct PressureReport {
    dataset: &'static str,
    seconds: f64,
    /// Products each engine is asked to change per second while it is under writes.
    changes_per_second: usize,
    cells: Vec<Cell>,
    /// From sending a stock change until a filtered listing shows it.
    visible: BTreeMap<&'static str, Latency>,
    rebuild: BTreeMap<&'static str, Rebuild>,
}

#[derive(Debug, Serialize)]
struct Cell {
    engine: &'static str,
    queries: &'static str,
    clients: usize,
    writes: bool,
    per_second: f64,
    latency: Latency,
    /// Products changed per second during this measurement.
    changed_per_second: f64,
}

#[derive(Debug, Serialize)]
struct Rebuild {
    seconds: f64,
    products: usize,
    /// The search mix, by four clients, while the new index was built and swapped in.
    searches: Latency,
    failed: usize,
}

const CLIENTS: [usize; 4] = [1, 4, 8, 16];

/// Products changed per write request, and write requests per second.
const CHANGES: usize = 20;
const WRITES_PER_SECOND: usize = 10;

/// Products per write request of a rebuild, within the 8 MB Loci takes at once.
const BATCH: usize = 250;

/// How one engine is asked.
struct Engine {
    name: &'static str,
    base: String,
    index: String,
}

impl Engine {
    fn agent() -> Agent {
        Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(600)))
            .proxy(None)
            .http_status_as_error(false)
            .build()
            .into()
    }

    fn loci(&self) -> bool {
        self.name == "loci"
    }

    fn search(&self, agent: &Agent, index: &str, body: &str) -> Result<Vec<u8>> {
        let url = if self.loci() {
            format!("{}/v1/indexes/{index}/search", self.base)
        } else {
            format!("{}/{index}/_search", self.base)
        };
        let mut response = agent
            .post(url)
            .header("Content-Type", "application/json")
            .send(body)?;
        let status = response.status();
        let answer = response
            .body_mut()
            .with_config()
            .limit(64 << 20)
            .read_to_vec()?;
        ensure!(
            status.is_success(),
            "{} answered {status}: {}",
            self.name,
            String::from_utf8_lossy(&answer[..answer.len().min(300)])
        );
        Ok(answer)
    }

    fn send(&self, agent: &Agent, method: &str, path: &str, body: &Value) -> Result<Value> {
        let url = format!("{}/{path}", self.base);
        let mut response = match method {
            "PUT" => agent.put(url).send_json(body)?,
            _ => agent.post(url).send_json(body)?,
        };
        let status = response.status();
        let answer = response.body_mut().read_to_string()?;
        ensure!(
            status.is_success(),
            "{} answered {status}: {answer}",
            self.name
        );
        Ok(serde_json::from_str(&answer).unwrap_or(Value::Null))
    }

    /// Write whole products.
    fn write(&self, agent: &Agent, index: &str, products: &[Product]) -> Result<()> {
        if self.loci() {
            let operations: Vec<Value> = products
                .iter()
                .map(|p| json!({"op": "upsert", "document": p.document}))
                .collect();
            self.send(
                agent,
                "POST",
                &format!("v1/indexes/{index}/bulk"),
                &json!({"operations": operations}),
            )?;
            return Ok(());
        }
        self.elastic_bulk(
            agent,
            index,
            products
                .iter()
                .map(|p| (json!({"index": {"_id": p.document.id}}), p.elastic.clone())),
        )
    }

    fn elastic_bulk(
        &self,
        agent: &Agent,
        index: &str,
        lines: impl Iterator<Item = (Value, Value)>,
    ) -> Result<()> {
        let body: String = lines
            .map(|(action, source)| format!("{action}\n{source}\n"))
            .collect();
        let answer: Value = agent
            .post(format!("{}/{index}/_bulk", self.base))
            .header("Content-Type", "application/x-ndjson")
            .send(body)?
            .body_mut()
            .with_config()
            .limit(64 << 20)
            .read_json()?;
        ensure!(
            answer["errors"] == json!(false),
            "Elasticsearch refused a write"
        );
        Ok(())
    }

    /// Change some fields of products: Loci takes the whole document under a new revision,
    /// Elasticsearch the changed fields.
    fn change(&self, agent: &Agent, changes: &[(Document, BTreeMap<String, Value>)]) -> Result<()> {
        if self.loci() {
            let products: Vec<Product> = changes
                .iter()
                .map(|(document, fields)| {
                    let mut document = revised(document);
                    document.fields.extend(fields.clone());
                    Product {
                        document,
                        elastic: Value::Null,
                    }
                })
                .collect();
            return self.write(agent, &self.index, &products);
        }
        self.elastic_bulk(
            agent,
            &self.index,
            changes.iter().map(|(document, fields)| {
                (
                    json!({"update": {"_id": document.id}}),
                    json!({"doc": fields}),
                )
            }),
        )
    }
}

/// `document` under a revision no other write has used, as changed content needs one.
fn revised(document: &Document) -> Document {
    static REVISION: AtomicUsize = AtomicUsize::new(0);
    let next = REVISION.fetch_add(1, Ordering::Relaxed);
    Document {
        revision: format!("{}-{}-{next}", document.revision, std::process::id()),
        ..document.clone()
    }
}

/// The kinds of listing that [`Samples::listing`] draws.
const LISTINGS: [&str; 6] = [
    "filtered",
    "faceted",
    "multi-select facets",
    "nested facets",
    "grouped",
    "deep page",
];

/// Request bodies per kind of query, for one engine.
type Queries = BTreeMap<&'static str, Vec<String>>;

fn loci_body(request: &SearchRequest) -> Result<String> {
    let mut body = serde_json::to_value(request)?;
    if let Some(body) = body.as_object_mut() {
        body.retain(|_, value| !value.is_null());
    }
    Ok(body.to_string())
}

fn queries(
    dataset: &Dataset,
    samples: &Samples,
    documents: usize,
    random: &mut Random,
) -> Result<[Queries; 2]> {
    let mut loci = Queries::new();
    let mut elastic = Queries::new();
    let judged = dataset.judged()?;
    for _ in 0..500 {
        let query = &random.pick(&judged).query;
        let typed: String = query.chars().take(2 + random.below(6)).collect();
        for (kind, text, prefix) in [("text", query, false), ("typing", &typed, true)] {
            let request = SearchRequest {
                text: text.clone(),
                prefix,
                limit: 10,
                ..SearchRequest::default()
            };
            loci.entry(kind).or_default().push(loci_body(&request)?);
            let body = typing_query(dataset, text, prefix);
            elastic.entry(kind).or_default().push(body.to_string());
        }
        let Some(typo) = misspell(query, 1, random) else {
            continue;
        };
        let mut body = typing_query(dataset, &typo, false);
        body["query"]["multi_match"]["fuzziness"] = json!("AUTO");
        elastic.entry("typos").or_default().push(body.to_string());
        let request = SearchRequest {
            text: typo,
            fuzzy: true,
            limit: 10,
            ..SearchRequest::default()
        };
        loci.entry("typos").or_default().push(loci_body(&request)?);
    }
    while LISTINGS
        .iter()
        .any(|kind| loci.get(kind).is_none_or(|bodies| bodies.len() < 300))
    {
        let (kind, request) = samples.listing(random, documents)?;
        loci.entry(kind).or_default().push(loci_body(&request)?);
        let mut body = elastic_request(&request, &samples.names);
        // Loci answers with whole documents, so Elasticsearch does here.
        if let Some(body) = body.as_object_mut() {
            body.remove("_source");
        }
        elastic.entry(kind).or_default().push(body.to_string());
    }
    Ok([loci, elastic])
}

/// Products with new prices and stock.
fn changes(
    pool: &[Document],
    count: usize,
    random: &mut Random,
) -> Vec<(Document, BTreeMap<String, Value>)> {
    (0..count)
        .map(|_| {
            let fields = [
                (
                    "price".to_owned(),
                    json!(random.below(50_000) as f64 / 100.0),
                ),
                (
                    format!("stock.{}", random.pick(&SHOPS)),
                    json!(random.below(20)),
                ),
            ];
            (random.pick(pool).clone(), fields.into())
        })
        .collect()
}

/// `clients` threads asking `bodies` in turn for `seconds`, beside a steady writer if asked.
fn measure(
    engine: &Engine,
    (kind, bodies): (&'static str, &[String]),
    clients: usize,
    pool: Option<&[Document]>,
    seconds: f64,
) -> Result<Cell> {
    let times = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let done = AtomicBool::new(false);
    let changed = AtomicUsize::new(0);
    let started = Instant::now();
    let length = Duration::from_secs_f64(seconds);
    std::thread::scope(|scope| -> Result<()> {
        let writer = pool.map(|pool| {
            let (done, changed) = (&done, &changed);
            scope.spawn(move || -> Result<()> {
                let agent = Engine::agent();
                let mut random = Random::new(clients as u64 + 17);
                let mut due = Instant::now();
                while !done.load(Ordering::Relaxed) {
                    engine.change(&agent, &changes(pool, CHANGES, &mut random))?;
                    changed.fetch_add(CHANGES, Ordering::Relaxed);
                    due += Duration::from_millis(1_000 / WRITES_PER_SECOND as u64);
                    std::thread::sleep(due.saturating_duration_since(Instant::now()));
                }
                Ok(())
            })
        });
        let readers: Vec<_> = (0..clients)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    let agent = Engine::agent();
                    let mut own = Vec::new();
                    while started.elapsed() < length {
                        let body = &bodies[next.fetch_add(1, Ordering::Relaxed) % bodies.len()];
                        let asked = Instant::now();
                        engine.search(&agent, &engine.index, body)?;
                        own.push(asked.elapsed().as_secs_f64() * 1e3);
                    }
                    times.lock().expect("no reader panicked").extend(own);
                    Ok(())
                })
            })
            .collect();
        let read: Vec<Result<()>> = readers
            .into_iter()
            .map(|reader| reader.join().expect("no reader panicked"))
            .collect();
        done.store(true, Ordering::Relaxed);
        if let Some(writer) = writer {
            writer.join().expect("the writer did not panic")?;
        }
        read.into_iter().collect()
    })?;
    let elapsed = started.elapsed().as_secs_f64();
    let times = times.into_inner().expect("no reader panicked");
    Ok(Cell {
        engine: engine.name,
        queries: kind,
        clients,
        writes: pool.is_some(),
        per_second: times.len() as f64 / elapsed,
        latency: summarize(times, Vec::new()),
        changed_per_second: changed.into_inner() as f64 / elapsed,
    })
}

/// Milliseconds from sending a stock change until a listing filtered by the new value holds
/// the product, asking again as soon as each answer is in.
fn visible(engine: &Engine, pool: &[Document]) -> Result<Latency> {
    let agent = Engine::agent();
    let mut times = Vec::new();
    for (n, document) in pool.iter().take(30).enumerate() {
        let value = 100_000 + n;
        let field = format!("stock.{}", SHOPS[0]);
        let body = if engine.loci() {
            json!({"limit": 1, "filter": {"op": "eq", "field": field, "value": value}})
        } else {
            json!({"size": 1, "query": {"bool": {"filter": [{"term": {(&field): value}}]}}})
        }
        .to_string();
        let started = Instant::now();
        engine.change(
            &agent,
            &[(document.clone(), [(field, json!(value))].into())],
        )?;
        loop {
            let answer: Value =
                serde_json::from_slice(&engine.search(&agent, &engine.index, &body)?)?;
            let hits = &answer["hits"];
            if !hits
                .as_array()
                .or(hits["hits"].as_array())
                .context("hits")?
                .is_empty()
            {
                break;
            }
            ensure!(
                started.elapsed() < Duration::from_secs(60),
                "a change never showed"
            );
        }
        times.push(started.elapsed().as_secs_f64() * 1e3);
    }
    Ok(summarize(times, Vec::new()))
}

/// Build the index again under a new name and point an alias at it, while four clients
/// search through the alias.
fn rebuild(engine: &Engine, dataset: &Dataset, bodies: &[String]) -> Result<Rebuild> {
    let agent = Engine::agent();
    let alias = format!("{}-live", engine.index);
    let next = format!("{}-next", engine.index);
    let point = |to: &str| {
        if engine.loci() {
            engine.send(
                &agent,
                "PUT",
                &format!("v1/aliases/{alias}"),
                &json!({"index": to}),
            )
        } else {
            engine.send(
                &agent,
                "POST",
                "_aliases",
                &json!({"actions": [
                    {"remove": {"index": "*", "alias": &alias, "must_exist": false}},
                    {"add": {"index": to, "alias": &alias}}]}),
            )
        }
    };
    point(&engine.index)?;
    let done = AtomicBool::new(false);
    let failed = AtomicUsize::new(0);
    let asked = AtomicUsize::new(0);
    let times = Mutex::new(Vec::new());
    let mut products = 0;
    let mut seconds = 0.0;
    std::thread::scope(|scope| -> Result<()> {
        for _ in 0..4 {
            scope.spawn(|| {
                let agent = Engine::agent();
                let mut own = Vec::new();
                while !done.load(Ordering::Relaxed) {
                    let body = &bodies[asked.fetch_add(1, Ordering::Relaxed) % bodies.len()];
                    let started = Instant::now();
                    if engine.search(&agent, &alias, body).is_err() {
                        failed.fetch_add(1, Ordering::Relaxed);
                    }
                    own.push(started.elapsed().as_secs_f64() * 1e3);
                }
                times.lock().expect("no reader panicked").extend(own);
            });
        }
        let built = (|| -> Result<()> {
            let started = Instant::now();
            if engine.loci() {
                let mut settings = loci_settings(dataset);
                settings["model"] = json!("lexical");
                engine.send(&agent, "PUT", &format!("v1/indexes/{next}"), &settings)?;
            } else {
                engine.send(&agent, "PUT", &next, &elastic_index(dataset))?;
            }
            let mut batch = Vec::with_capacity(BATCH);
            dataset.products(&mut |mut product| {
                enrich(dataset.kind, products, &mut product);
                products += 1;
                batch.push(product);
                if batch.len() == BATCH {
                    engine.write(&agent, &next, &batch)?;
                    batch.clear();
                }
                Ok(())
            })?;
            if !batch.is_empty() {
                engine.write(&agent, &next, &batch)?;
            }
            if !engine.loci() {
                // It takes no body, not even an empty object.
                let url = format!("{}/{next}/_refresh", engine.base);
                ensure!(
                    agent.post(url).send_empty()?.status().is_success(),
                    "refresh the rebuilt index"
                );
            }
            point(&next)?;
            seconds = started.elapsed().as_secs_f64();
            // Searches after the swap count too.
            std::thread::sleep(Duration::from_secs(1));
            Ok(())
        })();
        done.store(true, Ordering::Relaxed);
        built
    })?;
    if !engine.loci() {
        let url = format!("{}/{next}", engine.base);
        ensure!(
            agent.delete(url).call()?.status().is_success(),
            "delete the rebuilt index"
        );
    }
    let times = times.into_inner().expect("no reader panicked");
    Ok(Rebuild {
        seconds,
        products,
        searches: summarize(times, Vec::new()),
        failed: failed.into_inner(),
    })
}

pub fn run(settings: &Settings) -> Result<PressureReport> {
    let dataset = Dataset::open(settings.dataset)?;
    let index = format!("{}-full", dataset.index());
    let mut random = Random::new(0x5851_F42D_4C95_7F2D);
    let (samples, pool, documents) = {
        let catalog = Catalog::open(settings.db)?;
        let snapshot = catalog.snapshot(&index)?;
        let documents = snapshot
            .search(
                &SearchRequest {
                    limit: 0,
                    ..SearchRequest::default()
                },
                &[],
            )?
            .total;
        let samples = Samples::draw(&snapshot, dataset.kind, documents, &mut random)?;
        let request = SearchRequest {
            offset: random.below(documents - 2_000),
            limit: 2_000,
            ..SearchRequest::default()
        };
        (samples, snapshot.search(&request, &[])?.hits, documents)
    };
    let engines = [
        ("loci", settings.loci_url),
        ("elasticsearch", settings.elastic_url),
    ]
    .map(|(name, base)| Engine {
        name,
        base: base.trim_end_matches('/').to_owned(),
        index: index.clone(),
    });
    for engine in &engines {
        ensure!(
            engine.base.starts_with("http://127.0.0.1:"),
            "the benchmark talks to servers on 127.0.0.1"
        );
    }
    let queries = queries(&dataset, &samples, documents, &mut random)?;
    let mut cells = Vec::new();
    for (engine, queries) in engines.iter().zip(&queries) {
        // Once through everything, so both start warm.
        for (kind, bodies) in queries {
            measure(engine, (kind, bodies), 4, None, settings.seconds)?;
        }
        for writes in [false, true] {
            for (kind, bodies) in queries {
                for clients in CLIENTS {
                    let pool = writes.then_some(&pool[..]);
                    let cell = measure(engine, (kind, bodies), clients, pool, settings.seconds)?;
                    eprintln!(
                        "{} {kind} {clients} clients writes {writes}: {:.0}/s",
                        engine.name, cell.per_second
                    );
                    cells.push(cell);
                }
            }
        }
    }
    let mut shown = BTreeMap::new();
    let mut rebuilt = BTreeMap::new();
    for (engine, queries) in engines.iter().zip(&queries) {
        shown.insert(engine.name, visible(engine, &pool)?);
        // What the writes changed goes back.
        let products: Vec<Product> = pool
            .iter()
            .map(|document| {
                let mut elastic = json!(document.fields);
                elastic["description"] = json!(document.text);
                elastic["product_id"] = json!(document.id);
                Product {
                    document: revised(document),
                    elastic,
                }
            })
            .collect();
        for products in products.chunks(BATCH) {
            engine.write(&Engine::agent(), &index, products)?;
        }
        if settings.rebuild {
            let mix: Vec<String> = ["text", "filtered", "faceted"]
                .iter()
                .flat_map(|kind| &queries[kind][..200])
                .cloned()
                .collect();
            rebuilt.insert(engine.name, rebuild(engine, &dataset, &mix)?);
        }
    }
    Ok(PressureReport {
        dataset: dataset.name(),
        seconds: settings.seconds,
        changes_per_second: CHANGES * WRITES_PER_SECOND,
        cells,
        visible: shown,
        rebuild: rebuilt,
    })
}
