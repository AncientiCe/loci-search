//! `loci write-bench`: bulk load, write-to-search visibility, and sustained writes
//! on a running `loci serve` and on Elasticsearch, both over HTTP, with the same
//! documents and the same bge-small-en-v1.5 encoder.
//!
//! Loci embeds documents itself. For Elasticsearch this client embeds each batch
//! with the same `LocalEncoder` and sends the vectors in `_bulk`; the embedding time
//! is reported apart from the HTTP time.

use anyhow::{Context, Result, bail, ensure};
use loci_search::embedding::{LocalEncoder, ModelPack};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use ureq::Agent;

const MODEL: ModelPack = ModelPack::BgeSmallEn;
const MODEL_NAME: &str = "bge-small-en-v1.5";
const DIMENSIONS: usize = 384;
const LOAD_BATCH: usize = 500;
const POLL: Duration = Duration::from_millis(50);
const VISIBILITY_CAP: Duration = Duration::from_secs(120);
const SUSTAIN_BATCH: usize = 100;
const SEARCHERS: usize = 4;
const SEARCH_LIMIT: usize = 10;
const ES_NUM_CANDIDATES: usize = 100;
const MAX_QUERIES: usize = 2000;
const WRITE_TIMEOUT: Duration = Duration::from_secs(600);
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Settings for `loci write-bench`.
#[derive(clap::Args, Debug)]
pub struct Settings {
    /// JSONL documents, one `{"id","title","text"}` per line.
    #[arg(long)]
    docs: PathBuf,
    /// Models directory written by `loci model-install` (`<data>/models`) with bge-small-en-v1.5.
    #[arg(long)]
    model_cache: PathBuf,
    /// Base URL of a running `loci serve`.
    #[arg(long, default_value = "http://127.0.0.1:7707")]
    loci_url: String,
    /// Base URL of Elasticsearch.
    #[arg(long, default_value = "http://127.0.0.1:9200")]
    elastic_url: String,
    /// Index name prefix used on both engines; each base size gets `<index>-<base>-<run>`.
    #[arg(long, default_value = "write-bench")]
    index: String,
    /// Base corpus sizes, each loaded into a fresh index.
    #[arg(long, value_delimiter = ',', default_value = "10000")]
    base: Vec<usize>,
    /// Batch sizes for the visibility test.
    #[arg(long, value_delimiter = ',', default_value = "1,100,1000")]
    batches: Vec<usize>,
    /// Visibility rounds per batch size.
    #[arg(long, default_value_t = 5)]
    rounds: usize,
    /// Length of the sustained write-and-search phase.
    #[arg(long, default_value_t = 60)]
    sustain_seconds: u64,
    /// Optional JSONL query texts (field `text`) for search load; document titles otherwise.
    #[arg(long)]
    queries: Option<PathBuf>,
    /// The `loci serve` data directory, if this machine can read it, to report its size.
    #[arg(long)]
    loci_data: Option<PathBuf>,
    /// Seed for markers and run ids; the clock otherwise.
    #[arg(long)]
    seed: Option<u64>,
    /// Engines to measure, in order: `loci`, `elasticsearch`, or both.
    #[arg(long, value_delimiter = ',', default_value = "loci,elasticsearch")]
    engines: Vec<String>,
    /// ONNX threads for each client-side query encoder. In the sustained phase every
    /// Elasticsearch searcher embeds its query with its own encoder, under the same load
    /// as Loci's server-side query embedding.
    #[arg(long, default_value_t = 2)]
    client_query_threads: usize,
    /// Directory for report.json.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Doc {
    pub id: String,
    #[serde(default)]
    pub title: String,
    pub text: String,
}

/// Parse `{"id","title","text"}` lines, skipping blank ones.
pub fn parse_docs(reader: impl BufRead) -> Result<Vec<Doc>> {
    let mut docs = Vec::new();
    for (number, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let doc: Doc = serde_json::from_str(&line)
            .with_context(|| format!("documents line {}", number + 1))?;
        ensure!(
            !doc.id.is_empty() && !doc.text.trim().is_empty(),
            "documents line {} needs a non-empty id and text",
            number + 1
        );
        docs.push(doc);
    }
    Ok(docs)
}

/// Parse query lines with a `text` field, skipping blank lines and empty texts.
pub fn parse_queries(reader: impl BufRead) -> Result<Vec<String>> {
    #[derive(Deserialize)]
    struct Line {
        text: String,
    }
    let mut queries = Vec::new();
    for (number, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let parsed: Line =
            serde_json::from_str(&line).with_context(|| format!("queries line {}", number + 1))?;
        if !parsed.text.trim().is_empty() {
            queries.push(parsed.text);
        }
    }
    Ok(queries)
}

/// Count and percentiles of latency samples in milliseconds (nearest rank).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Summary {
    pub count: usize,
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub p99_ms: Option<f64>,
    pub max_ms: Option<f64>,
    pub mean_ms: Option<f64>,
}

pub fn summarize(samples: &[f64]) -> Summary {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = |p: f64| -> Option<f64> {
        if sorted.is_empty() {
            return None;
        }
        let index = ((p * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len()) - 1;
        Some(sorted[index])
    };
    Summary {
        count: sorted.len(),
        p50_ms: rank(0.50),
        p95_ms: rank(0.95),
        p99_ms: rank(0.99),
        max_ms: sorted.last().copied(),
        mean_ms: (!sorted.is_empty()).then(|| sorted.iter().sum::<f64>() / sorted.len() as f64),
    }
}

/// xorshift64* for markers; quality is not a concern here.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn letters(&mut self, count: usize) -> String {
        (0..count)
            .map(|_| char::from(b'a' + (self.next() % 26) as u8))
            .collect()
    }
}

/// A word no corpus contains: `zq` and ten random lowercase letters.
pub fn marker(rng: &mut Rng) -> String {
    format!("zq{}", rng.letters(10))
}

/// The Elasticsearch index body. It mirrors the comparison index that
/// `elastic::Client::build_bucketed` and `tools/fiqa.py` create (standard `text`
/// with an `english` subfield, HNSW m 16 / ef_construction 100), adds `title`, and
/// keeps the default 1 s refresh interval.
pub fn elastic_index_body() -> Value {
    json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {"dynamic": "strict", "_source": {"excludes": ["embedding"]}, "properties": {
            "title": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "text": {"type": "text", "analyzer": "standard", "fields": {
                "english": {"type": "text", "analyzer": "english"}}},
            "embedding": {"type": "dense_vector", "dims": DIMENSIONS, "index": true,
                "similarity": "cosine",
                "index_options": {"type": "hnsw", "m": 16, "ef_construction": 100}}
        }}
    })
}

/// NDJSON `_bulk` body indexing each document with its vector.
pub fn elastic_bulk_body(docs: &[Doc], vectors: &[Vec<f32>]) -> Result<String> {
    ensure!(docs.len() == vectors.len(), "one vector per document");
    let mut body = String::new();
    for (doc, vector) in docs.iter().zip(vectors) {
        ensure!(
            vector.len() == DIMENSIONS,
            "expected {DIMENSIONS} dimensions"
        );
        body.push_str(&json!({"index": {"_id": doc.id}}).to_string());
        body.push('\n');
        body.push_str(
            &json!({"title": doc.title, "text": doc.text, "embedding": vector}).to_string(),
        );
        body.push('\n');
    }
    Ok(body)
}

/// The `loci serve` bulk body: one upsert per document, title in `fields`.
pub fn loci_bulk_body(docs: &[Doc]) -> Value {
    let operations = docs
        .iter()
        .map(|doc| {
            let fields = if doc.title.is_empty() {
                json!({})
            } else {
                json!({"title": doc.title})
            };
            json!({"op": "upsert", "document": {
                "id": doc.id, "revision": "1", "text": doc.text, "fields": fields}})
        })
        .collect::<Vec<_>>();
    json!({ "operations": operations })
}

fn elastic_hybrid_body(text: &str, vector: &[f32]) -> Value {
    json!({
        "size": SEARCH_LIMIT, "track_total_hits": false, "_source": false,
        "query": {"match": {"text.english": text}},
        "knn": {"field": "embedding", "query_vector": vector, "k": SEARCH_LIMIT,
            "num_candidates": ES_NUM_CANDIDATES}
    })
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn agent(timeout: Duration) -> Agent {
    Agent::config_builder()
        .timeout_global(Some(timeout))
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .http_status_as_error(false)
        .proxy(None)
        .build()
        .into()
}

/// Read a response as JSON, turning transport failures and non-2xx statuses into errors.
fn finish(
    url: &str,
    result: std::result::Result<ureq::http::Response<ureq::Body>, ureq::Error>,
) -> Result<Value> {
    let mut response = result.with_context(|| format!("request to {url} failed"))?;
    let status = response.status();
    let text = response
        .body_mut()
        .with_config()
        .limit(64 * 1024 * 1024)
        .read_to_string()
        .with_context(|| format!("reading the response from {url}"))?;
    if !status.is_success() {
        let shown = text.chars().take(500).collect::<String>();
        bail!("{url} returned {status}: {shown}");
    }
    if text.trim().is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_str(&text).with_context(|| format!("parsing the response from {url}"))
}

/// The time to write one batch: client-side embedding (Elasticsearch only) and the
/// HTTP request until the engine acknowledged it.
struct WriteTiming {
    embed_ms: Option<f64>,
    ack_ms: f64,
}

/// One search request; Elasticsearch hybrid queries carry a client-side vector.
struct SearchQuery {
    text: String,
    vector: Option<Vec<f32>>,
}

trait Target: Sync {
    fn key(&self) -> &'static str;
    fn create(&self, index: &str) -> Result<()>;
    fn write(&self, index: &str, docs: &[Doc]) -> Result<WriteTiming>;
    /// Make written documents searchable before the first search (Elasticsearch `_refresh`).
    fn refresh(&self, index: &str) -> Result<Option<f64>>;
    /// The engine's normal text search: hybrid on Loci, match + kNN on Elasticsearch.
    fn search(&self, index: &str, query: &SearchQuery) -> Result<Vec<String>>;
    /// [`Target::search`], also returning the server's own time per phase in milliseconds:
    /// Loci's `took` breakdown, Elasticsearch's `took`.
    fn timed_search(&self, index: &str, query: &SearchQuery) -> Result<BTreeMap<String, f64>>;
    /// The search used to find a visibility marker. `text` is the full text of one marked
    /// document, so a query that finds an indexed document does not depend on ranking luck.
    fn marker_search(&self, index: &str, marker: &str, text: &str) -> Result<Vec<String>>;
    fn disk(&self, index: &str) -> Result<Value>;
    fn embeds_queries(&self) -> bool;
}

struct Loci {
    base: String,
    write: Agent,
    read: Agent,
    data: Option<PathBuf>,
}

impl Loci {
    fn new(base: &str, data: Option<PathBuf>) -> Self {
        Self {
            base: base.trim_end_matches('/').into(),
            write: agent(WRITE_TIMEOUT),
            read: agent(READ_TIMEOUT),
            data,
        }
    }

    fn url(&self, route: &str) -> String {
        format!("{}{route}", self.base)
    }

    fn describe(&self) -> Result<Value> {
        let url = self.url("/health");
        let health = finish(&url, self.read.get(&url).call())
            .with_context(|| format!("loci serve is unreachable at {}", self.base))?;
        Ok(json!({
            "url": self.base,
            "health": health,
            "server_version": Value::Null,
            "note": "loci serve does not expose its version; bench_version is this binary's",
            "index_settings": {"model": MODEL_NAME},
            "search_body": {"text": "<query>", "limit": SEARCH_LIMIT},
            "marker_search_body": {"text": "<full text of one marked document>", "limit": SEARCH_LIMIT},
        }))
    }

    fn page(&self, index: &str, query: &SearchQuery) -> Result<Value> {
        let url = self.url(&format!("/v1/indexes/{index}/search"));
        finish(
            &url,
            self.read
                .post(&url)
                .send_json(json!({"text": query.text, "limit": SEARCH_LIMIT})),
        )
    }

    fn hits(page: &Value) -> Result<Vec<String>> {
        page["hits"]
            .as_array()
            .context("loci search response has no hits array")?
            .iter()
            .map(|hit| {
                hit["document"]
                    .as_str()
                    .map(String::from)
                    .context("loci hit has no document id")
            })
            .collect()
    }
}

impl Target for Loci {
    fn key(&self) -> &'static str {
        "loci"
    }

    fn create(&self, index: &str) -> Result<()> {
        let url = self.url(&format!("/v1/indexes/{index}"));
        let created = finish(
            &url,
            self.write.put(&url).send_json(json!({"model": MODEL_NAME})),
        )?;
        ensure!(
            created["created"] == Value::Bool(true),
            "loci index {index} already exists; pick another --index"
        );
        Ok(())
    }

    fn write(&self, index: &str, docs: &[Doc]) -> Result<WriteTiming> {
        let url = self.url(&format!("/v1/indexes/{index}/bulk"));
        let body = loci_bulk_body(docs);
        let started = Instant::now();
        finish(&url, self.write.post(&url).send_json(&body))?;
        Ok(WriteTiming {
            embed_ms: None,
            ack_ms: ms(started.elapsed()),
        })
    }

    fn refresh(&self, _index: &str) -> Result<Option<f64>> {
        Ok(None)
    }

    fn search(&self, index: &str, query: &SearchQuery) -> Result<Vec<String>> {
        Self::hits(&self.page(index, query)?)
    }

    fn timed_search(&self, index: &str, query: &SearchQuery) -> Result<BTreeMap<String, f64>> {
        let page = self.page(index, query)?;
        Self::hits(&page)?;
        Ok(page["took"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(phase, ms)| Some((phase.clone(), ms.as_f64()?)))
            .collect())
    }

    /// Hybrid search for the marked document's own text. The marker alone is a nonsense word
    /// whose embedding is noise, so a single marked document could rank outside the top hits
    /// even once indexed; its full text ranks it first.
    fn marker_search(&self, index: &str, _marker: &str, text: &str) -> Result<Vec<String>> {
        self.search(
            index,
            &SearchQuery {
                text: text.into(),
                vector: None,
            },
        )
    }

    fn disk(&self, _index: &str) -> Result<Value> {
        Ok(match &self.data {
            Some(data) => {
                let bytes = directory_bytes(data)?;
                let models = directory_bytes(&data.join("models"))?;
                json!({
                    "data_directory": data,
                    "bytes": bytes,
                    "bytes_without_models": bytes.saturating_sub(models),
                    "note": "whole loci serve data directory: catalog and every index on the server; bytes also counts the models folder"
                })
            }
            None => json!({"bytes": Value::Null, "note": "pass --loci-data to measure"}),
        })
    }

    fn embeds_queries(&self) -> bool {
        false
    }
}

struct Elastic {
    base: String,
    write: Agent,
    read: Agent,
    encoder: Mutex<LocalEncoder>,
}

impl Elastic {
    fn url(&self, route: &str) -> String {
        format!("{}{route}", self.base)
    }

    fn describe(&self) -> Result<Value> {
        let url = self.url("/");
        let root = finish(&url, self.read.get(&url).call())
            .with_context(|| format!("Elasticsearch is unreachable at {}", self.base))?;
        Ok(json!({
            "url": self.base,
            "version": root["version"]["number"],
            "lucene_version": root["version"]["lucene_version"],
            "build_flavor": root["version"]["build_flavor"],
            "cluster_name": root["cluster_name"],
            "index_body": elastic_index_body(),
            "refresh_interval": "default (1s); never forced during visibility or sustained phases",
            "search_body": elastic_hybrid_body("<query>", &[]),
            "marker_search_body": {"size": SEARCH_LIMIT, "query": {"match": {"text.english": "<marker>"}}},
        }))
    }

    fn embed(&self, docs: &[Doc]) -> Result<(Vec<Vec<f32>>, f64)> {
        let texts = docs.iter().map(|doc| doc.text.clone()).collect::<Vec<_>>();
        let mut encoder = self
            .encoder
            .lock()
            .map_err(|_| anyhow::anyhow!("encoder lock poisoned"))?;
        let started = Instant::now();
        let vectors = encoder.embed_documents(&texts)?;
        Ok((vectors, ms(started.elapsed())))
    }

    fn ids(&self, url: &str, response: &Value) -> Result<Vec<String>> {
        ensure!(
            response["timed_out"] == Value::Bool(false)
                && response["_shards"]["failed"].as_u64() == Some(0),
            "incomplete Elasticsearch response from {url}"
        );
        response["hits"]["hits"]
            .as_array()
            .context("Elasticsearch response has no hits")?
            .iter()
            .map(|hit| {
                hit["_id"]
                    .as_str()
                    .map(String::from)
                    .context("Elasticsearch hit has no _id")
            })
            .collect()
    }

    fn query(&self, index: &str, body: &Value) -> Result<Vec<String>> {
        let (url, response) = self.response(index, body)?;
        self.ids(&url, &response)
    }

    fn response(&self, index: &str, body: &Value) -> Result<(String, Value)> {
        let url = self.url(&format!("/{index}/_search"));
        let response = finish(&url, self.read.post(&url).send_json(body))?;
        Ok((url, response))
    }
}

impl Target for Elastic {
    fn key(&self) -> &'static str {
        "elasticsearch"
    }

    fn create(&self, index: &str) -> Result<()> {
        let url = self.url(&format!("/{index}"));
        let status = self
            .read
            .head(&url)
            .call()
            .with_context(|| format!("request to {url} failed"))?
            .status();
        ensure!(
            status.as_u16() == 404,
            "Elasticsearch index {index} already exists (HEAD returned {status}); pick another --index"
        );
        finish(&url, self.write.put(&url).send_json(elastic_index_body()))?;
        Ok(())
    }

    fn write(&self, index: &str, docs: &[Doc]) -> Result<WriteTiming> {
        let (vectors, embed_ms) = self.embed(docs)?;
        let body = elastic_bulk_body(docs, &vectors)?;
        let url = self.url(&format!("/{index}/_bulk"));
        let started = Instant::now();
        let result = finish(
            &url,
            self.write
                .post(&url)
                .header("Content-Type", "application/x-ndjson")
                .send(body.as_bytes()),
        )?;
        let ack_ms = ms(started.elapsed());
        if result["errors"] != Value::Bool(false) {
            let first = result["items"]
                .as_array()
                .and_then(|items| items.iter().find(|item| item["index"]["error"].is_object()))
                .cloned()
                .unwrap_or(Value::Null);
            bail!("Elasticsearch bulk indexing failed: {first}");
        }
        Ok(WriteTiming {
            embed_ms: Some(embed_ms),
            ack_ms,
        })
    }

    fn refresh(&self, index: &str) -> Result<Option<f64>> {
        let url = self.url(&format!("/{index}/_refresh"));
        let started = Instant::now();
        finish(&url, self.write.post(&url).send_empty())?;
        Ok(Some(ms(started.elapsed())))
    }

    fn search(&self, index: &str, query: &SearchQuery) -> Result<Vec<String>> {
        let vector = query
            .vector
            .as_deref()
            .context("Elasticsearch hybrid search needs a query vector")?;
        self.query(index, &elastic_hybrid_body(&query.text, vector))
    }

    fn timed_search(&self, index: &str, query: &SearchQuery) -> Result<BTreeMap<String, f64>> {
        let vector = query
            .vector
            .as_deref()
            .context("Elasticsearch hybrid search needs a query vector")?;
        let (url, response) = self.response(index, &elastic_hybrid_body(&query.text, vector))?;
        self.ids(&url, &response)?;
        Ok(response["took"]
            .as_f64()
            .map(|took| ("took_ms".to_string(), took))
            .into_iter()
            .collect())
    }

    /// BM25 `match` on the marker: Elasticsearch shows a document to every query type at the
    /// same refresh, and the rare marker always ranks it first.
    fn marker_search(&self, index: &str, marker: &str, _text: &str) -> Result<Vec<String>> {
        self.query(
            index,
            &json!({"size": SEARCH_LIMIT, "track_total_hits": false, "_source": false,
                "query": {"match": {"text.english": marker}}}),
        )
    }

    fn disk(&self, index: &str) -> Result<Value> {
        let url = self.url(&format!("/_cat/indices/{index}?bytes=b&format=json"));
        let rows = finish(&url, self.read.get(&url).call())?;
        let row = rows
            .as_array()
            .and_then(|rows| rows.first())
            .context("_cat/indices returned no row")?;
        let number = |key: &str| {
            row[key]
                .as_str()
                .and_then(|value| value.parse::<u64>().ok())
        };
        Ok(json!({
            "bytes": number("store.size"),
            "primary_bytes": number("pri.store.size"),
            "documents": number("docs.count"),
            "source": "_cat/indices store.size"
        }))
    }

    fn embeds_queries(&self) -> bool {
        true
    }
}

fn directory_bytes(path: &Path) -> Result<u64> {
    let mut total = 0;
    let entries = match fs::read_dir(path) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error).with_context(|| format!("reading {}", path.display())),
    };
    for entry in entries {
        let entry = entry?;
        let metadata = match entry.metadata() {
            Ok(metadata) => metadata,
            // SQLite journals come and go while the server runs.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        if metadata.is_dir() {
            total += directory_bytes(&entry.path())?;
        } else {
            total += metadata.len();
        }
    }
    Ok(total)
}

/// Polls `found` every `POLL` until it returns true or `VISIBILITY_CAP` passes.
struct Wait {
    found_ms: Option<f64>,
    first_attempt_ms: f64,
    attempts: usize,
    errors: usize,
    last_error: Option<String>,
}

fn wait_until(mut found: impl FnMut() -> Result<bool>) -> Wait {
    let started = Instant::now();
    let mut wait = Wait {
        found_ms: None,
        first_attempt_ms: 0.0,
        attempts: 0,
        errors: 0,
        last_error: None,
    };
    loop {
        let attempt = Instant::now();
        let result = found();
        if wait.attempts == 0 {
            wait.first_attempt_ms = ms(attempt.elapsed());
        }
        wait.attempts += 1;
        match result {
            Ok(true) => {
                wait.found_ms = Some(ms(started.elapsed()));
                return wait;
            }
            Ok(false) => {}
            Err(error) => {
                wait.errors += 1;
                wait.last_error = Some(format!("{error:#}"));
            }
        }
        if started.elapsed() >= VISIBILITY_CAP {
            return wait;
        }
        std::thread::sleep(POLL.saturating_sub(attempt.elapsed()));
    }
}

/// New documents drawn round-robin from `pool` with fresh ids, optionally carrying a marker.
struct Feed<'a> {
    pool: &'a [Doc],
    next: usize,
}

impl Feed<'_> {
    fn take(&mut self, count: usize, prefix: &str, marker: Option<&str>) -> Vec<Doc> {
        (0..count)
            .map(|i| {
                let source = &self.pool[self.next % self.pool.len()];
                self.next += 1;
                Doc {
                    id: format!("{prefix}-{i}"),
                    title: source.title.clone(),
                    text: match marker {
                        Some(marker) => format!("{} {marker}", source.text),
                        None => source.text.clone(),
                    },
                }
            })
            .collect()
    }
}

fn load(target: &dyn Target, index: &str, docs: &[Doc], probe: &SearchQuery) -> Result<Value> {
    target.create(index)?;
    let started = Instant::now();
    let mut acks = Vec::new();
    let mut embeds = Vec::new();
    for (number, batch) in docs.chunks(LOAD_BATCH).enumerate() {
        let timing = target
            .write(index, batch)
            .with_context(|| format!("{} bulk batch {}", target.key(), number + 1))?;
        acks.push(timing.ack_ms);
        embeds.extend(timing.embed_ms);
    }
    let wall_ms = ms(started.elapsed());
    let refresh_ms = target.refresh(index)?;
    let searched = Instant::now();
    let wait = wait_until(|| Ok(!target.search(index, probe)?.is_empty()));
    let searchable_after_load_ms = wait.found_ms.map(|_| ms(searched.elapsed()));
    eprintln!(
        "{} loaded {} documents into {index} in {:.1} s",
        target.key(),
        docs.len(),
        wall_ms / 1000.0
    );
    Ok(json!({
        "documents": docs.len(),
        "batch_size": LOAD_BATCH,
        "batches": acks.len(),
        "wall_ms": wall_ms,
        "docs_per_second": docs.len() as f64 / (wall_ms / 1000.0),
        "embed_ms": (!embeds.is_empty()).then(|| embeds.iter().sum::<f64>()),
        "http_ms": acks.iter().sum::<f64>(),
        "batch_ack": summarize(&acks),
        "batch_embed": (!embeds.is_empty()).then(|| summarize(&embeds)),
        "refresh_ms": refresh_ms,
        "probe_query": probe.text,
        "first_search_ms": wait.first_attempt_ms,
        "searchable_after_load_ms": searchable_after_load_ms,
        "time_to_searchable_ms": searchable_after_load_ms
            .map(|after| wall_ms + refresh_ms.unwrap_or(0.0) + after),
        "search_attempts": wait.attempts,
        "search_errors": wait.errors,
        "last_search_error": wait.last_error,
    }))
}

fn visibility(
    target: &dyn Target,
    index: &str,
    batches: &[usize],
    rounds: usize,
    feed: &mut Feed,
    rng: &mut Rng,
) -> Result<Value> {
    let mut reports = Vec::new();
    for &batch in batches {
        let (mut acks, mut embeds, mut after_ack, mut from_start) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut timeouts, mut errors, mut last_error) = (0, 0, None);
        for _ in 0..rounds {
            let marker = marker(rng);
            let prefix = format!("wv-{marker}");
            let docs = feed.take(batch, &prefix, Some(&marker));
            let started = Instant::now();
            let timing = target
                .write(index, &docs)
                .with_context(|| format!("{} visibility write of {batch}", target.key()))?;
            let acked = Instant::now();
            let id_prefix = format!("{prefix}-");
            let wait = wait_until(|| {
                Ok(target
                    .marker_search(index, &marker, &docs[0].text)?
                    .iter()
                    .any(|id| id.starts_with(&id_prefix)))
            });
            acks.push(timing.ack_ms);
            embeds.extend(timing.embed_ms);
            errors += wait.errors;
            last_error = wait.last_error.or(last_error);
            if wait.found_ms.is_some() {
                let seen = Instant::now();
                after_ack.push(ms(seen - acked));
                from_start.push(ms(seen - started));
            } else {
                timeouts += 1;
            }
        }
        eprintln!(
            "{} visibility for batches of {batch}: {} of {rounds} seen",
            target.key(),
            after_ack.len()
        );
        reports.push(json!({
            "batch_size": batch,
            "rounds": rounds,
            "ack": summarize(&acks),
            "embed": (!embeds.is_empty()).then(|| summarize(&embeds)),
            "visible_after_ack": summarize(&after_ack),
            "visible_from_write_start": summarize(&from_start),
            "timeouts": timeouts,
            "search_errors": errors,
            "last_search_error": last_error,
        }));
    }
    Ok(Value::Array(reports))
}

fn sustained(
    target: &dyn Target,
    index: &str,
    seconds: u64,
    feed: &mut Feed,
    run: &str,
    queries: &[SearchQuery],
    encoders: Vec<LocalEncoder>,
) -> Value {
    let stop = AtomicBool::new(false);
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let (writer, searchers) = std::thread::scope(|scope| {
        let stop = &stop;
        let mut encoders = encoders.into_iter();
        let searchers = (0..SEARCHERS)
            .map(|worker| {
                let mut encoder = encoders.next();
                scope.spawn(move || {
                    let (mut latencies, mut errors, mut last_error) = (Vec::new(), 0usize, None);
                    let mut phases = BTreeMap::<String, Vec<f64>>::new();
                    let mut client_embeds = Vec::new();
                    let mut next = worker;
                    while !stop.load(Ordering::Relaxed) && Instant::now() < deadline {
                        let mut query = &queries[next % queries.len()];
                        next += SEARCHERS;
                        let started = Instant::now();
                        let embedded;
                        if let Some(encoder) = encoder.as_mut() {
                            match encoder.embed_query(&query.text) {
                                Ok(vector) => {
                                    client_embeds.push(ms(started.elapsed()));
                                    embedded = SearchQuery {
                                        text: query.text.clone(),
                                        vector: Some(vector),
                                    };
                                    query = &embedded;
                                }
                                Err(error) => {
                                    errors += 1;
                                    last_error = Some(format!("{error:#}"));
                                    continue;
                                }
                            }
                        }
                        match target.timed_search(index, query) {
                            Ok(took) => {
                                latencies.push(ms(started.elapsed()));
                                for (phase, ms) in took {
                                    phases.entry(phase).or_default().push(ms);
                                }
                            }
                            Err(error) => {
                                errors += 1;
                                last_error = Some(format!("{error:#}"));
                            }
                        }
                    }
                    (latencies, errors, last_error, phases, client_embeds)
                })
            })
            .collect::<Vec<_>>();
        let started = Instant::now();
        let (mut acks, mut embeds, mut documents, mut errors, mut last_error) =
            (Vec::new(), Vec::new(), 0usize, 0usize, None);
        let mut batch = 0usize;
        while Instant::now() < deadline {
            let docs = feed.take(SUSTAIN_BATCH, &format!("ws-{run}-{batch}"), None);
            batch += 1;
            match target.write(index, &docs) {
                Ok(timing) => {
                    acks.push(timing.ack_ms);
                    embeds.extend(timing.embed_ms);
                    documents += docs.len();
                }
                Err(error) => {
                    errors += 1;
                    last_error = Some(format!("{error:#}"));
                }
            }
        }
        let elapsed = started.elapsed().as_secs_f64();
        stop.store(true, Ordering::Relaxed);
        let searchers = searchers
            .into_iter()
            .map(|worker| worker.join().expect("searcher thread panicked"))
            .collect::<Vec<_>>();
        (
            (acks, embeds, documents, errors, last_error, elapsed),
            searchers,
        )
    });
    let (acks, embeds, documents, write_errors, write_error, elapsed) = writer;
    let mut latencies = Vec::new();
    let (mut search_errors, mut search_error) = (0, None);
    let mut phases = BTreeMap::<String, Vec<f64>>::new();
    let mut client_embeds = Vec::new();
    for (samples, errors, last, took, embeds) in searchers {
        latencies.extend(samples);
        client_embeds.extend(embeds);
        for (phase, values) in took {
            phases.entry(phase).or_default().extend(values);
        }
        search_errors += errors;
        search_error = last.or(search_error);
    }
    eprintln!(
        "{} sustained: {documents} documents and {} searches in {elapsed:.1} s",
        target.key(),
        latencies.len()
    );
    json!({
        "seconds": elapsed,
        "writer_batch": SUSTAIN_BATCH,
        "searchers": SEARCHERS,
        "documents_acknowledged": documents,
        "write_batches": acks.len(),
        "write_errors": write_errors,
        "last_write_error": write_error,
        "write_docs_per_second": documents as f64 / elapsed,
        "write_ack": summarize(&acks),
        "write_embed": (!embeds.is_empty()).then(|| summarize(&embeds)),
        "searches": latencies.len(),
        "searches_per_second": latencies.len() as f64 / elapsed,
        "search_errors": search_errors,
        "last_search_error": search_error,
        "search": summarize(&latencies),
        "search_client_embed": (!client_embeds.is_empty()).then(|| summarize(&client_embeds)),
        "search_server_phases": phases
            .iter()
            .map(|(phase, values)| (phase.clone(), json!(summarize(values))))
            .collect::<serde_json::Map<_, _>>(),
    })
}

/// Search texts for the base: `--queries` if given, else document titles (or the
/// first words of the text when a document has no title).
fn query_texts(given: &[String], docs: &[Doc]) -> Vec<String> {
    if !given.is_empty() {
        return given.iter().take(MAX_QUERIES).cloned().collect();
    }
    docs.iter()
        .map(|doc| {
            if doc.title.trim().is_empty() {
                doc.text
                    .split_whitespace()
                    .take(8)
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                doc.title.clone()
            }
        })
        .take(MAX_QUERIES)
        .collect()
}

/// Queries for one engine; for Elasticsearch each is embedded once, up front, and
/// the per-query embedding time is returned apart from search latency.
fn prepare_queries(
    target: &dyn Target,
    encoder: &Mutex<LocalEncoder>,
    texts: &[String],
) -> Result<(Vec<SearchQuery>, Option<Summary>)> {
    if !target.embeds_queries() {
        let queries = texts
            .iter()
            .map(|text| SearchQuery {
                text: text.clone(),
                vector: None,
            })
            .collect();
        return Ok((queries, None));
    }
    let mut encoder = encoder
        .lock()
        .map_err(|_| anyhow::anyhow!("encoder lock poisoned"))?;
    let mut times = Vec::with_capacity(texts.len());
    let mut queries = Vec::with_capacity(texts.len());
    for text in texts {
        let started = Instant::now();
        let vector = encoder.embed_query(text)?;
        times.push(ms(started.elapsed()));
        queries.push(SearchQuery {
            text: text.clone(),
            vector: Some(vector),
        });
    }
    Ok((queries, Some(summarize(&times))))
}

fn validate(settings: &Settings, documents: usize) -> Result<()> {
    ensure!(
        !settings.index.is_empty()
            && settings.index.len() <= 64
            && settings.index.bytes().all(|byte| byte.is_ascii_lowercase()
                || byte.is_ascii_digit()
                || matches!(byte, b'-' | b'_')),
        "--index must be lowercase letters, digits, '-' or '_' (at most 64)"
    );
    ensure!(
        !settings.base.is_empty() && settings.base.iter().all(|&base| base > 0),
        "--base needs positive sizes"
    );
    ensure!(
        !settings.batches.is_empty()
            && settings
                .batches
                .iter()
                .all(|&batch| (1..=10_000).contains(&batch)),
        "--batches must be between 1 and 10000 (the loci serve bulk limit)"
    );
    ensure!(settings.rounds > 0, "--rounds must be at least 1");
    ensure!(
        !settings.engines.is_empty()
            && settings
                .engines
                .iter()
                .all(|engine| matches!(engine.as_str(), "loci" | "elasticsearch")),
        "--engines takes loci, elasticsearch, or both"
    );
    let largest = settings.base.iter().copied().max().unwrap_or(0);
    ensure!(
        documents >= largest,
        "--docs has {documents} documents but --base asks for {largest}"
    );
    Ok(())
}

fn now() -> String {
    jiff::Timestamp::now().to_string()
}

fn write_report(out: &Path, report: &Value) -> Result<()> {
    let path = out.join("report.json");
    fs::write(&path, serde_json::to_vec_pretty(report)?)
        .with_context(|| format!("writing {}", path.display()))
}

pub fn run(settings: &Settings) -> Result<()> {
    let docs = parse_docs(BufReader::new(
        File::open(&settings.docs)
            .with_context(|| format!("opening {}", settings.docs.display()))?,
    ))?;
    validate(settings, docs.len())?;
    let given_queries = match &settings.queries {
        Some(path) => parse_queries(BufReader::new(
            File::open(path).with_context(|| format!("opening {}", path.display()))?,
        ))?,
        None => Vec::new(),
    };
    fs::create_dir_all(&settings.out)?;
    let seed = settings.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(1, |elapsed| elapsed.as_nanos() as u64)
    });
    let mut rng = Rng::new(seed);
    let run = rng.letters(6);

    let loci = Loci::new(&settings.loci_url, settings.loci_data.clone());
    let elastic = Elastic {
        base: settings.elastic_url.trim_end_matches('/').into(),
        write: agent(WRITE_TIMEOUT),
        read: agent(READ_TIMEOUT),
        encoder: Mutex::new(MODEL.open(&settings.model_cache).with_context(|| {
            format!("opening {MODEL_NAME} in {}", settings.model_cache.display())
        })?),
    };
    let client_encoders = |target: &dyn Target| -> Result<Vec<LocalEncoder>> {
        if !target.embeds_queries() {
            return Ok(Vec::new());
        }
        (0..SEARCHERS)
            .map(|_| MODEL.open_threads(&settings.model_cache, settings.client_query_threads))
            .collect()
    };
    let measured = |key: &str| settings.engines.iter().any(|engine| engine == key);
    let mut engines = json!({});
    if measured("loci") {
        engines["loci"] = loci.describe()?;
    }
    if measured("elasticsearch") {
        engines["elasticsearch"] = elastic.describe()?;
    }

    let mut report = json!({
        "tool": "loci write-bench",
        "bench_version": env!("CARGO_PKG_VERSION"),
        "started_at": now(),
        "finished_at": Value::Null,
        "engines": engines,
        "settings": {
            "docs": settings.docs,
            "documents_in_file": docs.len(),
            "model": MODEL_NAME,
            "model_cache": settings.model_cache,
            "index_prefix": settings.index,
            "run_id": run,
            "seed": seed,
            "base": settings.base,
            "batches": settings.batches,
            "rounds": settings.rounds,
            "sustain_seconds": settings.sustain_seconds,
            "engines": settings.engines,
            "client_query_threads": settings.client_query_threads,
            "queries": settings.queries,
            "query_source": if given_queries.is_empty() { "document titles" } else { "--queries" },
            "load_batch": LOAD_BATCH,
            "poll_interval_ms": ms(POLL),
            "visibility_cap_seconds": VISIBILITY_CAP.as_secs(),
            "sustained_writer_batch": SUSTAIN_BATCH,
            "sustained_searchers": SEARCHERS,
            "search_limit": SEARCH_LIMIT,
            "elastic_num_candidates": ES_NUM_CANDIDATES,
            "write_timeout_seconds": WRITE_TIMEOUT.as_secs(),
            "read_timeout_seconds": READ_TIMEOUT.as_secs(),
        },
        "notes": [
            "Loci embeds documents server-side, splitting text into spans of about 320 characters, one vector per span. Elasticsearch gets one vector per document from the same encoder (embed_documents, 512-token limit) computed by this client; that time is embed_ms, apart from http_ms.",
            "Loci builds its search projection on the first search of a new generation; first_search_ms is that first request and is part of time_to_searchable_ms.",
            "Elasticsearch time_to_searchable_ms is bulk wall time + _refresh + the first match+kNN search that returns hits. query_embedding is each query embedded once, up front, on an idle client.",
            "In the sustained phase each Elasticsearch searcher embeds its query with its own client encoder (client_query_threads ONNX threads) right before the request; that time is part of sustained search latency and reported as search_client_embed. Loci embeds the query server-side, inside search latency, reported as search_server_phases.embed_ms.",
            "Visibility latencies are measured by polling every 50 ms, so they have 50 ms resolution. visible_after_ack starts when the write was acknowledged; visible_from_write_start also includes client-side embedding and the write request.",
            "All latencies are in milliseconds; summaries use the nearest-rank percentile."
        ],
        "runs": [],
    });

    for &base in &settings.base {
        let index = format!("{}-{base}-{run}", settings.index);
        let base_docs = &docs[..base];
        let pool = if docs.len() > base {
            &docs[base..]
        } else {
            &docs[..]
        };
        let texts = query_texts(&given_queries, base_docs);
        ensure!(!texts.is_empty(), "no query texts for search load");
        let mut entry = json!({"base": base, "index": index});
        for target in [&loci as &dyn Target, &elastic as &dyn Target] {
            if !measured(target.key()) {
                continue;
            }
            eprintln!("{}: base {base}, index {index}", target.key());
            let (queries, query_embedding) = prepare_queries(target, &elastic.encoder, &texts)?;
            let probe = &queries[queries.len() - 1];
            let loaded = load(target, &index, base_docs, probe)?;
            let mut feed = Feed { pool, next: 0 };
            let visible = visibility(
                target,
                &index,
                &settings.batches,
                settings.rounds,
                &mut feed,
                &mut rng,
            )?;
            let sustain = sustained(
                target,
                &index,
                settings.sustain_seconds,
                &mut feed,
                &run,
                &queries,
                client_encoders(target)?,
            );
            let disk = target.disk(&index)?;
            entry[target.key()] = json!({
                "load": loaded,
                "visibility": visible,
                "sustained": sustain,
                "query_embedding": query_embedding,
                "disk": disk,
            });
            report["runs"]
                .as_array_mut()
                .context("runs")?
                .retain(|run| run["base"] != json!(base));
            report["runs"]
                .as_array_mut()
                .context("runs")?
                .push(entry.clone());
            write_report(&settings.out, &report)?;
        }
    }
    report["finished_at"] = json!(now());
    write_report(&settings.out, &report)?;
    eprintln!(
        "Write benchmark report written to {}",
        settings.out.join("report.json").display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_uses_nearest_rank() {
        let samples = (1..=100).rev().map(f64::from).collect::<Vec<_>>();
        let summary = summarize(&samples);
        assert_eq!(summary.count, 100);
        assert_eq!(summary.p50_ms, Some(50.0));
        assert_eq!(summary.p95_ms, Some(95.0));
        assert_eq!(summary.p99_ms, Some(99.0));
        assert_eq!(summary.max_ms, Some(100.0));
        assert_eq!(summary.mean_ms, Some(50.5));
        let one = summarize(&[7.0]);
        assert_eq!((one.p50_ms, one.p99_ms), (Some(7.0), Some(7.0)));
        let empty = summarize(&[]);
        assert_eq!(empty.count, 0);
        assert_eq!(empty.p50_ms, None);
        assert_eq!(serde_json::to_value(&empty).unwrap()["max_ms"], Value::Null);
    }

    #[test]
    fn markers_are_unique_lowercase_words() {
        let mut rng = Rng::new(42);
        let markers = (0..1000).map(|_| marker(&mut rng)).collect::<Vec<_>>();
        for marker in &markers {
            assert_eq!(marker.len(), 12);
            assert!(marker.starts_with("zq"));
            assert!(marker.bytes().all(|byte| byte.is_ascii_lowercase()));
        }
        let unique = markers.iter().collect::<std::collections::HashSet<_>>();
        assert_eq!(unique.len(), markers.len());
        assert_eq!(marker(&mut Rng::new(7)), marker(&mut Rng::new(7)));
        assert_ne!(marker(&mut Rng::new(7)), marker(&mut Rng::new(8)));
        // A zero seed must not stick at zero.
        assert_ne!(marker(&mut Rng::new(0)), "zqaaaaaaaaaa");
    }

    #[test]
    fn docs_jsonl_parses_and_reports_bad_lines() {
        let input = "{\"id\":\"a\",\"title\":\"A\",\"text\":\"alpha\"}\n\n{\"id\":\"b\",\"text\":\"beta\"}\n";
        let docs = parse_docs(input.as_bytes()).unwrap();
        assert_eq!(
            docs,
            vec![
                Doc {
                    id: "a".into(),
                    title: "A".into(),
                    text: "alpha".into()
                },
                Doc {
                    id: "b".into(),
                    title: String::new(),
                    text: "beta".into()
                },
            ]
        );
        let error = parse_docs("{\"id\":\"a\",\"text\":\"x\"}\nnot json\n".as_bytes())
            .unwrap_err()
            .to_string();
        assert!(error.contains("line 2"), "{error}");
        assert!(parse_docs("{\"id\":\"\",\"text\":\"x\"}".as_bytes()).is_err());
        assert_eq!(
            parse_queries("{\"text\":\"q one\"}\n{\"text\":\" \"}\n".as_bytes()).unwrap(),
            vec!["q one".to_string()]
        );
    }

    #[test]
    fn elastic_mapping_and_bulk_body() {
        let body = elastic_index_body();
        assert_eq!(body["settings"]["number_of_shards"], 1);
        assert_eq!(body["settings"]["number_of_replicas"], 0);
        assert!(body["settings"].get("refresh_interval").is_none());
        let properties = &body["mappings"]["properties"];
        assert_eq!(
            properties["text"]["fields"]["english"]["analyzer"],
            "english"
        );
        assert_eq!(properties["title"]["fields"]["keyword"]["type"], "keyword");
        assert_eq!(properties["embedding"]["dims"], 384);
        assert_eq!(properties["embedding"]["similarity"], "cosine");
        assert_eq!(properties["embedding"]["index"], true);
        assert_eq!(properties["embedding"]["index_options"]["type"], "hnsw");

        let docs = vec![
            Doc {
                id: "d1".into(),
                title: "T".into(),
                text: "one \"quoted\"\nline".into(),
            },
            Doc {
                id: "d2".into(),
                title: String::new(),
                text: "two".into(),
            },
        ];
        let vectors = vec![vec![0.5; DIMENSIONS], vec![0.25; DIMENSIONS]];
        let bulk = elastic_bulk_body(&docs, &vectors).unwrap();
        assert!(bulk.ends_with('\n'));
        let lines = bulk
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0], json!({"index": {"_id": "d1"}}));
        assert_eq!(lines[1]["text"], "one \"quoted\"\nline");
        assert_eq!(lines[1]["title"], "T");
        assert_eq!(lines[1]["embedding"].as_array().unwrap().len(), DIMENSIONS);
        assert_eq!(lines[2], json!({"index": {"_id": "d2"}}));
        assert!(elastic_bulk_body(&docs, &vectors[..1]).is_err());
        assert!(elastic_bulk_body(&docs[..1], &[vec![0.0; 3]]).is_err());

        let loci = loci_bulk_body(&docs);
        assert_eq!(
            loci["operations"][0],
            json!({"op": "upsert", "document": {"id": "d1", "revision": "1",
                "text": "one \"quoted\"\nline", "fields": {"title": "T"}}})
        );
        assert_eq!(loci["operations"][1]["document"]["fields"], json!({}));
    }

    #[test]
    fn feed_gives_fresh_ids_and_markers() {
        let pool = vec![Doc {
            id: "p".into(),
            title: "P".into(),
            text: "pooled".into(),
        }];
        let mut feed = Feed {
            pool: &pool,
            next: 0,
        };
        let docs = feed.take(3, "wv-zqabc", Some("zqabc"));
        assert_eq!(
            docs.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(),
            ["wv-zqabc-0", "wv-zqabc-1", "wv-zqabc-2"]
        );
        assert!(docs.iter().all(|d| d.text == "pooled zqabc"));
        assert_eq!(feed.take(1, "x", None)[0].text, "pooled");
    }

    #[test]
    fn an_unreachable_server_fails_fast_with_its_url() {
        // Port 9 (discard) on loopback is closed on test machines.
        let loci = Loci::new("http://127.0.0.1:9", None);
        let error = format!("{:#}", loci.describe().unwrap_err());
        assert!(
            error.contains("unreachable at http://127.0.0.1:9"),
            "{error}"
        );
    }

    #[test]
    fn live_engines_end_to_end() {
        // Opt-in: LOCI_WRITE_BENCH_LIVE=1, LOCI_MODEL_CACHE with bge-small-en-v1.5, a
        // running loci serve (LOCI_WRITE_BENCH_LOCI_URL) and Elasticsearch
        // (LOCI_WRITE_BENCH_ELASTIC_URL).
        if std::env::var_os("LOCI_WRITE_BENCH_LIVE").is_none() {
            eprintln!("skipped: set LOCI_WRITE_BENCH_LIVE with live loci serve and Elasticsearch");
            return;
        }
        let models = std::env::var("LOCI_MODEL_CACHE").expect("LOCI_MODEL_CACHE");
        let dir = tempfile::tempdir().unwrap();
        let docs = dir.path().join("docs.jsonl");
        let lines = (0..60)
            .map(|i| {
                json!({"id": format!("d{i}"), "title": format!("Topic {i}"),
                    "text": format!("Document {i} describes topic {i} and its maintenance steps.")})
                .to_string()
            })
            .collect::<Vec<_>>();
        fs::write(&docs, lines.join("\n")).unwrap();
        let out = dir.path().join("out");
        let settings = Settings {
            docs,
            model_cache: models.into(),
            loci_url: std::env::var("LOCI_WRITE_BENCH_LOCI_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:7707".into()),
            elastic_url: std::env::var("LOCI_WRITE_BENCH_ELASTIC_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:9200".into()),
            index: "write-bench-test".into(),
            base: vec![40],
            batches: vec![1, 5],
            rounds: 2,
            sustain_seconds: 3,
            queries: None,
            loci_data: None,
            seed: None,
            engines: vec!["loci".into(), "elasticsearch".into()],
            client_query_threads: 2,
            out: out.clone(),
        };
        run(&settings).unwrap();
        let report: Value =
            serde_json::from_slice(&fs::read(out.join("report.json")).unwrap()).unwrap();
        assert!(report["finished_at"].is_string());
        let entry = &report["runs"][0];
        for engine in ["loci", "elasticsearch"] {
            assert_eq!(entry[engine]["load"]["documents"], 40);
            assert!(entry[engine]["load"]["time_to_searchable_ms"].is_number());
            for batch in entry[engine]["visibility"].as_array().unwrap() {
                assert_eq!(batch["timeouts"], 0, "{engine}: {batch}");
            }
            assert!(entry[engine]["sustained"]["documents_acknowledged"].as_u64() > Some(0));
        }
    }
}
