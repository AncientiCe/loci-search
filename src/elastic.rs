use crate::{
    Query,
    index::{Engine, RetrievalProfile},
    ranking::{self, Hit, SearchConfig, SearchResult, Strategy},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Duration;
use ureq::{Agent, http::Uri};

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct Options {
    pub analyzer: Analyzer,
    pub num_candidates: usize,
    /// Let Elasticsearch combine BM25 and kNN itself and return its own order, instead of
    /// handing both lists to Loci's fusion and reranker. Unset keeps the shared reranker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native: Option<Native>,
}

/// How Elasticsearch combines its BM25 and kNN results when it ranks on its own.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case", tag = "combine")]
pub enum Native {
    /// One request with a `match` query and a `knn` section; Elasticsearch adds the BM25
    /// score and the kNN score multiplied by `knn_boost`.
    Sum { knn_boost: f64 },
    /// The `rrf` retriever over a `match` retriever and a `knn` retriever.
    Rrf {
        rank_constant: usize,
        rank_window_size: usize,
    },
    /// The `linear` retriever with min-max normalized BM25 and kNN scores, weighting kNN
    /// by `knn_weight` and BM25 by `1 - knn_weight`.
    Linear {
        knn_weight: f64,
        rank_window_size: usize,
    },
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Analyzer {
    Standard,
    English,
}

/// Wall-clock phases of [`Client::build`]. Bulk includes index creation.
#[derive(Debug, Serialize)]
pub struct BuildTimings {
    pub documents: usize,
    pub bulk_seconds: f64,
    pub refresh_seconds: f64,
    pub force_merge_seconds: f64,
    pub total_seconds: f64,
}

pub struct Client {
    agent: Agent,
    base: String,
    index: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct Info {
    pub version: String,
    pub index: String,
    pub documents: usize,
    pub active_primary_shards: usize,
    pub index_bytes: u64,
}

impl Info {
    /// Whether a frozen plan recorded against `frozen` applies to this index: same
    /// Elasticsearch version, document count and single primary shard. The index name and its
    /// on-disk size are recorded but not compared, since segment merges and a rebuild on
    /// another machine change the bytes without changing what is searched.
    pub(crate) fn matches_frozen(&self, frozen: &Info) -> bool {
        self.version == frozen.version
            && self.documents == frozen.documents
            && self.active_primary_shards == frozen.active_primary_shards
    }
}

pub(crate) struct Lists {
    pub lexical: Vec<usize>,
    pub vector: Vec<usize>,
    pub took_ms: u64,
}

#[derive(Deserialize)]
struct MultiSearch {
    took: u64,
    responses: Vec<Response>,
}

#[derive(Deserialize)]
struct Response {
    took: Option<u64>,
    error: Option<Value>,
    timed_out: Option<bool>,
    #[serde(rename = "_shards")]
    shards: Option<Shards>,
    hits: Option<Hits>,
}

#[derive(Deserialize)]
struct Shards {
    failed: usize,
}

#[derive(Deserialize)]
struct Hits {
    hits: Vec<EsHit>,
}

#[derive(Deserialize)]
struct EsHit {
    #[serde(rename = "_id")]
    id: String,
    #[serde(rename = "_score")]
    score: Option<f64>,
}

impl Client {
    pub fn new(base: &str, index: &str) -> Result<Self> {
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
                && index.bytes().all(|byte| byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || matches!(byte, b'-' | b'_')),
            "invalid Elasticsearch index name"
        );
        let agent = Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(60)))
            .proxy(None)
            .build()
            .into();
        Ok(Self {
            agent,
            base: base.trim_end_matches('/').into(),
            index: index.into(),
        })
    }

    pub fn index_name(&self) -> &str {
        &self.index
    }

    pub(crate) fn info(&self) -> Result<Info> {
        let root = self.get("")?;
        let count = self.get(&format!("/{}/_count", self.index))?;
        let stats = self.get(&format!("/{}/_stats/store", self.index))?;
        let health = self.get(&format!("/_cluster/health/{}", self.index))?;
        Ok(Info {
            version: root["version"]["number"]
                .as_str()
                .context("missing Elasticsearch version")?
                .into(),
            index: self.index.clone(),
            documents: count["count"]
                .as_u64()
                .context("missing Elasticsearch count")?
                .try_into()?,
            active_primary_shards: health["active_primary_shards"]
                .as_u64()
                .context("missing Elasticsearch primary shard count")?
                .try_into()?,
            index_bytes: stats["_all"]["primaries"]["store"]["size_in_bytes"]
                .as_u64()
                .context("missing Elasticsearch primary store size")?,
        })
    }

    /// Create this index from the Loci passages and vectors, adding an integer
    /// `bucket` field from `bucket_of(passage id)`, then merge it to one segment.
    pub(crate) fn build_bucketed(
        &self,
        engine: &Engine,
        bucket_of: impl Fn(&str) -> u32 + Sync,
    ) -> Result<()> {
        self.build(engine, Some(&bucket_of)).map(drop)
    }

    /// Create this index from the Loci passages and vectors with four bulk workers, then
    /// refresh it and merge it to one segment, timing each phase. The mapping matches the
    /// comparison indexes built by `tools/fiqa.py`; `bucket_of` adds an integer `bucket`.
    pub fn build(
        &self,
        engine: &Engine,
        bucket_of: Option<&(dyn Fn(&str) -> u32 + Sync)>,
    ) -> Result<BuildTimings> {
        let started = std::time::Instant::now();
        let long: Agent = Agent::config_builder()
            .timeout_global(None)
            .proxy(None)
            .build()
            .into();
        let url = |route: &str| format!("{}/{}{route}", self.base, self.index);
        let mut mapping = json!({"dynamic": "strict", "_source": {"excludes": ["embedding"]}, "properties": {
            "text": {"type": "text", "analyzer": "standard", "fields": {
                "english": {"type": "text", "analyzer": "english"}}},
            "embedding": {"type": "dense_vector", "dims": engine.manifest.embedding.dimensions,
                "similarity": "cosine",
                "index_options": {"type": "hnsw", "m": 16, "ef_construction": 100}},
            "passage_id": {"type": "keyword"}
        }});
        if bucket_of.is_some() {
            mapping["properties"]["bucket"] = json!({"type": "integer"});
        }
        long.put(url(""))
            .header("Content-Type", "application/json")
            .send_json(json!({
                "settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"},
                "mappings": mapping
            }))
            .with_context(|| format!("create index {}", self.index))?;
        let conn = engine.conn.get()?;
        let mut statement = conn.prepare("SELECT rowid, id, text FROM artifacts ORDER BY rowid")?;
        let mut rows = statement.query([])?;
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Vec<u8>>(8);
        let receiver = std::sync::Mutex::new(receiver);
        std::thread::scope(|scope| -> Result<()> {
            let workers = (0..4)
                .map(|_| {
                    scope.spawn(|| -> Result<()> {
                        loop {
                            let Ok(body) = receiver.lock().expect("bulk queue").recv() else {
                                return Ok(());
                            };
                            let mut response = long
                                .post(url("/_bulk"))
                                .header("Content-Type", "application/x-ndjson")
                                .send(&body[..])?;
                            let result: Value = response.body_mut().read_json()?;
                            ensure!(
                                result["errors"] == Value::Bool(false),
                                "bulk indexing failed: {}",
                                result["items"]
                                    .as_array()
                                    .and_then(|items| items
                                        .iter()
                                        .find(|item| item["index"]["error"].is_object()))
                                    .unwrap_or(&Value::Null)
                            );
                        }
                    })
                })
                .collect::<Vec<_>>();
            let mut batch = Vec::new();
            let mut count = 0;
            while let Some(row) = rows.next()? {
                let rowid: usize = row.get(0)?;
                let id: String = row.get(1)?;
                let text: String = row.get(2)?;
                serde_json::to_writer(&mut batch, &json!({"index": {"_id": id}}))?;
                batch.push(b'\n');
                let mut document = json!({"passage_id": id, "text": text,
                    "embedding": engine.vectors[rowid]});
                if let Some(bucket_of) = bucket_of {
                    document["bucket"] = json!(bucket_of(&id));
                }
                serde_json::to_writer(&mut batch, &document)?;
                batch.push(b'\n');
                count += 1;
                if count % 400 == 0 {
                    sender.send(std::mem::take(&mut batch))?;
                    if count % 50_000 == 0 {
                        eprintln!("Submitted {count} passages");
                    }
                }
            }
            if !batch.is_empty() {
                sender.send(batch)?;
            }
            drop(sender);
            for worker in workers {
                worker.join().expect("bulk worker panicked")?;
            }
            Ok(())
        })?;
        let bulk_seconds = started.elapsed().as_secs_f64();
        eprintln!("Refreshing and merging to one segment");
        let phase = std::time::Instant::now();
        long.post(url("/_refresh")).send_empty()?;
        let refresh_seconds = phase.elapsed().as_secs_f64();
        let phase = std::time::Instant::now();
        long.post(url("/_forcemerge?max_num_segments=1"))
            .send_empty()?;
        let force_merge_seconds = phase.elapsed().as_secs_f64();
        long.put(url("/_settings"))
            .header("Content-Type", "application/json")
            .send_json(json!({"index": {"refresh_interval": "1s"}}))?;
        long.post(url("/_refresh")).send_empty()?;
        Ok(BuildTimings {
            documents: engine.ids.len(),
            bulk_seconds,
            refresh_seconds,
            force_merge_seconds,
            total_seconds: started.elapsed().as_secs_f64(),
        })
    }

    fn get(&self, route: &str) -> Result<Value> {
        Ok(self
            .agent
            .get(format!("{}{route}", self.base))
            .call()?
            .body_mut()
            .read_json()?)
    }

    pub(crate) fn search(
        &self,
        engine: &Engine,
        query: &Query,
        config: &SearchConfig,
        options: Options,
    ) -> Result<SearchResult> {
        let vector = engine.query_vector(query)?;
        if let Some(native) = options.native {
            return self.native_hybrid(engine, query, &vector, config, options, native);
        }
        if engine.manifest.retrieval_profile == Some(RetrievalProfile::Palace) {
            let sum = Native::Sum { knn_boost: 1.0 };
            return self.native_hybrid(engine, query, &vector, config, options, sum);
        }
        let values = self.rankings(engine, query, &vector, config.depth, options, None)?;
        ranking::search_external(engine, query, &vector, config, values)
    }

    /// BM25 and kNN lists restricted by an Elasticsearch filter clause, reranked by Loci.
    pub(crate) fn search_filtered(
        &self,
        engine: &Engine,
        query: &Query,
        config: &SearchConfig,
        options: Options,
        filter: &Value,
    ) -> Result<SearchResult> {
        let vector = engine.query_vector(query)?;
        let values = self.rankings(engine, query, &vector, config.depth, options, Some(filter))?;
        ranking::search_external(engine, query, &vector, config, values)
    }

    /// Elasticsearch combines BM25 and kNN itself. The hit order and scores are
    /// Elasticsearch's; Loci does not rescore them.
    fn native_hybrid(
        &self,
        engine: &Engine,
        query: &Query,
        vector: &[f32],
        config: &SearchConfig,
        options: Options,
        native: Native,
    ) -> Result<SearchResult> {
        let body = native_body(&query.text, vector, config.depth, options, native);
        let mut response = self
            .agent
            .post(format!("{}/{}/_search", self.base, self.index))
            .header("Content-Type", "application/json")
            .send_json(&body)
            .with_context(|| format!("Elasticsearch hybrid query {}", query.id))?;
        let result: Response = response.body_mut().read_json()?;
        if let Some(error) = result.error {
            bail!("Elasticsearch query {} failed: {error}", query.id);
        }
        ensure!(
            result.timed_out == Some(false)
                && result.shards.is_some_and(|shards| shards.failed == 0),
            "incomplete Elasticsearch response for {}",
            query.id
        );
        let took = result.took;
        let returned = result.hits.context("missing Elasticsearch hits")?.hits;
        let mut hits = Vec::new();
        let mut candidates = Vec::new();
        for hit in returned.into_iter().take(config.limit) {
            let index = engine.ids.binary_search(&hit.id).map_err(|_| {
                anyhow::anyhow!("Elasticsearch returned unknown passage {}", hit.id)
            })?;
            candidates.push(hit.id);
            hits.push(Hit {
                source: engine.source(index)?,
                score: hit.score.unwrap_or(0.0),
                lexical_rank: None,
                vector_rank: None,
                global_lexical_rank: None,
                graph_rank: None,
                routes: Vec::new(),
                walked_from: None,
            });
        }
        Ok(SearchResult {
            strategy: Strategy::Elasticsearch,
            hits,
            candidates,
            lexical_rescue_only_candidates: Vec::new(),
            expanded: Vec::new(),
            stop_reason: "elasticsearch_hybrid",
            work: ranking::Work {
                elasticsearch_took_ms: took,
                ..ranking::Work::default()
            },
        })
    }

    pub(crate) fn rankings(
        &self,
        engine: &Engine,
        query: &Query,
        vector: &[f32],
        depth: usize,
        options: Options,
        filter: Option<&Value>,
    ) -> Result<Lists> {
        let field = match options.analyzer {
            Analyzer::Standard => "text",
            Analyzer::English => "text.english",
        };
        let matched = json!({"match": {field: &query.text}});
        let lexical_query = match filter {
            Some(filter) => json!({"bool": {"must": matched, "filter": filter}}),
            None => matched,
        };
        let mut knn = json!({"field": "embedding", "query_vector": vector, "k": depth,
            "num_candidates": options.num_candidates});
        if let Some(filter) = filter {
            knn["filter"] = filter.clone();
        }
        let lexical = json!({
            "size": depth, "track_total_hits": false, "_source": false,
            "query": lexical_query,
            "sort": [{"_score": "desc"}, {"passage_id": "asc"}]
        });
        let dense = json!({
            "size": depth, "track_total_hits": false, "_source": false,
            "knn": knn,
            "sort": [{"_score": "desc"}, {"passage_id": "asc"}]
        });
        let body = format!("{{}}\n{lexical}\n{{}}\n{dense}\n");
        let mut response = self
            .agent
            .post(format!("{}/{}/_msearch", self.base, self.index))
            .header("Content-Type", "application/x-ndjson")
            .send(body.as_bytes())
            .with_context(|| format!("Elasticsearch query {}", query.id))?;
        let result: MultiSearch = response.body_mut().read_json()?;
        let [lexical, vector]: [Response; 2] = result
            .responses
            .try_into()
            .ok()
            .context("expected two Elasticsearch search results")?;
        let ids = |response: Response| -> Result<Vec<usize>> {
            if let Some(error) = response.error {
                bail!("Elasticsearch query {} failed: {error}", query.id);
            }
            ensure!(
                response.timed_out == Some(false)
                    && response.shards.is_some_and(|shards| shards.failed == 0),
                "incomplete Elasticsearch response for {}",
                query.id
            );
            response
                .hits
                .context("missing Elasticsearch hits")?
                .hits
                .into_iter()
                .map(|hit| {
                    engine.ids.binary_search(&hit.id).map_err(|_| {
                        anyhow::anyhow!("Elasticsearch returned unknown passage {}", hit.id)
                    })
                })
                .collect()
        };
        Ok(Lists {
            lexical: ids(lexical)?,
            vector: ids(vector)?,
            took_ms: result.took,
        })
    }
}

/// The `_search` body for Elasticsearch ranking BM25 and kNN by itself.
fn native_body(
    text: &str,
    vector: &[f32],
    depth: usize,
    options: Options,
    native: Native,
) -> Value {
    let field = match options.analyzer {
        Analyzer::Standard => "text",
        Analyzer::English => "text.english",
    };
    let matched = json!({"match": {field: text}});
    let mut knn = json!({
        "field": "embedding",
        "query_vector": vector,
        "k": depth,
        "num_candidates": options.num_candidates
    });
    match native {
        Native::Sum { knn_boost } => {
            if knn_boost != 1.0 {
                knn["boost"] = json!(knn_boost);
            }
            json!({
                "size": depth,
                "track_total_hits": false,
                "_source": false,
                "query": matched,
                "knn": knn
            })
        }
        Native::Rrf {
            rank_constant,
            rank_window_size,
        } => json!({
            "size": depth,
            "track_total_hits": false,
            "_source": false,
            "retriever": {"rrf": {
                "retrievers": [{"standard": {"query": matched}}, {"knn": knn}],
                "rank_constant": rank_constant,
                "rank_window_size": rank_window_size
            }}
        }),
        Native::Linear {
            knn_weight,
            rank_window_size,
        } => json!({
            "size": depth,
            "track_total_hits": false,
            "_source": false,
            "retriever": {"linear": {
                "retrievers": [
                    {"retriever": {"standard": {"query": matched}},
                     "weight": 1.0 - knn_weight, "normalizer": "minmax"},
                    {"retriever": {"knn": knn}, "weight": knn_weight, "normalizer": "minmax"}
                ],
                "rank_window_size": rank_window_size
            }}
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rebuilt_index_of_another_size_still_matches_a_frozen_plan() {
        let frozen = Info {
            version: "8.19.25".into(),
            index: "loci-hotpotqa-bge".into(),
            documents: 1_000_000,
            active_primary_shards: 1,
            index_bytes: 2_044_153_759,
        };
        let rebuilt = Info {
            index: "hotpotqa".into(),
            index_bytes: 3_620_000_000,
            ..frozen.clone()
        };
        assert!(rebuilt.matches_frozen(&frozen));
        let other_version = Info {
            version: "9.1.0".into(),
            ..frozen.clone()
        };
        assert!(!other_version.matches_frozen(&frozen));
        let fewer = Info {
            documents: 999_999,
            ..frozen.clone()
        };
        assert!(!fewer.matches_frozen(&frozen));
    }

    fn options(native: Native) -> Options {
        Options {
            analyzer: Analyzer::English,
            num_candidates: 256,
            native: Some(native),
        }
    }

    #[test]
    fn a_unit_knn_boost_keeps_the_original_palace_body() {
        let sum = Native::Sum { knn_boost: 1.0 };
        let body = native_body("red fox", &[0.5, 0.5], 100, options(sum), sum);
        assert_eq!(body["query"], json!({"match": {"text.english": "red fox"}}));
        assert_eq!(body["knn"]["num_candidates"], 256);
        assert!(body["knn"].get("boost").is_none());
        let boosted = Native::Sum { knn_boost: 20.0 };
        let body = native_body("red fox", &[0.5, 0.5], 100, options(boosted), boosted);
        assert_eq!(body["knn"]["boost"], 20.0);
    }

    #[test]
    fn retrievers_wrap_the_same_match_and_knn() {
        let rrf = Native::Rrf {
            rank_constant: 60,
            rank_window_size: 200,
        };
        let body = native_body("red fox", &[1.0], 100, options(rrf), rrf);
        let retrievers = &body["retriever"]["rrf"]["retrievers"];
        assert_eq!(
            retrievers[0]["standard"]["query"]["match"]["text.english"],
            "red fox"
        );
        assert_eq!(retrievers[1]["knn"]["k"], 100);
        assert_eq!(body["retriever"]["rrf"]["rank_window_size"], 200);
        let linear = Native::Linear {
            knn_weight: 0.75,
            rank_window_size: 200,
        };
        let body = native_body("red fox", &[1.0], 100, options(linear), linear);
        let retrievers = &body["retriever"]["linear"]["retrievers"];
        assert_eq!(retrievers[0]["weight"], 0.25);
        assert_eq!(retrievers[1]["normalizer"], "minmax");
    }
}
