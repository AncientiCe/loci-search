use anyhow::{Context, Result, ensure};
mod service;
mod write_bench;
use clap::{Args, Parser, Subcommand, ValueEnum};
use loci_search::{
    Embedding, Passage, Query,
    bench::{self, Run},
    elastic, fixture,
    index::{Engine, ingest},
    profile,
    ranking::{RegionalRerank, SearchConfig, Strategy},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(
    version,
    about = "SQLite-backed semantic region search and retrieval benchmarks"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

// Parsed once per process; boxing the larger variants would only add noise.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Command {
    /// Run the native HTTP search service.
    Serve {
        #[arg(long, default_value = "127.0.0.1:7707")]
        bind: std::net::SocketAddr,
        #[arg(long, default_value = "loci-data")]
        data: PathBuf,
        /// JSON file containing scoped bearer credentials.
        #[arg(long)]
        credentials: Option<PathBuf>,
    },
    /// Import Markdown, plain text, or JSONL records into a running server.
    Import {
        #[arg(long)]
        index: String,
        #[arg(long, default_value = "http://127.0.0.1:7707")]
        url: String,
        files: Vec<PathBuf>,
    },
    /// Explicitly install a verified local model pack from upstream or a local folder.
    ModelInstall {
        #[arg(value_enum)]
        model: loci_search::embedding::ModelPack,
        #[arg(long, default_value = "loci-data")]
        data: PathBuf,
        #[arg(long)]
        source: Option<PathBuf>,
    },
    /// Make a consistent, standalone copy of the document catalog.
    Backup {
        #[arg(long, default_value = "loci-data")]
        data: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Restore a catalog backup into a fresh data directory.
    Restore {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        data: PathBuf,
    },
    /// Build and save the batched global HNSW graph next to an index.
    GraphBuild {
        #[arg(long)]
        db: PathBuf,
    },
    /// Build and save passage title-mention links next to an index.
    LinksBuild {
        #[arg(long)]
        db: PathBuf,
        /// Write the build report here instead of stdout.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Tune bounded global lexical rescue on development queries only.
    RescueDev {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        dev: PathBuf,
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Build an Elasticsearch comparison index whose passages carry a hash bucket field.
    ElasticBuckets {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        elastic_url: String,
        #[arg(long)]
        index: String,
    },
    /// Build an Elasticsearch comparison index from this index's passages and vectors and
    /// report the bulk, refresh, and force-merge times.
    ElasticBuild {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        elastic_url: String,
        #[arg(long)]
        index: String,
    },
    /// Compare catalog search with Elasticsearch on the WANDS or ESCI product set: nDCG@10 on
    /// its judged queries, text search latency, and filtered, sorted, faceted listings.
    CatalogBench {
        /// Folder holding WANDS `product.csv`, `query.csv` and `label.csv`, or ESCI's
        /// `shopping_queries_dataset_products.parquet` and `..._examples.parquet`.
        #[arg(long)]
        dataset: PathBuf,
        /// Loci database; the products are loaded into its `wands` or `esci` index when it is
        /// missing.
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        elastic_url: String,
        /// Elasticsearch index, `wands` or `esci` when unset; created and loaded when missing.
        #[arg(long)]
        elastic_index: Option<String>,
        /// Timed passes over the judged queries, after one scored warm-up pass.
        #[arg(long, default_value_t = 5)]
        rounds: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Compare a whole catalog's listings, search as you type and typos with Elasticsearch.
    CatalogCompare {
        /// Folder holding WANDS or ESCI, as for `catalog-bench`.
        #[arg(long)]
        dataset: PathBuf,
        /// Loci database; the products are loaded into its `wands-full` or `esci-full` index
        /// when it is missing, and into the same Elasticsearch index.
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        elastic_url: String,
        /// Listings to generate and compare.
        #[arg(long, default_value_t = 1000)]
        listings: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Compare listings sorted by the rules of several languages with Elasticsearch, which
    /// needs its `analysis-icu` plugin.
    CatalogSorts {
        /// Folder holding WANDS or ESCI, as for `catalog-bench`.
        #[arg(long)]
        dataset: PathBuf,
        /// Loci database; products are loaded into its `wands-sorts` or `esci-sorts` index
        /// when it is missing, and into the same Elasticsearch index.
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        elastic_url: String,
        /// Listings to generate and compare.
        #[arg(long, default_value_t = 1000)]
        listings: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Load Loci and Elasticsearch with many clients, steady writes and a rebuild over HTTP.
    CatalogPressure {
        /// Folder holding WANDS or ESCI, as for `catalog-bench`.
        #[arg(long)]
        dataset: PathBuf,
        /// The `catalog.sqlite` that `loci serve` at `--loci-url` serves, loaded by
        /// `catalog-compare`.
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        loci_url: String,
        #[arg(long)]
        elastic_url: String,
        /// Length of each measurement.
        #[arg(long, default_value_t = 3.0)]
        seconds: f64,
        /// Also rebuild the whole index behind an alias while clients search.
        #[arg(long)]
        rebuild: bool,
        #[arg(long)]
        out: PathBuf,
    },
    /// Compare filtered Loci and Elasticsearch with an exhaustive filtered top 100.
    FilterDev {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        dev: PathBuf,
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long)]
        elastic_url: Option<String>,
        /// Index built by `elastic-buckets`.
        #[arg(long, requires = "elastic_url")]
        elastic_index: Option<String>,
        /// Fractions of the corpus a filter admits.
        #[arg(long, value_delimiter = ',', default_value = "0.001,0.01,0.1,0.5")]
        selectivities: Vec<f64>,
        /// Extra Loci plans: chunk, region, and postings budgets multiplied by each scale.
        #[arg(long, value_delimiter = ',', default_value = "1")]
        budget_scales: Vec<f64>,
        /// Elasticsearch kNN candidate counts to try (default: the frozen setting).
        #[arg(long, value_delimiter = ',')]
        elastic_candidates: Vec<usize>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Measure bulk load, write-to-search visibility, and sustained writes on `loci serve` and Elasticsearch.
    WriteBench(write_bench::Settings),
    /// Hold one prepared engine with a frozen regional or hybrid plan and answer `POST /search` over HTTP.
    BenchServe {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long, default_value = "127.0.0.1:7711")]
        bind: String,
    },
    /// Measure how much of the corpus each configuration scores against an exhaustive top 100.
    PruningDev {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        dev: PathBuf,
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Radius scales to try; 1.0 is the safe bound.
        #[arg(long, value_delimiter = ',', default_value = "1.0,0.5,0.3,0.2,0.1,0.0")]
        shrinks: Vec<f64>,
        /// Skip the global rescue and graph ablations.
        #[arg(long)]
        bound_only: bool,
        /// Skip branch-and-bound and run only the plan ablations.
        #[arg(long, conflicts_with = "bound_only")]
        no_bound: bool,
    },
    /// Audit candidate and final ranks on development queries against frozen Elasticsearch.
    RecallDev {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        dev: PathBuf,
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long, required_unless_present = "reachability")]
        elastic_url: Option<String>,
        #[arg(long, required_unless_present = "reachability")]
        elastic_index: Option<String>,
        #[arg(long)]
        out: PathBuf,
        /// Sweep regional reranker weights and write the selected weights here.
        #[arg(long, conflicts_with = "reachability")]
        tune_rerank: Option<PathBuf>,
        /// Run the frozen Loci plan in process and report whether missing multi-hop
        /// support is one link, HNSW neighbour or region step from the top hits.
        /// Needs `loci links-build`; Elasticsearch is not used.
        #[arg(long)]
        reachability: bool,
    },
    /// Tune the palace walk on development queries only, in process, from a frozen
    /// Loci plan. Needs `loci links-build`; Elasticsearch is not used.
    WalkDev {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        dev: PathBuf,
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Write the frozen report with the selected walk on its Loci plan here.
        #[arg(long)]
        freeze: Option<PathBuf>,
    },
    /// Tune route scoring (a top hit and a passage one link from it scored as one unit) on
    /// development queries only, on top of the Phase 1 walk. With `--es-traces`, also
    /// scores Elasticsearch's first round with the shared reranker, the walk and routes.
    RouteDev {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        dev: PathBuf,
        /// A frozen comparison whose Loci plan has no walk or routes.
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// JSONL from `loci es-traces` for the same queries.
        #[arg(long)]
        es_traces: Option<PathBuf>,
        /// Write the frozen report with the walk and selected routes on its Loci plan here.
        #[arg(long)]
        freeze: Option<PathBuf>,
        /// Only summarise route features from the baseline rankings (to set grid ranges
        /// before any trial runs); write them to `--out` and stop.
        #[arg(long)]
        features_only: bool,
    },
    /// Score a frozen route plan (`route-dev --freeze`) on held-out queries: the plan without
    /// and with its walk and routes, and with `--es-traces` Elasticsearch's first round with
    /// the shared reranker and with the same walk and routes. Nothing is tuned.
    RouteTest {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        queries: PathBuf,
        /// A frozen comparison whose Loci plan has a walk and routes.
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// JSONL from `loci es-traces` for the same queries.
        #[arg(long)]
        es_traces: Option<PathBuf>,
    },
    /// Tune Elasticsearch ranking BM25 and kNN by itself (summed scores, `rrf`, or `linear`
    /// retriever) on development queries only, and freeze the choice into a comparison.
    EsNativeDev {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        dev: PathBuf,
        /// A frozen comparison whose Elasticsearch plan sets the analyzer and depth.
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long)]
        elastic_url: String,
        #[arg(long)]
        elastic_index: String,
        /// Every trial and the selection.
        #[arg(long)]
        out: PathBuf,
        /// Write the frozen report with the selected native ranking on its Elasticsearch plan.
        #[arg(long)]
        freeze: PathBuf,
    },
    /// Capture the frozen Elasticsearch plan's BM25 and kNN lists for queries as JSONL.
    EsTraces {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        queries: PathBuf,
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long)]
        elastic_url: String,
        #[arg(long)]
        elastic_index: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Report how often every required passage is in the top 2, 5, 10, 20 and 100 hits.
    ///
    /// Scores each strategy in bench traces (repeat 0), and with `--db` and
    /// `--frozen-report` also runs the frozen Loci plan in process on the query vectors.
    SupportDepth {
        #[arg(long)]
        queries: PathBuf,
        #[arg(long)]
        traces: Vec<PathBuf>,
        #[arg(long, requires = "frozen_report")]
        db: Option<PathBuf>,
        #[arg(long, requires = "db")]
        frozen_report: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Profile regional query phases with the settings from a prior comparison.
    Profile {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        queries: PathBuf,
        #[arg(long)]
        frozen_report: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Cap the number of passages scored by global lexical rescue.
        #[arg(long)]
        rescue_max_scored: Option<usize>,
        /// Scan regions with int8 vectors and re-score this many candidates exactly.
        #[arg(long)]
        regional_rescore: Option<usize>,
        /// Seed routing with this many best-scoring leaf regions (default 2).
        #[arg(long)]
        routing_entries: Option<usize>,
        /// Add this many nearest passages from the persisted global HNSW graph.
        #[arg(long)]
        graph_candidates: Option<usize>,
    },
    /// Generate deterministic passages, embeddings, and relevance judgments.
    Fixture {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 100_000)]
        chunks: usize,
    },
    /// Encode passage and query text with an installed local model.
    ///
    /// Packed vectors resume from `out/vectors.f32` when that file already holds whole records.
    Embed {
        #[arg(value_enum)]
        model: loci_search::embedding::ModelPack,
        #[arg(long)]
        model_cache: PathBuf,
        #[arg(long)]
        passages: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Query JSONL files. Each is rewritten under the same file name in `out`.
        #[arg(long)]
        queries: Vec<PathBuf>,
        /// Encode only the first N passages. Zero reads the whole file.
        #[arg(long, default_value_t = 0)]
        limit: u64,
    },
    /// Atomically replace the index with a complete JSONL snapshot.
    Ingest {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        passages: PathBuf,
        #[arg(long)]
        embedding: PathBuf,
        /// Packed little-endian f32 vectors in passage JSONL order.
        #[arg(long)]
        vectors: Option<PathBuf>,
        /// Store the canonical snapshot without duplicate on-disk regional postings.
        #[arg(long)]
        compact: bool,
        /// Store corpus document frequencies and score with the Palace ranker.
        #[arg(long)]
        palace: bool,
        #[arg(long, default_value_t = 1024)]
        leaf_size: usize,
    },
    /// Search with a query JSON file containing a precomputed embedding.
    Search {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        query: PathBuf,
        #[arg(long, value_enum, default_value = "regional")]
        strategy: Strategy,
        #[arg(long)]
        explain: bool,
        /// Use an explicit regional reranker weight file.
        #[arg(long)]
        regional_rerank: Option<PathBuf>,
        /// Cap the number of passages scored by global lexical rescue.
        #[arg(long)]
        rescue_max_scored: Option<usize>,
        /// Scan regions with int8 vectors and re-score this many candidates exactly.
        #[arg(long)]
        regional_rescore: Option<usize>,
        /// Seed routing with this many best-scoring leaf regions (default 2).
        #[arg(long)]
        routing_entries: Option<usize>,
        /// Add this many nearest passages from the persisted global HNSW graph.
        #[arg(long)]
        graph_candidates: Option<usize>,
        #[command(flatten)]
        settings: Settings,
    },
    /// Compare global and regional retrieval on judged queries or a generated fixture.
    Bench {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, conflicts_with_all = ["db", "queries"], required_unless_present = "db")]
        fixture: bool,
        #[arg(long, requires = "queries")]
        db: Option<PathBuf>,
        #[arg(long, requires = "db")]
        queries: Option<PathBuf>,
        #[arg(long, default_value_t = 100_000)]
        chunks: usize,
        #[arg(long, default_value_t = 1024)]
        leaf_size: usize,
        #[arg(long, default_value_t = 3)]
        repeats: usize,
        #[arg(long, default_value_t = 12)]
        exact_queries: usize,
        /// Encode each query from its text and add that time to every sample.
        ///
        /// `bge-small-en-v1.5` and `multilingual-e5-small` use an installed model pack.
        /// `minilm-l6-v2-q8` uses the rc.11 sidecar, one text per call.
        #[arg(long, value_parser = parse_bench_embed)]
        embed_model: Option<BenchEmbed>,
        /// Model directory written by `loci model-install` (`<data>/models`).
        /// Required for a FastEmbed pack. The MiniLM sidecar does not use it.
        #[arg(long)]
        model_cache: Option<PathBuf>,
        /// After the one-query passes, time the queries at each of these concurrent widths.
        #[arg(long, value_delimiter = ',')]
        throughput_width: Vec<usize>,
        /// Separate development-query JSONL used to tune the comparison.
        #[arg(long, requires = "elastic_url", conflicts_with = "frozen_report")]
        dev: Option<PathBuf>,
        /// Carry over Loci settings from this report and tune only Elasticsearch on the new dev split.
        #[arg(long, requires = "dev")]
        transfer_report: Option<PathBuf>,
        /// Compare only Loci regional and Elasticsearch, without building the other controls.
        #[arg(long, requires = "transfer_report")]
        head_to_head: bool,
        /// Reuse all settings and verify the original index statistics without tuning.
        #[arg(long, requires = "elastic_url")]
        frozen_report: Option<PathBuf>,
        /// Override only the regional reranker in a frozen comparison.
        #[arg(long, requires = "frozen_report")]
        regional_rerank: Option<PathBuf>,
        /// Change only the regional lexical rescue scoring cap in a frozen comparison.
        #[arg(long, requires = "frozen_report")]
        rescue_max_scored: Option<usize>,
        /// Change only regional int8 scanning and its exact re-score depth in a frozen comparison.
        #[arg(long, requires = "frozen_report")]
        regional_rescore: Option<usize>,
        /// Change only the number of routing entry regions in a frozen comparison.
        #[arg(long, requires = "frozen_report")]
        routing_entries: Option<usize>,
        /// Change only the global HNSW candidate count in a frozen comparison.
        #[arg(long, requires = "frozen_report")]
        graph_candidates: Option<usize>,
        /// Loopback URL for a prepared single-shard Elasticsearch index.
        #[arg(long, requires_all = ["db", "elastic_index"], conflicts_with = "fixture")]
        elastic_url: Option<String>,
        #[arg(long, requires = "elastic_url")]
        elastic_index: Option<String>,
        /// Send regional searches to `loci bench-serve` at this loopback URL.
        #[arg(long, requires = "frozen_report")]
        loci_url: Option<String>,
        #[command(flatten)]
        settings: Settings,
    },
    /// Publish committed PostgreSQL passages as one retrieval generation.
    GenerationPublish {
        #[arg(long)]
        database_url: String,
        /// PostgreSQL schema. One index uses one schema.
        #[arg(long, default_value = "loci")]
        schema: String,
        #[arg(long)]
        root: PathBuf,
    },
    /// Query a published generation without opening PostgreSQL.
    GenerationSearch {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        text: String,
        /// Published generation directory id. Omit to read the newest generation.
        #[arg(long)]
        generation: Option<String>,
        #[arg(long, default_value_t = 5)]
        limit: usize,
    },
}

#[derive(Args)]
struct Settings {
    #[arg(long, default_value_t = 100)]
    limit: usize,
    #[arg(long, default_value_t = 200)]
    depth: usize,
    #[arg(long, default_value_t = 256)]
    graph_width: usize,
    #[arg(long, default_value_t = 12)]
    max_regions: usize,
    #[arg(long, default_value_t = 6_000)]
    max_chunks: usize,
    #[arg(long, default_value_t = 60_000)]
    max_postings: usize,
    #[arg(long, default_value_t = 40)]
    rescue: usize,
    /// Regional routing time budget in milliseconds. Zero uses work limits alone.
    #[arg(long, default_value_t = 0)]
    routing_ms: u64,
}

impl From<Settings> for SearchConfig {
    fn from(settings: Settings) -> Self {
        Self {
            limit: settings.limit,
            depth: settings.depth,
            graph_width: settings.graph_width,
            max_regions: settings.max_regions,
            max_chunks: settings.max_chunks,
            max_postings: settings.max_postings,
            rescue: settings.rescue,
            rescue_max_scored: None,
            rescue_max_terms: None,
            regional_rescore: None,
            routing_entries: None,
            graph_candidates: None,
            routing_ms: settings.routing_ms,
            regional_rerank: None,
            identifier_rerank: None,
            elastic_rerank: None,
            palace_now: None,
            walk: None,
            route: None,
        }
    }
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Serve {
            bind,
            data,
            credentials,
        } => service::serve(bind, &data, credentials.as_deref())?,
        Command::GenerationPublish {
            database_url,
            schema,
            root,
        } => {
            let mut durable =
                loci_search::durable::Durable::open_schema(&database_url, &schema, &root)?;
            print_json(&loci_search::generation::publish_live(&mut durable)?)?;
        }
        Command::GenerationSearch {
            root,
            text,
            generation,
            limit,
        } => print_json(&loci_search::generation::search_text(
            &root,
            generation.as_deref(),
            &text,
            limit,
            || {},
        )?)?,
        Command::Import { index, url, files } => service::import(&url, &index, &files)?,
        Command::ModelInstall {
            model,
            data,
            source,
        } => {
            println!(
                "{}",
                model
                    .install(&data.join("models"), source.as_deref())?
                    .display()
            );
        }
        Command::Backup { data, out } => service::backup(&data, &out)?,
        Command::Restore { input, data } => service::restore(&input, &data)?,
        Command::GraphBuild { db } => {
            let mut engine = Engine::open(&db)?;
            let started = std::time::Instant::now();
            let path = engine.build_dense_graph()?;
            print_json(&serde_json::json!({
                "path": path,
                "nodes": engine.manifest.chunks,
                "build_ms": started.elapsed().as_secs_f64() * 1000.0,
                "bytes": std::fs::metadata(&path)?.len(),
            }))?;
        }
        Command::LinksBuild { db, out } => {
            let mut engine = Engine::open(&db)?;
            let started = std::time::Instant::now();
            let (path, stats) = engine.build_links()?;
            let report = serde_json::json!({
                "path": path,
                "build_ms": started.elapsed().as_secs_f64() * 1000.0,
                "bytes": std::fs::metadata(&path)?.len(),
                "stats": stats,
            });
            match out {
                Some(out) => write_json(&out, &report)?,
                None => print_json(&report)?,
            }
        }
        Command::RescueDev {
            db,
            dev,
            frozen_report,
            out,
        } => {
            let mut engine = Engine::open(&db)?;
            let development = jsonl::<Query>(&dev)?;
            let frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            let tuning = bench::tune_bounded_rescue(&mut engine, &development, &frozen)?;
            write_json(&out, &tuning)?;
        }
        Command::CatalogBench {
            dataset,
            db,
            elastic_url,
            elastic_index,
            rounds,
            out,
        } => {
            ensure!(rounds > 0, "--rounds must be at least 1");
            let report = bench::catalog_bench(&bench::CatalogSettings {
                dataset: &dataset,
                db: &db,
                elastic_url: &elastic_url,
                elastic_index: elastic_index.as_deref(),
                rounds,
            })?;
            write_json(&out, &report)?;
            print_json(&report)?;
        }
        Command::CatalogCompare {
            dataset,
            db,
            elastic_url,
            listings,
            out,
        } => {
            let report = bench::catalog_compare(&bench::CompareSettings {
                dataset: &dataset,
                db: &db,
                elastic_url: &elastic_url,
                listings,
            })?;
            write_json(&out, &report)?;
            print_json(&report)?;
        }
        Command::CatalogSorts {
            dataset,
            db,
            elastic_url,
            listings,
            out,
        } => {
            let report = bench::catalog_sorts(&bench::CompareSettings {
                dataset: &dataset,
                db: &db,
                elastic_url: &elastic_url,
                listings,
            })?;
            write_json(&out, &report)?;
            print_json(&report)?;
        }
        Command::CatalogPressure {
            dataset,
            db,
            loci_url,
            elastic_url,
            seconds,
            rebuild,
            out,
        } => {
            let report = bench::catalog_pressure(&bench::PressureSettings {
                dataset: &dataset,
                db: &db,
                loci_url: &loci_url,
                elastic_url: &elastic_url,
                seconds,
                rebuild,
            })?;
            write_json(&out, &report)?;
            print_json(&report)?;
        }
        Command::ElasticBuild {
            db,
            elastic_url,
            index,
        } => {
            let engine = Engine::open(&db)?;
            let client = loci_search::elastic::Client::new(&elastic_url, &index)?;
            print_json(&client.build(&engine, None)?)?;
        }
        Command::ElasticBuckets {
            db,
            elastic_url,
            index,
        } => {
            let engine = Engine::open(&db)?;
            let client = loci_search::elastic::Client::new(&elastic_url, &index)?;
            let started = std::time::Instant::now();
            bench::build_elastic_buckets(&engine, &client)?;
            print_json(&serde_json::json!({
                "index": index,
                "documents": engine.manifest.chunks,
                "build_seconds": started.elapsed().as_secs_f64(),
            }))?;
        }
        Command::FilterDev {
            db,
            dev,
            frozen_report,
            elastic_url,
            elastic_index,
            selectivities,
            budget_scales,
            elastic_candidates,
            out,
        } => {
            let mut engine = Engine::open(&db)?;
            let development = jsonl::<Query>(&dev)?;
            let frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            let client = match (elastic_url, elastic_index) {
                (Some(url), Some(index)) => Some(loci_search::elastic::Client::new(&url, &index)?),
                (None, None) => None,
                _ => anyhow::bail!("--elastic-url and --elastic-index go together"),
            };
            let report = bench::filter_dev(
                &mut engine,
                &development,
                &frozen,
                client.as_ref(),
                &selectivities,
                &budget_scales,
                &elastic_candidates,
            )?;
            write_json(&out, &report)?;
        }
        Command::WriteBench(settings) => write_bench::run(&settings)?,
        Command::BenchServe {
            db,
            frozen_report,
            bind,
        } => {
            let engine = Engine::open(&db)?;
            let frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            let config = frozen.regional_config(&engine)?.clone();
            let strategy = frozen.loci_strategy()?;
            loci_search::remote::serve(engine, strategy, config, &bind)?;
        }
        Command::PruningDev {
            db,
            dev,
            frozen_report,
            out,
            shrinks,
            bound_only,
            no_bound,
        } => {
            let mut engine = Engine::open(&db)?;
            let development = jsonl::<Query>(&dev)?;
            let frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            let report = bench::pruning_dev(
                &mut engine,
                &development,
                &frozen,
                if no_bound { &[] } else { &shrinks },
                !bound_only,
            )?;
            write_json(&out, &report)?;
        }
        Command::RecallDev {
            db,
            dev,
            frozen_report,
            elastic_url,
            elastic_index,
            out,
            tune_rerank,
            reachability,
        } => {
            let mut engine = Engine::open(&db)?;
            let queries = jsonl::<Query>(&dev)?;
            let frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            if reachability {
                let report = bench::reachability(&mut engine, &queries, &frozen)?;
                write_json(&out, &report)?;
                return Ok(());
            }
            let (Some(elastic_url), Some(elastic_index)) = (elastic_url, elastic_index) else {
                anyhow::bail!("--elastic-url and --elastic-index are required");
            };
            let client = elastic::Client::new(&elastic_url, &elastic_index)?;
            if let Some(weights) = tune_rerank {
                let tuning = bench::tune_regional_rerank(&mut engine, &queries, &frozen, &client)?;
                write_json(&out, &tuning)?;
                write_json(&weights, &tuning.selected)?;
            } else {
                let diagnosis = bench::diagnose_recall(&mut engine, &queries, &frozen, &client)?;
                write_json(&out, &diagnosis)?;
            }
        }
        Command::WalkDev {
            db,
            dev,
            frozen_report,
            out,
            freeze,
        } => {
            let mut engine = Engine::open(&db)?;
            let queries = jsonl::<Query>(&dev)?;
            let frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            let tuning = bench::walk_dev(&mut engine, &queries, &frozen)?;
            write_json(&out, &tuning)?;
            match (freeze, tuning.selected) {
                (Some(path), Some(walk)) => bench::freeze_walk(&frozen_report, &walk, &path)?,
                (Some(_), None) => eprintln!("No walk beat the baseline; nothing frozen"),
                _ => {}
            }
        }
        Command::RouteDev {
            db,
            dev,
            frozen_report,
            out,
            es_traces,
            freeze,
            features_only,
        } => {
            let mut engine = Engine::open(&db)?;
            let queries = jsonl::<Query>(&dev)?;
            let frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            if features_only {
                let features = bench::route_features(&mut engine, &queries, &frozen)?;
                write_json(&out, &features)?;
                return Ok(());
            }
            let traces = es_traces
                .map(|path| jsonl::<bench::EsTrace>(&path))
                .transpose()?;
            let tuning = bench::route_dev(&mut engine, &queries, &frozen, traces.as_deref())?;
            write_json(&out, &tuning)?;
            match (freeze, tuning.selected) {
                (Some(path), Some(route)) => {
                    bench::freeze_route(&frozen_report, &tuning.walk_config, &route, &path)?;
                }
                (Some(_), None) => eprintln!("No route beat the baseline; nothing frozen"),
                _ => {}
            }
        }
        Command::RouteTest {
            db,
            queries,
            frozen_report,
            out,
            es_traces,
        } => {
            let mut engine = Engine::open(&db)?;
            let queries = jsonl::<Query>(&queries)?;
            let frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            let traces = es_traces
                .map(|path| jsonl::<bench::EsTrace>(&path))
                .transpose()?;
            let report = bench::route_test(&mut engine, &queries, &frozen, traces.as_deref())?;
            write_json(&out, &report)?;
        }
        Command::EsNativeDev {
            db,
            dev,
            frozen_report,
            elastic_url,
            elastic_index,
            out,
            freeze,
        } => {
            let mut engine = Engine::open(&db)?;
            let queries = jsonl::<Query>(&dev)?;
            let frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            let client = elastic::Client::new(&elastic_url, &elastic_index)?;
            let tuning = bench::native_dev(&mut engine, &queries, &frozen, &client)?;
            write_json(&out, &tuning)?;
            let raw = json::<serde_json::Value>(&frozen_report)?;
            write_json(&freeze, &bench::freeze_native(&raw, tuning.selected)?)?;
        }
        Command::EsTraces {
            db,
            queries,
            frozen_report,
            elastic_url,
            elastic_index,
            out,
        } => {
            let engine = Engine::open(&db)?;
            let queries = jsonl::<Query>(&queries)?;
            let frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            let client = elastic::Client::new(&elastic_url, &elastic_index)?;
            let traces = bench::capture_es_traces(&engine, &queries, &frozen, &client)?;
            write_jsonl(&out, &traces)?;
        }
        Command::SupportDepth {
            queries,
            traces,
            db,
            frozen_report,
            out,
        } => {
            let queries = jsonl::<Query>(&queries)?;
            let mut report = Vec::new();
            for path in &traces {
                report.extend(bench::support::from_traces(&queries, path)?);
            }
            if let (Some(db), Some(path)) = (db, frozen_report) {
                let mut engine = Engine::open(&db)?;
                let frozen = json::<bench::FrozenComparison>(&path)?;
                report.push(bench::support::live(&mut engine, &queries, &frozen)?);
            }
            write_json(&out, &report)?;
        }
        Command::Profile {
            db,
            queries,
            frozen_report,
            out,
            rescue_max_scored,
            regional_rescore,
            routing_entries,
            graph_candidates,
        } => {
            let mut engine = Engine::open(&db)?;
            let mut frozen = json::<bench::FrozenComparison>(&frozen_report)?;
            if let Some(cap) = rescue_max_scored {
                frozen = frozen.with_bounded_rescue(cap)?;
            }
            if let Some(rescore) = regional_rescore {
                frozen = frozen.with_regional_rescore(rescore)?;
            }
            if let Some(entries) = routing_entries {
                frozen = frozen.with_routing_entries(entries)?;
            }
            if let Some(count) = graph_candidates {
                frozen = frozen.with_graph_candidates(count)?;
            }
            let config = frozen.regional_config(&engine)?;
            let strategy = frozen.loci_strategy()?;
            let queries = jsonl::<Query>(&queries)?;
            let report = profile::run(&mut engine, &queries, strategy, config)?;
            write_json(&out, &report)?;
        }
        Command::Fixture { out, chunks } => {
            let (embedding, passages, queries) = fixture::generate(chunks)?;
            output_dir(&out)?;
            write_json(&out.join("embedding.json"), &embedding)?;
            write_jsonl(&out.join("passages.jsonl"), &passages)?;
            write_jsonl(&out.join("queries.jsonl"), &queries)?;
            write_json(&out.join("query.json"), &queries[0])?;
        }
        Command::Embed {
            model,
            model_cache,
            passages,
            out,
            queries,
            limit,
        } => embed_corpus(model, &model_cache, &passages, &out, &queries, limit)?,
        Command::Ingest {
            db,
            passages,
            embedding,
            vectors,
            compact,
            palace,
            leaf_size,
        } => {
            let mut passages = jsonl::<Passage>(&passages)?;
            let embedding = json::<Embedding>(&embedding)?;
            if let Some(path) = vectors {
                read_packed_vectors(&path, &mut passages, embedding.dimensions)?;
            }
            let profile = palace.then_some(loci_search::index::RetrievalProfile::Palace);
            let manifest = if compact {
                loci_search::index::ingest_compact_with_profile(
                    &db, passages, embedding, leaf_size, profile,
                )?
            } else {
                loci_search::index::ingest_with_profile(
                    &db, passages, embedding, leaf_size, profile,
                )?
            };
            print_json(&manifest)?;
        }
        Command::Search {
            db,
            query,
            strategy,
            explain,
            regional_rerank,
            rescue_max_scored,
            regional_rescore,
            routing_entries,
            graph_candidates,
            settings,
        } => {
            let query = json::<Query>(&query)?;
            let base: SearchConfig = settings.into();
            // Hybrid search starts from the `loci serve` defaults; the flags below override them.
            let mut config = if strategy == Strategy::Hybrid {
                SearchConfig::hybrid(base.limit)
            } else {
                base
            };
            if let Some(path) = regional_rerank {
                ensure!(
                    strategy.uses_rescue(),
                    "--regional-rerank requires regional or hybrid search"
                );
                config.regional_rerank = Some(json(&path)?);
            }
            if rescue_max_scored.is_some() {
                ensure!(
                    strategy.uses_rescue(),
                    "--rescue-max-scored requires regional or hybrid search"
                );
                config.rescue_max_scored = rescue_max_scored;
            }
            if regional_rescore.is_some() {
                ensure!(
                    strategy == Strategy::Regional,
                    "--regional-rescore requires regional search"
                );
                config.regional_rescore = regional_rescore;
            }
            if routing_entries.is_some() {
                ensure!(
                    strategy == Strategy::Regional,
                    "--routing-entries requires regional search"
                );
                config.routing_entries = routing_entries;
            }
            if graph_candidates.is_some() {
                ensure!(
                    strategy.uses_rescue(),
                    "--graph-candidates requires regional or hybrid search"
                );
                config.graph_candidates = graph_candidates;
            }
            let result = Engine::open(&db)?.search(&query, strategy, &config)?;
            if explain {
                print_json(&result)?;
            } else {
                let sources = result
                    .hits
                    .iter()
                    .map(|hit| &hit.source)
                    .collect::<Vec<_>>();
                print_json(&sources)?;
            }
        }
        Command::Bench {
            out,
            fixture,
            db,
            queries,
            chunks,
            leaf_size,
            repeats,
            exact_queries,
            embed_model,
            model_cache,
            throughput_width,
            dev,
            transfer_report,
            head_to_head,
            frozen_report,
            regional_rerank,
            rescue_max_scored,
            regional_rescore,
            routing_entries,
            graph_candidates,
            elastic_url,
            elastic_index,
            loci_url,
            settings,
        } => {
            let config = settings.into();
            ensure!(repeats > 0, "repeats must be positive");
            output_dir(&out)?;
            let (db, queries, ingest_ms) = if fixture {
                let (embedding, passages, queries) = fixture::generate(chunks)?;
                let db = out.join("fixture.sqlite");
                let started = Instant::now();
                ingest(&db, passages, embedding, leaf_size)?;
                (db, queries, Some(started.elapsed().as_secs_f64() * 1000.0))
            } else {
                (
                    db.context("provide --db")?,
                    jsonl::<Query>(&queries.context("provide --queries")?)?,
                    None,
                )
            };
            let started = Instant::now();
            let mut engine = Engine::open(&db)?;
            let run = Run {
                fixture,
                repeats,
                exact_queries,
                index_bytes: index_bytes(&db)?,
                ingest_ms,
                open_ms: started.elapsed().as_secs_f64() * 1000.0,
                throughput_widths: throughput_width,
                throughput_encoder: match &embed_model {
                    Some(BenchEmbed::Pack(model)) => Some(bench::ThroughputEncoder::Pack {
                        model: *model,
                        cache: model_cache.clone().context("provide --model-cache")?,
                    }),
                    Some(BenchEmbed::MiniLm) => Some(bench::ThroughputEncoder::MiniLm),
                    None => None,
                },
                remote: loci_url
                    .as_deref()
                    .map(loci_search::remote::Client::new)
                    .transpose()?,
            };
            eprintln!(
                "Loaded {} chunks and {} evaluation queries",
                engine.manifest.chunks,
                queries.len()
            );
            let mut encoder = match embed_model {
                Some(BenchEmbed::Pack(model)) => {
                    let cache = model_cache.context("provide --model-cache")?;
                    ensure!(
                        engine.manifest.embedding == model.manifest(),
                        "index embedding {} does not match {}",
                        engine.manifest.embedding.model_revision,
                        model.id()
                    );
                    Some(QueryEncoder::Pack(Box::new(model.open(&cache)?)))
                }
                Some(BenchEmbed::MiniLm) => {
                    ensure!(
                        engine.manifest.embedding == loci_search::generation::minilm_embedding(),
                        "index embedding {} is not {}",
                        engine.manifest.embedding.model_revision,
                        loci_search::generation::MODEL_ID
                    );
                    let (model, vocab) = loci_search::palace::pinned_minilm();
                    Some(QueryEncoder::MiniLm(loci_search::palace::MiniLm::open(
                        &model, &vocab, 1,
                    )?))
                }
                None => None,
            };
            let mut embed = encoder.as_mut().map(|encoder| {
                Box::new(move |text: &str| encoder.embed(text))
                    as Box<dyn FnMut(&str) -> Result<Vec<f32>>>
            });
            let embed = embed.as_mut().map(|encode| encode.as_mut());
            let trace_path = out.join("traces.partial");
            let traces = BufWriter::new(File::create(&trace_path)?);
            let report = if let Some(url) = elastic_url {
                let client =
                    elastic::Client::new(&url, &elastic_index.context("provide --elastic-index")?)?;
                if let Some(path) = frozen_report {
                    let mut frozen = json::<bench::FrozenComparison>(&path)?;
                    if let Some(weights) = regional_rerank {
                        frozen = frozen.with_regional_rerank(json::<RegionalRerank>(&weights)?)?;
                    }
                    if let Some(cap) = rescue_max_scored {
                        frozen = frozen.with_bounded_rescue(cap)?;
                    }
                    if let Some(rescore) = regional_rescore {
                        frozen = frozen.with_regional_rescore(rescore)?;
                    }
                    if let Some(entries) = routing_entries {
                        frozen = frozen.with_routing_entries(entries)?;
                    }
                    if let Some(count) = graph_candidates {
                        frozen = frozen.with_graph_candidates(count)?;
                    }
                    bench::evaluate_frozen(
                        &mut engine,
                        &queries,
                        &run,
                        &frozen,
                        &client,
                        embed,
                        traces,
                    )?
                } else {
                    let dev = jsonl::<Query>(&dev.context("provide --dev or --frozen-report")?)?;
                    let development = bench::Development {
                        queries: &dev,
                        elasticsearch: &client,
                    };
                    if let Some(path) = transfer_report {
                        let source = json::<bench::FrozenComparison>(&path)?;
                        bench::evaluate_transfer(
                            &mut engine,
                            &queries,
                            &run,
                            &source,
                            development,
                            head_to_head,
                            embed,
                            traces,
                        )?
                    } else {
                        bench::evaluate_comparison(
                            &mut engine,
                            &queries,
                            &config,
                            &run,
                            development,
                            embed,
                            traces,
                        )?
                    }
                }
            } else {
                bench::evaluate(&mut engine, &queries, &config, &run, embed, traces)?
            };
            fs::rename(trace_path, out.join("traces.jsonl"))?;
            write_json(&out.join("report.json"), &report)?;
            println!(
                "Benchmark report written to {}",
                out.join("report.json").display()
            );
        }
    }
    Ok(())
}

#[derive(Clone)]
enum BenchEmbed {
    Pack(loci_search::embedding::ModelPack),
    MiniLm,
}

fn parse_bench_embed(value: &str) -> Result<BenchEmbed, String> {
    if value == loci_search::generation::MODEL_ID {
        Ok(BenchEmbed::MiniLm)
    } else {
        loci_search::embedding::ModelPack::from_str(value, true)
            .map(BenchEmbed::Pack)
            .map_err(|error| error.to_string())
    }
}

enum QueryEncoder {
    Pack(Box<loci_search::embedding::LocalEncoder>),
    MiniLm(loci_search::palace::MiniLm),
}

impl QueryEncoder {
    fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        match self {
            Self::Pack(encoder) => encoder.embed_query(text),
            Self::MiniLm(encoder) => {
                let mut vectors = encoder.embed(&[text])?;
                vectors.pop().context("missing MiniLM query vector")
            }
        }
    }
}

fn embed_corpus(
    model: loci_search::embedding::ModelPack,
    model_cache: &Path,
    passages: &Path,
    out: &Path,
    queries: &[PathBuf],
    limit: u64,
) -> Result<()> {
    fs::create_dir_all(out)?;
    let embedding = model.manifest();
    write_json(&out.join("embedding.json"), &embedding)?;
    let mut encoder = model.open_threads(model_cache, 8)?;
    let record = embedding
        .dimensions
        .checked_mul(size_of::<f32>())
        .context("vector width overflows")?;
    let vector_path = out.join("vectors.f32");
    let existing = fs::metadata(&vector_path).map_or(0, |meta| meta.len());
    ensure!(
        existing.is_multiple_of(record as u64),
        "packed vector file ends in a partial record"
    );
    let skip = existing / record as u64;
    let mut packed = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&vector_path)?;
    let mut batch = Vec::new();
    let mut seen = 0u64;
    let mut written = skip;
    let started = Instant::now();
    for line in BufReader::new(File::open(passages)?).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        seen += 1;
        if seen <= skip {
            continue;
        }
        if limit > 0 && seen > limit {
            break;
        }
        let passage: Passage = serde_json::from_str(&line)?;
        batch.push(passage.text);
        if batch.len() == 64 {
            written = flush_passages(
                &mut encoder,
                &mut batch,
                &mut packed,
                written,
                embedding.dimensions,
                &started,
            )?;
        }
    }
    written = flush_passages(
        &mut encoder,
        &mut batch,
        &mut packed,
        written,
        embedding.dimensions,
        &started,
    )?;
    packed.flush()?;
    let elapsed = started.elapsed().as_secs_f64().max(0.001);
    println!(
        "encoded {written} passages in {elapsed:.1}s ({:.0}/s)",
        (written - skip) as f64 / elapsed
    );
    for path in queries {
        let name = path.file_name().context("query path has no file name")?;
        rewrite_queries(&mut encoder, &embedding, path, &out.join(name))?;
    }
    Ok(())
}

fn flush_passages(
    encoder: &mut loci_search::embedding::LocalEncoder,
    batch: &mut Vec<String>,
    packed: &mut File,
    mut written: u64,
    dimensions: usize,
    started: &Instant,
) -> Result<u64> {
    if batch.is_empty() {
        return Ok(written);
    }
    let vectors = encoder.embed_passages(batch)?;
    ensure!(
        vectors.len() == batch.len(),
        "passage embedding batch was short"
    );
    for vector in vectors {
        ensure!(
            vector.len() == dimensions,
            "passage embedding width changed"
        );
        for value in vector {
            packed.write_all(&value.to_le_bytes())?;
        }
    }
    written += batch.len() as u64;
    batch.clear();
    if written.is_multiple_of(1024) {
        let elapsed = started.elapsed().as_secs_f64().max(0.001);
        eprintln!(
            "encoded {written} passages ({:.0}/s)",
            written as f64 / elapsed
        );
    }
    Ok(written)
}

#[derive(Deserialize)]
struct SourceQuery {
    id: String,
    text: String,
    #[serde(default = "source_group")]
    group: String,
    #[serde(default)]
    judgments: std::collections::BTreeMap<String, u8>,
    #[serde(default)]
    required: Vec<String>,
}

fn source_group() -> String {
    "general".into()
}

fn rewrite_queries(
    encoder: &mut loci_search::embedding::LocalEncoder,
    embedding: &Embedding,
    input: &Path,
    output: &Path,
) -> Result<()> {
    let mut sources = Vec::new();
    for line in BufReader::new(File::open(input)?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            sources.push(serde_json::from_str::<SourceQuery>(&line)?);
        }
    }
    let mut encoded = Vec::with_capacity(sources.len());
    for batch in sources.chunks(64) {
        encoded.extend(
            encoder.embed_queries(
                &batch
                    .iter()
                    .map(|query| query.text.clone())
                    .collect::<Vec<_>>(),
            )?,
        );
    }
    ensure!(
        encoded.len() == sources.len(),
        "query embedding batch was short"
    );
    let mut file = BufWriter::new(File::create(output)?);
    for (source, vector) in sources.into_iter().zip(encoded) {
        serde_json::to_writer(
            &mut file,
            &Query {
                id: source.id,
                text: source.text,
                embedding: embedding.clone(),
                vector,
                group: source.group,
                judgments: source.judgments,
                required: source.required,
            },
        )?;
        file.write_all(b"\n")?;
    }
    file.flush()?;
    Ok(())
}

fn index_bytes(path: &Path) -> Result<u64> {
    let mut wal = path.as_os_str().to_owned();
    wal.push("-wal");
    let wal_bytes = match fs::metadata(wal) {
        Ok(metadata) => metadata.len(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
        Err(error) => return Err(error.into()),
    };
    Ok(fs::metadata(path)?.len() + wal_bytes)
}

fn read_packed_vectors(path: &Path, passages: &mut [Passage], dimensions: usize) -> Result<()> {
    let record_bytes = dimensions
        .checked_mul(size_of::<f32>())
        .context("vector size overflows")?;
    let bytes = record_bytes
        .checked_mul(passages.len())
        .context("packed vector file size overflows")?;
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    ensure!(
        record_bytes > 0 && file.metadata()?.len() == bytes as u64,
        "packed vector file does not match passage count and embedding dimensions"
    );
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut buffer = vec![0_u8; record_bytes];
    for passage in passages {
        ensure!(
            passage.vector.is_empty(),
            "passage {} also includes a JSON vector",
            passage.id
        );
        reader.read_exact(&mut buffer)?;
        let (components, _) = buffer.as_chunks::<4>();
        passage.vector = components.iter().copied().map(f32::from_le_bytes).collect();
    }
    ensure!(
        reader.fill_buf()?.is_empty(),
        "packed vector file grew during ingest"
    );
    Ok(())
}

fn output_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(path).with_context(|| format!("create new output directory {}", path.display()))
}

fn json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    serde_json::from_reader(BufReader::new(file))
        .with_context(|| format!("parse {}", path.display()))
}

fn jsonl<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut records = Vec::new();
    for (line, contents) in BufReader::new(file).lines().enumerate() {
        let contents = contents?;
        if !contents.trim().is_empty() {
            records.push(
                serde_json::from_str(&contents)
                    .with_context(|| format!("{}:{}", path.display(), line + 1))?,
            );
        }
    }
    Ok(records)
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn write_jsonl(path: &Path, values: &[impl Serialize]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    for value in values {
        serde_json::to_writer(&mut writer, value)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

fn print_json(value: &impl Serialize) -> Result<()> {
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, value)?;
    stdout.write_all(b"\n")?;
    Ok(())
}
