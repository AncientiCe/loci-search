# Changelog

## Unreleased

## [0.5.1]

Searches stay fast while many written documents wait for a background rebuild. On a large index under sustained writes, `loci serve` scored thousands of changed passages on every search; with 9,600 of them, a search now takes 1.5 to 2.7 ms instead of 19.7 ms, with the same results. `loci write-bench` now counts Elasticsearch's query embedding the same way as Loci's, and measured that way Loci answered searches faster during writes on a 10,000-document index: 16.8 / 23.8 ms p50 / p95 against 19.2 / 29.3 ms.

- Searching documents written since the last index build costs far less when thousands of them are waiting for a rebuild. Each overlay passage's terms are numbered when it is added, so a search checks a few numbers per passage instead of looking each query term up in every passage, and only the best `limit` overlay passages become hits. With 9,600 overlay passages, the size `loci serve` reached on a 100,000-document index during sustained writes, a search took 1.5 to 2.7 ms instead of 19.7 ms in a release-mode timing test, with the same hits and scores; the first search after a write took about 10 ms. Run it with `cargo test --release --test overlay -- --ignored --nocapture`.
- `loci write-bench` times Elasticsearch's query embedding under the same load as Loci's. In the sustained phase each Elasticsearch searcher embeds its query with its own client encoder (`--client-query-threads`, default 2) right before the request, and that time counts in its search latency (`search_client_embed`). Measured this way on a 10,000-document index during writes, Loci's search took 16.8 / 23.8 ms p50 / p95 against Elasticsearch's 19.2 / 29.3 ms.

## [0.5.0]

`loci serve` keeps search current while documents are written. A write is searchable as soon as it is acknowledged, without rebuilding the index: on a 10,000-document index, within 15 to 66 ms, against 354 to 955 ms for Elasticsearch on its default refresh. Concurrent searches no longer queue, and while writes stream in the median search takes 16.4 ms, down from 40.5 ms. Hybrid searches can follow title links between documents for multi-hop questions, and `loci write-bench` measures writes against Elasticsearch over HTTP. `SearchConfig` has a new public field, `palace_now`, so code that builds it field by field needs to set it.

- `loci serve` keeps semantic search current without rebuilding the index on every write. The catalog records which documents each generation changed; the next search hides their indexed copies and scores their current passages with the same reranker, IDF term coverage, and cosine similarity as the index (`Engine::search_overlay`). When changes pass 1,000 passages or 5% of the build, a rebuild runs on another thread and swaps in when ready. Before, the first search after any write rebuilt the whole index for that reader: 94 s on a 100,000-document index, during which searches waited. Now, on a 10,000-document index, a write is searchable 15 to 66 ms after it is acknowledged (Elasticsearch: 354 to 955 ms), and searches during sustained writes take 52 ms at p95. Searches build the overlay from stored vectors and never wait for the encoder a write is using. Model upgrades and other changes the catalog cannot list still rebuild in full.
- `loci serve` runs concurrent semantic searches side by side. Every search of an index build shares one prepared engine, and each model keeps a pool of query encoders, opened as needed up to a quarter of the CPUs and at most 4, with 2 ONNX threads each. Searches had queued for a single query encoder: on a 10,000-document index with writes streaming in, 26.6 ms of the 40.5 ms median search was that wait. Now the median is 16.4 ms and p95 23.2 ms, and four searchers completed 13,979 searches in 60 s instead of 5,776. Hybrid and regional responses report `took`, the server's milliseconds per phase, and `loci write-bench --engines` measures one engine or both and reports each engine's own search time per phase.
- `loci es-native-dev` tunes Elasticsearch's own hybrid ranking (BM25 plus a kNN boost; `rrf` and `linear` are also supported where the license allows) on development queries and freezes it for `loci bench`. On held-out HotpotQA 1M, Loci led it by 0.018 nDCG@10 and 3.0 points Recall@100. `loci elastic-build` times each phase of an Elasticsearch build.

- `loci serve` runs route scoring when a hybrid search sends `"routes": true`. A document whose text mentions another document's `title` field links to it; the first routed search on a generation builds those links for the documents the request may read, and each of the top 3 hits is then scored together with its linked passages (`SearchConfig::hybrid_route`). On held-out HotpotQA multi-hop questions this put both supporting passages in the top 10 for 84.1% of questions, against 66.9% for plain hybrid. Searches without `routes` are unchanged. `Engine::build_links_with(false)` builds links from `title` metadata only.

- `loci write-bench` measures writes on a running `loci serve` and on Elasticsearch over HTTP, with the same documents and the same bge-small-en-v1.5 encoder. For each base size it loads a fresh index on both engines in batches of 500 and reports wall time, client-side embedding time for Elasticsearch, and time until the base is searchable, including Loci's first search on the new generation. It then reports p50/p95/max time until new documents carrying a unique marker word are found by search, for each `--batches` size, with Elasticsearch on its default 1 s refresh, and write throughput and search latency while one writer and four searchers run for `--sustain-seconds`. The report also records engine versions, settings, and Elasticsearch's `store.size`.
- `SearchConfig.palace_now` sets the instant that Palace scoring resolves time words and recency against; unset keeps the clock.
- `examples/palace_scale.rs` rebuilds palace-rs exchange drawers from LongMemEval, then compares exhaustive Palace scoring with global, hybrid, and regional candidates under the same scorer, with a miss ledger per gold session. On LongMemEval-M (470 questions, about 4,070 drawers each) exhaustive scoring reproduced palace-rs exactly (345/432/446 any@1/5/10, 343 all@5, 381 all@10). A `.jsonl` file runs canonical BEAM: each conversation is indexed once and answers are also scored on the evidence turns BEAM cites. On BEAM 1M (625 scored questions, 100,833 drawers) exhaustive scoring reproduced palace-rs on every reported count, and regional candidates at the budget the development half picked matched it on held-out questions (any@5 299 against 300, all@5 221 against 221) at 12.6 ms p50 against 85.4 ms.
- The MiniLM encoder sidecar (`encoder/minilm-rc11`) gives any word over 100 characters a single `[UNK]` token, as the reference BERT tokenizer and palace-rs do. It used to try every substring of such a word, and a 26,427-character hash in BEAM 1M never finished embedding.

## [0.4.2]

Hybrid search answers long questions as fast as short ones. Its keyword search now reads only the 8 rarest terms of a question, which was where long questions spent most of their time. Against Elasticsearch 8.19 on Linux, with both engines over HTTP and the same reranker, quality stayed a statistical tie and the p95 lead grew to 44% on HotpotQA 1M with raw text, 66% with precomputed vectors, and 75% on FiQA. See the [benchmark results](https://github.com/AncientiCe/loci-search/blob/main/benchmarks/benchmark.md).

- Hybrid search runs its keyword rescue on the 8 query terms found in the fewest passages (`SearchConfig.rescue_max_terms`); reranker coverage still uses every term. Long questions had set the latency tail. On Linux, with both engines over HTTP and the same reranker, HotpotQA 1M raw-text p95 fell to 19.18 ms against Elasticsearch's 34.33 ms (−44%), precomputed-vector p95 to 6.89 ms against 20.36 ms, and FiQA p95 to 3.91 ms against 15.67 ms, with Recall@100 91.09% against 90.63% on HotpotQA and 74.00% against 74.21% on FiQA.
- `loci profile` profiles hybrid search, times IDF lookups separately, and reports each phase by query length.

## [0.4.1]

Hybrid search ranks exact identifiers first again. Queries such as `LMP-201` or `ERR_CONNECTION_RESET` now rerank on their keyword match, while questions keep the reranker that tied Elasticsearch. With this release's `loci serve` settings on both engines, FiQA held out the same result: tied quality, 4.73 ms p95 against Elasticsearch's 17.02 ms, and 5.8 times the queries per second at 16 clients. HotpotQA results are unchanged. See the [benchmark results](https://github.com/AncientiCe/loci-search/blob/main/benchmarks/benchmark.md).

- Hybrid search reranks queries that look like identifiers (at most four words, one a letter-digit code such as `LMP-201`, an underscore name such as `ERR_CONNECTION_RESET`, or a number of three or more digits) with 65% term coverage, 25% cosine, and 10% rank fusion instead of 92% cosine, through the new `SearchConfig.identifier_rerank`. An exact code whose embedding points elsewhere now ranks first again. No HotpotQA query matches the rule; on FiQA, with the rule on both engines, Loci reached 74.00% Recall@100 and 0.424 nDCG@10 against Elasticsearch's 74.21% and 0.425, at 4.73 ms p95 against 17.02 ms, and 2,727 queries per second at 16 clients against 473.
- `loci search --strategy hybrid` starts from the `loci serve` hybrid settings, and `--graph-candidates`, `--rescue-max-scored`, and `--regional-rerank` apply to hybrid as well as regional search.
- The README tells the benchmark story with charts. `benchmarks/benchmark.md` holds the current results and `benchmarks/benchmark_history.md` every earlier run.

## [0.4.0]

`loci serve` now answers text search on a model index with hybrid search, the configuration that beat Elasticsearch in the 0.3.0 benchmarks. It runs a bounded global keyword search, the HNSW graph, and a reranker weighted 8% term coverage and 92% cosine, without the regional scan. On two corpora, with both engines over HTTP on Linux, the same vectors and reranker, Elasticsearch's heap locked, and no swap, quality was a statistical tie and Loci was faster. On one million HotpotQA passages with raw query text, Loci reached 90.78% Recall@100 against 90.63%, at 25.35 ms p95 against 33.78 ms, and served 1.45 times the queries per second at 16 clients. On FiQA with precomputed Cohere vectors, it reached 74.00% against 74.21%, at 4.20 ms p95 against 15.06 ms, and served 5.4 times the queries per second. See the [benchmark history](https://github.com/AncientiCe/loci-search/blob/main/benchmarks/benchmark_history.md#hybrid-search-over-http-without-swap).

- `Strategy::Hybrid` searches with the bounded global rescue, the persisted HNSW graph, and the reranker, without the regional scan. It loads a lean index without per-region posting lists, int8 vectors, or scan scratch; a later regional search upgrades it. On one million HotpotQA passages a hybrid `bench-serve` was ready in 12.1 s at 2.49 GB, against 24.8 s and 4.51 GB for regional search with budgets of 1, at identical quality. Over HTTP on Linux, with no paging, its raw-text p95 was 25.35 ms against Elasticsearch's 33.78 ms (−25%), and 13.00 ms against 20.31 ms with precomputed vectors. On FiQA's 648 test queries, with Cohere vectors, it reached 74.00% Recall@100 and 0.425 nDCG@10 against Elasticsearch's 74.21% and 0.426, at 4.20 ms p95 against 15.06 ms, and served 2,577 queries per second at 16 clients against 473.
- `loci serve` runs hybrid search by default for text search on a model index, with the settings chosen on HotpotQA and FiQA (`SearchConfig::hybrid`). `"mode": "regional"` keeps regional search and its `budget`; a request that sends a `budget` without a mode stays regional, and hybrid search rejects a budget. Responses report `"strategy": "hybrid"`.
- `loci pruning-dev` sweeps the graph, width, and rescue grid as hybrid search and prepares the graph when the frozen plan has none.

## [0.3.0]

With its regional scan switched off, Loci beats Elasticsearch on speed at equal quality. Loci searches its HNSW graph (150 candidates, width 128), runs a bounded global keyword search (60 hits), and reranks with 8% term coverage and 92% cosine. On Linux, with the same one million HotpotQA passages and `bge-small-en-v1.5` vectors, 320 held-out queries, Loci's reranker on both engines, and both engines answering over loopback HTTP, Loci reached 90.78% Recall@100 and 0.822 nDCG@10. Elasticsearch 8.19 reached 90.63% and 0.823; the differences are not significant. Loci's p95 was 13.4 ms against 19.5 ms with precomputed vectors, and about 20% lower with query encoding included (25.7 against 32.4 ms, and 26.2 against 32.4 ms in a second run). At 16 concurrent clients Loci served 377 raw-text queries per second against 260, and 1,358 against 560 with precomputed vectors. This is one corpus, and swap in the benchmark VM touched both raw-text runs. In this release the faster configuration is a benchmark setting; `loci serve` still uses the regional search. See the [benchmark history](https://github.com/AncientiCe/loci-search/blob/main/benchmarks/benchmark_history.md#regions-off-graph-rescue-and-reranker-only).

- `loci bench-serve` holds one engine prepared with a frozen regional plan and answers `POST /search` over HTTP. `loci bench --loci-url` sends regional searches there, so Loci and Elasticsearch both pay an HTTP round trip. Reports record `regional_transport`.
- The reranker reads term coverage from the in-memory postings for every strategy once they are loaded, instead of re-reading passage text. Scores are unchanged; Elasticsearch candidates are no longer charged for the extra reads.
- `loci pruning-dev` scores the whole corpus with the final ranking function and measures how much of the top 100 each plan finds and how many passages it scores. Its branch-and-bound over regions skipped no passage: each region spans about 52° around its centroid, so the topology cannot rule a region out. Plans without the regional scan matched its quality in about half the time.
- Regional search, global rescue, and Elasticsearch comparisons accept a passage filter. `loci filter-dev` compares them with an exhaustive filtered top 100, and `loci elastic-buckets` builds a matching Elasticsearch index. Filtering gave Loci no advantage: below 1% of the corpus a brute-force scan won, and at matched quality Elasticsearch was as fast or faster.
- `--no-bound` runs the `pruning-dev` plan sweep without branch-and-bound.

## [0.2.0]

Loci now searches from query text with a local model and serves a local HTTP catalog. The release also records an honest comparison with Elasticsearch. With the same `bge-small-en-v1.5` vectors on Linux, one million HotpotQA passages, and query embedding counted on both sides, Loci reached 91.09% Recall@100 and 0.822 nDCG@10 at 37.5 ms p95. Elasticsearch 8.19 reached 90.31% and 0.790 at 34.3 ms. At 16 concurrent clients, Loci served 282 queries per second and Elasticsearch served 227. When Elasticsearch candidates used the same reranker, recall and nDCG@10 were tied on HotpotQA and FiQA. Loci matches Elasticsearch on this workload but does not beat it. See the [benchmark history](https://github.com/AncientiCe/loci-search/blob/main/benchmarks/benchmark_history.md#raw-text-verdict-against-elasticsearch).

- `loci bench --throughput-width 1,4,8,16` times concurrent queries on one shared index and reports queries per second with p50, p95, and p99.
- A comparison can rerank Elasticsearch candidates with the same weights as regional search through `elastic_rerank`.
- One opened index serves concurrent searches from a pool of read-only connections pinned to its generation.
- Local models run directly on ONNX Runtime and tokenize with `kitoken` instead of `fastembed`. `bge-small-en-v1.5` vectors match the previous encoder to within 4e-8, and the embedding manifest is unchanged, so existing indexes stay valid.
- Linux release binaries are built on Ubuntu 24.04 and need glibc 2.39 or newer.
- Timestamps parse with `jiff` instead of the unmaintained `chrono`. `cookie` and `url` are updated for RUSTSEC-2026-0594 and RUSTSEC-2026-0592.
- Answer `429` when every worker is busy, without starting that request. A request that already holds a worker still commits or rolls back as one generation.
- Updating one document replaces its text and vector together and leaves every other document's vector in place. Deleting it removes that vector.
- The fixture scorecard records each workload's query latency, catalog disk, process working set, and the time to restart and find the saved document again.
- A fresh data directory can import one Markdown note and highlight a sentence from it. The Rust test fails if that takes ten minutes or longer.
- Each in-flight regional search keeps its own scratch buffers, and a saved graph is rebuilt when the vectors change.
- Runnable Rust examples cover knowledge, catalog, records, and logs.
- Operator notes record the catalog file, the worker cap, and the published million-passage graph size.
- `loci bench --embed-model` encodes each query from its text and adds that time to the sample. The model must match the index.
- `loci embed` writes packed vectors for an installed local model and can resume a partial file.
- An interrupted model upgrade leaves the published generation and its vectors in place.
- A full day of one event per minute can be appended while searches stay exact, including a late event in an earlier hour.
- A document can set `embed` to false on a model index. It stays in lexical search and is left out of embedding and model rebuilds.
- A long lexical question borrows up to four distinctive terms from its best hit so a second document can enter the top results. Short identifier queries stay exact.
- Record one sequential pass of the four workload fixtures, and rehearse import, query comparison, backup, and restore on a disposable index.
- Say when an exact scan stops at its match cap, and keep private documents out of snippets, suggestions, and totals.
- Skip dense vectors and extra analyzers during import, and report them. NFCorpus's 3633 documents and five lexical totals matched Elasticsearch.
- Record catalog autocomplete latency and how soon a write can be searched.
- Append 2000 log events while searches run. This pass kept an exact count at 3763 events per second.
- Serve a local HTTP catalog with exact filters, permissions, cursors, and event retention.
- Embed new writes with a pinned local model and switch that model together with every stored vector.
- Reclaim expired cursors, expire automatic event streams, and compact the lexical index on a one-minute maintenance pass.

## [0.1.0]

First public preview of Loci Search, a local Rust CLI and library for explainable hybrid retrieval over precomputed embeddings.

- Build SQLite indexes from JSONL snapshots and search with BM25, global hybrid retrieval, or semantic region routing.
- Trace each hit back to its document, revision, and span. Inspect routing, lexical rescue, and optional HNSW candidate ranks.
- Evaluate retrieval quality and warm sequential latency with a deterministic fixture or with judged corpora. See the [benchmark history](https://github.com/AncientiCe/loci-search/blob/main/benchmarks/benchmark_history.md) for measured results and configurations.

This preview replaces the index on ingest and uses caller-provided embeddings for passages and queries.
