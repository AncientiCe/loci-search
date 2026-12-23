# Loci Search

[![CI](https://github.com/AncientiCe/loci-search/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AncientiCe/loci-search/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/loci-search.svg)](https://crates.io/crates/loci-search)
[![docs.rs](https://img.shields.io/docsrs/loci-search)](https://docs.rs/loci-search)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.95+](https://img.shields.io/badge/rust-1.95%2B-orange.svg)](https://www.rust-lang.org)
![Status: research preview](https://img.shields.io/badge/status-research%20preview-lightgrey.svg)

![Loci Search: self-hosted hybrid search in Rust. Against Elasticsearch 8.19, retrieval quality is tied, p95 latency is 44% lower on HotpotQA 1M and 75% lower on FiQA, and throughput is 6.6 times higher on FiQA at 16 clients.](docs/images/hero.svg)

Loci Search is a self-hosted search engine and Rust library. It keeps documents in SQLite, searches them with a keyword index and a vector graph, and returns each hit with its document, revision, and source span. On two public retrieval benchmarks it finds the same results as Elasticsearch and answers faster. Its memory-palace structure adds two more: links between passages answer multi-hop questions that Elasticsearch misses, and regions let a memory scorer skip most of a conversation history at no loss of recall.

[Benchmark results](benchmarks/benchmark.md) · [Benchmark history](benchmarks/benchmark_history.md) · [Running the service](docs/server.md) · [Changelog](CHANGELOG.md) · [MIT License](LICENSE)

## Same quality as Elasticsearch, faster

Both engines ran on the same Linux machine, answered over HTTP, used identical vectors and the same reranker, and were measured on held-out queries after their settings were frozen on development queries.

![p95 latency at equal quality. HotpotQA 1M raw text: Loci 19.2 ms, Elasticsearch 34.3 ms. HotpotQA 1M precomputed vectors: Loci 6.9 ms, Elasticsearch 20.4 ms. FiQA: Loci 3.9 ms, Elasticsearch 15.7 ms.](docs/images/latency.svg)

![Recall@100 and nDCG@10 for Loci and Elasticsearch on HotpotQA 1M and FiQA. Every difference is within its 95% interval of zero.](docs/images/quality.svg)

![Queries per second at 1, 4, 8, and 16 concurrent clients. HotpotQA 1M raw text: Loci 429, Elasticsearch 276 at 16 clients. FiQA: Loci 2,629, Elasticsearch 396 at 16 clients.](docs/images/throughput.svg)

| Corpus | Recall@100, Loci / Elasticsearch | nDCG@10, Loci / Elasticsearch | p95 latency, Loci / Elasticsearch | Queries per second at 16 clients |
| --- | --- | --- | --- | --- |
| HotpotQA, 1M passages, raw text | 91.09% / 90.63% | 0.824 / 0.823 | 19.2 / 34.3 ms | 429 / 276 |
| FiQA, 57,638 passages, precomputed vectors | 74.00% / 74.21% | 0.424 / 0.425 | 3.9 / 15.7 ms | 2,629 / 396 |

No quality difference is statistically significant. Against Elasticsearch's own hybrid ranking (BM25 plus a tuned kNN boost, without the shared reranker), Loci leads on HotpotQA quality too: 0.824 against 0.806 nDCG@10 and 91.1% against 88.1% Recall@100, both outside their 95% intervals, at 20.3 ms against 35.0 ms p95. FiQA is a tie.

Beyond search, each engine wins somewhere:

| | Loci | Elasticsearch |
| --- | --- | --- |
| 1M-passage index searchable after | 387 s | 169 s (862 s with a force merge) |
| Index size on disk | 2.69 GB | 3.62 GB |
| Restart to first answer, cold cache | 33.8 s | 16.7 s |
| Memory while serving | 3.0 GiB | 5.0 GiB |
| A new write is searchable after, median (10k index, batches of 1 to 1,000) | 15 to 66 ms | 354 to 955 ms |
| Search p50 / p95 while writes stream in (10k index), query embedding included | 16.8 / 23.8 ms | 19.2 / 29.3 ms |

The [benchmark results](benchmarks/benchmark.md) list the setup, paired confidence intervals, and every concurrency level. [Rerun the comparison](benchmarks/rerun.md) on your own machine with the frozen plans that produced them.

## Where the memory palace pays off

In the method of loci you remember by walking: one place leads to the next. Loci Search uses that structure in two ways, and both were measured on held-out questions with settings frozen beforehand. These runs were in process on Windows, not over HTTP.

**Walking from one passage to the next.** A multi-hop question needs two passages, and the first usually names the second. `loci links-build` stores those title mentions as links, and route scoring scores a top hit together with a passage one link away. On HotpotQA, both supporting passages reached the top 10 for 84.1% of questions, against 66.6% for Elasticsearch with the same reranker, at 0.4 ms extra per query.

![Share of held-out HotpotQA questions with both supporting passages in the top 10. First round only: Elasticsearch 66.6%, Loci hybrid 66.9%. With route scoring: Elasticsearch 83.8%, Loci 84.1%.](docs/images/multihop.svg)

The links do the work, not the search engine underneath: Elasticsearch's results given the same links and routes reach 83.8%. Questions that were already answered lose a little ranking quality (nDCG@10 0.951 to 0.942). `loci serve` runs it when a hybrid search sends `"routes": true`, linking documents through their `title` field; the library exposes it as `SearchConfig::hybrid_route`.

**Searching only the nearby rooms.** [Palace](https://github.com/AncientiCe/palace-rs) recalls conversation memory by scoring every stored drawer against the question. With the same scorer, Loci gives it only the drawers in the few regions nearest the question. Scoring every drawer in Loci first reproduced palace-rs's published recall exactly; then the region budget, picked on development questions, matched it on held-out ones.

![Median query time with the same Palace scorer, log scale. LongMemEval M: scoring every drawer 109.5 ms, regions 4.2 ms. BEAM 1M: 85.3 ms and 12.5 ms. LongMemEval M pooled into one 181,034-drawer index: 4.68 s and 19.5 ms.](docs/images/memory.svg)

| Dataset | Gold session in the top 5, every drawer / regions | p50, every drawer / regions |
| --- | --- | --- |
| LongMemEval M, 470 questions, about 4,070 drawers each | 432 / 434 | 109.5 / 4.2 ms |
| BEAM 1M, 625 questions, about 2,880 drawers per conversation | 585 / 584 | 85.3 / 12.5 ms |
| LongMemEval M pooled, 59 questions over 181,034 drawers | 31 / 32 | 4,676 / 19.5 ms |

Loci's hybrid search gives the scorer an equally good candidate list, and on BEAM and the pooled index it was faster than regions. The [benchmark results](benchmarks/benchmark.md#conversation-memory-palace-scoring-on-loci-regions) include the evidence-turn scores and the held-out splits.

## How a search runs

![A query runs a BM25 keyword search on its 8 rarest terms for the top 60 passages and an HNSW graph search for the 150 nearest neighbours. Reciprocal rank fusion keeps 200 candidates, and a reranker weighted 92% cosine similarity and 8% term coverage returns the top hits with their document, revision, and source span.](docs/images/hybrid-flow.svg)

Hybrid search, the default for text search in `loci serve`, builds two global candidate lists and merges them:

1. **Keyword search.** BM25 over in-memory postings, pruned with MaxScore, returns the best 60 passages. A long question is searched on its 8 rarest terms, which keeps its cost close to a short one's.
2. **Vector search.** An HNSW graph saved beside the index returns the 150 nearest passages.
3. **Fusion.** Reciprocal rank fusion keeps 200 candidates and reserves slots for keyword hits.
4. **Reranking.** Each candidate is scored 92% on cosine similarity and 8% on the IDF-weighted share of query terms it contains. A query that looks like an identifier, such as `LMP-201` or `ERR_CONNECTION_RESET`, is scored 65% on term coverage instead, so an exact code still ranks first when its embedding is poor.

The settings were chosen on HotpotQA and FiQA development queries by a rule fixed before measuring: the fastest p95 within 0.2 points of the best Recall@100. The whole path runs in one process with no external services, which is where the latency and throughput lead comes from.

## How we got here

Loci started as an experiment in the method of loci, the memory-palace technique: give every passage several addresses in a map of semantic regions, then search only the regions near a query. The benchmarks were run in the open, and the [history](benchmarks/benchmark_history.md) keeps every result, including the ones that did not favour Loci.

- **Regional search matched Elasticsearch but did not beat it.** On HotpotQA 1M with raw text, Loci tied Elasticsearch on quality, and Elasticsearch had the lower p95, 34.3 ms against 37.5 ms.
- **The quality lead came from the reranker.** Earlier gains over Elasticsearch disappeared once Elasticsearch's candidates used the same cosine-heavy reranker. Any engine can use it.
- **The regions could not rule anything out.** An exact branch-and-bound over the regions skipped no passage at all, because each region spans about 52° around its centre in 384 dimensions. Even scoring regions by their centre alone still scored 29% of the corpus.
- **Filters gave no edge.** At equal quality, filtered Elasticsearch was as fast or faster, and below 1% of the corpus a plain scan of the allowed passages won.
- **Removing the regional scan made Loci faster.** The keyword search and the vector graph found everything the regions found. Without the regional scan, Loci kept its quality, halved its startup time, nearly halved its memory, and pulled ahead of Elasticsearch.

That configuration became hybrid search in 0.4.0. Profiling it then showed that long questions spent most of their time in the keyword search. Searching only a question's 8 rarest terms widened the HotpotQA p95 lead over Elasticsearch from 25% to 44%, with no loss of recall. Regional search is still available with `"mode": "regional"` and `--strategy regional`.

The memory-palace idea came back in two narrower places. Regions were no help as the main scan over a million passages, but as a candidate filter for a heavier scorer they cut Palace's per-question cost 6.8 to 26 times without losing recall. And the walk the technique is named for, from one remembered place to the next, became links between passages: following them from the top hits was the first change in this project to beat Elasticsearch on quality by a clear margin, by 17.5 points on multi-hop questions.

## Highlights

- **One SQLite catalog.** Documents, revisions, embeddings, and the retrieval index live in SQLite. Writes commit as one generation, and readers keep the generation they opened.
- **Hybrid search by default.** BM25 and an HNSW graph, fused and reranked, with no external search or vector service.
- **Explainable hits.** Every result carries its document, revision, and source span, its keyword, vector, and graph ranks, and its score.
- **Local or caller-supplied embeddings.** `loci serve` embeds with a pinned local model pack (`bge-small-en-v1.5` or `multilingual-e5-small`). The CLI and library accept vectors from any model.
- **Filters, facets, and permissions.** Exact search supports filters, sorting, facets, aggregations, and per-reader visibility. Semantic search sees only the documents its reader may read.
- **Built-in evaluation.** `loci bench` reports Recall@k, nDCG, latency percentiles, and throughput, and compares against Elasticsearch on the same data.

## Quick start

Install Rust 1.95 or newer and a C compiler to build bundled SQLite. On Windows with the MSVC Rust toolchain, install the Visual Studio C++ Build Tools.

### Search a synthetic corpus from the CLI

From the repository root, generate a small corpus, ingest it, and run an explained query. This needs no downloads beyond the Rust dependencies and no embedding service.

```sh
cargo run --locked --release -- fixture --chunks 128 --out runs/example-data
cargo run --locked --release -- ingest --db runs/example.sqlite --passages runs/example-data/passages.jsonl --embedding runs/example-data/embedding.json
cargo run --locked --release -- search --db runs/example.sqlite --query runs/example-data/query.json --limit 5 --explain
```

Each explained hit shows where the passage came from and why it ranked:

```json
{
  "id": "chunk-000000000",
  "document": "fixture/000000000.txt",
  "revision": "1",
  "start": 0,
  "end": 82,
  "text": "NOVA000X means an expired lease after a gateway rotation. Rotate the lease holder.",
  "score": 0.7564,
  "lexical_rank": 1,
  "vector_rank": 17,
  "global_lexical_rank": 1,
  "routes": [{ "entry_landmark": "chunk-000000087", "path": [{ "region": 0, "via": "entry" }] }]
}
```

The CLI searches with regional search by default. Add `--strategy hybrid` to run the same search as `loci serve`; it builds the HNSW graph next to the index on first use.

### Run the search service

```sh
loci model-install bge-small-en-v1.5 --data loci-data
loci serve --data loci-data
```

In another terminal, create an index, add documents, and search them:

```sh
curl -X PUT localhost:7707/v1/indexes/manuals -H 'Content-Type: application/json' -d '{}'
curl -X POST localhost:7707/v1/indexes/manuals/bulk -H 'Content-Type: application/json' \
  -d '{"operations":[{"op":"upsert","document":{"id":"vault","revision":"1","text":"The encrypted vault rotates its master key every ninety days.","fields":{}}}]}'
curl -X POST localhost:7707/v1/indexes/manuals/search -H 'Content-Type: application/json' -d '{"text":"how often is the vault key rotated","limit":3}'
```

[Running the service](docs/server.md) covers search modes, credentials, imports, backups, and model upgrades. The API is described in [openapi.json](docs/openapi.json), and Python and TypeScript clients are in [clients](clients/).

## Install

- **Prebuilt binaries:** Windows and Linux x86-64 archives with SHA-256 checksums are attached to each [GitHub release](https://github.com/AncientiCe/loci-search/releases).
- **From crates.io:** `cargo install loci-search --locked`
- **From this checkout:** `cargo install --path . --locked --bin loci`

The installed binary is named `loci`.

## Commands

| Command | Purpose |
| --- | --- |
| `serve` | Run the HTTP search service over a data directory |
| `model-install` | Install a verified local embedding model pack |
| `import` | Send Markdown, text, or JSONL records to a running server |
| `backup`, `restore` | Copy the document catalog and restore it into a fresh directory |
| `fixture` | Generate deterministic passages, embeddings, and relevance judgments |
| `ingest` | Replace a retrieval index atomically with a JSONL snapshot |
| `embed` | Encode passages and queries with an installed local model |
| `search` | Search an index with a query file, regional or hybrid |
| `graph-build` | Build and save the HNSW graph next to an index |
| `links-build` | Build and save the passage title-mention links that route scoring follows |
| `bench` | Compare strategies, and optionally Elasticsearch, on judged queries |
| `bench-serve` | Serve a frozen benchmark plan over HTTP for server-to-server comparisons |
| `write-bench` | Measure bulk load, write-to-search visibility, and sustained writes on `loci serve` and Elasticsearch |
| `pruning-dev`, `filter-dev`, `rescue-dev`, `recall-dev`, `walk-dev`, `route-dev`, `profile` | Experiment and tuning tools that run on development queries only |
| `route-test`, `es-traces`, `support-depth` | Score a frozen route plan once on held-out queries, capture Elasticsearch's first-round lists, and report all-support depth for multi-hop queries |

## Use your own corpus

Use the files generated in the quick start as format examples. Each passage line has a stable `id`, `document`, `revision`, `start`, `end`, `text`, and numeric `vector`. The caller supplies the source offsets and may include an optional `metadata` object. An embedding manifest has `model_revision`, `dimensions`, and `normalization` set to `"l2"`. A query has `id`, `text`, `embedding` (the complete manifest), and `vector`. Evaluation also accepts `group`, a `judgments` object mapping chunk IDs to integer relevance grades, and `required` chunk IDs for all-evidence recall. Grade zero denotes nonrelevant.

Ingest replaces the complete index snapshot atomically. Use unique chunk IDs and the same embedding model revision for passages and queries. The engine normalizes finite nonzero vectors at both boundaries.

To benchmark judged queries, pass a JSONL file of queries to `bench`. This example uses the files from the quick start.

```sh
cargo run --locked --release -- bench --db runs/example.sqlite --queries runs/example-data/queries.jsonl --out runs/example-bench
```

## Status and limitations

Loci is a single-node research preview, and its formats and APIs may change before 1.0.

- The comparison with Elasticsearch above covers two corpora on one machine. It measures retrieval, indexing, restart, and writes. Product catalogs, with filters, facets, groups and typos, are [compared separately](benchmarks/catalog.md): Loci returns the same listings and is faster at text search, and slower at many listings, loading and rebuilds. Elasticsearch acknowledges writes far sooner: 41 ms for 100 documents, embedded beforehand by the client, against 1.8 s for Loci, which embeds them on the server. At 100,000 documents, Loci's search during writes slows to 49 / 109 ms p50 / p95 while changes wait for a background rebuild. A background rebuild can delay a large batch's visibility by seconds.
- Route scoring was measured on HotpotQA only, where passages are titled Wikipedia paragraphs that mention each other. In `loci serve` it is opt-in per request and links documents only through their `title` field. The route and conversation-memory timings were taken in process on Windows.
- Hybrid search recognises identifiers by their shape: at most four words, one of them a code with letters and digits, an underscore name, or a number of three or more digits. A code that does not fit that shape, such as a plain product name inside a long question, is ranked mostly by its embedding. Exact search (`"mode": "exact"`) matches keywords literally.
- There is no replication or sharding. One process serves one data directory.
- The CLI `ingest` command replaces a whole retrieval snapshot. The HTTP service applies incremental writes.

## Contributing

Issues and pull requests are welcome. See the [contributing guide](CONTRIBUTING.md) for the checks to run, and the [security policy](SECURITY.md) for reporting vulnerabilities privately. Maintainers can follow the [release instructions](docs/releasing.md).

## License

[MIT](LICENSE)
