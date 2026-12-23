# Benchmark results

Loci Search returns the same retrieval quality as Elasticsearch 8.19 and answers faster. On two public corpora, with both engines answering over HTTP on the same Linux machine, Recall@100 and nDCG@10 were statistically tied, Loci's p95 latency was 44% to 75% lower, and Loci served 1.6 to 6.6 times as many queries per second at 16 concurrent clients.

Two further results use the memory-palace structure directly. On multi-hop HotpotQA questions, following stored links from the top hits put both supporting passages in the top 10 for 84.1% of held-out questions, against 66.6% for Elasticsearch ([multi-hop questions](#multi-hop-questions-route-scoring)). On conversation memory, Palace scoring over Loci's regions matched scoring every drawer on LongMemEval M and BEAM 1M, 6.8 to 240 times faster ([conversation memory](#conversation-memory-palace-scoring-on-loci-regions)). Both were measured in process on Windows, not over HTTP.

Against Elasticsearch's own hybrid ranking, without the shared reranker, Loci is ahead on quality as well: +0.018 nDCG@10 and +3.0 points Recall@100 on HotpotQA, both outside their 95% intervals ([Elasticsearch's own ranking](#against-elasticsearchs-own-ranking)). Elasticsearch is faster to make a bulk load searchable, restarts faster, and acknowledges writes sooner; Loci makes each new write searchable 5 to 60 times sooner, answers searches faster while writes stream in on a 10,000-document index when both engines embed the query under the same load, and uses less memory and disk ([indexing, restart, and writes](#indexing-restart-and-writes)).

This page lists only the current results. The Elasticsearch comparison uses the hybrid search settings that `loci serve` uses. Earlier configurations, including the runs where Loci lost or tied, are in the [benchmark history](benchmark_history.md).

![p95 latency at equal quality. HotpotQA 1M raw text: Loci 19.2 ms, Elasticsearch 34.3 ms. HotpotQA 1M precomputed vectors: Loci 6.9 ms, Elasticsearch 20.4 ms. FiQA: Loci 3.9 ms, Elasticsearch 15.7 ms.](../docs/images/latency.svg)

![Recall@100 and nDCG@10 for Loci and Elasticsearch on HotpotQA 1M and FiQA. Every difference is within its 95% interval of zero.](../docs/images/quality.svg)

![Queries per second at 1, 4, 8, and 16 concurrent clients. HotpotQA 1M raw text: Loci 429, Elasticsearch 276 at 16 clients. FiQA: Loci 2,629, Elasticsearch 396 at 16 clients.](../docs/images/throughput.svg)

## How the comparison was run

| Condition | Setting |
| --- | --- |
| Machine | One Docker Desktop Linux VM, 16 CPUs, 19.5 GiB. Both engines and the benchmark client ran in the same VM and network namespace. |
| Transport | Both engines answered over loopback HTTP. Loci ran `loci bench-serve`; the client sent each engine the same query text and vector and read the returned passages from its own copy of the index. |
| Loci | Hybrid search with the `loci serve` settings (`SearchConfig::hybrid`): a keyword search for 60 passages over the 8 rarest query terms, 150 HNSW graph neighbours at width 128, and the reranker. No regional scan. |
| Elasticsearch | 8.19.25, one shard, English analyzer over all query terms, kNN with 256 candidates, a 4 GiB heap locked in memory with `bootstrap.memory_lock`. |
| Embeddings | Identical vectors in both engines: `bge-small-en-v1.5` for HotpotQA, Cohere English v3 for FiQA. |
| Reranking | The same reranker on both engines' candidates: 92% cosine similarity and 8% IDF-weighted term coverage over all query terms, or 65% coverage, 25% cosine, and 10% rank fusion for identifier-like queries such as `LMP-201`. Quality differences therefore come from candidate generation. |
| Queries | Held-out queries only, three passes each. Settings were chosen on separate development queries and frozen before the held-out run. |
| Paging | Swap counters were read before and after each run. No memory was swapped back in during any run. |

### How the Loci settings were chosen

On the development queries of each corpus, Loci swept 150, 200, and 300 graph candidates, graph widths of 128 and 256, and 40 or 60 keyword hits. A rule fixed before the run picked the fastest p95 within 0.2 points of the best development Recall@100. Both corpora chose 150 graph candidates at width 128.

Profiling then showed that the keyword search on long questions set the latency tail: questions with 17 or more distinct terms spent 6.3 ms on average there. Running the keyword search on only the rarest query terms, by the same rule, chose 8 terms. On HotpotQA development queries that cut p95 from 13.8 ms to 4.9 ms, with Recall@100 0.2 points lower and the same nDCG@10; FiQA development quality did not change. The reranker still scores coverage over every query term.

Queries that look like identifiers (at most four words, one of them a code such as `LMP-201`, `ERR_CONNECTION_RESET`, or a number of three or more digits) rerank with keyword-heavy weights, so an exact code still ranks first when its embedding is poor. No HotpotQA query matches that rule; one FiQA test query does (`Tax: 1099 paper form`).

## HotpotQA, one million passages

320 held-out questions from BEIR HotpotQA, three passes each, over one million passages embedded with `bge-small-en-v1.5`.

| Track | Engine | Recall@100 | nDCG@10 | p50 | p95 | p99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Raw text, query encoding included | Loci | 91.09% | 0.8236 | 15.74 ms | 19.18 ms | 21.29 ms |
| Raw text, query encoding included | Elasticsearch | 90.63% | 0.8225 | 24.63 ms | 34.33 ms | 39.23 ms |
| Precomputed vectors | Loci | 91.09% | 0.8236 | 5.47 ms | 6.89 ms | 7.47 ms |
| Precomputed vectors | Elasticsearch | 90.63% | 0.8225 | 13.69 ms | 20.36 ms | 25.61 ms |

Loci minus Elasticsearch, paired by query: nDCG@10 +0.0011 (95% interval −0.0035 to +0.0060), Recall@100 +0.47 points (−0.31 to +1.25). Query encoding took 9.5 ms at p50 and is included for both engines in the raw-text track.

| Concurrent clients | Loci, raw text | Elasticsearch, raw text | Loci, vectors | Elasticsearch, vectors |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 54.0 | 36.3 | 206.1 | 70.0 |
| 4 | 211.6 | 137.9 | 821.1 | 280.9 |
| 8 | 343.2 | 221.6 | 1,507.4 | 449.7 |
| 16 | 429.2 | 275.6 | 1,875.5 | 406.6 |

## FiQA

648 official test questions from BEIR FiQA, three passes each, over 57,638 passages with Cohere English v3 1,024-dimension vectors. Only the precomputed-vector track can run, because the Cohere model is not available locally.

| Engine | Candidate recall | Recall@100 | nDCG@10 | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Loci | 79.24% | 74.00% | 0.4242 | 3.11 ms | 3.91 ms | 4.35 ms |
| Elasticsearch | 77.77% | 74.21% | 0.4253 | 14.29 ms | 15.67 ms | 17.41 ms |

Loci minus Elasticsearch, paired by query: nDCG@10 −0.0011 (95% interval −0.0049 to +0.0014), Recall@100 −0.21 points (−0.84 to +0.42).

| Concurrent clients | Loci | Elasticsearch |
| ---: | ---: | ---: |
| 1 | 373.6 | 69.8 |
| 4 | 1,340.3 | 259.9 |
| 8 | 2,134.5 | 397.4 |
| 16 | 2,629.3 | 396.1 |

## Against Elasticsearch's own ranking

The tables above give both engines the same reranker, so they compare candidate generation. This run compares each engine as it ships: Loci with its hybrid search, and Elasticsearch with its own hybrid query, which adds the BM25 match score and the kNN score times a boost. Elasticsearch's other ways to combine them, reciprocal rank fusion and the linear retriever, need a paid license and were not run. The boost and the number of kNN candidates were tuned on development queries only, over boosts of 1 to 5,000 and 256 or 512 candidates. The grid was widened twice because the best setting sat at its edge. Both corpora chose a boost of 500 with 512 candidates, which was then frozen and run once on the held-out queries, three passes each, on the same machine and over HTTP.

| Corpus | Engine | Recall@100 | nDCG@10 | p95, raw text | p95, vectors | Queries per second at 16 clients |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HotpotQA 1M | Loci | 91.1% | 0.824 | 20.3 ms | 7.4 ms | 411 raw, 2,006 vectors |
| HotpotQA 1M | Elasticsearch, own ranking | 88.1% | 0.806 | 35.0 ms | 19.9 ms | 312 raw, 698 vectors |
| FiQA | Loci | 74.0% | 0.424 | | 4.3 ms | 3,253 |
| FiQA | Elasticsearch, own ranking | 73.9% | 0.422 | | 18.3 ms | 668 |

On HotpotQA, Loci minus Elasticsearch, paired by query: nDCG@10 +0.018 (95% interval +0.002 to +0.035), Recall@100 +3.0 points (+1.4 to +4.5). On FiQA the difference is a tie. In the same session, Elasticsearch with the shared reranker tied Loci again on HotpotQA (0.823 nDCG@10, 90.6% Recall@100) at 35.1 ms p95 raw text and 246 queries per second.

## Multi-hop questions: route scoring

A HotpotQA question usually needs two passages, one of which names the other. `loci links-build` stores a link from each passage to the passages whose titles it mentions. Route scoring then takes each of the top 3 hits, pairs it with passages one link away, and scores each pair as one unit with the shared reranker, plus 0.2 for the link and minus a 0.05 margin. The best two pairs per hit lift the linked passage, and the first hit keeps its place. These settings are `SearchConfig::hybrid_route` in the library, and `loci serve` uses them when a hybrid search sends `"routes": true`.

![Share of held-out HotpotQA questions with both supporting passages in the top 10. First round only: Elasticsearch with the shared reranker 66.6%, Loci hybrid 66.9%. With route scoring: Elasticsearch 83.8%, Loci 84.1%.](../docs/images/multihop.svg)

Every setting was frozen on 250 development questions and run once on the 320 held-out questions, in process on precomputed `bge-small-en-v1.5` vectors over the same one million passages. All-support@k is the share of questions with every required passage in the top k.

| Engine | all-support@2 | all-support@5 | all-support@10 | all-support@100 | nDCG@10 | Recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Loci hybrid | 0.444 | 0.619 | 0.669 | 0.822 | 0.8219 | 90.78% |
| Loci hybrid + routes | 0.575 | 0.791 | 0.841 | 0.913 | 0.8801 | 95.31% |
| Elasticsearch + shared reranker | 0.444 | 0.619 | 0.666 | 0.816 | 0.8225 | 90.63% |
| Elasticsearch + routes | 0.575 | 0.788 | 0.838 | 0.906 | 0.8801 | 95.16% |

Loci with routes minus Elasticsearch with the shared reranker, paired by query: all-support@10 +0.175 (95% interval +0.128 to +0.222), 60 questions gained and 4 lost; nDCG@10 +0.058 (+0.040 to +0.075).

- **The gain comes from the links, not from Loci's first round.** Given Elasticsearch's BM25 and kNN lists, the same links and route scoring reach 0.838 all-support@10, within 0.003 of Loci. Any engine with the link graph could do this.
- **Questions that were already answered lose a little.** On the 214 questions where Loci hybrid already had every supporting passage in the top 10, nDCG@10 fell from 0.951 to 0.942, and 5 of them dropped a passage out of the top 10.
- **Cost.** Links and routes add 0.19 ms at p50 and 0.41 ms at p95 to an in-process hybrid search (4.58 ms p50 with routes on Windows). The links file for one million passages is 78 MB and builds in 4.6 seconds. Elasticsearch latency on that machine was not reliable and is not reported.
- **Over HTTP on Linux.** With the `loci serve` settings plus routes, on the Linux machine above, the held-out run reached 84.4% all-support@10, 0.882 nDCG@10, and 95.6% Recall@100, at 8.29 ms p95 with precomputed vectors and 20.66 ms with raw text: about 1.2 ms more than hybrid without routes. On that machine the links built in 8 seconds.

## Conversation memory: Palace scoring on Loci regions

Palace scores a memory by comparing the question with every stored drawer: 65% cosine similarity and 35% BM25, plus date, recency, preference, and other bonuses. That is accurate but grows with the store. Loci's Palace retrieval profile (`RetrievalProfile::Palace`) keeps the same scorer and gives it only the candidates from a few regions of the store. These runs measured what that costs.

![Median query time with the same Palace scorer, log scale. LongMemEval M: scoring every drawer 109.5 ms, regions 4.2 ms. BEAM 1M: 85.3 ms and 12.5 ms. LongMemEval M pooled into one 181,034-drawer index: 4.68 s and 19.5 ms.](../docs/images/memory.svg)

Drawers are palace-rs exchange chunks embedded with `minilm-l6-v2-q8`, one per user turn and its reply. Scoring every drawer in Loci reproduced the published palace-rs counts exactly on both datasets, so the comparison isolates candidate selection. For each dataset, a rule fixed before the run picked the cheapest region budget whose development any@5 and all@5 were each within one question of scoring every drawer; on BEAM it also had to match the evidence turns. All timings are in process on Windows (Ryzen 7 7800X3D), with query embedding (about 2 ms) excluded.

**LongMemEval M**, 470 questions, each over its own history of about 4,070 drawers. A session counts when any of its drawers is in the top results.

| Candidates | Drawers scored | any@1 | any@5 | all@5 | all@10 | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Every drawer | 4,072 | 345 | 432 | 343 | 381 | 109.5 ms | 228.9 ms |
| Loci hybrid | 185 | 345 | 432 | 344 | 383 | 6.4 ms | 12.6 ms |
| Loci regions (8 regions) | 100 | 347 | 434 | 347 | 382 | 4.2 ms | 9.3 ms |

On the 239 held-out questions, regions reached any@5 221 and all@5 182, against 219 and 178 for every drawer.

**BEAM 1M**, 625 scored questions over 35 conversations of about 2,880 drawers each. Each conversation has only 10 sessions, so session recall at 5 is easy; the strict measure is whether the turns BEAM cites as evidence are in the top 5 drawers.

| Candidates | Drawers scored | any@5 | all@5 | Evidence turns, any@5 | Evidence turns, all@5 | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Every drawer | 2,883 | 585 | 443 | 357 | 76 | 85.3 ms | 140.0 ms |
| Loci hybrid | 185 | 583 | 441 | 358 | 76 | 6.0 ms | 8.9 ms |
| Loci regions (32 regions) | 400 | 584 | 442 | 356 | 76 | 12.5 ms | 17.7 ms |
| Loci regions (8 regions) | 100 | 581 | 440 | 358 | 77 | 3.5 ms | 5.1 ms |

On the 321 held-out questions, the chosen 32-region budget reached any@5 299 and all@5 221, against 300 and 221 for every drawer, and the same 42 questions with every evidence turn in the top 5.

**Pooled LongMemEval M.** Every 8th question (59 in all) was asked against one index holding the sessions of all of them, 181,034 drawers. Scoring every drawer took 4.68 s at p50; regions took 19.5 ms and hybrid 13.9 ms, with any@5 of 31, 32, and 30.

- Regions beat scoring every drawer by a wide margin, but not Loci hybrid. Hybrid was as accurate within two questions everywhere, faster on BEAM and on the pooled index, and slower only on LongMemEval M per question.
- The pooled sample is small, and pooling mixes different simulated users, so its recall is low for every method.

## Indexing, restart, and writes

These runs used the same Linux machine and the same one million HotpotQA passages and vectors.

| Measure | Loci | Elasticsearch |
| --- | --- | --- |
| Build the 1M index from the same passages and vectors | 387 s (ingest 188 s, graph 199 s), plus 8 s for route links | Searchable after 169 s (bulk 166 s, refresh 3 s); 862 s with a force merge to one segment |
| Index size on disk | 2.69 GB (2.55 GB SQLite, 140 MB graph), plus 78 MB of links | 3.62 GB |
| Restart with an empty page cache until the first answer | 33.8 s | 16.7 s |
| Memory after serving the benchmark | 3.0 GiB | 5.0 GiB (4 GiB fixed heap) |

Loci's build includes the HNSW graph that its searches use. Elasticsearch builds its graphs while it indexes, and its searches before the force merge read many segments.

The write test, `loci write-bench`, sends the same documents to a running `loci serve` and to Elasticsearch over HTTP. Loci embeds each document on the server. The client embeds documents for Elasticsearch with the same `bge-small-en-v1.5` model, and that time is not counted in Elasticsearch's write acknowledgement. Elasticsearch keeps its default 1 s refresh. Visibility is the time from a write's acknowledgement until a search finds it, polled every 50 ms, over 5 rounds per batch size. The sustained phase runs one writer, sending batches of 100, against four searchers for 60 seconds.

| 10,000-document index | Loci | Elasticsearch |
| --- | --- | --- |
| Load 10,000 documents, including embedding | 205 s | 208 s |
| A write is searchable after, median, batches of 1 / 100 / 1,000 | 15 / 21 / 66 ms | 955 / 755 / 354 ms |
| Searches in 60 s of sustained writes | 13,680 | 11,827 |
| Search latency during sustained writes, p50 / p95, query embedding included | 16.8 / 23.8 ms | 19.2 / 29.3 ms |
| Write acknowledgement for 100 documents, p50 | 1.8 s, with embedding | 41 ms, embedding excluded |

The load and visibility rows come from a run at commit 3f6e927. The sustained rows come from a later run at 2f01e2b, in which each Elasticsearch searcher embedded its query with its own client encoder right before the request, under the same load as Loci's server-side query embedding, and both engines used 2 ONNX threads per query encoder; that run measured one visibility round, so its visibility numbers are not shown. With 1 thread per encoder both engines were slower: Loci 17.6 / 26.8 ms, Elasticsearch 20.1 / 31.4 ms.

At 100,000 documents, Loci loaded in 1,844 s and Elasticsearch in 1,954 s. A write was searchable after a median of 28 / 38 / 110 ms in Loci, against 953 / 352 / 102 ms in Elasticsearch. One Loci round with a 1,000-document batch took 18.9 s, when a background rebuild finished during it. Rerun at d3fdab0, Loci answered 4,157 searches in 60 s of sustained writes at 49 / 109 ms p50 / p95, against Elasticsearch's 37,530 at 6 / 10 ms with its query embedding excluded (that run predates 2f01e2b); before the fixes to search during writes it had answered 232 at 3.6 s p95. At this size a background rebuild takes about 90 s, so changed passages pile up on top of the last build: a median 9,600 of them, whose scoring took 27 ms of Loci's 46 ms server time, with 15 ms of query embedding. Its slowest 1,000-document batch became searchable after 9.5 s, and medians were 31 / 43 / 129 ms.

New writes are searchable at once because `loci serve` keeps a small overlay of changed documents on top of the last full build and scores them with the same reranker. A full rebuild runs in the background once changes pass 1,000 passages or 5% of the index. On the 10,000-document index, most of either engine's search latency during writes is the query embedding: at the median, 12.6 ms on Loci's server and 14.4 ms on Elasticsearch's client. The search itself took 2.5 ms in Loci, against Elasticsearch's own `took` of 3 ms. The same query embedded once on an idle machine took a median 9.4 ms.

On Windows, a hybrid server for the HotpotQA index was ready to answer in 12.1 seconds with a 2.49 GB working set. Regional search on the same index took 24.8 seconds and 4.51 GB.

## What these results do not show

- Two corpora on one machine. Other data, larger corpora, and other hardware may behave differently.
- Quality is a tie, not a win. Both engines' candidates go through the same reranker. With the older 65% coverage, 25% cosine reranker weights, Elasticsearch's HotpotQA candidates reached 0.790 nDCG@10; the cosine-heavy reranker lifts either engine.
- Loci's keyword search reads only the 8 rarest terms of a long question, while Elasticsearch's BM25 reads all of them. On these corpora that cost no measurable quality; on queries whose meaning sits in common words it could.
- The raw-text track includes about 9.5 ms of query encoding on both sides, which narrows the relative difference.
- Elasticsearch's throughput at 16 clients varies between runs. Across the recorded HTTP runs it ranged from 258 to 276 raw-text queries per second and 407 to 565 vector queries per second on HotpotQA, and 396 to 473 on FiQA. Loci led at every concurrency in every run.
- The comparison covers retrieval, indexing, restart, and writes. Filters, facets, groups and catalog search are compared in [Catalog search](catalog.md), where Loci loses several measures. It does not cover replication, or Elasticsearch features that Loci does not have. Elasticsearch's own ranking ran without reciprocal rank fusion or the linear retriever, which its basic license does not include.
- The write tests ran once per size. At 100,000 documents, search during writes slows as unbuilt changes accumulate, because a background rebuild takes about 90 s.
- Route scoring was measured on HotpotQA only, whose passages are Wikipedia paragraphs with titles that other paragraphs mention. Collections without such links give it nothing to follow. `loci serve` runs it only when a request asks, and its timings are in process on Windows, not over HTTP.
- The conversation-memory results compare candidate sets under one scorer on one Windows machine, in process. They do not compare Loci with another memory system, and their recall is the scorer's, not an answer accuracy.

## Reproduce

[Rerun the comparison](rerun.md) walks through rebuilding both indexes from public data and running the frozen plans in [`plans/`](plans/) on your own machine. The [reproduction guide](reproduce.md) covers the older data and index builds. The held-out runs used these commands inside the Linux VM, with Elasticsearch listening on port 9200 in the same network namespace:

```sh
loci bench-serve --db /data/loci.sqlite --frozen-report /data/frozen-serve8.json --bind 127.0.0.1:7711
loci bench --db /data/loci.sqlite --queries /data/test.jsonl --frozen-report /data/frozen-serve8.json \
  --embed-model bge-small-en-v1.5 --model-cache /data/models \
  --elastic-url http://127.0.0.1:9200/ --elastic-index loci-hotpotqa-bge \
  --loci-url http://127.0.0.1:7711/ --throughput-width 1,4,8,16 --repeats 3 --out /data/out/serve8-raw
```

The frozen plan's hybrid settings are those of `SearchConfig::hybrid`: `graph_candidates` 150, `graph_width` 128, `rescue` 60, `rescue_max_terms` 8, `regional_rerank`, and `identifier_rerank`, which the Elasticsearch plan also sets. Leave out `--embed-model` and `--model-cache` for the precomputed-vector track. Each report records its settings, the index and Elasticsearch statistics it was checked against, paired confidence intervals, and throughput rows.

For Elasticsearch's own ranking, `loci es-native-dev` tunes the boost and candidates on development queries and writes a frozen plan; `loci bench` with that plan then runs the held-out queries once. `loci elastic-build` times an Elasticsearch build, and `loci write-bench` runs the write tests against a running `loci serve`:

```sh
loci es-native-dev --db /data/loci.sqlite --dev /data/dev.jsonl --frozen-report /data/frozen-serve8.json \
  --elastic-url http://127.0.0.1:9200 --elastic-index loci-hotpotqa-bge --out /data/out/native-dev.json --freeze /data/frozen-native.json
loci elastic-build --db /data/loci.sqlite --elastic-url http://127.0.0.1:9200 --index cmp-build
loci write-bench --docs docs.jsonl --queries queries.jsonl --model-cache models --loci-url http://127.0.0.1:7707 \
  --elastic-url http://127.0.0.1:9200 --index cmpv --base 10000,100000 --batches 1,100,1000 --rounds 5 --sustain-seconds 60 --out out
```

The multi-hop run builds the links once, captures Elasticsearch's first-round lists, and scores the frozen route plan on the held-out queries:

```sh
loci links-build --db runs/hotpotqa-bge/loci.sqlite
loci es-traces --db runs/hotpotqa-bge/loci.sqlite --queries test.jsonl --frozen-report runs/walk/frozen-route.json \
  --elastic-url http://127.0.0.1:9200/ --elastic-index loci-hotpotqa-bge --out runs/walk/es-test-traces.jsonl
loci route-test --db runs/hotpotqa-bge/loci.sqlite --queries test.jsonl \
  --frozen-report runs/walk/frozen-route.json --es-traces runs/walk/es-test-traces.jsonl --out runs/walk/route-test.json
```

The conversation-memory runs use the Palace scale example. LongMemEval M is the cleaned JSON file; BEAM 1M is the JSONL that palace-rs `tools/beam-convert` writes from the `beam_1M` parquet shard:

```sh
cargo build --release --manifest-path encoder/minilm-rc11/Cargo.toml
cargo run --release --example palace_scale -- embed <questions> --cache <vectors.bin>
cargo run --release --example palace_scale -- run <questions> --cache <vectors.bin> --out <dir>
cargo run --release --example palace_scale -- summarize <dir>/results.jsonl
```

Add `--pooled --every 8` to `run` for the pooled index.
