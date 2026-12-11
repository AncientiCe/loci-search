# Running the service

`loci serve` keeps a document catalog in a data directory and answers the HTTP API in [openapi.json](openapi.json). The retrieval CLI still accepts caller-supplied vectors. This process can also embed text with a pinned local model.

```sh
loci serve --data loci-data
```

The default bind is `127.0.0.1:7707`. A non-loopback bind requires `--credentials`. The file is a JSON array of bearer tokens. Each token is at least 24 characters and lists the indexes it can use (`*` for every index), whether it can write, and the reader principals applied to its searches.

```json
[{
  "token": "replace-with-a-long-random-string",
  "indexes": ["*"],
  "write": true,
  "principals": ["staff"]
}]
```

Create an index with `PUT /v1/indexes/{name}`. `"model": "lexical"` stores text only. `"bge-small-en-v1.5"` or `"multilingual-e5-small"` embeds each write unless that document sets `"embed": false`. A skipped document remains in lexical search and is left out of the vector rebuild. Install the pack before the first embedded write:

```sh
loci model-install bge-small-en-v1.5 --data loci-data
loci model-install multilingual-e5-small --data loci-data --source /path/to/verified-pack
```

`PUT /v1/indexes/{name}/model` rebuilds every embedded document vector and publishes the new model in one generation. Documents with `"embed": false` stay lexical. A reader opened on the previous generation keeps that generation. An upgrade that stops before commit leaves that generation and its vectors in place. A bulk write that started against the old model is rejected. A later bulk write replaces only the documents in that batch: their text and vectors change together, and every other document keeps the vector it already has. Deleting a document removes its vector.

`POST /v1/indexes/{name}/search` with only `text`, `limit`, and `filter` on a model index runs hybrid search: a bounded global keyword search, the HNSW graph, and a reranker that weighs term coverage 8% and cosine similarity 92%. It uses 150 graph candidates at width 128 and 60 keyword hits, the settings chosen on HotpotQA and FiQA development queries. The first search builds the index and graph for the documents that request may read. Later writes do not rebuild it: the next search hides the indexed copies of changed documents and scores their current passages with the same reranker, so a write is searchable as soon as it is acknowledged. Once changes since the build pass 1,000 passages or 5% of it, a rebuild runs in the background and replaces the build when it is ready; searches never wait for it. A change the catalog cannot list, such as a model upgrade, still rebuilds before the next search. `"mode": "regional"` runs regional search instead and accepts a `budget` of regions, passages, and postings. A request that sends a `budget` without a mode stays regional, and hybrid search rejects a budget. Hybrid search with `"routes": true` also follows title links for multi-hop questions: a document whose text mentions another document's `title` field links to it, and each of the top 3 hits is scored together with the passages it links to, so a passage that answers the second half of a question can rank right behind the one that names it. The first routed search on a generation builds the links for the documents that request may read; searches without `routes` are unchanged. Regional search rejects `routes`. Hybrid and regional responses include `took`, the server's milliseconds per phase: `snapshot_ms` to open the catalog snapshot, `projection_ms` to find or update the index build, `embed_wait_ms` waiting for a free query encoder, `embed_ms` embedding the query, `engine_ms` to load the build's search structures, `search_ms` for the search itself, and `total_ms`, with `overlay_passages`, the number of changed passages scored on top of the build. Concurrent searches share one prepared build, and each model keeps a pool of query encoders, up to a quarter of the CPUs and at most 4. `"mode": "exact"` runs the filtered, sorted, and faceted catalog search. Filters on fields declared in the index's `mappings` (`eq`, `prefix` and `range`, alone or combined with `and` and `or`) read their candidates from typed indexes kept on every write, so a filtered listing reads only the documents that can match; `exists`, `not` and filters on unmapped fields still check every readable document. A mapping name with `*` is a pattern that types every field it matches, including fields first created by a later write: `"stock.*": "integer"` makes `stock.berlin` and `stock.paris` integers. A field's own mapping wins over a pattern, and a longer pattern over a shorter one.

When every worker is already busy, the service answers `429` and does not start that request. A request that already holds a worker still commits or rolls back as one generation.

The service runs maintenance about once a minute. It deletes expired cursor pages, merges lexical segments, and expires events on indexes whose stream policy has `"automatic": true`. `POST /v1/indexes/{name}/expire` applies the same retention cutoff at a caller-supplied timestamp, which is how the log fixture checks a fixed day.

```sh
loci import --index manuals notes.md records.jsonl
loci backup --data loci-data --out loci-data.sqlite
loci restore --input loci-data.sqlite --data loci-data-restored
```

Import sends batches to a running server. The named index must already exist. It reads `LOCI_TOKEN` when the server requires a bearer token. Backup writes a new SQLite snapshot and refuses to replace an existing file. Restore checks that snapshot, then copies it into an empty data directory.

The console at `/` and the clients under `clients/` call this API. Runnable Rust examples, one per workload:

```sh
cargo run --locked --example knowledge
cargo run --locked --example catalog
cargo run --locked --example records
cargo run --locked --example logs
```

`python tools/rehearse_cutover.py --binary target/debug/loci` imports two documents, checks an ordered query, restores a backup into an empty directory, and checks that a second restore refuses to overwrite it. That script stays in Python because it replays an Elasticsearch export. Product checks run in Rust: `cargo test --bin loci a_fresh_catalog_highlights_an_imported_note_within_ten_minutes` starts from an empty data directory, imports one Markdown note, and checks that search highlights a sentence from that note within ten minutes. `benchmarks/workloads/live.py --scorecard` records fixture disk, working set, and restart time.

The supported release is the latest version published from an annotated tag. `main` can move ahead of that release. An exact search that stops at `match_limit` sets `exact` to false and `limit_reason` to `match_limit` instead of presenting a partial total as complete. The default cap is 100000 authorized matches.

A data directory is one SQLite catalog, `catalog.sqlite`, plus its WAL and shared-memory files. Each bulk write is one immediate transaction. A crash before commit leaves the previous generation, and a repeated idempotency key replays that committed result. Search workers follow the machine's parallelism, clamped between 4 and 32. A full queue returns HTTP 429. The published HotpotQA million-passage run, recorded in `benchmarks/benchmark_history.md`, kept a 140 MB graph beside the index. Building that graph took 369 seconds on 16 threads. Those figures belong to that corpus and that machine. The fixture scorecard measures the four tiny workloads; it is not a capacity plan.
