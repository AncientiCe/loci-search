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

Create an index with `PUT /v1/indexes/{name}`. Without a `model`, the index uses `bge-small-en-v1.5` and hybrid search. `"model": "lexical"` stores text only. `"bge-small-en-v1.5"` or `"multilingual-e5-small"` embeds each write unless that document sets `"embed": false`. A skipped document remains in lexical search and is left out of the vector rebuild. The service downloads nothing on its own: install the pack before creating the index, or creation answers 400 with the command to run:

```sh
loci model-install bge-small-en-v1.5 --data loci-data
loci model-install multilingual-e5-small --data loci-data --source /path/to/verified-pack
```

`"retrieval_profile": "palace"` with `"model": "minilm-l6-v2-q8"` creates a conversation-memory index scored like [Palace](https://github.com/AncientiCe/palace-rs). It is opt-in and needs three things the default index does not: PostgreSQL at `LOCI_POSTGRES_URL` (`deploy/postgres/compose.yaml` starts one), the `encoder/minilm-rc11` encoder process built with `cargo build --release --manifest-path encoder/minilm-rc11/Cargo.toml` (or named by `LOCI_PALACE_ENCODER`), and the pinned `Xenova/all-MiniLM-L6-v2` weights, read from the Hugging Face cache or from `LOCI_PALACE_MODEL_DIR`.

`PUT /v1/aliases/{alias}` with `{"index": "products-v2"}` points an alias at an index, replacing its previous one in a single transaction. Every `/v1/indexes/{name}` route accepts the alias in place of the name, so a full reindex can build `products-v2` beside `products-v1` and switch every reader at once. An alias cannot share a name with an index, and setting one needs write access to both names; `GET /v1/aliases` lists them and `DELETE /v1/aliases/{alias}` removes one.

`PUT /v1/indexes/{name}/model` rebuilds every embedded document vector and publishes the new model in one generation. Documents with `"embed": false` stay lexical. A reader opened on the previous generation keeps that generation. An upgrade that stops before commit leaves that generation and its vectors in place. A bulk write that started against the old model is rejected. A later bulk write replaces only the documents in that batch: their text and vectors change together, and every other document keeps the vector it already has. Deleting a document removes its vector.

`POST /v1/indexes/{name}/search` with `text` on a model index runs hybrid search, which accepts `text`, `limit`, `filter`, `budget`, and `routes`. Any other field is rejected with 400; send `"mode": "exact"` for the exact catalog search. Hybrid search is a bounded global keyword search, the HNSW graph, and a reranker that weighs term coverage 8% and cosine similarity 92%. It uses 150 graph candidates at width 128 and 60 keyword hits, the settings chosen on HotpotQA and FiQA development queries. The first search builds the index and graph for the documents that request may read and keeps them under `projections/` in the data directory, so after a restart the first search reopens that build and scores only the writes made since. Builds for the four most recently searched combinations of reader and filter are kept, and a new Loci version rebuilds them once. Later writes do not rebuild it: the next search hides the indexed copies of changed documents and scores their current passages with the same reranker, so a write is searchable as soon as it is acknowledged. Once changes since the build pass 1,000 passages or 5% of it, a rebuild runs in the background and replaces the build when it is ready; searches never wait for it. A change the catalog cannot list, such as a model upgrade, still rebuilds before the next search. `"mode": "regional"` runs regional search instead and accepts a `budget` of regions, passages, and postings. A request that sends a `budget` without a mode stays regional, and hybrid search rejects a budget. Hybrid search with `"routes": true` also follows title links for multi-hop questions: a document whose text mentions another document's `title` field links to it, and each of the top 3 hits is scored together with the passages it links to, so a passage that answers the second half of a question can rank right behind the one that names it. The first routed search on a generation builds the links for the documents that request may read; searches without `routes` are unchanged. Regional search rejects `routes`. Hybrid and regional responses include `took`, the server's milliseconds per phase: `snapshot_ms` to open the catalog snapshot, `projection_ms` to find or update the index build, `embed_wait_ms` waiting for a free query encoder, `embed_ms` embedding the query, `engine_ms` to load the build's search structures, `search_ms` for the search itself, and `total_ms`, with `overlay_passages`, the number of changed passages scored on top of the build. Concurrent searches share one prepared build, and each model keeps a pool of query encoders, up to a quarter of the CPUs and at most 4. `"mode": "exact"` runs the filtered, sorted, and faceted catalog search. Filters on fields declared in the index's `mappings` (`eq`, `prefix` and `range`, alone or combined with `and` and `or`) read their candidates from typed indexes kept on every write, so a filtered listing reads only the documents that can match; `exists`, `not` and filters on unmapped fields still check every readable document. A mapping name with `*` is a pattern that types every field it matches, including fields first created by a later write: `"stock.*": "integer"` makes `stock.berlin` and `stock.paris` integers. A field's own mapping wins over a pattern, and a longer pattern over a shorter one. A search with no text whose filter uses only such mapped filters (dates excepted) is a listing the indexes answer whole: its total is counted from them, a sort by a mapped single-valued field walks that field's index and decodes only the page, facets on mapped `keyword`, `text`, `boolean` and `integer` fields are counted from the indexes too, and `match_limit` does not apply, so totals are exact and every page can be reached. A mapping `{"type": "nested", "properties": {...}}` declares a list of objects, such as `attributes: [{"name": "color", "value": "red"}]`, whose properties are typed like fields. `{"op": "nested", "path": "attributes", "filter": ...}` matches when one object satisfies the inner filter, whose fields name that object's properties, and `"nested_facets": [{"path": "attributes", "name": "name", "value": "value"}]` returns, under `nested_facets.attributes`, the documents counted per value for each name. Text and keyword fields can take analyzers for exact search. `"analyzers": {"prefixes": {"tokenizer": "standard", "filters": ["lowercase", "ascii_folding", {"edge_ngram": {"min": 1, "max": 15}}]}}` declares a chain; tokenizers are `standard`, `whitespace`, `keyword` and `{"pattern": "regex"}`, filters are `lowercase`, `ascii_folding`, `edge_ngram` and `ngram`, and `standard`, `folding` and `keyword` need no declaration. A mapping `{"type": "text", "analyzer": "prefixes", "search_analyzer": "folding"}` indexes the field with the first chain and analyzes search text with the second. A field whose search analyzer makes n-grams matches a document holding at least half of the query's grams, which tolerates typos. Analyzed matches rank with the field's `boosts` weight. `"prefix": true` makes exact search search as you type: the last word of `text` also matches words it begins, ranked at half weight below whole words, unless the text ends with a space. `"facet_filters": {"brand": <filter>, "attributes:color": <filter>}` makes facets multi-select: hits match `filter` and every facet filter, while each facet counts the matches of `filter` and the other facet filters, so a selected brand leaves the other brands in the brand facet. A key is a facet field, or `path:name` for one name of a nested facet; facet filters do not change text ranking. `"group": {"field": "group_id", "size": 3}` collapses matches that share a value into one hit, the first in sort order, with up to `size` others of its group in `inner_hits` and the count of groups in `total_groups`; `offset`, `limit` and cursors then count groups, and a document without the field forms its own group.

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
