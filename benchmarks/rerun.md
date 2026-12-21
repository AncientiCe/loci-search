# Rerun the Elasticsearch comparison

This guide reruns the published comparison in [benchmark.md](benchmark.md) on your own machine with the settings that produced it. You rebuild both indexes from public data, then run each frozen plan once on the held-out queries. Nothing is tuned on your side, so your quality numbers should match ours and your latency numbers show how the two engines compare on your hardware.

The frozen plans are in [`plans/`](plans/):

| Plan | Result it reproduces |
| --- | --- |
| [`hotpotqa-shared.json`](plans/hotpotqa-shared.json) | HotpotQA 1M, both engines with the same reranker |
| [`hotpotqa-native.json`](plans/hotpotqa-native.json) | HotpotQA 1M, Elasticsearch with its own hybrid ranking (boost 500, 512 candidates) |
| [`hotpotqa-routes.json`](plans/hotpotqa-routes.json) | HotpotQA 1M with route scoring |
| [`fiqa-shared.json`](plans/fiqa-shared.json) | FiQA, both engines with the same reranker |
| [`fiqa-native.json`](plans/fiqa-native.json) | FiQA, Elasticsearch with its own hybrid ranking |

Each plan records the Loci index it was frozen against: model revision, passage count, region count, leaf size, and average passage length. `loci bench` refuses a plan whose index differs, so a run that starts has the same corpus and vectors. On the Elasticsearch side it checks the version, the document count, and a single primary shard. The index name and its size on disk are not compared, because segment merges change the bytes.

## What you need

- A Linux machine or VM with 16 CPUs, 20 GiB of memory, and 40 GB of free disk. The published runs used a Docker Desktop Linux VM with 16 CPUs and 19.5 GiB.
- Docker, Python 3.12 for the data preparation scripts, and a `loci` binary from the [latest release](https://github.com/AncientiCe/loci-search/releases) or `cargo install loci-search --locked`.
- About six hours for the one-time HotpotQA re-embedding on 16 cores. Everything else takes minutes.

## 1. Prepare HotpotQA with `bge-small-en-v1.5` vectors

Download the inputs listed in [Run the million-passage HotpotQA comparison](reproduce.md#run-the-million-passage-hotpotqa-comparison) into `runs/hotpotqa-1m`, then build the snapshot. It selects the same 250 development and 320 test queries and the same one million passages by hash, and checks every input checksum.

```sh
python -m pip install --target runs/hotpotqa-1m/python-deps pyarrow==23.0.1 numpy==2.4.2 orjson==3.11.7
python -B tools/hotpotqa.py runs/hotpotqa-1m --deps runs/hotpotqa-1m/python-deps
```

Re-embed every passage and both query files with the pinned local model. `loci embed` resumes where it stopped if interrupted.

```sh
loci model-install bge-small-en-v1.5 --data runs/hotpotqa-bge
loci embed bge-small-en-v1.5 --model-cache runs/hotpotqa-bge/models \
  --passages runs/hotpotqa-1m/passages.jsonl --out runs/hotpotqa-bge \
  --queries runs/hotpotqa-1m/dev.jsonl --queries runs/hotpotqa-1m/test.jsonl
loci ingest --db runs/hotpotqa-bge/loci.sqlite --passages runs/hotpotqa-1m/passages.jsonl \
  --embedding runs/hotpotqa-bge/embedding.json --vectors runs/hotpotqa-bge/vectors.f32 \
  --compact --leaf-size 1024
```

The index must report 1,000,000 chunks and 2,775 regions. For the route plan, also run `loci links-build --db runs/hotpotqa-bge/loci.sqlite`.

## 2. Start Elasticsearch 8.19.25 and build its index

```sh
docker network create loci-bench
docker run -d --name es --network loci-bench --ulimit memlock=-1:-1 \
  -e discovery.type=single-node -e xpack.security.enabled=false -e xpack.ml.enabled=false \
  -e bootstrap.memory_lock=true -e node.processors=16 -e ES_JAVA_OPTS="-Xms4g -Xmx4g" \
  docker.elastic.co/elasticsearch/elasticsearch:8.19.25
```

Run `loci` in the same network namespace as Elasticsearch so both answer over loopback, for example in a container started with `--network container:es`. `loci elastic-build` creates the index from the Loci index, with the same passages, vectors, and mapping, and force-merges it to one segment:

```sh
loci elastic-build --db runs/hotpotqa-bge/loci.sqlite --elastic-url http://127.0.0.1:9200 --index loci-hotpotqa-bge
```

## 3. Run the frozen plans

Serve the Loci side over HTTP, then run each plan once with three passes:

```sh
loci bench-serve --db runs/hotpotqa-bge/loci.sqlite --frozen-report benchmarks/plans/hotpotqa-shared.json --bind 127.0.0.1:7711
```

```sh
loci bench --db runs/hotpotqa-bge/loci.sqlite --queries runs/hotpotqa-bge/test.jsonl \
  --frozen-report benchmarks/plans/hotpotqa-shared.json \
  --embed-model bge-small-en-v1.5 --model-cache runs/hotpotqa-bge/models \
  --elastic-url http://127.0.0.1:9200/ --elastic-index loci-hotpotqa-bge \
  --loci-url http://127.0.0.1:7711/ --throughput-width 1,4,8,16 --repeats 3 --out runs/rerun/hotpotqa-shared-raw
```

Leave out `--embed-model` and `--model-cache` for the precomputed-vector track. Repeat with `hotpotqa-native.json` and `hotpotqa-routes.json`, restarting `bench-serve` with the plan you run. The first run builds the HNSW graph next to the index, which took about 20 minutes on 16 threads. Later runs load it.

## 4. FiQA

Prepare FiQA with its published Cohere vectors as described in [Compare against Elasticsearch on FiQA](reproduce.md#compare-against-elasticsearch-on-fiqa), then build and run:

```sh
loci elastic-build --db runs/fiqa/loci.sqlite --elastic-url http://127.0.0.1:9200 --index loci-fiqa
loci bench --db runs/fiqa/loci.sqlite --queries runs/fiqa/test.jsonl \
  --frozen-report benchmarks/plans/fiqa-shared.json \
  --elastic-url http://127.0.0.1:9200/ --elastic-index loci-fiqa \
  --throughput-width 1,4,8,16 --repeats 3 --out runs/rerun/fiqa-shared
```

FiQA has only the precomputed-vector track, because the Cohere query model cannot run locally.

## Reading your results

Each run writes `report.json` with the settings it used, both engines' quality and latency, paired 95% intervals for Loci minus Elasticsearch, and the throughput rows. Compare it with the published figures:

| Plan | Loci Recall@100 | Elasticsearch Recall@100 | Loci nDCG@10 | Elasticsearch nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA, shared reranker | 91.09% | 90.63% | 0.8236 | 0.8225 |
| HotpotQA, Elasticsearch's own ranking | 91.1% | 88.1% | 0.824 | 0.806 |
| FiQA, shared reranker | 74.00% | 74.21% | 0.4242 | 0.4253 |
| FiQA, Elasticsearch's own ranking | 74.0% | 73.9% | 0.424 | 0.422 |

Quality should match to the last digit on Loci's side, which is deterministic for a given index. Elasticsearch's HNSW graph depends on its build, so its figures can move slightly. Latency and throughput depend on your machine; the comparison that carries over is the ratio between the two engines on the same box. Please open an issue with your `report.json` files, whether they agree with ours or not.
