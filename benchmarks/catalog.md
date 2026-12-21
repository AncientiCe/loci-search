# Catalog search against Elasticsearch

`loci catalog-bench` compares Loci's exact search with Elasticsearch on [WANDS](https://github.com/wayfair/WANDS), Wayfair's public product search set (MIT): 42,994 products, 480 queries and 233,448 graded judgements. It measures two things:

- **Relevance.** nDCG@10 on every judged query, with the WANDS gains: Exact 1, Partial 0.5, Irrelevant 0. Products nobody judged count 0.
- **Latency.** Text search over the 480 queries, plus four listings that filter, sort and count a facet.

Both engines get the same products and the same fields. The product name is `title`, which both engines count twice. The description is the document text. The features, class and category are searched as text. Class and category are also keywords for filters and facets. The ratings and review counts are numbers. Elasticsearch searches with a `multi_match` of type `most_fields` over the same five fields, with the name boosted 2, and its default `standard` analyzer. Loci searches with its defaults. Neither engine is tuned.

## Run it

```sh
# Download product.csv, query.csv and label.csv from https://github.com/wayfair/WANDS/tree/main/dataset
docker run -d --name catalog-es -p 127.0.0.1:9200:9200 -e discovery.type=single-node \
  -e xpack.security.enabled=false -e ES_JAVA_OPTS="-Xms4g -Xmx4g" \
  docker.elastic.co/elasticsearch/elasticsearch:8.19.25
loci catalog-bench --dataset wands/ --db runs/catalog-wands/loci.sqlite \
  --elastic-url http://127.0.0.1:9200/ --rounds 3 --out runs/catalog-wands/report.json
```

The command loads each index when it is missing, merges the Elasticsearch index to one segment, scores one pass over the queries, then times `--rounds` more passes. Each listing runs `20 × rounds` times on each engine. The report also checks that both engines return the same total and the same facet counts for every listing.

## Results

Run on 2026-12-22 with Elasticsearch 8.19.25 on Windows 11 (16 CPUs). Elasticsearch ran in a Docker Desktop VM with a 4 GB heap. Loci ran in process on the host, while Elasticsearch was reached over HTTP. Elasticsearch's own `took` therefore appears beside its wall time; `took` leaves out the HTTP round trip.

| Relevance | Loci | Elasticsearch |
| --- | ---: | ---: |
| nDCG@10 | 0.688 | 0.697 |
| Top 10 judged Exact | 36.2% | 33.2% |
| Top 10 with no judgement | 19.3% | 13.0% |

Loci minus Elasticsearch nDCG@10 is −0.008, with a 95% paired bootstrap interval of −0.029 to +0.012: no significant difference. Loci's top 10 holds more unjudged products, which count as misses, so its true figure can only be higher than measured.

| Latency, p50 / p95 ms | Loci | Elasticsearch wall | Elasticsearch `took` |
| --- | ---: | ---: | ---: |
| Text search, top 10, 480 queries | 3.0 / 7.7 | 2.1 / 4.1 | 1 / 3 |
| Area Rugs by rating, category facet (1,316 matches) | 22 / 25 | 2.5 / 3.1 | 0 / 1 |
| Rating ≥ 4.5 by reviews, class facet (28,399 matches) | 21 / 22 | 8.4 / 9.2 | 3 / 4 |
| All products by rating count, offset 5,000, class facet | 7.8 / 8.6 | 15.6 / 19.3 | 10 / 13 |
| "wood coffee table", top 20, class facet (22,223 matches) | 22 / 25 | 8.6 / 9.2 | 4 / 5 |

All four listings return the same totals and facet counts on both engines. Loci's text search p99 is 11 ms, against 5.2 ms for Elasticsearch.

Loci matches Elasticsearch on relevance, is close on text search, and is faster on the deep page:

- **Text search is 1.5 times slower at p50 and 2 times at p99.** Loci keeps scored postings: for every word, the documents holding it with the word's weighted frequency in each, updated on every write. A search reads its words' postings, scores every match from them, and reads only the page's products. Elasticsearch also skips postings blocks that cannot reach the top 10; Loci scores every match, which keeps its totals exact.
- **Filtered listings and the text search with a facet are 2 to 9 times slower.** They count from the field indexes rather than by a scan, but facets still join the field index with the matches in SQLite.

Building the indexes took 38 s for Loci and 8.5 s for Elasticsearch, including its merge to one segment. Without postings, Loci took 25 s on the same day, and its database was 483 MB instead of 503 MB.

### Earlier runs

Before scored postings, Loci found each word's matches in SQLite's full-text index and read products in order of a bound on their score. On 2026-12-21 that gave text search 19 ms at p50, 56 ms at p95 and 90 ms at p99, and "wood coffee table" with its facet 71 ms. Its nDCG@10 was 0.6880, because the full-text index splits a few non-ASCII words differently from Loci's scoring; postings split words as scoring does, so they give the same 0.6884 as reading every match.

Earlier that day, before per-product counts were added, the bounded path gave text search 18.8 ms at p50, 79 ms at p95 and 131 ms at p99, and "wood coffee table" with its facet 99 ms. Relevance did not change.

The first run of this benchmark, on 2026-12-21, read and scored every match of any query word. Text search took 215 ms at p50, 936 ms at p95 and 1.4 s at p99, and "wood coffee table" with its facet took 567 ms. Its nDCG@10 was 0.6884.
