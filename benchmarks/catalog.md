# Catalog search against Elasticsearch

`loci catalog-bench` compares Loci's exact search with Elasticsearch on two public product search sets:

- [WANDS](https://github.com/wayfair/WANDS), Wayfair's set (MIT): 42,994 products, 480 queries and 233,448 graded judgements.
- [ESCI](https://github.com/amazon-science/esci-data), Amazon's shopping queries set (Apache-2.0). The benchmark takes its 1,215,854 English products and the 8,956 English test queries of its small version, the set ESCI's ranking task scores.

It measures two things:

- **Relevance.** nDCG@10 on every judged query. WANDS gains are Exact 1, Partial 0.5 and Irrelevant 0. ESCI gains are those of its ranking task: E (exact) 1, S (substitute) 0.1, C (complement) 0.01 and I (irrelevant) 0. Products nobody judged count 0.
- **Latency.** Text search over the 480 queries, plus four listings that filter, sort and count a facet.

Both engines get the same products and the same fields. The product name is `title`, which both engines count twice. The description is the document text. In WANDS the features, class and category are searched as text, class and category are also keywords for filters and facets, and the ratings and review counts are numbers. In ESCI the bullet points, brand and color are searched as text, and brand and color are also keywords. Elasticsearch searches with a `multi_match` of type `most_fields` over the same five fields, with the name boosted 2, and its default `standard` analyzer. Loci searches with its defaults. Neither engine is tuned.

## Run it

```sh
# WANDS: download product.csv, query.csv and label.csv from https://github.com/wayfair/WANDS/tree/main/dataset
# ESCI: download shopping_queries_dataset_products.parquet and shopping_queries_dataset_examples.parquet
#   from https://github.com/amazon-science/esci-data/tree/main/shopping_queries_dataset
docker run -d --name catalog-es -p 127.0.0.1:9200:9200 -e discovery.type=single-node \
  -e xpack.security.enabled=false -e ES_JAVA_OPTS="-Xms4g -Xmx4g" \
  docker.elastic.co/elasticsearch/elasticsearch:8.19.25
loci catalog-bench --dataset wands/ --db runs/catalog-wands/loci.sqlite \
  --elastic-url http://127.0.0.1:9200/ --rounds 3 --out runs/catalog-wands/report.json
loci catalog-bench --dataset esci/ --db runs/catalog-esci/loci.sqlite \
  --elastic-url http://127.0.0.1:9200/ --rounds 1 --out runs/catalog-esci/report.json
```

The dataset is recognized by its files, and each one gets its own index, `wands` or `esci`, in both engines.

The command loads each index when it is missing, streaming the products to both engines in batches of 1,000, and merges the Elasticsearch index to one segment. It scores one pass over the queries, then times `--rounds` more passes. Each listing runs `20 × rounds` times on each engine. The report also checks whether both engines return the same total and the same first 100 facet buckets for every listing.

## WANDS results

Run on 2026-12-22 with Elasticsearch 8.19.25 on Windows 11 (16 CPUs). Elasticsearch ran in a Docker Desktop VM with a 4 GB heap. Loci ran in process on the host, while Elasticsearch was reached over HTTP. Elasticsearch's own `took` therefore appears beside its wall time; `took` leaves out the HTTP round trip.

| Relevance | Loci | Elasticsearch |
| --- | ---: | ---: |
| nDCG@10 | 0.689 | 0.697 |
| Top 10 judged Exact | 36.4% | 33.2% |
| Top 10 with no judgement | 19.3% | 13.0% |

Loci minus Elasticsearch nDCG@10 is −0.008, with a 95% paired bootstrap interval of −0.029 to +0.012: no significant difference. These figures were measured again after words with and without accents became one word; the latencies below are from before. Loci's top 10 holds more unjudged products, which count as misses, so its true figure can only be higher than measured.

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

## ESCI results

Run on 2026-12-22 on the same machine and Elasticsearch, with one timed pass over the 8,956 queries.

| Relevance | Loci | Elasticsearch |
| --- | ---: | ---: |
| nDCG@10 | 0.229 | 0.191 |
| Top 10 judged E | 14.6% | 12.2% |
| Top 10 with no judgement | 74.7% | 78.6% |

Loci minus Elasticsearch nDCG@10 is +0.039, with a 95% paired bootstrap interval of +0.035 to +0.042: Loci ranks better. ESCI judges about 20 products per query, chosen from what Amazon's own search returned, so three quarters of either engine's top 10 is unjudged and counts as a miss. The figures are lower than reranking studies on ESCI report, because those rank only the judged products.

| Latency, p50 / p95 ms | Loci | Elasticsearch wall | Elasticsearch `took` |
| --- | ---: | ---: | ---: |
| Text search, top 10, 8,956 queries | 19 / 204 | 11 / 95 | 10 / 93 |
| Amazon Basics by ID, color facet (2,652 matches) | 170 / 181 | 6.2 / 7.5 | 3 / 4 |
| All products by ID, offset 5,000, brand facet | 279 / 292 | 163 / 174 | 134 / 142 |
| "usb c cable", top 20, brand facet | 375 / 390 | 77 / 81 | 50 / 53 |

Loci's text search p99 is 486 ms, against 132 ms. Its five slowest queries took 4 to 62 seconds each. Four hold words with accents, such as "pokémon cards black and white", and the fifth is a question of eight words whose borrowed words have accents. Those searches fell back to reading every match, which on 1.2 million products takes seconds.

They now score from postings like every other search. Timed once each on the same database, the slowest of the five went from 62 s to 0.54 s, "pokémon cards black and white" from 36 s to 0.13 s, and the slowest of the 47 queries with a non-ASCII character took 0.40 s. The tables above are from before this change: the full ESCI run has not been repeated since.

"usb c cable" matches 88,121 products in Loci and 86,067 in Elasticsearch, so their brand facets differ. The two split text into words differently: Elasticsearch's `standard` analyzer follows Unicode word boundaries, while Loci splits at every character that is not a letter or digit. Which products account for the difference has not been traced.

Loading took 2,025 s for Loci and 194 s for Elasticsearch. Loci's database is 7.3 GB, against 1.4 GB for Elasticsearch's index: Loci stores each product's JSON uncompressed (1.5 GB), SQLite's full-text index keeps a second copy of the text, and the postings take 0.3 GB.

### Through the HTTP search call

The benchmark times the search engine itself. The HTTP API makes one more call around it, which issues the cursor for the next page. Timed on the ESCI catalog in process, without HTTP itself, twice per search:

| Search, first page of 10 | Matches | Engine | With its cursor | With its cursor, before |
| --- | ---: | ---: | ---: | ---: |
| "usb c cable" | 88,149 | 13 ms | 12, 13 ms | 11,594, 2,055 ms |
| "pokémon cards black and white" | 100,000 (limit) | 100 ms | 107, 105 ms | 11,872, 2,504 ms |
| "red dress" | 100,000 (limit) | 14 ms | 14, 15 ms | 10,179, 2,248 ms |
| "iphone 12 case" | 100,000 (limit) | 19 ms | 20, 22 ms | 7,657, 2,291 ms |

Before, each of these searches loaded every match and stored the whole result for paging. Now the cursor stores the request, and writes keep the old copies of the documents they change while a cursor is live. With 200 live cursors, rewriting 100 products took 43 ms, against 47 ms with none. The second page of "red dress" took 18 ms when nothing had changed, 119 ms after 101 products had, and 470 ms after 951.

### Earlier runs

Before scored postings, Loci found each word's matches in SQLite's full-text index and read products in order of a bound on their score. On 2026-12-21 that gave text search 19 ms at p50, 56 ms at p95 and 90 ms at p99, and "wood coffee table" with its facet 71 ms. Its nDCG@10 was 0.6880, because the full-text index splits a few non-ASCII words differently from Loci's scoring; postings split words as scoring does, so they give the same 0.6884 as reading every match.

Earlier that day, before per-product counts were added, the bounded path gave text search 18.8 ms at p50, 79 ms at p95 and 131 ms at p99, and "wood coffee table" with its facet 99 ms. Relevance did not change.

The first run of this benchmark, on 2026-12-21, read and scored every match of any query word. Text search took 215 ms at p50, 936 ms at p95 and 1.4 s at p99, and "wood coffee table" with its facet took 567 ms. Its nDCG@10 was 0.6884.
