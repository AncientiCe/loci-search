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

Run on 2026-12-22 at commit 1c1c716 with Elasticsearch 8.19.25 on Windows 11 (16 CPUs). Elasticsearch ran in a Docker Desktop VM with a 4 GB heap. Loci ran in process on the host, while Elasticsearch was reached over HTTP. Elasticsearch's own `took` therefore appears beside its wall time; `took` leaves out the HTTP round trip.

| Relevance | Loci | Elasticsearch |
| --- | ---: | ---: |
| nDCG@10 | 0.689 | 0.697 |
| Top 10 judged Exact | 36.4% | 33.2% |
| Top 10 with no judgement | 19.3% | 13.0% |

Loci minus Elasticsearch nDCG@10 is −0.008, with a 95% paired bootstrap interval of −0.029 to +0.012: no significant difference. Loci's top 10 holds more unjudged products, which count as misses, so its true figure can only be higher than measured.

| Latency, p50 / p95 ms | Loci | Elasticsearch wall | Elasticsearch `took` |
| --- | ---: | ---: | ---: |
| Text search, top 10, 480 queries | 1.8 / 4.9 | 2.4 / 3.9 | 1 / 2 |
| Area Rugs by rating, category facet (1,316 matches) | 7.2 / 8.1 | 3.2 / 5.3 | 1 / 3 |
| Rating ≥ 4.5 by reviews, class facet (28,399 matches) | 7.7 / 8.8 | 8.1 / 11.6 | 4 / 7 |
| All products by rating count, offset 5,000, class facet | 1.6 / 1.9 | 18.8 / 26.7 | 15 / 22 |
| "wood coffee table", top 20, class facet (22,223 matches) | 3.8 / 4.3 | 6.1 / 7.0 | 3 / 4 |

All four listings return the same totals and facet counts on both engines. Loci's text search p99 is 7.2 ms, against 4.8 ms for Elasticsearch.

Loci matches Elasticsearch on relevance and is close to it on speed. Elasticsearch's wall time includes an HTTP round trip that Loci's does not, so where the two are close, compare with `took` as well:

- **Text search was close at p50 and 1.5 times slower at p99.** The table is from before [text scoring got faster](#text-scoring). Loci keeps scored postings: for every word, the documents holding it with the word's weighted frequency in each, updated on every write. A search reads its words' postings, scores every match from them, and reads only the page's products. Elasticsearch also skips postings blocks that cannot reach the top 10; Loci scores every match, which keeps its totals exact.
- **The deep page is about 10 times faster, and the text search with a facet is on par.** Facets over many matches are counted from [columns](#facet-counting).
- **The small filtered listing was about twice as slow.** Loci decoded its sort field from each matching product. It has [got faster](#small-filtered-listings) since.

Building the indexes, in an earlier run, took 38 s for Loci and 8.5 s for Elasticsearch, including its merge to one segment. Without postings, Loci took 25 s on the same day, and its database was 483 MB instead of 503 MB.

## ESCI results

Run on 2026-12-22 on the same machine and Elasticsearch, with one timed pass over the 8,956 queries. The run used commit 1c1c716 and indexes loaded earlier that day.

| Relevance | Loci | Elasticsearch |
| --- | ---: | ---: |
| nDCG@10 | 0.229 | 0.191 |
| Top 10 judged E | 14.7% | 12.2% |
| Top 10 with no judgement | 74.7% | 78.6% |

Loci minus Elasticsearch nDCG@10 is +0.039, with a 95% paired bootstrap interval of +0.035 to +0.042: Loci ranks better. ESCI judges about 20 products per query, chosen from what Amazon's own search returned, so three quarters of either engine's top 10 is unjudged and counts as a miss. The figures are lower than reranking studies on ESCI report, because those rank only the judged products.

| Latency, p50 / p95 ms | Loci | Elasticsearch wall | Elasticsearch `took` |
| --- | ---: | ---: | ---: |
| Text search, top 10, 8,956 queries | 11 / 103 | 8.4 / 65 | 7 / 64 |
| Amazon Basics by ID, color facet (2,652 matches) | 20 / 20 | 4.9 / 5.7 | 2 / 3 |
| All products by ID, offset 5,000, brand facet | 65 / 71 | 125 / 136 | 104 / 115 |
| "usb c cable", top 20, brand facet | 40 / 43 | 57 / 62 | 38 / 41 |

Loci's text search p99 is 235 ms, against 91 ms, and its slowest query took 0.57 s, against 0.21 s.

Two earlier runs that day used older code. The first, before words with and without accents became one word, gave Loci's text search 19 ms at p50 and 486 ms at p99, and its slowest query took 62 s. The second, before facets were counted from documents and columns, gave the three listings 106, 162 and 225 ms, against 6.8, 118 and 56 ms for Elasticsearch. Relevance was the same in the last two runs. Text search has [got faster](#text-scoring) since the last one.

"usb c cable" matches 88,149 products in Loci and 86,067 in Elasticsearch, so their brand facets differ. The two split text into words differently: Elasticsearch's `standard` analyzer follows Unicode word boundaries, while Loci splits at every character that is not a letter or digit. Which products account for the difference has not been traced.

Loading took 2,025 s for Loci and 194 s for Elasticsearch. Load time and size are from the earlier run and were not measured again. Loci's database was 7.3 GB, against 1.4 GB for Elasticsearch's index: Loci stores each product's JSON uncompressed (1.5 GB), SQLite's full-text index keeps a second copy of the text, and the postings take 0.3 GB.

### Facet counting

How facets are counted changed twice on 2026-12-22. First, a facet over few matches began to be counted from the matching documents, and a larger one by an in-memory check of the field index. Then keyword, boolean and integer fields got columns, which hold each document's values as small numbers by row ID, and larger facets are now counted from those. The same listings, timed in process on the same databases, median of 11, with identical pages and counts:

| Listing | Matches | Before | From documents | With columns |
| --- | ---: | ---: | ---: | ---: |
| ESCI, Amazon Basics by ID, color facet | 2,652 | 105 ms | 20 ms | 21 ms |
| ESCI, all products by ID, offset 5,000, brand facet | 1,215,854 | 158 ms | 149 ms | 61 ms |
| ESCI, "usb c cable", brand facet | 88,149 | 223 ms | 122 ms | 39 ms |
| ESCI, "pokemon", brand facet | 1,592 | 130 ms | 5.8 ms | 5.6 ms |
| ESCI, Nike, color and brand facets | 6,160 | 245 ms | 38 ms | 39 ms |
| ESCI, color Black, brand facet | 125,446 | 233 ms | 146 ms | 56 ms |
| ESCI, "red dress", brand and color facets | 100,000 (limit) | 1,006 ms | 378 ms | 233 ms |
| WANDS, Area Rugs by rating, category facet | 1,316 | 15 ms | 13 ms | 7.5 ms |
| WANDS, rating ≥ 4.5 by reviews, class facet | 28,399 | 14 ms | 12 ms | 8.3 ms |
| WANDS, all products by rating count, offset 5,000, class facet | 42,994 | 5.3 ms | 5.3 ms | 2.2 ms |
| WANDS, "wood coffee table", class facet | 22,223 | 14 ms | 8.4 ms | 4.5 ms |

These were timed without Elasticsearch running. ESCI's two columns take about 19 MB. Loading its first 50,000 products took 21.9 s with columns and 21.0 s without, and the database was 297 MB instead of 295 MB. Adding one product took 17 ms either way, and changing the color of 100 took 66 ms, against 65 ms.

### Small filtered listings

Listings of up to a few thousand matches were timed again after two changes. A page now walks its sort index until it is full, when that is likely to be quicker than reading every match, and a facet reads only the column blocks and values its matches use. Loci was timed alone and in process, on the same databases as above: the median of 31 runs, with a new connection each time. Old and new code returned identical pages, totals and facets.

| Listing, first 20 | Matches | Before | After |
| --- | ---: | ---: | ---: |
| ESCI, Amazon Basics by ID, color facet | 2,652 | 20 ms | 9.5 ms |
| ESCI, Amazon Basics by ID | 2,652 | 9.0 ms | 5.1 ms |
| ESCI, Amazon Basics by title | 2,652 | 13.4 ms | 15.8 ms |
| ESCI, Nike by ID, color and brand facets | 6,160 | 38 ms | 14 ms |
| ESCI, brands starting with "Ama" by ID, color facet | 9,509 | 30 ms | 13 ms |
| ESCI, "pokemon", brand facet | 1,592 | 5.2 ms | 3.0 ms |
| WANDS, Area Rugs by rating, category facet | 1,316 | 7.8 ms | 4.4 ms |
| WANDS, Area Rugs by title | 1,316 | 7.5 ms | 1.7 ms |
| WANDS, Area Rugs by rating and reviews, offset 500 | 1,316 | 6.9 ms | 7.6 ms |

In the run above, Elasticsearch took 4.9 ms for the first of these and 3.2 ms for the Area Rugs facet listing, over HTTP. It was not running for this one. Amazon Basics by title got slower because its products come late in title order: the walk is given up, and every match is read after all.

The two new indexes cost little to keep. Loading ESCI's first 50,000 products took 20.4 s with them and 19.8 s without (means of three runs), and the database was 299 MB instead of 297 MB. Adding one product took 17 ms either way.

### Through the HTTP search call

The benchmark times the search engine itself. The HTTP API makes one more call around it, which issues the cursor for the next page. Timed on the ESCI catalog in process, without HTTP itself, twice per search:

| Search, first page of 10 | Matches | Engine | With its cursor | With its cursor, before |
| --- | ---: | ---: | ---: | ---: |
| "usb c cable" | 88,149 | 13 ms | 12, 13 ms | 11,594, 2,055 ms |
| "pokémon cards black and white" | 100,000 (limit) | 100 ms | 107, 105 ms | 11,872, 2,504 ms |
| "red dress" | 100,000 (limit) | 14 ms | 14, 15 ms | 10,179, 2,248 ms |
| "iphone 12 case" | 100,000 (limit) | 19 ms | 20, 22 ms | 7,657, 2,291 ms |

Before, each of these searches loaded every match and stored the whole result for paging. Now the cursor stores the request, and writes keep the old copies of the documents they change while a cursor is live. With 200 live cursors, rewriting 100 products took 43 ms, against 47 ms with none. The second page of "red dress" took 18 ms when nothing had changed, 119 ms after 101 products had, and 470 ms after 951.

### Text scoring

After the runs above, on 2026-12-22, the scoring of matches changed. Loci still scores every match, but it adds the scores up in an array with a slot per product instead of a hash table. It also finds products whose ID or SKU is the search text, and the products a question of eight or more words borrows, from the postings instead of the full-text index. Loci's text search was timed again alone, on the same databases and without Elasticsearch running, with one untimed pass first on WANDS and none on ESCI:

| Text search, ms | p50 | p95 | p99 | Slowest |
| --- | ---: | ---: | ---: | ---: |
| WANDS before | 1.8 | 4.9 | 7.2 | 11 |
| WANDS after | 1.0 | 1.8 | 2.1 | 3.5 |
| ESCI before | 11 | 103 | 235 | 571 |
| ESCI after | 8.0 | 29 | 48 | 123 |

The ESCI pass had five more queries than the 8,956 of the benchmark. The old and new code returned the same pages and totals for the 480 WANDS queries and 752 ESCI queries, so relevance has not changed. Elasticsearch, in the runs above, had a p99 of 4.8 ms on WANDS and 91 ms on ESCI.

### Earlier runs

Before scored postings, Loci found each word's matches in SQLite's full-text index and read products in order of a bound on their score. On 2026-12-21 that gave text search 19 ms at p50, 56 ms at p95 and 90 ms at p99, and "wood coffee table" with its facet 71 ms. Its nDCG@10 was 0.6880, because the full-text index splits a few non-ASCII words differently from Loci's scoring; postings split words as scoring does, so they give the same 0.6884 as reading every match.

Earlier that day, before per-product counts were added, the bounded path gave text search 18.8 ms at p50, 79 ms at p95 and 131 ms at p99, and "wood coffee table" with its facet 99 ms. Relevance did not change.

The first run of this benchmark, on 2026-12-21, read and scored every match of any query word. Text search took 215 ms at p50, 936 ms at p95 and 1.4 s at p99, and "wood coffee table" with its facet took 567 ms. Its nDCG@10 was 0.6884.
