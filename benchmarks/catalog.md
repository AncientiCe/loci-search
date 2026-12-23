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

## Whole catalog: listings, typing, typos and many clients

Run on 2026-12-23 at commit 1c794f9, and with many clients at f971214, with Elasticsearch 8.19.25, on the same machine as the runs below. These two commands go further than `catalog-bench`. The products gain what a shop adds: attributes come from the data, while variant groups, prices, listing dates and stock in four shops are made up from a fixed seed, since no public set has them.

- `loci catalog-compare` generates listings from the products themselves and checks that both engines return the same IDs in the same order, the same totals, groups and facet counts. It then scores judged queries whole, cut off after 1 to 6 letters, and with one or two typos, always against the judgements of the whole query.
- `loci catalog-pressure` asks both engines over HTTP with 1, 4, 8 and 16 clients, with and without steady price and stock changes, and rebuilds the index behind an alias while clients search.

Ranking settings were chosen on WANDS, so ESCI is the held-out test. The raw reports are [WANDS](catalog/wands-compare.json), [ESCI](catalog/esci-compare.json), sorts by language on [WANDS](catalog/wands-sorts.json) and [ESCI](catalog/esci-sorts.json), and [many clients](catalog/wands-pressure.json). [Elasticsearch's index settings, mappings and one request per kind of listing](catalog/elasticsearch.json) are beside them.

**Where Loci wins:** text search at any number of clients, Recall@100 on both sets, whole queries and typos on ESCI, the first letters on WANDS, memory, and the time until a change shows. **Where it loses:** typos on WANDS, most listings with filters, facets or groups, the speed of search as you type, deep pages with several clients, load time, rebuild time and disk size.

### Do listings agree?

Yes: all 1,000 on WANDS and all 300 on ESCI. For two WANDS listings Elasticsearch's `cardinality` estimated the number of groups slightly wrong; counted exactly, it agrees with Loci. Sorts by a language's rules agree too, as [below](#do-sorts-by-a-languages-rules-agree).

The second run of each listing is timed. Loci runs in process here and Elasticsearch over HTTP.

WANDS, 42,994 products:

| Listings | Identical | Loci p50 / p95 / p99 ms | Elasticsearch p50 / p95 / p99 ms |
| --- | ---: | ---: | ---: |
| Deep page | 164 of 164 | 1.9 / 13.7 / 18.3 | 6.1 / 21.8 / 36.0 |
| Faceted | 168 of 168 | 3.1 / 16.5 / 25.2 | 3.4 / 8.6 / 11.6 |
| Filtered | 168 of 168 | 4.0 / 16.6 / 25.8 | 2.2 / 4.7 / 7.0 |
| Grouped | 151 of 151 | 11.9 / 25.3 / 37.1 | 4.4 / 10.1 / 12.3 |
| Multi-select facets | 186 of 186 | 6.8 / 43.9 / 68.0 | 2.5 / 7.0 / 8.6 |
| Nested facets | 163 of 163 | 38.2 / 94.5 / 100.4 | 41.3 / 300.0 / 308.6 |

ESCI, 1,215,854 products:

| Listings | Identical | Loci p50 / p95 / p99 ms | Elasticsearch p50 / p95 / p99 ms |
| --- | ---: | ---: | ---: |
| Deep page | 40 of 40 | 28.7 / 608.1 / 1435.3 | 274.9 / 949.3 / 1213.0 |
| Faceted | 48 of 48 | 78.5 / 683.8 / 3351.5 | 7.7 / 148.9 / 206.5 |
| Filtered | 47 of 47 | 11.4 / 1051.9 / 1953.2 | 2.9 / 40.3 / 50.3 |
| Grouped | 56 of 56 | 239.7 / 796.0 / 3361.0 | 31.6 / 133.2 / 140.1 |
| Multi-select facets | 66 of 66 | 186.4 / 844.3 / 1306.8 | 6.7 / 66.5 / 100.2 |
| Nested facets | 43 of 43 | 85.5 / 574.2 / 950.3 | 16.9 / 219.5 / 468.3 |

### Do sorts by a language's rules agree?

Yes, apart from curly quotes: all 1,000 listings on WANDS and all 300 on ESCI. `loci catalog-sorts` sorts product titles by Danish, German, German phone book, Spanish, Swedish and Japanese rules, and by English with numbers by value. Half the listings are filtered, faceted or grouped as above; the other half are 1,000 products in a row from anywhere in the whole order. WANDS has all its 42,994 products. ESCI has 119,407: the 61,686 English products whose title has a letter or sign outside ASCII, and one in twenty of the rest. Elasticsearch used its `analysis-icu` plugin.

Curly quotes are made straight in the sorted titles, for both engines. Unicode [changed their order in CLDR 43](https://cldr.unicode.org/downloads/cldr-43), so `6”` now sorts with `6"`. Loci follows that. Elasticsearch 8.19's plugin holds ICU 68, from 2020, where each kind of quote has a place of its own. With the quotes left curly, 25 of 60 ESCI listings agreed; in the whole German order the engines disagreed on 366 pairs of neighbours, each with a curly quote in a title.

Loci's slow listings are filters that keep most of the catalog, such as "has a price" or "listed since February". It counts every match. The slowest took 3.4 s on ESCI.

### Ranking

nDCG@10 for the same queries on both engines:

| Queries | Loci | Elasticsearch | Difference, 95% interval | Loci p50 / p99 ms | Elasticsearch p50 / p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| WANDS, whole | 0.689 | 0.697 | −0.028 to +0.012 | 0.6 / 2.0 | 7.0 / 16.7 |
| WANDS, first letter | 0.018 | 0.006 | +0.005 to +0.019 | 10.0 / 20.7 | 5.5 / 7.8 |
| WANDS, first 2 letters | 0.054 | 0.038 | +0.005 to +0.028 | 7.9 / 16.7 | 4.5 / 7.3 |
| WANDS, first 3 letters | 0.165 | 0.137 | +0.013 to +0.044 | 7.5 / 15.3 | 4.2 / 7.4 |
| WANDS, first 4 letters | 0.242 | 0.226 | +0.001 to +0.032 | 7.2 / 14.9 | 4.0 / 6.6 |
| WANDS, first 5 letters | 0.276 | 0.258 | +0.001 to +0.036 | 7.7 / 18.6 | 4.0 / 9.4 |
| WANDS, first 6 letters | 0.310 | 0.290 | +0.001 to +0.037 | 8.3 / 19.4 | 4.4 / 9.3 |
| WANDS, one typo | 0.676 | 0.715 | −0.061 to −0.018 | 9.6 / 31.8 | 17.8 / 46.7 |
| WANDS, two typos | 0.657 | 0.686 | −0.049 to −0.008 | 10.3 / 30.7 | 17.4 / 43.2 |
| ESCI, whole | 0.241 | 0.201 | +0.029 to +0.051 | 5.8 / 40.9 | 18.2 / 211.0 |
| ESCI, first letter | 0.000 | 0.000 | +0.000 to +0.000 | 250.2 / 609.5 | 41.5 / 98.2 |
| ESCI, first 2 letters | 0.000 | 0.000 | −0.001 to +0.001 | 179.9 / 465.4 | 10.9 / 81.9 |
| ESCI, first 3 letters | 0.007 | 0.007 | −0.003 to +0.002 | 162.6 / 456.0 | 6.1 / 103.6 |
| ESCI, first 4 letters | 0.022 | 0.022 | −0.003 to +0.005 | 163.2 / 455.2 | 6.6 / 101.1 |
| ESCI, first 5 letters | 0.035 | 0.032 | −0.001 to +0.008 | 171.5 / 555.8 | 8.0 / 119.1 |
| ESCI, first 6 letters | 0.047 | 0.043 | −0.002 to +0.011 | 178.8 / 572.9 | 9.2 / 115.7 |
| ESCI, one typo | 0.218 | 0.172 | +0.034 to +0.058 | 90.6 / 256.9 | 67.9 / 334.3 |
| ESCI, two typos | 0.199 | 0.163 | +0.026 to +0.047 | 95.3 / 260.1 | 65.8 / 319.5 |

On WANDS, Loci is significantly worse with typos. Everywhere else it is better or not significantly different. One typed letter says too little on ESCI for either engine to find a judged product.

One random typo per query makes these scores move between runs. With five drawn per query, WANDS gives 0.676 against 0.707 for one typo (interval −0.050 to −0.013) and 0.660 against 0.684 for two (−0.043 to −0.009). Elasticsearch's lead comes from its fuzzy search also matching other endings and near spellings of words that are spelled right: on WANDS that lifts even correct queries from 0.696 to 0.715. Loci with other endings counted at half weight gained 0.008 to 0.014 on WANDS, but lost 0.012 to 0.014 on ESCI, where the same habit takes Elasticsearch from 0.201 to 0.174 on correct queries. So Loci does not do it.

Recall@100 of the products judged Exact or E, for whole queries: WANDS 0.658 against 0.611 (+0.028 to +0.068, 379 queries), ESCI 0.469 against 0.414 (+0.043 to +0.067, 996 queries).

### Many clients

WANDS over HTTP: searches per second, with p50 / p95 / p99 ms. Each cell ran three seconds. Under writes, each engine also changed the price and stock of 200 products a second.

| Queries | Writes | Engine | 1 client | 4 clients | 8 clients | 16 clients |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Text | no | Loci | 669/s (1.4 / 2.3 / 2.8) | 2,124/s (1.8 / 3.0 / 3.6) | 3,684/s (2.1 / 3.6 / 4.5) | 5,261/s (2.9 / 5.4 / 7.1) |
| Text | no | Elasticsearch | 247/s (3.7 / 7.9 / 11.4) | 972/s (3.7 / 8.3 / 11.9) | 1,635/s (4.4 / 10.1 / 14.6) | 2,282/s (6.0 / 14.8 / 20.6) |
| Text | yes | Loci | 593/s (1.6 / 2.6 / 3.2) | 1,901/s (2.0 / 3.3 / 4.1) | 3,042/s (2.4 / 4.4 / 5.6) | 3,442/s (4.2 / 8.6 / 11.2) |
| Text | yes | Elasticsearch | 145/s (6.2 / 13.1 / 17.0) | 517/s (6.9 / 14.4 / 18.8) | 1,059/s (6.6 / 14.9 / 20.3) | 1,932/s (6.9 / 17.4 / 23.9) |
| Typos | no | Loci | 85/s (10.6 / 26.6 / 36.8) | 225/s (16.4 / 35.5 / 59.1) | 401/s (18.4 / 38.9 / 65.2) | 609/s (24.2 / 53.6 / 85.2) |
| Typos | no | Elasticsearch | 59/s (16.1 / 30.6 / 45.0) | 235/s (15.7 / 31.4 / 44.7) | 429/s (17.2 / 35.5 / 49.2) | 627/s (23.3 / 50.1 / 62.6) |
| Typos | yes | Loci | 69/s (12.3 / 31.0 / 44.1) | 215/s (16.5 / 35.9 / 58.9) | 380/s (18.9 / 41.3 / 66.1) | 523/s (27.1 / 61.6 / 93.5) |
| Typos | yes | Elasticsearch | 45/s (20.5 / 38.0 / 55.0) | 171/s (20.7 / 44.2 / 60.7) | 338/s (21.1 / 43.1 / 58.5) | 465/s (30.9 / 62.9 / 81.4) |
| Typing | no | Loci | 116/s (8.3 / 16.2 / 21.3) | 285/s (13.9 / 25.9 / 31.7) | 459/s (17.0 / 32.4 / 39.6) | 585/s (26.9 / 51.9 / 60.5) |
| Typing | no | Elasticsearch | 516/s (1.7 / 3.6 / 5.4) | 1,970/s (1.7 / 3.7 / 5.7) | 3,259/s (2.1 / 4.5 / 6.8) | 4,011/s (3.6 / 7.2 / 10.1) |
| Typing | yes | Loci | 95/s (9.9 / 21.5 / 27.4) | 272/s (14.0 / 26.4 / 35.4) | 436/s (17.6 / 33.4 / 40.5) | 540/s (28.5 / 55.5 / 73.4) |
| Typing | yes | Elasticsearch | 315/s (2.7 / 5.4 / 7.7) | 1,037/s (3.3 / 6.5 / 9.0) | 2,082/s (3.2 / 7.0 / 10.1) | 3,424/s (4.0 / 8.5 / 12.0) |
| Filtered | no | Loci | 55/s (6.1 / 77.0 / 86.2) | 121/s (10.0 / 151.0 / 168.5) | 171/s (11.0 / 235.4 / 268.8) | 182/s (15.8 / 465.2 / 519.2) |
| Filtered | no | Elasticsearch | 388/s (2.4 / 5.3 / 7.1) | 1,389/s (2.6 / 5.8 / 7.7) | 1,912/s (3.7 / 8.0 / 10.7) | 2,024/s (7.2 / 15.0 / 18.8) |
| Filtered | yes | Loci | 43/s (8.0 / 89.2 / 95.7) | 120/s (9.9 / 148.9 / 166.2) | 169/s (11.8 / 234.6 / 269.8) | 177/s (19.9 / 448.9 / 499.7) |
| Filtered | yes | Elasticsearch | 346/s (2.5 / 5.8 / 7.5) | 1,264/s (2.7 / 6.3 / 8.3) | 1,681/s (4.1 / 9.0 / 11.4) | 1,849/s (7.7 / 15.8 / 20.0) |
| Faceted | no | Loci | 123/s (5.8 / 20.3 / 27.8) | 335/s (8.3 / 30.9 / 43.4) | 585/s (9.9 / 34.7 / 45.4) | 800/s (14.8 / 50.6 / 68.1) |
| Faceted | no | Elasticsearch | 226/s (3.8 / 8.7 / 11.5) | 877/s (3.9 / 9.4 / 12.2) | 1,380/s (5.1 / 11.9 / 15.1) | 1,637/s (8.9 / 19.0 / 24.1) |
| Faceted | yes | Loci | 100/s (7.0 / 24.2 / 31.3) | 307/s (9.1 / 32.5 / 43.4) | 509/s (11.3 / 38.7 / 51.3) | 659/s (18.3 / 55.9 / 73.9) |
| Faceted | yes | Elasticsearch | 203/s (4.1 / 9.3 / 12.2) | 787/s (4.3 / 9.9 / 12.8) | 1,219/s (5.6 / 13.0 / 16.5) | 1,465/s (9.7 / 20.4 / 26.2) |
| Multi-select facets | no | Loci | 89/s (7.0 / 35.0 / 57.5) | 234/s (10.2 / 49.3 / 105.0) | 440/s (10.9 / 52.3 / 110.5) | 706/s (13.7 / 64.0 / 125.6) |
| Multi-select facets | no | Elasticsearch | 376/s (1.9 / 6.4 / 7.4) | 1,473/s (1.9 / 6.4 / 8.1) | 2,425/s (2.4 / 7.9 / 10.7) | 3,091/s (4.2 / 11.7 / 15.7) |
| Multi-select facets | yes | Loci | 74/s (8.2 / 37.0 / 70.2) | 226/s (10.5 / 50.2 / 88.2) | 414/s (11.6 / 56.4 / 112.5) | 612/s (17.2 / 70.9 / 131.1) |
| Multi-select facets | yes | Elasticsearch | 301/s (2.5 / 7.2 / 9.3) | 1,193/s (2.5 / 7.2 / 9.4) | 2,055/s (2.9 / 8.6 / 12.1) | 2,504/s (5.1 / 13.6 / 18.6) |
| Nested facets | no | Loci | 15/s (47.1 / 178.4 / 198.8) | 41/s (70.6 / 254.1 / 270.2) | 60/s (94.5 / 317.3 / 393.8) | 76/s (183.5 / 417.4 / 507.8) |
| Nested facets | no | Elasticsearch | 13/s (15.0 / 264.0 / 265.3) | 56/s (18.5 / 271.8 / 293.9) | 88/s (25.1 / 307.3 / 341.1) | 122/s (37.0 / 454.5 / 479.0) |
| Nested facets | yes | Loci | 13/s (46.8 / 190.1 / 197.7) | 40/s (72.4 / 260.2 / 278.6) | 59/s (101.1 / 333.8 / 382.7) | 67/s (216.7 / 479.1 / 575.7) |
| Nested facets | yes | Elasticsearch | 12/s (22.6 / 283.6 / 283.9) | 52/s (22.1 / 279.3 / 297.5) | 83/s (30.4 / 318.3 / 338.7) | 101/s (48.7 / 475.9 / 531.3) |
| Grouped | no | Loci | 35/s (18.2 / 90.8 / 101.0) | 84/s (32.8 / 156.4 / 182.4) | 117/s (43.5 / 240.9 / 275.2) | 132/s (64.2 / 443.0 / 522.7) |
| Grouped | no | Elasticsearch | 199/s (4.5 / 10.4 / 12.3) | 702/s (5.0 / 11.9 / 14.0) | 1,039/s (6.9 / 16.1 / 19.7) | 1,240/s (11.7 / 26.1 / 35.1) |
| Grouped | yes | Loci | 31/s (20.7 / 100.3 / 116.4) | 82/s (32.9 / 164.2 / 184.2) | 113/s (43.8 / 243.6 / 288.6) | 125/s (68.0 / 453.3 / 541.2) |
| Grouped | yes | Elasticsearch | 171/s (4.9 / 11.6 / 14.1) | 554/s (6.2 / 14.8 / 18.9) | 766/s (9.0 / 21.3 / 29.7) | 938/s (14.7 / 36.2 / 47.5) |
| Deep page | no | Loci | 97/s (3.5 / 52.9 / 86.9) | 238/s (5.1 / 92.3 / 156.0) | 342/s (6.0 / 145.9 / 241.4) | 375/s (8.0 / 285.1 / 491.1) |
| Deep page | no | Elasticsearch | 117/s (6.4 / 24.2 / 35.1) | 451/s (6.6 / 25.0 / 36.0) | 771/s (7.7 / 29.8 / 45.7) | 999/s (12.4 / 44.7 / 68.2) |
| Deep page | yes | Loci | 80/s (4.4 / 58.6 / 103.6) | 230/s (5.3 / 94.5 / 153.7) | 329/s (6.4 / 145.9 / 242.3) | 356/s (10.2 / 280.6 / 489.4) |
| Deep page | yes | Elasticsearch | 117/s (6.3 / 24.4 / 34.3) | 436/s (6.6 / 24.9 / 37.9) | 722/s (8.0 / 30.6 / 47.4) | 932/s (12.7 / 45.7 / 66.2) |

At 16 clients Loci answers 2.3 times as many text searches as Elasticsearch, about as many with a typo, and 11 times fewer filtered listings. The clients shared the machine with both servers. Beyond 8 clients Loci's filtered, grouped and deep pages gain little. An earlier run the same day gave Loci 6,595 text searches a second at 16 clients and a rebuild of 282 s, so expect differences of a quarter between runs.

| | Loci | Elasticsearch |
| --- | ---: | ---: |
| Stock change until a filtered listing shows it, p50 / p99 | 8.4 / 44.1 ms | 1,022 / 1,075 ms |
| Rebuild behind an alias, four clients searching | 386 s | 25 s |
| Searches during the rebuild, p50 / p95 / p99 | 4.7 / 65.8 / 164.8 ms | 4.3 / 11.3 / 15.2 ms |
| Failed searches during the rebuild | 0 of 96,835 | 0 of 20,255 |
| Loading WANDS, nothing else running | 81 s | not measured |
| Loading ESCI, nothing else running | 1,407 s | 230 s |
| WANDS on disk | 1.27 GB | 0.15 GB |
| ESCI on disk | 8.9 GB | 1.7 GB |
| Memory after the run, peak | 129 MB, 810 MB | 5.5 GB (4 GB heap) |

Elasticsearch shows a change at its next refresh, once a second by default. Its memory is mostly the heap this benchmark gives it. Its ESCI load is from a run earlier that night, on the same data. Loci loads slowly because a batch rewrites an index page for almost every word in it.

The first run of `catalog-pressure` found faults that a single client never met, all fixed before these figures. Every search with more results than its page waited for the disk to save its cursor, so Loci answered about 65 text searches a second however many clients asked. A request that found all workers busy was refused at once. During a rebuild four searches failed because writes took too long, and SQLite's log reached 4.3 GB.

```sh
loci catalog-compare --dataset wands/ --db runs/wands/catalog.sqlite \
  --elastic-url http://127.0.0.1:9200/ --listings 1000 --out runs/wands/compare.json
# Elasticsearch needs its analysis-icu plugin for this one.
loci catalog-sorts --dataset wands/ --db runs/wands/sorts.sqlite \
  --elastic-url http://127.0.0.1:9200/ --listings 1000 --out runs/wands/sorts.json
# catalog-pressure changes the catalog and leaves the rebuilt index in it: serve a copy.
loci serve --bind 127.0.0.1:7717 --data runs/wands &
loci catalog-pressure --dataset wands/ --db runs/wands/catalog.sqlite --loci-url http://127.0.0.1:7717 \
  --elastic-url http://127.0.0.1:9200 --rebuild --out runs/wands/pressure.json
```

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
