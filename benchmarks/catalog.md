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

Run on 2026-12-21 with Elasticsearch 8.19.25 on Windows 11 (16 CPUs). Elasticsearch ran in a Docker Desktop VM with a 4 GB heap. Loci ran in process on the host, while Elasticsearch was reached over HTTP. Elasticsearch's own `took` therefore appears beside its wall time; `took` leaves out the HTTP round trip.

| Relevance | Loci | Elasticsearch |
| --- | ---: | ---: |
| nDCG@10 | 0.688 | 0.697 |
| Top 10 judged Exact | 36.2% | 33.2% |
| Top 10 with no judgement | 19.3% | 13.0% |

Loci minus Elasticsearch nDCG@10 is −0.008, with a 95% paired bootstrap interval of −0.029 to +0.012: no significant difference. Loci's top 10 holds more unjudged products, which count as misses, so its true figure can only be higher than measured.

| Latency, p50 / p95 ms | Loci | Elasticsearch wall | Elasticsearch `took` |
| --- | ---: | ---: | ---: |
| Text search, top 10, 480 queries | 215 / 936 | 3.2 / 5.0 | 2 / 3 |
| Area Rugs by rating, category facet (1,316 matches) | 18 / 22 | 3.2 / 4.7 | 1 / 2 |
| Rating ≥ 4.5 by reviews, class facet (28,399 matches) | 19 / 22 | 8.1 / 11.4 | 4 / 6 |
| All products by rating count, offset 5,000, class facet | 10 / 12 | 13.4 / 19.0 | 8 / 12 |
| "wood coffee table", top 20, class facet (22,223 matches) | 567 / 684 | 7.8 / 8.7 | 4 / 5 |

All four listings return the same totals and facet counts on both engines.

Loci matches Elasticsearch on relevance. It is slower everywhere except the deep page:

- **Text search is about 70 times slower.** Loci matches any query word, then reads and scores every matching document. "wood coffee table" matches 22,223 of the 42,994 products. Elasticsearch scores postings and stops at the top 10.
- **Filtered listings are 2 to 6 times slower.** They are answered from the field indexes rather than by a scan.

Building the indexes took 13.3 s for Loci and 8.5 s for Elasticsearch, including its merge to one segment.
