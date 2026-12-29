# Task 6 — Retrieval evaluation and error analysis

Variant D ranked the most relevant articles closer to the top on average. It also handled the three queries with time or place constraints and no search terms. Those queries explain the overall advantage in binary precision and MAP. On queries with text, A retrieved more relevant articles near the top under the binary definition, while D scored higher on graded relevance.

## Evaluation protocol

The index contained 21,578 Reuters articles. For each of 15 test queries, we pooled the top 20 results from each of four variants and removed duplicate article IDs within that query. The 1,200 result positions yielded 582 distinct query–article pairs. Each pair shared a single judgment across all variants.

The run used weights selected on three training queries. D assigned 0.35 to BM25, 0.25 to semantic similarity, 0.20 to time and 0.20 to place. The temporal and geographic decay scales were 4 days and 300 km. Each variant normalized its active weights. These settings remained fixed during test evaluation.

| Variant | Signals | Precision@10 | MAP | nDCG@10 |
|---|---|---:|---:|---:|
| A | BM25 | 80.00% | 66.43% | 52.23% |
| B | BM25 and semantic similarity | 82.00% | 70.24% | 55.37% |
| C | BM25, time and place | 88.00% | 68.18% | 79.64% |
| D | All four signals | **96.00%** | **74.51%** | **86.54%** |

Each query has equal weight. Precision@10 and AP count grades 1 (partial) and 2 (full) as relevant. A Precision@10 of 96% therefore means that 144 of the 150 top-ten positions received at least partial credit. AP uses the full ranks of the pooled relevant articles and assigns zero gain to unjudged articles outside the pool. nDCG@10 gives more credit to fully relevant results near the top.

## Where D gained and lost against A

Across all 15 queries, D improved Precision@10 by 16.00 percentage points, MAP by 8.08 points and nDCG@10 by 34.31 points. D improved nDCG@10 on 11 queries and tied on four. AP rose on six and fell on nine.

Q5 (London on 15 June), Q14 (April) and Q15 (Germany) contain no text. A and B had no active signals and broke ties by numeric article ID. D could use the requested date or place. These three queries account for every Precision@10 win by D over A. On Q3 and Q8, D lost one and two relevant top-ten positions respectively.

| Diagnostic subset | Precision@10 | MAP | nDCG@10 |
|---|---:|---:|---:|
| A on the 12 queries with text | 97.50% | 82.29% | 64.27% |
| D on the same 12 queries | 95.00% | 69.52% | 83.17% |

The subset keeps the original rankings and judgments. It helps explain the full 15-query result. D gained 18.90 points in graded ranking quality on text queries while losing 2.50 points in binary precision and 12.77 points in MAP. A system can move highly relevant items upward while pushing some partly relevant items further down. The metrics reward those changes differently.

## Three ranking failures

These are the three lowest nDCG@10 scores for D. Each case illustrates a remaining failure even where D improved on A. Article numbers are Reuters NEWIDs.

| Query | Precision@10 A → D | AP A → D | nDCG@10 A → D |
|---|---:|---:|---:|
| Q6 · Coffee prices, March 1987, Brazil | 100% → 100% | 93.40% → 86.47% | 38.44% → 51.07% |
| Q8 · Trade deficit, June 1987, United States | 100% → 80% | 76.47% → 34.39% | 40.74% → 47.04% |
| Q9 · Wheat production, March 1987, Canada | 100% → 100% | 83.69% → 72.27% | 69.44% → 69.44% |

### Q6 — A strong topical match with a weak link to Brazil

D ranked article 977 first. It reports Dutch roasters' views on falling coffee prices in March and received grade 1. Article 1312, ranked fourth, covers prices and the Brazilian Coffee Institute's response to failed quota negotiations. It received grade 2 despite its London dateline. All five of A's first results received grade 1. D placed one full match among its first five, but three partial matches still preceded it.

A useful follow-up would compare the stored geographic point with the countries discussed in the price-related passages of both documents. This would test whether the ranking adequately represents Brazil's role in the story.

### Q8 — Confusing the federal budget deficit with the trade deficit

D ranked article 19660 first. It covers US fiscal policy and federal revenue in June, earning grade 0. Article 18472, at rank five, addresses the US foreign trade gap directly and earned grade 2 despite its Singapore dateline. A's first five results were all partial matches. D found a full match there but also put an irrelevant article first. This helps explain the simultaneous gain in nDCG and drop in precision.

The shared word “deficit” and the US reporting location are plausible contributors. To test this explanation, inspect the text, semantic, time and place scores and the order before and after reranking. A future experiment could test phrase matching for “trade deficit” and “trade gap” on a development set.

### Q9 — Finding wheat production in the wrong country

D promoted article 8179 from A's fourth position to first. Its March forecast concerns Australian wheat acreage and output. Both systems returned only partial matches in their first five positions. Article 3334 reports a March estimate of Canada's wheat crop from Washington and was absent from both top fives. The Washington dateline and the Canadian subject illustrate why the reporting location can be a poor proxy for the country producing a crop.

A follow-up would check which country is associated with the production estimate and compare that with the stored geographic point. Any proposed change should be tested separately on development data.

## Judgment quality and limitations

AI generated draft grades using titles, dates, datelines and selected content passages. The review input omitted ranks and variant names. The reported evaluation used AI-assisted judgments. Independent human verification of every pair was not established. The recorded scores depend on this judgment set. Component scores were unavailable for this analysis, so the proposed mechanisms remain hypotheses.

Q7 deserves particular review. All 28 draft grades were 1, including article 4091, published in March but reporting Danish unemployment for January. Article 12752 reports Danish unemployment for February. Article 11276 reports March unemployment in Norway. If the query targets the month measured, each matches only part of the request. With uniform positive grades, every permutation of ten pooled articles has nDCG@10 of 1.00. That score cannot establish that the system found a full match. Review the time interpretation and the grades consistently across all variants before drawing conclusions from Q7.

The evidence comes from the reported evaluation output, pooled rankings, article text and judgments. No weights were changed for this analysis.
