# Hybrid ranking and evaluation review

The first ten results for Q1 now include four articles graded relevant, up from two.
The fully relevant Bahia article (NEWID 1) stayed first. The reranker can only reorder
the original top 20. All four articles with a positive grade in that window now appear
in the first ten. Six of the ten are still graded unrelated.

## Setup and reproduction

With the project virtual environment active, run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -B -m pytest -q -p no:cacheprovider
```

Restart the API after updating dependencies. The new dependency is
[snowballstemmer](https://pypi.org/project/snowballstemmer/3.0.1/) for Porter stemming.
The ranking change does not require rebuilding the index.

The [saved comparison](ranking-results.json) contains all 15 sets of before and
after IDs and metrics. The grades follow the order of `after_ids`. Each ID is a
Reuters NEWID. The grades are 0 for unrelated, 1 for partial and 2 for full relevance.

To rerun the comparison, use the original pre-change Task 6C pool and its matching
merged judgments. Substitute the actual paths to these local files. The pool
contains course data and stays outside Git. A newly generated pool would already
include the new ranking and cannot serve as the original baseline.

```sh
python -B -X utf8 -m evaluation.compare_reranking --pool data/processed/task6c/pool.json --qrels qrels_merged.json
```

The script reads local files and uses the project's MiniLM model. It prints JSON and
leaves the inputs unchanged. The command does not contact Elasticsearch.

## What changed

The first pass still uses BM25 (40%), semantic similarity (30%), time (15%) and
location (15%), with decay scales of 7 days and 500 km. Missing components are
excluded and the active weights renormalized.

For searches with both text signals, at least two distinct content stems and a
time or place, [the reranker](../src/retrieval/rerank.py) takes a fixed 20 hits.

1. Count distinct query stems present in the title or body. Porter stemming groups
   forms such as “harvest” and “harvesting”. Local tokenization approximates the index analyzer.
2. For partial matches with equal coverage, compare the MiniLM query embedding
   with the headline embedding, using the body if the headline is missing.
3. Combine the first-pass and topical ranks with equal-weight reciprocal rank fusion,
   `1/(60 + original rank) + 1/(60 + topical rank)`. Break ties by original rank.
   The tail stays fixed. When the order changes, the displayed scores are scaled
   to the original window's score range. The original scores are in `_first_pass_score`.

The same logic runs in the [search API path](../src/retrieval/search.py) and the
full-rank evaluation path. The ranking code receives no relevance grades.

## Provisional results for variant D

This is an offline replay using the saved rankings of 21,578 articles. The replay
reorders the first 20 per query and retains the saved ranks below 20 for AP.
No fresh Elasticsearch search was run. Both versions used the same 575 judgments.
Only 25 were user-reviewed. The other 550 are AI suggestions pending human review.

| Version | Mean P@10 | MAP | Mean nDCG@10 |
|---|---:|---:|---:|
| Original | 86.67% | 76.29% | 81.27% |
| First trial with simple plural handling | 89.33% | 78.50% | 83.53% |
| Current Porter version | 88.00% | 77.97% | 83.26% |

The first trial moved the fully relevant Q1 article down to second. Inspecting
the stemming mismatch prompted the Porter change. Q1 informed development, so
these numbers do not establish performance on unseen queries.

| ID | Query | P@10 before → after | AP before → after | nDCG@10 before → after |
|---|---|---:|---:|---:|
| Q1 | cocoa harvest · February 1987 · Brazil | 20.00% → 40.00% | 36.67% → 51.68% | 59.53% → 75.85% |
| Q2 | oil prices OPEC · last week of March 1987 · Persian Gulf | 100.00% → 100.00% | 62.42% → 63.56% | 71.02% → 71.02% |
| Q3 | interest rates · Tokyo | 90.00% → 90.00% | 61.12% → 61.33% | 83.52% → 83.52% |
| Q4 | grain exports · April 1987 | 100.00% → 100.00% | 82.04% → 82.04% | 88.00% → 88.00% |
| Q5 | 15 June 1987 · London | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| Q6 | coffee prices · March 1987 · Brazil | 80.00% → 80.00% | 86.40% → 81.22% | 43.92% → 46.95% |
| Q7 | unemployment · March 1987 · Denmark | 80.00% → 80.00% | 89.01% → 89.01% | 90.31% → 90.31% |
| Q8 | trade deficit · June 1987 · United States | 70.00% → 70.00% | 49.28% → 53.32% | 59.78% → 62.15% |
| Q9 | wheat production · March 1987 · Canada | 60.00% → 60.00% | 59.69% → 69.61% | 32.47% → 40.57% |
| Q10 | currency exchange · Japan | 100.00% → 100.00% | 69.50% → 69.50% | 100.00% → 100.00% |
| Q11 | stock market · October 1987 | 100.00% → 100.00% | 63.59% → 63.59% | 95.76% → 95.76% |
| Q12 | company acquisitions | 100.00% → 100.00% | 89.74% → 89.74% | 94.77% → 94.77% |
| Q13 | crude oil | 100.00% → 100.00% | 94.94% → 94.94% | 100.00% → 100.00% |
| Q14 | April 1987 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |
| Q15 | Germany | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% |

### Items to check together

- Q1 article 4470 moved from 6 to 2. Articles 17568 and 11459 moved from 13 and 14
  to 6 and 10 respectively. The soy harvest story still appears at rank 5.
- Q6 AP fell from 86.40% to 81.22%. Q9 now puts article 8179 (graded unrelated)
  ahead of 409 (partial), despite higher aggregate nDCG for that query.
- Review the suggested grades and test fresh queries before drawing final conclusions.
  Check the live website against the saved results.

### Training checks

The original training run compared two settings. The alternative used weights
35/25/20/20 and scales 4 days and 300 km. Counts below measure the publication
month only. They do not measure overall relevance or prove which setting is best.

| Training query | Current, in month | Alternative, in month |
|---|---:|---:|
| Coffee exports · March 1987 · Brazil | 5/10 | 6/10 |
| Dollar · April 1987 · Tokyo | 7/10 | 10/10 |
| Wheat · May 1987 · Chicago | 0/10 | 0/10 |

There are no May 1987 articles. Replace that training example with a covered
month for a future comparison and judge topic, time and location together.
Only the first of these three examples exercises the multi-term reranker.
No configuration weights changed.

### Temporal extraction

Commit `ab4d322` preserves separate occurrences of the same expression while
resolving overlapping matches once. On the same 50 articles, recall went from
61.36% to 78.41% and F1 from 70.13% to 80.23%. Precision reached 82.14% and
normalization accuracy reached 85.51% among matched mentions. This fix followed
inspection of the holdout. Review the annotation for NEWID 3715 before finalizing.
Previously saved extractions and indexed data do not update automatically.

AI assistance was used for implementation, testing, evaluation and drafting this review.
