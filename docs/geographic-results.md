# Geographic extraction, offline geocoding and evaluation

**Reuters-21578, Distribution 1.0 · 21,578 articles · Tasks 2 and 6A**

The extractor found place names in **90.33%** of articles. Offline geocoding
assigned coordinates to at least one extracted name in **87.21%** of articles.
On the 500-article evaluation sample, the predicted countries achieved
**82.93% micro F1** against Reuters editorial country labels.

## 1. Geographic extraction

The archived run used [spaCy named entity recognition](../src/extraction/geographic.py)
on the title, dateline and body. It retained geopolitical entities (GPE),
other locations (LOC) and facilities (FAC).

| Measure | Result |
|---|---:|
| Articles processed | 21,578 |
| At least one detected place name | 19,492 (90.33%) |
| No detected place name | 2,086 (9.67%) |
| Article–name pairs before normalization | 53,941 |
| Article–name pairs after normalization and filtering | 52,977 |
| Distinct normalized name strings | 5,447 |

Normalization merged 719 pairs and filtering removed 245. The number of
articles with at least one candidate stayed at 19,492. A single article can
contribute multiple names.

## 2. Offline geocoding

The archived geocoder resolved **41,103 of 52,977 article–name pairs (77.59%)**.
Of the 11,874 unresolved pairs, 8,875 had no match. The remainder were
ambiguous, held for review or needed more context.

| Source of coordinates | Articles | Share of all articles |
|---|---:|---:|
| Extracted names only | 1,253 | 5.81% |
| Both extracted names and Reuters PLACES | 17,566 | 81.41% |
| Reuters PLACES only | 836 | 3.87% |
| Neither source | 1,923 | 8.91% |

Extracted names supplied coordinates for **18,819 articles (87.21%)**.
Using PLACES as a fallback added 836 articles, bringing combined coverage to
**19,655 (91.09%)**. Coverage measures the availability of a point. A point
can still refer to the wrong place.

The saved archive used [GeoNames](https://www.geonames.org/) via geonamescache
3.0.0 (cities5000, CC BY 4.0), [country-state-city](https://pypi.org/project/country-state-city/)
0.1.0, [Google DSPL country coordinates](https://developers.google.com/public-data/docs/canonical/countries_csv)
for Kuwait and [1990 U.S. Census population centers](https://www.census.gov/geographies/reference-files/time-series/geo/centers-population/historical-by-year.1990.html)
for states. The current [raw indexing resolver](../src/extraction/gazetteer.py)
uses a different local lookup and extracts from title and body, handling the
dateline separately. A fresh raw build can therefore produce different counts.

## 3. Country evaluation (Task 6A)

The [evaluator](../evaluation/evaluate_geo.py) compares unique (NEWID, country)
pairs against Reuters PLACES. Predictions come exclusively from the country
codes attached to extracted georeferences. It excludes both the article
geopoint and PLACES fallback points to avoid counting reference labels as
predictions. Metrics are micro-averaged across pairs.

| Scope | True positives | False positives | False negatives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random 500, seed 42 | 510 | 141 | 69 | 78.34% | 88.08% | **82.93%** |
| All 21,578 | 20,707 | 6,808 | 2,063 | 75.26% | 90.94% | **82.36%** |

The full collection includes the 500 sampled articles. In the sample, 365
country sets matched exactly, including 35 where both sets were empty.
Another 73 articles had extra countries only, 42 had missing countries only,
and 20 had both. Across the full collection, 15,899 sets matched exactly.

### Three cases to review

| NEWID | Reuters countries | Predicted countries | Explanation |
|---|---|---|---|
| 19 | US, YE | US | The gazetteer had no match for North Yemen. |
| 107 | IQ, IR | GB, IQ, IR | London contributed GB. Reuters omitted GB, so this valid place mention counted as an extra country. |
| 1998 | CA | CA, US | The geocoder resolved Ontario to a U.S. location despite the Canadian context. |

Reuters labels describe which countries an article concerns. They can omit
places mentioned in passing. These scores measure country agreement and do
not establish the accuracy of individual coordinates.

## Reproduce the evaluation

From the repository root with the project environment active, point the
following command to the original local archive.

```sh
python -B -X utf8 -m evaluation.evaluate_geo --geo-zip "PATH_TO/Reuters_geocoded.zip" --sample-size 500 --seed 42
```

The evaluator checks that every NEWID from 1 through 21,578 occurs once,
then samples from sorted IDs. It reads the archive directly without Elasticsearch.
The extraction and normalization counts above come from saved run summaries.
The geocoding counts and evaluation were checked against the archived records.
The archive, article text and per-article exports remain outside the repository.
