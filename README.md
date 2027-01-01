# Dispatch · Spatio-Temporal Retrieval

Explore Reuters-21578, Distribution 1.0 (21,578 articles from 1987). FastAPI
serves ranking and analytics. The Streamlit entry point is `dispatch/app.py`.
Use Python 3.11 on Windows and run commands from the repository root.

See the [geographic extraction, offline geocoding and Task 6A results](docs/geographic-results.md) for coverage, country-level scores and error examples.

See the [ranking and evaluation review](docs/ranking-review.md) for the 15-query comparison, setup changes and open review items.

## Set up a clean environment

Use the course copy of the corpus for research and teaching. Put all 22 original
files from `reut2-000.sgm` to `reut2-021.sgm` directly in `data/raw/`. Keep
the dataset, derived text, local credentials and private keys out of Git.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r dispatch/requirements.txt
python -m pip check
python -m pytest -q tests/test_parser.py tests/test_dispatch_ready.py
python -m src.preprocessing.parser
```

The parser reads Latin-1 and extracts individual REUTERS blocks tolerantly.
It counts missing source fields before substituting UNPROC text, leaves
BRIEF bodies empty, splits bylines and leaves email null. Check for 21,578
distinct IDs. The handout implies 737 missing titles and 2,535 missing
BODY and DATELINE fields each. Keep actual counts if they differ.

## Connect to a local, running Elasticsearch node

Start the Elasticsearch service first. The development node used HTTPS on
port 9200. Use its own CA and an account with the necessary permissions.
For Windows PowerShell, update the path for your installation. Setting these
variables affects this shell and its child processes. Do not print the password.

```powershell
$cert = "$env:USERPROFILE\Downloads\elasticsearch-9.5.6-windows-x86_64\elasticsearch-9.5.6\config\certs\http_ca.crt"
if (-not (Test-Path -LiteralPath $cert)) { throw "Check your CA path" }
$env:ES_URL = "https://localhost:9200"
$env:ES_CA_CERT = $cert
$env:ES_USERNAME = Read-Host "Elasticsearch username"
$env:ES_PASSWORD = [System.Net.NetworkCredential]::new("",(Read-Host "Password" -AsSecureString)).Password
$env:ES_INDEX = "reuters"
python -m src.indexing.connection
```

## Check an existing index first

If `reuters` already has the 21,578 documents, skip the build section.
Run the command in the configured terminal. It calls the project's Python
services and Elasticsearch directly, without updating the index. It does
not require an API server. It loads the configured spaCy and embedding models
on first use. The first run may download the embedding model.

```powershell
python check_dispatch.py --training
```

The check saves a timestamped JSON file under `data/processed/`. Keep it
local. It contains the raw/unique label counts, index totals, real analyzer
tokens, temporal examples, autocomplete, Q1-Q5 top tens, the change in
Q2 ranks from text only, top places, comparison counts and daily buckets.
The optional training flag runs three separate training queries with two
weight/scale settings. Review the actual examples, document the reason for
the choice, update `config/ranking.json` only if justified and rerun the
checks with the final configuration. No candidate is selected automatically.

PASS means the programmed checks passed. REVIEW flags evidence to inspect.
ERROR reports the failed stage. For failures inspect local logs without
sharing credentials. Confirm Q2 dates and the cause of one rank change
manually. Document any discrepancy between PLACES occurrences, distinct
article counts and handout counts. The geographic coverage ratio alone
does not measure extraction accuracy.

## Build an independent index from the raw files

Use a fresh index in a **separate PowerShell session** configured as above.
The new raw path does not need an external geocoding ZIP. It runs spaCy
and embedding inference over the collection and can take considerable time.
Use the same model at indexing and query time. The mapping and analyzers
live in `config/mappings.json` and `config/settings.json`.

```powershell
$env:ES_INDEX = "reuters_build"
python -m src.indexing.create_index
python -m src.indexing.indexer --from-raw --limit 20
python -m src.indexing.indexer --from-raw --all
python check_dispatch.py
```

The pilot validates all source IDs first. The full run skips existing IDs,
indexes new documents in batches of 500 with NEWID as _id, logs failed
items and verifies document and embedding counts. To deliberately replace
**only a disposable reuters_build**, set ES_INDEX to that exact name and
use `python -m src.indexing.indexer --from-raw --all --rebuild-test`.
This optional command deletes and recreates that test index. Do not run it
on a test index whose contents you want to retain. The reuters index is
excluded from this replacement path. Never mix different pipelines in a
partially populated index.

For the earlier data preparation route, replace `--from-raw` with
`--geo-zip PATH_TO_Reuters_geocoded.zip`. That archive must contain
articles.jsonl with georeferences and places_points keyed by Reuters ID.
The offline route uses a different gazetteer and may produce different
counts. Do not claim it duplicates the original archive.

## Start the demo

In the configured shell, choose the index you intend to demonstrate.
Then run the API. The second command belongs in a second activated terminal.

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
# Second terminal
python -m streamlit run dispatch/app.py
```

Open http://127.0.0.1:8000/docs to exercise the API. The UI defaults to
http://127.0.0.1:8000 and supports ARCHIVE_API. Check the live mode.

| Service | What to demonstrate |
|---|---|
| /autocomplete | co, coc, cocao and opec oil. Up to 10 distinct titles from 3 characters, exact prefix first and fuzzy AUTO if empty. |
| /search | All five handout tuples in check_dispatch.py. Inspect the first ten IDs, titles and scores and explain one change. |
| /analytics/geographic | Entire archive, Original text, then Grouped places. Switch on Article density. Compare the three country rows with Reuters. |
| /analytics/temporal | Daily from 26 Feb to 20 Oct 1987, including empty days. Try crude oil near Persian Gulf and download the CSV. |

### Design decisions and limits

* Both document and query time parsing use the same rule set with spaCy
  DATE entities and dateparser. The article publication day anchors document
  expressions. The query anchor is 20 October 1987. A range has zero temporal
  distance inside it. One malformed source timestamp has a documented
  date-only fallback in the parser.
* Raw indexing extracts GPE, LOC and FAC spans from the title and body.
  The shared offline resolver uses GeoNames cities, aliases, representative
  country coordinates, explicit regional entries and a cache. A single
  mentioned country can disambiguate cities. Otherwise the largest city
  wins. Salvador with Bahia resolves in Brazil. Georgia with Tbilisi
  resolves to the country and Georgia with Atlanta to the US state.
  Unknown or historical places can be missed. An unresolved single
  user-entered location may use the existing cached Nominatim lookup.
* A city from the dateline has priority for geopoint, followed by the
  most frequent body match, the first resolvable point for the first
  PLACES label, then null. The source is recorded in geopoint_source.
  PLACES fallback points are not added to extracted mentions. Country
  coordinates approximate centers, not polygon-derived centroids.
* Elasticsearch script_score combines BM25 (title boosted by 3, normalized
  as s/(s+5)) and cosine shifted into [0,1]. The query scans all candidates
  with scores and omits the dense vectors from returned sources. Python
  adds Gaussian time and Haversine distance scores before top-k selection.
  Missing query dimensions lose their weight, then weights are normalized.
  Ties use ascending numeric Reuters ID. This is an exact full scan for this
  small corpus and requires Elasticsearch to allow script scoring.
  For multi-term hybrid queries with time or location, a second stage combines
  this ranking with term coverage and headline similarity over the first 20 hits.
  Both the API and offline evaluation use this step.
* Analytics use hard publication filters. Country queries match nested
  country codes. Other locations use a 500 km circle. Both analytics share
  the same query and ignore top_k. A ranked hit may fall outside those
  boundaries. Original places are grouped on georeferences.text with a
  reverse_nested count of parent articles. The map aggregates at geotile
  precision 4. One article can count in several cells.

### Sources and submission notes

- Reuters-21578, Distribution 1.0. Cite the dataset and respect its usage terms.
- [Elasticsearch script score](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-script-score-query),
  [spaCy English pipelines](https://spacy.io/models/en), dateparser and
  [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- [GeoNames](https://www.geonames.org/) via geonamescache, CC BY 4.0.
  Regional points use GeoNames IDs 235616, 3471168, 5332921 and 4197000.
  CountryInfo provides country centers. OpenStreetMap contributors supply
  the base map and Nominatim. See both requirements files for dependencies.
- Disclose use of AI assistance in coding and checking, name each member's
  contributions, and verify the implementation before the live demo.
