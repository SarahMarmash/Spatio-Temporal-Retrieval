"""Index Reuters from SGM files using offline resolution or a geocoding ZIP.

Run from the repository root with python -m src.indexing.indexer --help.
By default existing IDs are skipped. For a fresh run use --rebuild-test
which targets only the dedicated reuters_build index.
"""
import argparse
import json
import math
import os
import re
from collections import Counter
from functools import lru_cache
from getpass import getpass
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

from elasticsearch.helpers import streaming_bulk

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
ARTICLES_PATH = ROOT_DIR / "data" / "processed" / "articles.jsonl"
TEMPORAL_PATH = ROOT_DIR / "data/processed/temporal_articles_simple_v2.jsonl"
TOTAL = 21578


def load_articles(path):
    """Read nonempty JSON lines as articles."""
    with open(path, encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def article_key(row):
    """Normalize supported Reuters identifiers to numeric strings."""
    for field in ("newid", "article_id", "id"):
        if row.get(field) is not None:
            return str(int(row[field]))
    raise ValueError("Article without a Reuters ID")


def build_temporal_lookup(articles):
    """Group extracted dates by article ID."""
    return {article_key(row): row["temporal_expressions"] for row in articles}


def build_geo_lookup(articles):
    """Look up geographic references by article ID."""
    return {article_key(row): row["georeferences"] for row in articles}


def merge_temporal(articles, temporal_lookup):
    """Attach saved dates to each article in place."""
    for article in articles:
        article["temporal_expressions"] = temporal_lookup[article_key(article)]
    return articles


def merge_geo(articles, geo_lookup):
    """Attach saved geographic references in place."""
    for article in articles:
        article["georeferences"] = geo_lookup[article_key(article)]
    return articles


def read_geocoding(path):
    """Validate ZIP records and index them by article ID."""
    rows = {}
    with ZipFile(path) as archive, archive.open("articles.jsonl") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = article_key(row)
            if key in rows:
                raise ValueError(f"Repeated geographic ID {key}")
            for field in ("georeferences", "places_points"):
                for ref in row[field]:
                    point = ref["location"]
                    if not (-90 <= point["lat"] <= 90 and -180 <= point["lon"] <= 180):
                        raise ValueError(f"Invalid coordinates for article {key}")
            rows[key] = row
    if len(rows) != TOTAL:
        raise ValueError(f"Expected {TOTAL} geographic records, got {len(rows)}")
    return rows


def read_corpus(geo):
    """Check the complete ID join before sending any data to Elasticsearch."""
    from src.preprocessing.parser import parse_article, read_articles

    articles = []
    seen = set()
    for path in sorted(RAW_DIR.glob("reut2-*.sgm")):
        for raw in read_articles(path):
            article = parse_article(raw)
            key = article_key(article)
            if key in seen or (geo is not None and key not in geo):
                raise ValueError(f"Duplicate or unmatched SGM ID {key}")
            seen.add(key)
            articles.append(article)
    if len(seen) != TOTAL:
        raise ValueError(f"Expected {TOTAL} unique SGM IDs, got {len(seen)}")
    if geo is not None and seen != set(geo):
        raise ValueError(f"Found {len(seen)} SGM IDs for {len(geo)} geographic rows")
    return articles


@lru_cache(maxsize=8192)
def mention_pattern(text, name):
    # The ZIP contains distinct references, not counts of mentions.
    """Match place names and common country abbreviations."""
    aliases = {s for s in (text, name) if s}
    names = {alias.casefold() for alias in aliases}
    if "united states" in names:
        aliases.update(("U.S.", "U.S", "U.S.A.", "USA"))
    if "united kingdom" in names:
        aliases.update(("U.K.", "U.K", "UK"))
    words = [re.escape(s).replace(r"\ ", r"\s+") for s in sorted(aliases, key=len, reverse=True)]
    return re.compile(r"(?<!\w)(?:" + "|".join(words) + r")(?!\w)", re.I)


def resolve_geopoint(article, saved=None):
    """Use a matched dateline city, then BODY frequency, then the first PLACES tag."""
    if saved is None:
        saved = article
    refs = saved.get("georeferences") or []
    city = (article.get("dateline") or "").partition(",")[0].strip().casefold()
    for ref in refs:
        if city and ref.get("kind") == "city" and city in (
            (ref.get("text") or "").casefold(), (ref.get("name") or "").casefold()
        ):
            return ref["location"], "dateline"

    if city:
        from src.extraction.gazetteer import resolve
        dateline = saved.get("dateline_ref") or resolve(
            city, [r.get("text") or "" for r in refs], city_only=True
        )
        if dateline:
            return dateline["location"], "dateline"

    body = article.get("content") or ""
    best, best_count = None, 0
    for ref in refs:
        text, name = ref.get("text") or "", ref.get("name") or ""
        if not (text or name):
            continue
        count = len(mention_pattern(text, name).findall(body))
        if count > best_count:
            best, best_count = ref["location"], count
    if best:
        return best, "georeference"

    # The parser preserves the original order. ZIP tags are alphabetically sorted.
    places = article.get("places") or saved.get("places") or []
    if places:
        for item in saved.get("places_points", []):
            if item["text"].casefold() == places[0].casefold():
                return item["location"], "places"
        from src.extraction.gazetteer import country_for_label
        country = country_for_label(places[0])
        if country:
            return country["location"], "places"
    return None, None


def add_geopoints(articles, geo=None):
    """Attach a representative location and its source to each article."""
    for article in articles:
        saved = geo[article_key(article)] if geo is not None else article
        article["geopoint"], article["geopoint_source"] = resolve_geopoint(article, saved)
    return articles


def article_text(article):
    """Join the headline and body for embedding."""
    return (article.get("title") or "") + "\n" + (article.get("content") or "")


def add_embeddings(articles, dims=384):
    """Attach vectors after checking their dimensions."""
    from src.indexing.embeddings import generate_embeddings

    vectors = generate_embeddings([article_text(a) for a in articles], batch_size=32)
    for article, vector in zip(articles, vectors, strict=True):
        values = [float(x) for x in vector]
        if len(values) != dims or not all(map(math.isfinite, values)) or not any(values):
            raise ValueError(f"Invalid embedding for ID {article_key(article)}")
        article["content_vector"] = values
    return articles


def check_mapping(es, index):
    """Validate the target index and return its field definitions."""
    mapping = es.indices.get_mapping(index=index)[index]["mappings"]["properties"]
    required = {"title", "content", "id", "date", "dateline", "places", "topics",
                "authors", "geopoint", "geopoint_source", "content_vector",
                "temporal_expressions", "georeferences"}
    missing = required - mapping.keys()
    if missing:
        raise ValueError(f"Missing fields in {index}: {sorted(missing)}")
    if mapping["content_vector"].get("dims") != 384 or mapping["geopoint"]["type"] != "geo_point":
        raise ValueError("Expected a 384-dimensional vector and a geo_point")
    for key, fields in (("temporal_expressions", {"text", "value", "start_date", "end_date"}),
                        ("georeferences", {"text", "location"})):
        if not fields.issubset(mapping[key].get("properties", {})):
            raise ValueError(f"Check the mapping for {key}")
    return mapping


def project(rows, field, mapping, omitted):
    """Keep mapped fields and count omitted keys."""
    allowed = mapping[field]["properties"]
    result = []
    for row in rows or []:
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object in {field}, got {type(row).__name__}")
        omitted.update(f"{field}.{k}" for k in row if k not in allowed)
        result.append({k: v for k, v in row.items() if k in allowed})
    return result


def prepare_batch(batch, geo, mapping, omitted):
    """Build index documents from articles with precomputed dates."""
    if geo is None:
        from src.extraction.gazetteer import geocode_article
        geo = {article_key(a): geocode_article(a) for a in batch}
    docs = []
    for article in batch:
        key = article_key(article)
        try:
            doc = {k: article[k] for k in ("id", "title", "date", "content", "dateline",
                                           "places", "topics") if k in article}
            doc["authors"] = project(article.get("authors"), "authors", mapping, omitted)
            doc["georeferences"] = project(geo[key]["georeferences"], "georeferences",
                                            mapping, omitted)
            dates = article["temporal_expressions"]
            doc["temporal_expressions"] = project(dates, "temporal_expressions", mapping, omitted)
            docs.append(doc)
        except Exception as exc:
            raise ValueError(f"Failed preparing article {key}: {exc}") from exc
    add_geopoints(docs, geo)
    return add_embeddings(docs, mapping["content_vector"]["dims"])


def generate_actions(articles, index=None):
    """Yield Elasticsearch bulk actions for each article."""
    if index is None:
        from src.indexing.connection import ES_INDEX
        index = ES_INDEX
    for doc in articles:
        yield {"_op_type": "create", "_index": index, "_id": article_key(doc), "_source": doc}


def bulk_index(articles, es=None, index=None):
    """Send bulk actions and report successes and failures."""
    owns_client = es is None
    if owns_client:
        from src.indexing.connection import get_es
        es = get_es()
    success = failed = 0
    try:
        for ok, result in streaming_bulk(es, generate_actions(articles, index),
                                         chunk_size=500, raise_on_error=False):
            if ok:
                success += 1
            else:
                failed += 1
                info = next(iter(result.values()))
                if failed <= 3:
                    print("Failed ID", info.get("_id"), str(info.get("error"))[:600])
        return success, failed
    finally:
        if owns_client:
            es.close()


def verify_index(es=None, index=None):
    """Refresh the index and return its document count."""
    owns_client = es is None
    if owns_client or index is None:
        from src.indexing.connection import ES_INDEX, get_es
        if owns_client:
            es = get_es()
        if index is None:
            index = ES_INDEX
    try:
        es.indices.refresh(index=index)
        count = es.count(index=index)["count"]
        print(f"Total indexed articles: {count:,}")
        return count
    finally:
        if owns_client:
            es.close()


def run(es, index, articles, geo, batch_size):
    """Index missing articles in batches and report progress."""
    mapping = check_mapping(es, index)
    created = skipped = 0
    omitted, sources = Counter(), Counter()
    iterator = iter(articles)
    while batch := list(islice(iterator, batch_size)):
        ids = [article_key(doc) for doc in batch]
        found = es.mget(index=index, ids=ids, source=False)["docs"]
        if len(found) != len(ids) or any("found" not in row for row in found):
            raise RuntimeError("Could not check existing IDs. Retry the same command.")
        existing = {row["_id"] for row in found if row["found"]}
        skipped += len(existing)
        new = [doc for doc in batch if article_key(doc) not in existing]
        if new:
            docs = prepare_batch(new, geo, mapping, omitted)
            sources.update(doc["geopoint_source"] or "missing" for doc in docs)
            success, failed = bulk_index(docs, es, index)
            created += success
            if failed or success != len(new):
                raise RuntimeError(f"Batch had {failed} failures. Fix the error and rerun to resume.")
        print(f"Progress: {created + skipped:,}/{len(articles):,} | New: {created:,} | "
              f"Already present: {skipped:,}", flush=True)
    print("Geopoint sources (new documents):", dict(sources))
    if omitted:
        print("Unmapped fields omitted from index only:", dict(omitted))
    count = verify_index(es, index)
    for field in ("content_vector", "geopoint"):
        total = es.count(index=index, query={"exists": {"field": field}})["count"]
        print(f"With {field}: {total:,}")
        if field == "content_vector" and total != count:
            raise RuntimeError("Existing articles lack embeddings. Check the index before continuing.")
    if len(articles) == TOTAL and count != TOTAL:
        raise RuntimeError(f"Expected {TOTAL} articles, found {count}")


def main():
    """Parse indexing options and start the import."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--limit", type=int, help="Process only the first N Reuters IDs")
    mode.add_argument("--all", action="store_true", help="Process the full corpus")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--geo-zip", type=Path,
                        default=Path.home() / "Downloads" / "Reuters_geocoded.zip")
    parser.add_argument("--from-raw", action="store_true", help="Use the bundled offline resolver instead of a ZIP")
    parser.add_argument("--rebuild-test", action="store_true", help="Replace ONLY the disposable reuters_build index")
    parser.add_argument("--ca", type=Path, help="Use local HTTPS Elasticsearch with this CA")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and not 1 <= args.limit <= TOTAL):
        parser.error("Use a positive batch size and a limit from 1 to 21578")
    if not args.from_raw and not args.geo_zip.is_file():
        parser.error(f"Missing geographic ZIP: {args.geo_zip}")
    if args.ca:
        if not args.ca.is_file():
            parser.error(f"CA certificate not found: {args.ca}")
        os.environ.update(ES_URL="https://localhost:9200",
                          ES_USERNAME="elastic", ES_CA_CERT=str(args.ca.resolve()))
        os.environ["ES_PASSWORD"] = getpass("Elasticsearch password: ")

    from src.indexing.connection import ES_INDEX, get_es
    if (args.rebuild_test or args.from_raw) and ES_INDEX != "reuters_build":
        parser.error("Set ES_INDEX=reuters_build explicitly and use the configured connection")
    if ES_INDEX not in {"reuters", "reuters_build"}:
        parser.error(f"Unexpected index {ES_INDEX!r}. Expected reuters or reuters_build.")
    with get_es() as es:
        print("Connected to Elasticsearch", es.info()["version"]["number"], "| Index:", ES_INDEX)
        print("Checking Reuters IDs and geographic records...", flush=True)
        geo = None if args.from_raw else read_geocoding(args.geo_zip)
        articles = read_corpus(geo)
        temporal_lookup = build_temporal_lookup(load_articles(TEMPORAL_PATH))
        articles = merge_temporal(articles, temporal_lookup)

        print(f"Matched {len(articles):,} unique IDs")
        if args.rebuild_test:
            # Resolve paths and validate all input IDs before replacing any test index.
            from src.indexing.create_index import create_index
            create_index(recreate=True)
        if not es.indices.exists(index=ES_INDEX):
            raise RuntimeError("Create the index first with python -m src.indexing.create_index")
        run(es, ES_INDEX, articles[:args.limit], geo, args.batch_size)


if __name__ == "__main__":
    main()
