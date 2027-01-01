"""Index already enriched Reuters articles. Never run extraction here."""
import argparse
import json
import math
import os
import re
from functools import lru_cache
from getpass import getpass
from pathlib import Path

from elasticsearch.helpers import streaming_bulk

ROOT_DIR = Path(__file__).resolve().parents[2]
ARTICLES_PATH = ROOT_DIR / "data" / "processed" / "enriched_articles.jsonl"
TOTAL = 21578
FIELDS = ("id", "title", "content", "date", "dateline", "places", "topics")
NESTED = ("authors", "georeferences", "temporal_expressions")


def validate_geo(article):
    """Allow empty results but require all three outputs of geocode_article."""
    refs = article["georeferences"]
    points = article["places_points"]
    if not isinstance(refs, list) or not isinstance(points, list):
        raise ValueError("Invalid geographic lists")
    locations = refs + points
    if article["dateline_ref"] is not None:
        locations.append(article["dateline_ref"])
    for item in locations:
        point = item["location"]
        if not (-90 <= point["lat"] <= 90 and -180 <= point["lon"] <= 180):
            raise ValueError("Invalid coordinates")


def load_geography(path):
    """Index the separate geographic records by Reuters NEWID."""
    records = {}
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(int(row["newid"]))
            if key in records:
                raise ValueError(f"Duplicate geographic ID: {key}")
            validate_geo({**row, "dateline_ref": None})
            for ref in row["georeferences"]:
                if "geonameid" in ref:
                    ref["geonameid"] = str(ref["geonameid"])
            records[key] = row
    if len(records) != TOTAL:
        raise ValueError(f"Expected {TOTAL} geographic records, got {len(records)}")
    return records


def load_articles(path, limit=None, geo_path=None):
    """Check the input before writing anything to Elasticsearch."""
    geography = load_geography(geo_path) if geo_path else None
    articles = []
    seen = set()
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            article = json.loads(line)
            raw = str(article["id"]).strip()
            if not raw.isdecimal() or int(raw) < 1:
                raise ValueError(f"Invalid ID: {raw}")
            article["id"] = str(int(raw))
            if article["id"] in seen:
                raise ValueError(f"Duplicate ID: {raw}")
            seen.add(article["id"])
            if not article.get("date") or not isinstance(article["temporal_expressions"], list):
                raise ValueError(f"Check date and temporal results for ID {raw}")
            if geography is not None:
                geo = geography.get(article["id"])
                if geo is None:
                    raise ValueError(f"No geographic record for ID {raw}")
                # Keep the original dateline, dates and text. Prefer nonempty imported lists.
                for field in ("georeferences", "places_points"):
                    if geo[field]:
                        article[field] = geo[field]
            validate_geo(article)
            articles.append(article)
            if len(articles) == limit:
                break

    expected = limit or TOTAL
    if len(articles) != expected:
        raise ValueError(f"Expected {expected} articles, got {len(articles)}")
    return articles


@lru_cache(maxsize=8192)
def mention_pattern(text, name):
    aliases = {s for s in (text, name) if s}
    if "united states" in {s.casefold() for s in aliases}:
        aliases.update(("U.S.", "U.S", "U.S.A.", "USA"))
    if "united kingdom" in {s.casefold() for s in aliases}:
        aliases.update(("U.K.", "U.K", "UK"))
    words = [re.escape(s).replace(r"\ ", r"\s+") for s in sorted(aliases, key=len, reverse=True)]
    return re.compile(r"(?<!\w)(?:" + "|".join(words) + r")(?!\w)", re.I)


def resolve_geopoint(article):
    """Choose a representative point using saved coordinates only."""
    refs = article["georeferences"]
    city = (article.get("dateline") or "").partition(",")[0].strip().casefold()
    for ref in refs:
        if city and ref.get("kind") == "city" and city in (
            (ref.get("text") or "").casefold(), (ref.get("name") or "").casefold()
        ):
            return ref["location"], "dateline"

    if article["dateline_ref"]:
        return article["dateline_ref"]["location"], "dateline"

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

    if article["places_points"]:
        return article["places_points"][0]["location"], "places"
    return None, None


def prepare_document(article, mapping):
    """Keep only fields allowed by the strict mapping."""
    doc = {key: article[key] for key in FIELDS if key in article}
    for field in NESTED:
        allowed = mapping[field]["properties"]
        doc[field] = [
            {k: v for k, v in item.items() if k in allowed}
            for item in article.get(field) or []
        ]
    doc["geopoint"], doc["geopoint_source"] = resolve_geopoint(article)
    return doc


def index_batch(es, index, batch, mapping):
    from src.indexing.embeddings import generate_embeddings

    # Skip existing IDs before computing embeddings.
    ids = [a["id"] for a in batch]
    rows = es.mget(index=index, ids=ids, source=False)["docs"]
    if len(rows) != len(ids) or any("found" not in row for row in rows):
        raise RuntimeError("Could not check existing IDs")
    existing = {row["_id"] for row in rows if row["found"]}
    docs = [prepare_document(a, mapping) for a in batch if a["id"] not in existing]
    if not docs:
        return 0

    texts = [(d.get("title") or "") + "\n" + (d.get("content") or "") for d in docs]
    vectors = generate_embeddings(texts, batch_size=32)
    actions = []
    for doc, vector in zip(docs, vectors, strict=True):
        if len(vector) != 384 or not all(map(math.isfinite, vector)) or not any(vector):
            raise ValueError(f"Invalid vector for ID {doc['id']}")
        doc["content_vector"] = vector
        actions.append({"_op_type": "create", "_index": index, "_id": doc["id"], "_source": doc})

    for ok, result in streaming_bulk(es, actions, raise_on_error=False):
        if not ok:
            error = result["create"]
            raise RuntimeError(f"ID {error['_id']}: {error['error']}")
    return len(docs)


def run(es, index, articles, batch_size):
    mapping = es.indices.get_mapping(index=index)[index]["mappings"]["properties"]
    required = {*FIELDS, *NESTED, "content_vector", "geopoint", "geopoint_source"}
    if not required.issubset(mapping) or mapping["content_vector"].get("dims") != 384:
        raise ValueError("Check the Reuters mapping and vector dimensions")
    if mapping["geopoint"]["type"] != "geo_point":
        raise ValueError("Expected a geo_point")
    for field, keys in (("temporal_expressions", {"text", "value", "start_date", "end_date"}),
                        ("georeferences", {"text", "location"})):
        if not keys.issubset(mapping[field]["properties"]):
            raise ValueError(f"Check the mapping for {field}")

    created = 0
    for start in range(0, len(articles), batch_size):
        batch = articles[start:start + batch_size]
        created += index_batch(es, index, batch, mapping)
        done = start + len(batch)
        print(f"{done}/{len(articles)} | New: {created} | Skipped: {done - created}", flush=True)

    es.indices.refresh(index=index)
    count = es.count(index=index)["count"]
    print("Total indexed articles:", count)
    if len(articles) == TOTAL and count != TOTAL:
        raise RuntimeError(f"Expected {TOTAL} articles, found {count}")
    if es.count(index=index, query={"exists": {"field": "content_vector"}})["count"] != count:
        raise RuntimeError("Some indexed articles lack embeddings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--limit", type=int, help="Process only the first N Reuters IDs")
    mode.add_argument("--all", action="store_true", help="Process the full corpus")
    parser.add_argument("--geo", type=Path, help="Optional geographic JSONL keyed by newid")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--rebuild-test", action="store_true", help="Replace ONLY the disposable reuters_build index")
    parser.add_argument("--ca", type=Path, help="Use local HTTPS Elasticsearch with this CA")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and not 1 <= args.limit <= TOTAL):
        parser.error("Use a positive batch size and a limit from 1 to 21578")
    if args.ca:
        if not args.ca.is_file():
            parser.error(f"CA certificate not found: {args.ca}")
        os.environ.update(ES_URL="https://localhost:9200",
                          ES_USERNAME="elastic", ES_CA_CERT=str(args.ca.resolve()))
        os.environ["ES_PASSWORD"] = getpass("Elasticsearch password: ")

    from src.indexing.connection import ES_INDEX, get_es
    if args.rebuild_test and ES_INDEX != "reuters_build":
        parser.error("Set ES_INDEX=reuters_build explicitly and use the configured connection")
    if ES_INDEX not in {"reuters", "reuters_build"}:
        parser.error(f"Unexpected index {ES_INDEX!r}. Expected reuters or reuters_build.")
    with get_es() as es:
        print("Connected to Elasticsearch", es.info()["version"]["number"], "| Index:", ES_INDEX)
        articles = load_articles(ARTICLES_PATH, args.limit, args.geo)
        print(f"Matched {len(articles):,} unique IDs")
        if args.rebuild_test:
            # Only the disposable test index can be replaced.
            from src.indexing.create_index import create_index
            create_index(recreate=True)
        if not es.indices.exists(index=ES_INDEX):
            raise RuntimeError("Create the index first with python -m src.indexing.create_index")
        run(es, ES_INDEX, articles, args.batch_size)


if __name__ == "__main__":
    main()
