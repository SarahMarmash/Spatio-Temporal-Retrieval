"""Task 6A: country-level micro scores against Reuters-21578 PLACES.

From the project root, choose one read-only source:
    python -m evaluation.evaluate_geo --geo-zip PATH_TO_Reuters_geocoded.zip
    python -m evaluation.evaluate_geo --es

The same NEWIDs are sampled irrespective of input order. Empty PLACES means
an empty reference set, not proof that the article mentions no locations.
Use --csv PATH for a new per-article audit file. No article text is exported.
"""
import argparse
import csv
import json
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import pycountry

TOTAL = 21578
# Comparison policy: group East/West Germany and both Yemens by modern code.
# Keep the USSR, Czechoslovakia and Yugoslavia distinct from successor states.
ALIASES = {
    "usa": "US", "uk": "GB", "uae": "AE", "antigua": "AG", "brunei": "BN",
    "burma": "MM", "ivory-coast": "CI", "kampuchea": "KH", "swaziland": "SZ",
    "trinidad-tobago": "TT", "turkey": "TR", "us-virgin-islands": "VI",
    "zaire": "CD", "congo": "CG", "south-korea": "KR", "north-korea": "KP",
    "east-germany": "DE", "west-germany": "DE", "ussr": "SU",
    "czechoslovakia": "CS", "yugoslavia": "YU",
    "yemen-arab-republic": "YE", "yemen-demo-republic": "YE",
}


@lru_cache(maxsize=256)
def reference_code(label):
    key = label.strip().lower()
    if key in ALIASES:
        return ALIASES[key]
    try:
        return pycountry.countries.lookup(key.replace("-", " ")).alpha_2
    except LookupError as exc:
        raise ValueError(f"Unmapped PLACES label: {label!r}") from exc


def country_sets(row):
    """Count each country once per article, including cities and states."""
    if not isinstance(row.get("places"), list) or not isinstance(row.get("georeferences"), list):
        raise ValueError("Both places and georeferences must be lists")
    expected = {reference_code(label) for label in row["places"]}
    # Never take predictions from geopoint or places_points: both can use PLACES.
    predicted = set()
    for ref in row["georeferences"]:
        if "country_code" not in ref:
            raise ValueError("Missing georeferences.country_code in the source")
        code = (ref["country_code"] or "").strip().upper()
        if code:  # An offshore feature such as the Persian Gulf can have no country.
            if len(code) != 2 or not code.isascii() or not code.isalpha():
                raise ValueError(f"Invalid country code: {code!r}")
            predicted.add(code)
    return expected, predicted


def archive_rows(path):
    with ZipFile(path) as archive, archive.open("articles.jsonl") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                yield int(row["newid"]), row


def index_rows():
    from elasticsearch.helpers import scan
    from src.indexing.connection import ES_INDEX, get_es

    query = {"query": {"match_all": {}}, "_source": ["id", "places", "georeferences"]}
    with get_es() as es:
        print("Index:", ES_INDEX)
        for hit in scan(es, index=ES_INDEX, query=query, size=500,
                        allow_partial_search_results=False, request_timeout=120):
            row = hit["_source"]
            if int(row["id"]) != int(hit["_id"]):
                raise ValueError("Elasticsearch _id does not match Reuters NEWID")
            yield int(row["id"]), row


def collect(rows):
    data = {}
    for uid, row in rows:
        if uid in data:
            raise ValueError(f"Duplicate NEWID {uid}")
        data[uid] = country_sets(row)
    if set(data) != set(range(1, TOTAL + 1)):
        raise ValueError(f"Expected NEWIDs 1..{TOTAL} exactly once, found {len(data)} IDs")
    return data


def evaluate(data, ids):
    counts = Counter()
    for uid in ids:
        expected, predicted = data[uid]
        counts["tp"] += len(expected & predicted)
        counts["fp"] += len(predicted - expected)
        counts["fn"] += len(expected - predicted)
        counts["empty"] += not expected
        counts["empty_predicted"] += bool(predicted) and not expected
        counts["exact"] += expected == predicted
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return dict(counts, n=len(ids),
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else 0.0,
                f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)


def display(label, stats):
    print(f"\n{label} | {stats['n']:,} articles")
    print("TP: {tp:,} | FP: {fp:,} | FN: {fn:,}".format(**stats))
    print("Precision: {precision:.2%} | Recall: {recall:.2%} | F1: {f1:.2%}".format(**stats))
    print("Exact country sets: {exact:,} (includes both empty)".format(**stats))
    print("Empty PLACES: {empty:,} | Of those with predictions: {empty_predicted:,}".format(**stats))


def export_csv(path, data, sample):
    with path.open("x", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(["newid", "in_sample", "expected", "predicted", "tp", "fp", "fn"])
        for uid in sorted(data):
            gold, pred = data[uid]
            groups = [gold, pred, gold & pred, pred - gold, gold - pred]
            writer.writerow([uid, int(uid in sample), *(" ".join(sorted(g)) for g in groups)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--geo-zip", type=Path, help="Combined Reuters_geocoded.zip")
    source.add_argument("--es", action="store_true", help="Use the configured Elasticsearch index")
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", type=Path, help="Optional audit CSV, must not exist")
    args = parser.parse_args()
    if not 500 <= args.sample_size <= TOTAL:
        parser.error(f"--sample-size must be 500..{TOTAL}")
    if args.csv and args.csv.exists():
        parser.error("Audit CSV already exists. Choose a new filename.")
    if args.geo_zip:
        print("Archive:", args.geo_zip.name)
    data = collect(index_rows() if args.es else archive_rows(args.geo_zip))
    ids = sorted(data)
    sample = random.Random(args.seed).sample(ids, args.sample_size)
    print("Micro scores on unique (NEWID, country) pairs vs Reuters PLACES")
    display(f"Random sample, seed {args.seed}", evaluate(data, sample))
    if len(sample) != len(ids):
        display("Full collection", evaluate(data, ids))
    print("\nPLACES are editorial labels. This does not test coordinate accuracy.")
    if args.csv:
        export_csv(args.csv, data, set(sample))
        print("Audit CSV:", args.csv)


if __name__ == "__main__":
    main()
