"""Read-only checks for Tasks 1-5. Run from the repository root."""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta
from getpass import getpass
import json
import math
import os
from pathlib import Path

QUESTIONS = {
    "Q1": ("cocoa harvest", "February 1987", "Brazil"),
    "Q2": ("oil prices OPEC", "last week of March 1987", "Persian Gulf"),
    "Q3": ("interest rates", "", "Tokyo"),
    "Q4": ("grain exports", "April 1987", ""),
    "Q5": ("", "15 June 1987", "London"),
}
LOCATIONS = {"usa": 12542, "uk": 1489, "japan": 1138}


def raw_summary(source=None):
    from src.preprocessing.parser import RAW_DIR, parse_collection
    root = source if source is not None else RAW_DIR
    files = sorted(root.glob("reut2-*.sgm"))
    if not files:
        raise FileNotFoundError("No SGML under data/raw")
    missing, occurrences, counts = Counter(), Counter(), Counter()
    seen = set()
    for row in parse_collection(root, missing):
        if row["id"] in seen:
            raise ValueError("Duplicate Reuters ID")
        seen.add(row["id"])
        occurrences.update(row["places"])
        counts.update(set(row["places"]))
    return {"files": len(files), "documents": len(seen),
            "missing": {tag: missing[tag] for tag in ["title", "body", "dateline"]},
            "places": {k: {"occurrences": occurrences[k], "documents": counts[k],
                           "handout": v} for k, v in LOCATIONS.items()}}


def analyzers(es, index):
    cases = {
        "content": "Showers continued throughout the week in <b>Bahia</b>",
        "title": "BAHIA COCOA REVIEW",
        "title.autocomplete": "cocoa",
    }
    return {field: {"input": text, "tokens": [
        token["token"] for token in es.indices.analyze(
            index=index, field=field, text=text)["tokens"]
    ]} for field, text in cases.items()}


def totals(es, index):
    def count(query):
        result = es.count(index=index, query=query)
        if result["_shards"]["failed"]:
            raise RuntimeError("Partial count")
        return result["count"]
    fields = {f: count({"exists": {"field": f}}) for f in ("date", "content_vector", "geopoint")}
    return {"documents": count({"match_all": {}}), **fields,
            "places": {k: count({"term": {"places": k}}) for k in LOCATIONS}}


def time_examples():
    from src.extraction.temporal import extract_temporal_expressions
    cases = ["February 22", "early January", "last year", "the week ended February 22",
             "last Tuesday", "next month", "last week of March 1987"]
    return {q: extract_temporal_expressions(q, "1987-02-26") for q in cases}


def top(query, config=None):
    from src.retrieval.search import hybrid_search
    rows = hybrid_search(*query, top_k=10, ranking_config=config)
    return [{"rank": i, "id": hit["_id"], "title": hit["_source"].get("title"),
             "date": hit["_source"].get("date"), "score": hit["_score"]}
            for i, hit in enumerate(rows, 1)]


def valid_top(rows):
    scores = [row["score"] for row in rows]
    return (len(rows) == len({r["id"] for r in rows}) == 10 and
            scores == sorted(scores, reverse=True) and
            all(math.isfinite(x) and 0 <= x <= 1.000001 for x in scores) and scores[0] > 0)


def reports(query):
    from src.analytics.geographic import get_geographic_report
    from src.analytics.temporal import get_timeline
    geo, days = get_geographic_report(*query), get_timeline(*query)
    return {"total": geo["total"], "with_references": geo["with_references"],
            "original": geo["original"], "normalized": geo["normalized"],
            "comparison": geo["comparison"], "cells": len(geo["tiles"]),
            "daily": days, "daily_total": sum(d["count"] for d in days)}


def valid_report(result):
    first = date(1987, 2, 26)
    expected = [(first + timedelta(days=n)).isoformat() for n in range(237)]
    return ([d["date"] for d in result["daily"]] == expected
            and result["total"] == result["daily_total"] and result["total"] > 0)


def run(es, index, path, training=False, source=None):
    from src.retrieval.autocomplete import autocomplete
    from src.retrieval.search import load_ranking_config
    out = {"index": index, "ranking": load_ranking_config(), "questions": QUESTIONS}
    checks = {}
    out["checks"] = checks

    def check(label, task, valid):
        try:
            value = task()
            out[label] = value
            checks[label] = "PASS" if valid(value) else "REVIEW"
        except Exception as exc:
            # Never persist credentials, environment values or Elasticsearch response bodies.
            checks[label] = "ERROR " + type(exc).__name__
            if hasattr(exc, "status_code"):
                checks[label] += " " + str(exc.status_code)
        print(label, checks[label], flush=True)
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    check("raw", lambda: raw_summary(source), lambda d: d["files"] == 22 and d["documents"] == 21578
          and d["missing"] == {"title": 737, "body": 2535, "dateline": 2535})
    check("index_counts", lambda: totals(es, index),
          lambda d: d["documents"] == d["date"] == d["content_vector"] == 21578)
    if "raw" in out and "index_counts" in out:
        check("labels_match_index", lambda: {
            k: out["raw"]["places"][k]["documents"] - out["index_counts"]["places"][k]
            for k in LOCATIONS}, lambda d: not any(d.values()))
    check("analyze", lambda: analyzers(es, index),
          lambda d: d["content"]["tokens"] == ["shower","continu","throughout","week","bahia"]
          and d["title.autocomplete"]["tokens"] == ["coc","coco","cocoa"])
    check("dates", time_examples, lambda d:
          any(r.get("start_date") == "1987-02-16" and r.get("end_date") == "1987-02-22"
              for r in d["the week ended February 22"]) and
          any(r.get("start_date") == "1987-03-25" and r.get("end_date") == "1987-03-31"
              for r in d["last week of March 1987"]) and all(d.values()))
    for q in ["co", "coc", "cocao", "opec oil"]:
        check("autocomplete_" + q, lambda: autocomplete(es, q, index),
              lambda titles: not titles if q == "co" else 0 < len(titles) <= 10 and
              any(("COCOA" in t.upper() if q != "opec oil" else
                   "OPEC" in t.upper() and "OIL" in t.upper()) for t in titles))
    for prefix in ["coc", "cocao"]:
        entries = out.get("autocomplete_" + prefix, [])
        check("bahia_" + prefix, lambda: any("BAHIA COCOA REVIEW" in t.upper() for t in entries), bool)
    check("archive", lambda: reports(("", "", "")), lambda d:
          valid_report(d) and d["total"] == 21578 and len(d["original"]) == 10
          and len(d["normalized"]) == 10 and d["cells"] > 0)
    check("gulf", lambda: reports(("crude oil", "", "Persian Gulf")), valid_report)
    check("combined", lambda: reports(("oil", "March 1987", "United States")),
          lambda d: valid_report(d) and all(day["date"].startswith("1987-03")
                                            for day in d["daily"] if day["count"]))
    for label, query in QUESTIONS.items():
        check(label, lambda: top(query), valid_top)
    check("Q2_text_only", lambda: top((QUESTIONS["Q2"][0], "", "")), valid_top)
    if "Q2" in out and "Q2_text_only" in out:
        before = {row["id"]: row["rank"] for row in out["Q2_text_only"]}
        check("Q2_rank_change", lambda: [
            {"id": row["id"], "text_only": before.get(row["id"], "outside top 10"),
             "full": row["rank"]} for row in out["Q2"] if before.get(row["id"]) != row["rank"]
        ], bool)
    if training:
        # Compare candidate weights on distinct training tuples. No automatic winner.
        candidates = {
            "current": out["ranking"],
            "closer": dict(alpha=.35, beta=.25, gamma=.20, delta=.20, sigma_t=4, sigma_g=300),
        }
        training_queries = [
            ("coffee exports", "March 1987", "Brazil"),
            ("dollar", "April 1987", "Tokyo"),
            ("wheat", "May 1987", "Chicago"),
        ]
        out["training_queries"] = training_queries
        out["training_settings"] = candidates
        for label, config in candidates.items():
            for n, q in enumerate(training_queries, 1):
                check(f"training_{label}_{n}", lambda: top(q, config), valid_top)
    return all(v == "PASS" for v in checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ca", type=Path, help="Local HTTPS certificate. Password is prompted privately.")
    parser.add_argument("--training", action="store_true", help="Also export a small weight comparison for Task 5b")
    parser.add_argument("--raw-dir", type=Path, help="Alternative path to the original SGM files")
    args = parser.parse_args()
    if args.ca:
        if not args.ca.is_file():
            parser.error("Missing http_ca.crt")
        os.environ.update(ES_URL="https://localhost:9200", ES_CA_CERT=str(args.ca.resolve()),
                          ES_USERNAME=os.getenv("ES_USERNAME") or "elastic",
                          ES_PASSWORD=getpass("Elasticsearch password: "))
    from src.indexing.connection import get_es, ES_INDEX
    folder = Path("data/processed")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("dispatch-check-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".json")
    with get_es() as es:
        try:
            print("Connected:", es.info()["version"]["number"], "index:", ES_INDEX)
        except Exception as exc:
            raise SystemExit("Connection failed: " + type(exc).__name__ +
                             ". Check HTTPS, credentials and CA path.") from None
        ok = run(es, ES_INDEX, path, args.training, args.raw_dir)
    print("Local evidence:", path)
    if not ok:
        raise SystemExit("Review the flagged checks in the JSON before presenting.")
    print("Automated checks passed. Inspect rankings and the browser before the demo.")


if __name__ == "__main__":
    main()
