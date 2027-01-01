"""Judge articles interactively with --judge, then run without flags to score."""
import argparse
import json
from statistics import mean

from evaluation.metrics import ndcg_at_k, precision_at_k
from evaluation.pooling import DEPTH, FIELDS, OUT, TOTAL, load_json


def validate(pool, qrels):
    if set(pool) != {f"Q{i}" for i in range(1, 16)} or set(qrels) != set(pool):
        raise ValueError("Expected matching Q1 through Q15 in pool and judgments")
    for qid, row in pool.items():
        keys = set(row["documents"])
        if keys != set(qrels[qid]) or set(row["rankings"]) != set("ABCD"):
            raise ValueError(f"{qid}: inconsistent pool or judgments")
        if keys != set().union(*row["rankings"].values()):
            raise ValueError(f"{qid}: pool is not the union of the top lists")
        for variant, top in row["rankings"].items():
            ranks = row["ranks"][variant]
            if (len(top) != DEPTH or set(ranks) != keys or
                    len(set(ranks.values())) != len(keys) or
                    any(type(i) is not int or not 1 <= i <= TOTAL for i in ranks.values()) or
                    any(ranks[uid] != i for i, uid in enumerate(top, 1))):
                raise ValueError(f"{qid}/{variant}: invalid rankings")
        for uid, grade in qrels[qid].items():
            if grade is not None and (type(grade) is not int or grade not in (0, 1, 2)):
                raise ValueError(f"{qid}/{uid}: expected 0, 1, 2 or null")


def judge(pool, qrels, selected):
    """Hide variant names/ranks. Save each human decision before moving on."""
    path = OUT / "qrels.json"
    if not set(selected).issubset(pool):
        raise ValueError("Use query IDs Q1 through Q15")
    for qid in selected:
        row = pool[qid]
        query = row["query"]
        for uid in sorted(row["documents"], key=int):
            if qrels[qid][uid] is not None:
                continue
            doc = row["documents"][uid]
            print("\n", qid, " | ".join(query[k] or "-" for k in FIELDS))
            print("NEWID", uid, doc.get("date"), doc.get("dateline"))
            print(doc.get("title") or "", doc.get("content") or "", sep="\n")
            while True:
                grade = input("0 unrelated, 1 partial, 2 fully relevant, q save and quit: ").strip().lower()
                if grade in ("0", "1", "2", "q"):
                    break
            if grade == "q":
                return
            qrels[qid][uid] = int(grade)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(qrels, indent=2), encoding="utf-8")
            tmp.replace(path)
    print("Selected queries judged.")


def evaluate_variant(variant, pool, qrels):
    rows = {}
    for qid, row in pool.items():
        grades = qrels[qid]
        ranked = [grades[uid] for uid in row["rankings"][variant]]
        # All judged relevant articles count, even below 20 in this variant.
        # Unjudged articles outside the pool contribute zero gain.
        relevant = sorted(row["ranks"][variant][uid] for uid, value in grades.items() if value > 0)
        ap = mean(i / rank for i, rank in enumerate(relevant, 1)) if relevant else 0.0
        rows[qid] = {
            "Precision@10": precision_at_k(ranked, 10),
            "AP": ap,
            "nDCG@10": ndcg_at_k(ranked, list(grades.values()), 10),
        }
    means = {("MAP" if k == "AP" else k): mean(x[k] for x in rows.values())
             for k in ("Precision@10", "AP", "nDCG@10")}
    return means, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", nargs="*", help="Resume judgments for all or selected query IDs")
    args = parser.parse_args()
    if not all((OUT / f).is_file() for f in ("pool.json", "qrels.json")):
        parser.error("First run python -m evaluation.pooling --build")
    run = load_json(OUT / "pool.json")
    pool = run["queries"]
    qrels = load_json(OUT / "qrels.json")
    validate(pool, qrels)
    if args.judge is not None:
        judge(pool, qrels, [i.upper() for i in args.judge] or list(pool))
        return
    pending = sum(g is None for q in qrels.values() for g in q.values())
    if pending:
        parser.error(f"{pending} judgments missing. Run python -m evaluation.evaluate --judge")
    results, details = {}, {}
    for name in "ABCD":
        results[name], details[name] = evaluate_variant(name, pool, qrels)
    print(json.dumps(results, indent=2))
    report = dict(means=results, per_query=details, configs=run["configs"],
                  policy="Binary relevance >= 1. AP uses full ranks with unjudged items scored 0.")
    (OUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
