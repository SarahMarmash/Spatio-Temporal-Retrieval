"""Task 6C. Run python -m evaluation.pooling --help from the project root."""
import argparse
import json
import os
from getpass import getpass
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "processed" / "task6c"
TOTAL = 21578
DEPTH = 20
KEYS = ("alpha", "beta", "gamma", "delta")
FIELDS = ("text_query", "temporal_query", "spatial_query")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_queries():
    queries = load_json(HERE / "queries.json")
    ids = [q["id"] for q in queries]
    if len(ids) != 15 or set(ids) != {f"Q{i}" for i in range(1, 16)}:
        raise ValueError("Expected exactly one entry for each of Q1 through Q15")
    for q in queries:
        if not all(isinstance(q[k], str) for k in FIELDS) or not any(q[k].strip() for k in FIELDS):
            raise ValueError(f"Invalid query: {q['id']}")
    return queries


def load_variants():
    from src.retrieval.search import load_ranking_config, validate_ranking_config

    base = validate_ranking_config(load_ranking_config())
    masks = load_json(HERE / "variants.json")
    if set(masks) != set("ABCD"):
        raise ValueError("Expected variants A, B, C and D")
    configs = {}
    for name, enabled in masks.items():
        if not enabled or not set(enabled).issubset(KEYS):
            raise ValueError(f"Invalid signal list for {name}")
        config = base.copy()
        total = sum(base[k] for k in KEYS if k in enabled)
        if not total:
            raise ValueError(f"No positive weights for {name}")
        for k in KEYS:
            config[k] = base[k] / total if k in enabled else 0.0
        configs[name] = validate_ranking_config(config)
    return configs


def components(query, config):
    # Text contributes to both BM25 and semantic similarity.
    active = [config["alpha"] or config["beta"], config["gamma"], config["delta"]]
    return tuple(query[k].strip() if use else "" for k, use in zip(FIELDS, active))


def rank_query(query, configs, search):
    """Generate full ranks. With no usable signal all scores tie at zero."""
    corpus = range(1, TOTAL + 1)
    orders = {}
    for name, config in configs.items():
        inputs = components(query, config)
        if any(inputs):
            ids = search(*inputs, top_k=TOTAL, ranking_config=config, ids_only=True)
            if len(ids) != TOTAL or set(ids) != set(corpus):
                raise ValueError(f"{query['id']} {name}: incomplete or duplicate Reuters IDs")
        else:
            ids = list(corpus)  # Same numeric tie-break as hybrid_search.
        orders[name] = ids
        print(f"  {name}: {ids[:3]}" + (" (all tied by NEWID)" if not any(inputs) else ""),
              flush=True)
    return orders


def pool_query(query, configs, search, es, index):
    orders = rank_query(query, configs, search)
    top = {name: [str(uid) for uid in ids[:DEPTH]] for name, ids in orders.items()}
    union = {uid for ids in top.values() for uid in ids}
    # A pooled article can be below rank 20 in another variant. Keep its
    # actual rank there so AP is not accidentally truncated to the top 20.
    ranks = {name: {str(uid): n for n, uid in enumerate(ids, 1) if str(uid) in union}
             for name, ids in orders.items()}
    response = es.mget(index=index, ids=sorted(union, key=int),
                       source_includes=["title", "content", "date", "dateline"])
    docs = {row["_id"]: row["_source"] for row in response["docs"] if row.get("found")}
    if set(docs) != union:
        raise RuntimeError(f"{query['id']}: missing documents in the index")
    print(f"  Unique articles to judge: {len(docs)}", flush=True)
    return dict(query=query, rankings=top, ranks=ranks, documents=docs)


def build_pool(queries, configs):
    from src.indexing.connection import ES_INDEX, get_es
    from src.retrieval.search import hybrid_search

    pool = {}
    with get_es() as es:
        count = es.count(index=ES_INDEX)["count"]
        print(f"Index: {ES_INDEX} | Articles: {count:,}", flush=True)
        if count != TOTAL:
            raise ValueError(f"Expected {TOTAL} articles. Check ES_INDEX.")
        for q in queries:
            print(q["id"], *(q[k] for k in FIELDS), flush=True)
            pool[q["id"]] = pool_query(q, configs, hybrid_search, es, ES_INDEX)
    return pool


def save_pool(pool, configs):
    OUT.mkdir(parents=True, exist_ok=True)
    qrels = {qid: dict.fromkeys(data["documents"]) for qid, data in pool.items()}
    # Exclusive creation protects the students' previous judgments.
    for name, value in [("pool.json", dict(configs=configs, queries=pool)), ("qrels.json", qrels)]:
        with (OUT / name).open("x", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
    print("Saved pool and blank judgments in", OUT)
    print("Total article-query pairs:", sum(map(len, qrels.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check the plan without connecting")
    mode.add_argument("--preview", nargs="+", metavar="QID", help="Run chosen queries without saving")
    mode.add_argument("--build", action="store_true", help="Run all 15 queries and create a fresh pool")
    parser.add_argument("--ask-password", action="store_true", help="Prompt for ES_PASSWORD")
    args = parser.parse_args()
    queries = load_queries()
    if args.preview:
        selected = {i.upper() for i in args.preview}
        queries = [q for q in queries if q["id"] in selected]
        if len(queries) != len(selected):
            parser.error("Use query IDs Q1 through Q15")
    if args.build and any((OUT / n).exists() for n in ("pool.json", "qrels.json", "results.json")):
        parser.error(f"Previous evaluation exists at {OUT}. Keep or move it before a new run.")
    if args.ask_password and not args.check:
        os.environ["ES_PASSWORD"] = getpass("Elasticsearch password: ")
    configs = load_variants()
    print(f"Queries: {len(queries)} | Variants: {len(configs)} | Pool depth: {DEPTH}")
    for name, config in configs.items():
        ties = [q["id"] for q in queries if not any(components(q, config))]
        print(name, " ".join(f"{k}={config[k]:.4f}" for k in KEYS), "| ID ties:", ", ".join(ties) or "-")
    if args.check:
        print("Plan OK. No search run or files written.")
        return
    pool = build_pool(queries, configs)
    if args.build:
        save_pool(pool, configs)
    else:
        print("Preview OK. No files written.")


if __name__ == "__main__":
    main()
