import json
from src.retrieval.search import hybrid_search



def load_queries():
    # Open queries.json
    with open('queries.json', 'r') as f:
        return json.load(f)

    # Load JSON
    # Return queries

def load_variants():
    # Open variants.json
    with open("variants.json", 'r' ) as f:
        return json.load(f)
    # Load and return variants

def build_pool():
    queries = load_queries()
    variants = load_variants()
    pool = {}

    for query in queries:
        query_id = query["id"]
        pool[query_id] = {"rankings": {}, "documents": {}}

        for variant, weights in variants.items():
            hits = hybrid_search(
                text_query=query["text_query"],
                temporal_query=query["temporal_query"],
                spatial_query=query["spatial_query"],
                top_k=20,
                ranking_weights=weights
            )

            # Save ranked article IDs
            pool[query_id]["rankings"][variant] = [
                hit["_id"] for hit in hits
            ]

            # Collect unique articles
            for hit in hits:
                pool[query_id]["documents"][hit["_id"]] = hit["_source"]

    return pool



def save_pool(pool):
        with open("evaluation/pool.json", "w") as f:
            json.dump(pool, f, indent=2)

def build_qrels(pool):
    qrels = {}

    for query_id, query_data in pool.items():
        qrels[query_id] = {}

        for article_id in query_data["documents"]:
            qrels[query_id][article_id] = None

    return qrels

def save_qrels(qrels):
    with open("evaluation/qrels.json", "x") as f:
        json.dump(qrels, f, indent=2)

if __name__ == "__main__":
    results = build_pool()
    save_pool(results)

    qrels = build_qrels(results)
    save_qrels(qrels)

    print("Pooling completed successfully")