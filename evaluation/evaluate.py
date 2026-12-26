import json

from jsonschema.exceptions import relevance

from evaluation.metrics import (
    precision_at_k,
    average_precision,
    ndcg_at_k,
    mean_average_precision
)
def load_json(path):
    with open(path) as f:
        return json.load(f)
    # Open file
    # Load and return JSON

def evaluate_variant(variant, pool, qrels):
    precision_scores = []
    ap_scores = []
    ndcg_scores = []

    for query_id, query_data in pool.items():

        # Get ranked article IDs
        ranked_ids = query_data["rankings"][variant]


        # Get relevance judgments
        judgments = qrels[query_id]
        relevance = [judgments[str(article_id)] for article_id in ranked_ids] #relevance = [2, 0, 1]


        # Calculate metrics
        # Get all relevance grades for this query
        all_relevance = list(judgments.values())

        # Count all relevant documents in the pool
        total_relevant = sum(r > 0 for r in all_relevance)

        # Calculate metrics
        precision_scores.append(precision_at_k(relevance, 10))

        ap_scores.append(
            average_precision(relevance, total_relevant)
        )

        ndcg_scores.append(
            ndcg_at_k(relevance, all_relevance, 10))

        return {
            "Precision@10": sum(precision_scores) / len(precision_scores),
            "MAP": mean_average_precision(ap_scores),
            "nDCG@10": sum(ndcg_scores) / len(ndcg_scores)
        }
def evaluate_all():
        # Load evaluation files
        pool = load_json("evaluation/pool.json")
        qrels = load_json("evaluation/qrels.json")

        results = {}

        # Evaluate each variant
        for variant in ["A", "B", "C", "D"]:
            results[variant] = evaluate_variant(variant, pool, qrels)

        return results

if __name__ == "__main__":
    results = evaluate_all()

    print(json.dumps(results, indent=2))

    with open("evaluation/results.json", "w") as f:
        json.dump(results, f, indent=2)