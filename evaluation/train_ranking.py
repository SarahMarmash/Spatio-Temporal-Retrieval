import json
from pathlib import Path
from src.retrieval.search import hybrid_search

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/processed/training_pool_repeat.json"

CONFIGS = {
    "current": dict(alpha=0.4, beta=0.3, gamma=0.15, delta=0.15,
                    sigma_t=7, sigma_g=500),
    "alternative": dict(alpha=0.35, beta=0.25, gamma=0.2, delta=0.2,
                        sigma_t=4, sigma_g=300)
}


def build_training_pool():
    queries = json.loads(
        (ROOT / "evaluation/training_queries.json").read_text()
    )
    pool = {}

    for q in queries:
        rankings, documents = {}, {}

        for name, config in CONFIGS.items():
            hits = hybrid_search(
                q["text_query"],
                q["temporal_query"],
                q["spatial_query"],
                top_k=10,
                ranking_config=config
            )

            rankings[name] = [h["_id"] for h in hits]
            documents.update({h["_id"]: h["_source"] for h in hits})

        pool[q["id"]] = {
            "query": q,
            "rankings": rankings,
            "documents": documents
        }

    return pool


if __name__ == "__main__":
    if OUTPUT.exists():
        raise FileExistsError("Training pool already exists")

    with OUTPUT.open("x") as f:
        json.dump(build_training_pool(), f, indent=2)