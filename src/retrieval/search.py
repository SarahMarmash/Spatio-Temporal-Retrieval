import json
from pathlib import Path
import math
from elasticsearch.helpers import scan
from heapq import nlargest
from src.retrieval.semantic import text_score_query
from src.indexing.connection import get_es, ES_INDEX
from src.indexing.embeddings import generate_embedding
from src.retrieval.temporal_score import (
    parse_temporal_query,
    temporal_score
)
from src.retrieval.lexical import build_bm25_query
from src.retrieval.spatial_score import (
    parse_spatial_query,
    spatial_score
)

ROOT_DIR = Path(__file__).resolve().parents[2]
RANKING_PATH = ROOT_DIR / "config/ranking.json"


def load_ranking_config():
    with open(RANKING_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    return config


def validate_ranking_config(config):

    # Check required keys
    required_keys = [
        "alpha", "beta", "gamma",
        "delta", "sigma_t", "sigma_g"
    ]

    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required key: {key}")
    # Check non-negative weights
    weights = [
        config["alpha"],
        config["beta"],
        config["gamma"],
        config["delta"]
    ]

    for weight in weights:
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Weights must be non-negative")

    # Check sum of weights
    if not math.isclose(sum(weights), 1.0):
        raise ValueError("Sum of weights must equal 1")
    # Check sigma values
    if any(not math.isfinite(config[k]) or config[k] <= 0 for k in ("sigma_t", "sigma_g")):
        raise ValueError("Sigma values must be positive")
    # Return validated configuration
    return config


def get_active_weights(
    text_query,
    temporal_query,
    spatial_query,
    config
):
    # Copy the original weights
    weights = config.copy()

    # Disable text weights if text query is empty
    if not text_query or not text_query.strip():
        weights["alpha"] = 0
        weights["beta"] = 0

    # Disable temporal weight if temporal query is empty
    if not temporal_query or not temporal_query.strip():
        weights["gamma"] = 0

    # Disable spatial weight if spatial query is empty
    if not spatial_query or not spatial_query.strip():
        weights["delta"] = 0

    # Calculate total active weight
    total = (
            weights["alpha"]
            + weights["beta"]
            + weights["gamma"]
            + weights["delta"]
    )

    # Handle zero total weight
    if total == 0:
        raise ValueError("No active query components with positive weights")

    # Normalize active weights
    for key in ["alpha", "beta", "gamma", "delta"]:
        weights[key] = weights[key] / total

    return weights


def hybrid_search(
    text_query="",
    temporal_query="",
    spatial_query="",
    top_k=10,
    reference_date="1987-10-20",
    *, ranking_config=None
):
    # Load and validate configuration
    config = validate_ranking_config(load_ranking_config() if ranking_config is None else ranking_config)

    # Resolve the spatial query once before scoring articles
    query_point = parse_spatial_query(spatial_query)

    weights = get_active_weights(
        text_query, temporal_query, spatial_query, config
    )

    # Parse temporal query
    start_date, end_date = parse_temporal_query(
        temporal_query, reference_date
    )

    if temporal_query.strip() and start_date is None:
        raise ValueError("Invalid temporal query")

    query = {"match_all": {}}
    if text_query.strip():
        lexical = {"bool": {
            "filter": [{"match_all": {}}],
            "should": [build_bm25_query(text_query)],
            "minimum_should_match": 0,
        }}
        query = text_score_query(lexical, generate_embedding(text_query),
                                 weights["alpha"], weights["beta"])

    def ranked(hits):
        for hit in hits:
            article = hit["_source"]
            if text_query.strip() and hit.get("_score") is None:
                raise RuntimeError("Elasticsearch did not return text scores")
            score = float(hit["_score"]) if text_query.strip() else 0.0
            if start_date and article.get("date"):
                score += weights["gamma"] * temporal_score(
                    article["date"], start_date, end_date, sigma=weights["sigma_t"]
                )
            if query_point is not None:
                score += weights["delta"] * spatial_score(
                    article.get("geopoint"), query_point, sigma=weights["sigma_g"]
                )
            hit["_score"] = score
            yield hit

    # Apply both decays before top-k selection. Keep only k articles in memory.
    with get_es() as es:
        hits = scan(client=es, index=ES_INDEX, request_timeout=120, query={
            "query": query, "track_scores": True,
            "_source": {"excludes": ["content_vector"]},
        }, allow_partial_search_results=False)
        return nlargest(top_k, ranked(hits),
                        key=lambda hit: (hit["_score"], -int(hit["_id"])))


if __name__ == "__main__":

    results = hybrid_search(
        text_query="cocoa harvest",
        temporal_query="February 1987",
        top_k=10
    )

    for hit in results:
        article = hit["_source"]

        print(
            article["id"],
            article["title"],
            article["date"],
            hit["_score"]
        )
