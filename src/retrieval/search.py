import json
from pathlib import Path
import math
from elasticsearch.helpers import scan
import numpy as np
from src.indexing.connection import get_es, ES_INDEX
from src.indexing.embeddings import generate_embedding
from src.retrieval.temporal_score import (
    parse_temporal_query,
    temporal_score
)
from datetime import date
ROOT_DIR = Path(__file__).resolve().parents[2]
RANKING_PATH = ROOT_DIR / "config/ranking.json"
from src.retrieval.lexical import build_bm25_query
from src.retrieval.spatial_score import (
    parse_spatial_query,
    spatial_score
)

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
        if weight < 0:
            raise ValueError("Weights must be non-negative")

    # Check sum of weights
    if not math.isclose(sum(weights), 1.0):
        raise ValueError("Sum of weights must equal 1")
    # Check sigma values
    if config["sigma_t"] <= 0 or config["sigma_g"] <= 0:
        raise ValueError("Sigma values must be positive")
    # Return validated configuration
    return config


def normalize_bm25(score, k=5):
 return score/(score+k)



def normalize_semantic(score):
    # Convert the shifted cosine similarity from [0, 2] to [0, 1].
   return score/2

def calculate_final_score(
    bm25_score,
    semantic_score,
    temporal_score,
    spatial_score,
    config
):
    # Get weights from config
    alpha = config["alpha"]
    beta = config["beta"]
    gamma = config["gamma"]
    delta = config["delta"]

    # Calculate weighted score
    score = (
        alpha * bm25_score
        + beta * semantic_score
        + gamma * temporal_score
        + delta * spatial_score
    )

    return score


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
        ## because bm25 and semantinc depend in text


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


    # Return updated config


def hybrid_search(
    text_query="",
    temporal_query="",
    spatial_query="",
    top_k=10,
    reference_date="1987-10-20"
):
    # Load and validate configuration
    config = validate_ranking_config(load_ranking_config())

    # Resolve the spatial query once before scoring articles
    query_point = parse_spatial_query(spatial_query)

    weights = get_active_weights(
        text_query, temporal_query, spatial_query, config
    )

    es = get_es()

    # Parse temporal query
    start_date, end_date = parse_temporal_query(
        temporal_query, reference_date
    )

    if temporal_query.strip() and start_date is None:
        raise ValueError("Invalid temporal query")

    # Prepare text query
    query_vector = None
    base_query = {"match_all": {}}

    if text_query.strip():
        query_vector = generate_embedding(text_query)

        base_query = {
            "bool": {
                "filter": [{"match_all": {}}],
                "should": [
                    build_bm25_query(text_query)
                ],
                "minimum_should_match": 0
            }
        }

    # Retrieve articles
    hits = scan(
        client=es,
        index=ES_INDEX,
        query={
            "query": base_query,
            "track_scores": True,
            "fields": ["content_vector"]
        }
    )

    results = []

    for hit in hits:
        article = hit["_source"]

        bm25 = semantic = temporal = spatial = 0.0

        # BM25 and Semantic scores
        if query_vector is not None:
            bm25 = normalize_bm25(hit["_score"] or 0)

            vector = article.get("content_vector")

            if vector is None:
                vector = hit.get("fields", {}).get("content_vector")

            if vector is not None and len(vector) > 0:
                cosine = np.dot(query_vector, np.asarray(vector).flatten())
                semantic = normalize_semantic(np.clip(cosine, -1, 1) + 1)

        # Temporal score
        if start_date and article.get("date"):
            temporal = temporal_score(
                article["date"],
                start_date,
                end_date,
                sigma=weights["sigma_t"]
            )

        # Calculate spatial relevance
        if query_point is not None:
            spatial = spatial_score(
                article.get("geopoint"),
                query_point,
                sigma=weights["sigma_g"]
            )
        # Final weighted score
        hit["_score"] = float(calculate_final_score(
            bm25, semantic, temporal, spatial, weights
        ))

        results.append(hit)

    # Sort and return top K results
    results.sort(key=lambda hit: hit["_score"], reverse=True)

    return results[:top_k]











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