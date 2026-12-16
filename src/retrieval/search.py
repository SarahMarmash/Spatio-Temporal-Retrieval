import json
from pathlib import Path
import math
from src.indexing.connection import get_es, ES_INDEX
from src.indexing.embeddings import generate_embedding
from src.retrieval.temporal_score import (
    parse_temporal_query,
    temporal_score
)
from datetime import date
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

    # Load ranking configuration
    config = load_ranking_config()


    # Validate configuration
    config = validate_ranking_config(config)

    # Get active weights
    weights = get_active_weights(
        text_query,
        temporal_query,
        spatial_query,
        config
    )


    # Connect to Elasticsearch
    es=get_es()

    # Parse temporal query

    start_date, end_date = parse_temporal_query(
        temporal_query,
        reference_date
    )
    if temporal_query and temporal_query.strip():
        if start_date is None:
            raise ValueError("Invalid temporal query")


    # Parse spatial query
    query_location = None


        # Extract geographic location


        # Get coordinates

        # Validate extracted location

    query_vector = None

    if text_query and text_query.strip():
        query_vector = generate_embedding(text_query)


    # Calculate ranking scores
    base_query = {
        "match_all": {}
    }
    if text_query and text_query.strip():
        base_query = {
            "bool": {
                "filter": [
                    {"match_all": {}}
                ],
                "should": [
                    {
                        "multi_match": {
                            "query": text_query,
                            "fields": ["title^3", "content"]
                        }
                    }
                ],
                "minimum_should_match": 0
            }
        }

    # Combine scores
    # Prepare script parameters
    # Convert query dates to epoch days
    epoch = date(1970, 1, 1)

    start_day = None
    end_day = None

    if start_date is not None:
        start_day = (date.fromisoformat(start_date) - epoch).days

        if end_date is not None:
            end_day = (date.fromisoformat(end_date) - epoch).days
        else:
            end_day = start_day
    params = {
        "alpha": weights["alpha"],
        "beta": weights["beta"],
        "gamma": weights["gamma"],
        "delta": weights["delta"],
        "sigma_t": weights["sigma_t"],
        "sigma_g": weights["sigma_g"],
        "query_vector": query_vector,
        "start_day": start_day,
        "end_day": end_day
    }
    script_source = """
        double bm25 = 0.0;
        double semantic = 0.0;
        double temporal = 0.0;
        double spatial = 0.0;

        // BM25 Score
        if (params.alpha > 0) {
            bm25 = _score / (_score + 5.0);
        }

        // Semantic Score
        if (params.beta > 0 && params.query_vector != null) {
            if (doc['content_vector'].size() > 0) {
                semantic = (
                    cosineSimilarity(
                        params.query_vector,
                        'content_vector'
                    ) + 1.0
                ) / 2.0;
            }
        }

        // Temporal Score
        if (params.gamma > 0 && params.start_day != null) {
            if (doc['date'].size() > 0) {

                double article_day = Math.floor(
                    doc['date'].value.toInstant().toEpochMilli()
                    / 86400000.0
                );

                double distance = 0.0;

                if (article_day < params.start_day) {
                    distance = params.start_day - article_day;
                }
                else if (article_day > params.end_day) {
                    distance = article_day - params.end_day;
                }

                temporal = Math.exp(
                    -(distance * distance) /
                    (2.0 * params.sigma_t * params.sigma_t)
                );
            }
        }

        // TODO: Spatial Scoring

        // Final Weighted Score
        double final_score =
              params.alpha * bm25
            + params.beta * semantic
            + params.gamma * temporal
            + params.delta * spatial;

        return final_score;
    """

    # Build Elasticsearch query
    search_query = {
        "script_score": {
            "query": base_query,
            "script": {
                "source": script_source,
                "params": params
            }
        }
    }

    # Execute search
    response = es.search(
        index=ES_INDEX,
        query=search_query,
        size=top_k
    )

    # Return results
    return response["hits"]["hits"]
    # Sort results

    # Return top K results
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