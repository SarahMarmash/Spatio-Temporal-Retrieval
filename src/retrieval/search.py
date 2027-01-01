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
from src.retrieval.rerank import WINDOW, eligible, rerank_hits
from src.retrieval.spatial_score import (
    parse_spatial_query,
    spatial_score
)

ROOT_DIR = Path(__file__).resolve().parents[2]
RANKING_PATH = ROOT_DIR / "config/ranking.json"


def load_ranking_config():
    """Read the ranking weights and decay settings."""
    with open(RANKING_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


WEIGHT_KEYS = ("alpha", "beta", "gamma", "delta")


def validate_ranking_config(config):
    """Check the weight total and positive decay scales."""
    required_keys = WEIGHT_KEYS + ("sigma_t", "sigma_g")
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required key: {key}")
    weights = [config[key] for key in WEIGHT_KEYS]
    for weight in weights:
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Weights must be non-negative")

    if not math.isclose(sum(weights), 1.0):
        raise ValueError("Sum of weights must equal 1")
    if any(not math.isfinite(config[k]) or config[k] <= 0 for k in ("sigma_t", "sigma_g")):
        raise ValueError("Sigma values must be positive")
    return config


def get_active_weights(
    text_query,
    temporal_query,
    spatial_query,
    config
):
    """Redistribute weight across the supplied query components."""
    weights = config.copy()

    if not text_query or not text_query.strip():
        weights["alpha"] = 0
        weights["beta"] = 0

    if not temporal_query or not temporal_query.strip():
        weights["gamma"] = 0

    if not spatial_query or not spatial_query.strip():
        weights["delta"] = 0

    total = sum(weights[key] for key in WEIGHT_KEYS)
    if total == 0:
        raise ValueError("No active query components with positive weights")

    for key in WEIGHT_KEYS:
        weights[key] = weights[key] / total

    return weights


def hybrid_search(
    text_query="",
    temporal_query="",
    spatial_query="",
    top_k=10,
    reference_date="1987-10-20",
    *, ranking_config=None, ids_only=False, include_context=False
):
    """Return ranked hits, optional UI context, or numeric IDs for evaluation."""
    config = validate_ranking_config(load_ranking_config() if ranking_config is None else ranking_config)

    # Resolve the spatial query once before scoring articles
    query_point = parse_spatial_query(spatial_query)

    weights = get_active_weights(
        text_query, temporal_query, spatial_query, config
    )

    start_date, end_date = parse_temporal_query(
        temporal_query, reference_date
    )

    if temporal_query.strip() and start_date is None:
        raise ValueError("Invalid temporal query")

    query = {"match_all": {}}
    has_text = bool(text_query.strip())
    use_rerank = eligible(text_query, weights)
    if has_text:
        # Keep semantic matches even when no query terms match.
        lexical = {"bool": {
            "filter": [{"match_all": {}}],
            "should": [build_bm25_query(text_query)],
            "minimum_should_match": 0,
        }}
        query_vector = generate_embedding(text_query)
        query = text_score_query(lexical, query_vector,
                                 weights["alpha"], weights["beta"])

    # The scan includes every document. Check availability independently
    # of the topic, place, and the number of hits requested.
    explain = include_context and not ids_only
    text_weight = weights["alpha"] + weights["beta"]
    period_end = end_date or start_date
    has_publications = False

    def ranked(hits):
        nonlocal has_publications
        """Add temporal and spatial scores to each search hit."""
        for hit in hits:
            article = hit["_source"]
            if has_text and hit.get("_score") is None:
                raise RuntimeError("Elasticsearch did not return text scores")
            score = float(hit["_score"]) if has_text else 0.0
            if explain and has_text and text_weight:
                # ES has applied only BM25 and cosine at this point.
                hit["_text_score"] = score / text_weight
            if start_date and article.get("date"):
                if explain and not has_publications:
                    has_publications = start_date <= article["date"][:10] <= period_end
                score += weights["gamma"] * temporal_score(
                    article["date"], start_date, end_date, sigma=weights["sigma_t"]
                )
            if query_point is not None:
                score += weights["delta"] * spatial_score(
                    article.get("geopoint"), query_point, sigma=weights["sigma_g"]
                )
            hit["_score"] = score
            yield hit

    # A fixed window makes the first ten consistent for UI and full-rank evaluation.
    limit = max(top_k, WINDOW) if use_rerank else top_k
    with get_es() as es:
        hits = scan(client=es, index=ES_INDEX, request_timeout=120, query={
            "query": query, "track_scores": True,
            "_source": ["date", "geopoint"] if ids_only else {"excludes": ["content_vector"]},
        }, allow_partial_search_results=False)
        if ids_only:
            # Keep only scores and IDs when evaluating the full ranking for MAP.
            pairs = sorted((-h["_score"], int(h["_id"])) for h in ranked(hits))
            ids = [uid for _, uid in pairs]
            if use_rerank and ids:
                # Avoid sending full article bodies through the entire scoring scan.
                response = es.mget(index=ES_INDEX, ids=ids[:WINDOW],
                                   source_includes=["title", "content"])
                docs = {int(d["_id"]): d["_source"] for d in response["docs"] if d.get("found")}
                if set(docs) != set(ids[:WINDOW]):
                    raise RuntimeError("Incomplete reranking window")
                head = [{"_id": uid, "_source": docs[uid], "_score": -score}
                        for score, uid in pairs[:WINDOW]]
                ids[:WINDOW] = [h["_id"] for h in rerank_hits(text_query, head, query_vector)]
            return ids[:top_k]
        results = nlargest(limit, ranked(hits),
                           key=lambda hit: (hit["_score"], -int(hit["_id"])))
        if use_rerank:
            results = rerank_hits(text_query, results, query_vector)
        results = results[:top_k]
        if not explain:
            return results
        text_scores = [h.pop("_text_score") for h in results if "_text_score" in h]
        return {"hits": results, "context": {
            "period_start": start_date,
            "period_end": period_end,
            "has_publications": has_publications if start_date else None,
            "best_text_score": max(text_scores, default=None),
        }}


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
