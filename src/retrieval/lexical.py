from src.indexing.connection import ES_INDEX


def build_bm25_query(text_query: str) -> dict:
    """Build a BM25 query with title boosting and full-term matching bonus."""

    text_query = (text_query or "").strip()

    if not text_query:
        return {"match_none": {}}

    base_query = {
        "multi_match": {
            "query": text_query,
            "fields": ["title^3", "content"],
            "type": "best_fields"
        }
    }

    # No additional bonus for single-word queries
    if len(text_query.split()) == 1:
        return base_query

    return {
        "bool": {
            "must": [
                base_query
            ],
            "should": [
                {
                    "multi_match": {
                        "query": text_query,
                        "fields": ["title", "content"],
                        "operator": "and",
                        "type": "best_fields"
                    }
                }
            ],
            "minimum_should_match": 0
        }
    }

def lexical_search(
    es,
    text_query: str,
    top_k: int = 10,
    index: str = ES_INDEX
) -> list[dict]:
    """Retrieve the top matching articles using BM25."""

    text_query = (text_query or "").strip()

    if not text_query or top_k <= 0:
        return []

    query = build_bm25_query(text_query)

    response = es.search(
        index=index,
        size=top_k,
        query=query,
        source=[
            "id",
            "title",
            "content",
            "date",
            "geopoint"
        ]
    )

    return response["hits"]["hits"]