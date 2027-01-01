"""Compute cosine similarity in Elasticsearch, using one script per document."""
from src.indexing.connection import ES_INDEX, get_es
from src.indexing.embeddings import generate_embedding


def text_score_query(base_query, vector, alpha, beta):
    # Elasticsearch supplies the lexical score through _score.
    """Combine normalized lexical and cosine scores in Elasticsearch."""
    return {"script_score": {
        "query": base_query,
        "script": {
            "source": """
                double lexical = _score / (_score + 5.0);
                double semantic = 0.0;
                if (doc['content_vector'].size() != 0) {
                    double c = cosineSimilarity(params.q, 'content_vector');
                    semantic = (1.0 + Math.max(-1.0, Math.min(1.0, c))) / 2.0;
                }
                return params.alpha * lexical + params.beta * semantic;
            """,
            "params": {"q": vector, "alpha": alpha, "beta": beta}
        }
    }}


def semantic_search(query, top_k=10):
    """Rank all documents by embedding similarity alone."""
    scored = text_score_query({"match_all": {}}, generate_embedding(query), 0.0, 1.0)
    with get_es() as es:
        return es.search(index=ES_INDEX, query=scored, size=top_k,
                         source_excludes=["content_vector"])["hits"]["hits"]
