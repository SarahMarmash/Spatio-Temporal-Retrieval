from src.indexing.connection import get_es, ES_INDEX
from src.indexing.embeddings import generate_embedding

def semantic_search(query, top_k=10):
    es=get_es()
    query_vector = generate_embedding(query)

    search_query ={
        "script_score":{
            "query": {
                "match_all": {}
            },
            "script": {
                "source": "cosineSimilarity(params.query_vector, 'content_vector') + 1.0",
                "params": {"query_vector": query_vector}

            }
        }

    }

    def semantic_search(query, top_k=10):
        es = get_es()
        query_vector = generate_embedding(query)

        search_query = {
            "script_score": {
                "query": {
                    "match_all": {}
                },
                "script": {
                    "source": "cosineSimilarity(params.query_vector, 'content_vector') + 1.0",
                    "params": {"query_vector": query_vector}

                }
            }

        }

    response = es.search(
        index=ES_INDEX,
        query=search_query,
        size=top_k
    )

    return response["hits"]["hits"]




