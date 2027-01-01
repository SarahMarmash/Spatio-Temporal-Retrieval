from src.indexing.connection import ES_INDEX


def autocomplete(es, prefix: str, index: str = ES_INDEX) -> list[str]:
    """Return up to 10 unique matching article titles."""

    prefix = prefix.strip()

    # Minimum three characters
    if len(prefix) < 3:
        return []

    # Try prefix matching first, then fuzzy matching
    for fuzziness in (0, "AUTO"):

        response = es.search(
            index=index,
            size=10,
            source=["title"],
            collapse={
                "field": "title.keyword"
            },
            query={
                "match": {
                    "title.autocomplete": {
                        "query": prefix,
                        "operator": "and",
                        "fuzziness": fuzziness,
                        "fuzzy_transpositions": True
                    }
                }
            }
        )

        hits = response["hits"]["hits"]

        if hits:
            return [
                hit["_source"]["title"]
                for hit in hits
            ]

    return []