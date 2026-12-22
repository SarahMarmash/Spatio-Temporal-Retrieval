from src.indexing.connection import get_es, ES_INDEX
from src.retrieval.temporal_score import parse_temporal_query
from datetime import date
from src.extraction.gazetteer import resolve
from src.retrieval.spatial_score import parse_spatial_query


def build_analytics_query(text_query="", temporal_query="", spatial_query=""):
    """Use the same filters for geographic and timeline reports."""
    query = {"match_all": {}}

    if text_query.strip():
        query = {
            "multi_match": {
                "query": text_query,
                "fields": ["title", "content"]
            }
        }

    # Temporal filter
    filters = []

    if temporal_query.strip():
        start_date, end_date = parse_temporal_query(
            temporal_query, "1987-10-20"
        )

        if start_date is None:
            raise ValueError("Invalid temporal query")

        filters.append({
            "range": {
                "date": {
                    "gte": f"{start_date}T00:00:00",
                    "lte": f"{end_date or start_date}T23:59:59"
                }
            }
        })

    # Spatial filter
    if spatial_query.strip():

        location_name = spatial_query.strip()

        # Identify country queries
        place = resolve(location_name)
        if place and place["kind"] == "country_or_territory":

            # Match geographic references within the country
            filters.append({
                "nested": {
                    "path": "georeferences",
                    "query": {
                        "term": {
                            "georeferences.country_code": place["country_code"]
                        }
                    }
                }
            })

        else:

            # Distance-based filtering for cities and other locations
            query_point = parse_spatial_query(location_name)

            if query_point is None:
                raise ValueError("Invalid spatial query")

            filters.append({
                "geo_distance": {
                    "distance": "500km",
                    "geopoint": query_point
                }
            })
    # Combine query and filters
    query = {
        "bool": {
            "must": [query],
            "filter": filters
        }
    }
    return query


def get_timeline(text_query="", temporal_query="", spatial_query=""):

    # Build text query
    query = build_analytics_query(text_query, temporal_query, spatial_query)

    # Date histogram
    aggregations = {
        "daily_articles": {
            "date_histogram": {
                "field": "date",
                "calendar_interval": "1d",
                "format": "yyyy-MM-dd",
                "min_doc_count": 0,
                "extended_bounds": {
                    "min": "1987-02-26",
                    "max": "1987-10-20"
                }
            }
        }
    }

    # Execute search
    with get_es() as es:
        response = es.search(index=ES_INDEX, query=query, aggs=aggregations,
                             size=0, allow_partial_search_results=False)
    if response.get("timed_out") or response.get("_shards", {}).get("failed"):
        raise RuntimeError("Incomplete timeline")

    # Extract results
    buckets = response["aggregations"]["daily_articles"]["buckets"]

    results = []

    for bucket in buckets:
        day = bucket["key_as_string"]
        count = bucket["doc_count"]
        results.append({"date": day, "count": count})

    return results


def plot_timeline(results):
    import matplotlib.pyplot as plt

    dates = [date.fromisoformat(item["date"]) for item in results]
    counts = [item["count"] for item in results]

    plt.figure(figsize=(12, 5))
    plt.plot(dates, counts, color="blue")

    plt.xlabel("Date")
    plt.ylabel("Number of Articles")
    plt.title("Documents Over Time")

    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    results = get_timeline(text_query="crude oil")
    plot_timeline(results)
