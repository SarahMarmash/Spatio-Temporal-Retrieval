"""Top geographic references in the whole Reuters archive or filtered articles."""
from src.analytics.temporal import build_analytics_query
from src.indexing.connection import ES_INDEX, get_es


# Compare original Reuters tags with explicit country references and with all
# references in the country (including city and state mentions).
COUNTRIES = {"US": ("United States", "usa"), "GB": ("United Kingdom", "uk"),
             "JP": ("Japan", "japan")}


def top_places(raw):
    # The 4,096 shard candidates cover every distinct key in Reuters-21578.
    options = {"size": 10, "shard_size": 4096, "order": {"articles": "desc"}}
    if raw:
        group = {"terms": {"field": "georeferences.text", **options}}
    else:
        # Do not combine homonyms like London, GB and London, US.
        group = {"multi_terms": {"terms": [
            {"field": "georeferences.name"},
            {"field": "georeferences.country_code", "missing": "-"},
            {"field": "georeferences.kind"},
            {"field": "georeferences.geonameid", "missing": "-"},
        ], **options}}
    group["aggs"] = {
        "articles": {"reverse_nested": {}},
        "point": {"geo_centroid": {"field": "georeferences.location"}},
    }
    return group


def build_aggregations():
    tags = {cc: {"term": {"places": tag}} for cc, (_, tag) in COUNTRIES.items()}
    by_country = {cc: {"term": {"georeferences.country_code": cc}} for cc in COUNTRIES}
    return {
        "labels": {"filters": {"filters": tags}},
        "geo": {
            "nested": {"path": "georeferences"},
            "aggs": {
                "covered": {"reverse_nested": {}},
                "original": top_places(raw=True),
                "normalized": top_places(raw=False),
                "countries": {
                    "filters": {"filters": by_country},
                    "aggs": {
                        "any_place": {"reverse_nested": {}},
                        "direct": {
                            "filter": {"term": {"georeferences.kind": "country_or_territory"}},
                            "aggs": {"articles": {"reverse_nested": {}}},
                        },
                    },
                },
                # Zoom 4 has at most 16 x 16 tiles worldwide.
                "tiles": {
                    "geotile_grid": {"field": "georeferences.location", "precision": 4, "size": 256},
                    "aggs": {
                        "articles": {"reverse_nested": {}},
                        "point": {"geo_centroid": {"field": "georeferences.location"}},
                    },
                },
            },
        },
    }


def format_report(response):
    aggs = response["aggregations"]
    geo = aggs["geo"]

    def ranked(group):
        rows = []
        for bucket in geo[group]["buckets"]:
            key = bucket["key"]
            name = key if isinstance(key, str) else f"{key[0]} ({key[1]})"
            if not isinstance(key, str) and key[1] == "-":
                name = key[0]
            rows.append({"place": name, "count": bucket["articles"]["doc_count"],
                         "location": bucket["point"].get("location")})
        return rows

    comparison = []
    for code, (name, tag) in COUNTRIES.items():
        country = geo["countries"]["buckets"][code]
        comparison.append({
            "country": name, "label": tag,
            "reuters": aggs["labels"]["buckets"][code]["doc_count"],
            "direct": country["direct"]["articles"]["doc_count"],
            "any_place": country["any_place"]["doc_count"],
        })
    cells = [{"location": b["point"]["location"], "count": b["articles"]["doc_count"]}
             for b in geo["tiles"]["buckets"] if b["point"].get("location")]
    return {"total": response["hits"]["total"]["value"],
            "with_references": geo["covered"]["doc_count"],
            "original": ranked("original"), "normalized": ranked("normalized"),
            "comparison": comparison, "tiles": cells}


def get_geographic_report(text_query="", temporal_query="", spatial_query=""):
    query = build_analytics_query(text_query, temporal_query, spatial_query)
    with get_es() as es:
        response = es.search(index=ES_INDEX, query=query, size=0, track_total_hits=True,
                             allow_partial_search_results=False, aggs=build_aggregations())
    if response.get("timed_out") or response.get("_shards", {}).get("failed", 0):
        raise RuntimeError("Incomplete geographic aggregation")
    return format_report(response)
