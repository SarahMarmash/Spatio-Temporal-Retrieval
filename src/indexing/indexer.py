import json
from pathlib import Path
from collections import Counter
from countryinfo import CountryInfo
from src.extraction import geocoder
from src.indexing.embeddings import generate_embeddings
from src.indexing.connection import get_es, ES_INDEX
from elasticsearch.helpers import streaming_bulk
import logging
ROOT_DIR = Path(__file__).resolve().parents[2]

LOG_PATH = ROOT_DIR / "outputs/logs/indexing.log"
ARTICLES_PATH = ROOT_DIR / "data/processed/articles.jsonl"

LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    encoding="utf-8"
)


def load_articles(path):
    articles = []

    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                articles.append(json.loads(line))

    return articles



def build_temporal_lookup(articles):
    lookup = {}
    for article in articles:
        article_id =str( article["article_id"])
        lookup[article_id] = article["temporal_expressions"]
    return lookup

def merge_temporal(articles, temporal_lookup):
    for article in articles:
        article_id =str( article["id"])
        article["temporal_expressions"] = temporal_lookup[article_id]

    return articles



def build_geo_lookup(articles):
    lookup = {}
    for article in articles:
        article_id =str( article["article_id"])
        lookup[article_id] = article["georeferences"]

    return lookup
def merge_geo(articles, geo_lookup):
    for article in articles:
        article_id = str(article["id"])
        article["georeferences"] = geo_lookup[article_id]

    return articles

def get_country_centroid(country):
    try:
        lat, lon = CountryInfo(country).latlng()

        return {"lat": lat, "lon": lon}

    except (KeyError, ValueError, TypeError):
        return None

def resolve_geopoint(article):
    dateline=article.get("dateline")
    if dateline:
        city = dateline.split(",")[0].strip()
        location = geocoder(city)
        if location:
            return location,"dateline"

    georeferences = article.get("georeferences", [])
    if georeferences:
        names=[]
        for geo in georeferences:
            names.append(geo["text"])

        counts = Counter(names)
        most_frequent = counts.most_common(1)[0][0]
        for geo in georeferences:
            if geo["text"] == most_frequent:
                return geo["location"],"georeference"

        place=article.get("place")

        if place:
            country = place[0]
            location = get_country_centroid(country)

            if location:
                return location, "places"
        return None, None

def add_geopoints(articles):

    for article in articles:

        # Call resolve_geopoint()
        location, source = resolve_geopoint(article)

        # Add geopoint  and source to article
        article["geopoint"] = location
        article["geopoint_source"] = source




    return articles

def add_embeddings(articles):
    texts = []

    for article in articles:
        title = article.get("title") or ""
        content = article.get("content") or ""

        text = title + "\n" + content
        texts.append(text)

    vectors = generate_embeddings(texts, batch_size=32)

    for article, vector in zip(articles, vectors):
        article["content_vector"] = vector

    return articles

def generate_actions(articles):
    for article in articles:
        article_id = str(article["id"])

        yield {
            "_index": ES_INDEX,
            "_id": article_id,
            "_source": article
        }


def bulk_index(articles):
    es = get_es()

    success = 0
    failed = 0

    logging.info("Indexing started")

    for ok, result in streaming_bulk(
        client=es,
        actions=generate_actions(articles),
        chunk_size=1000,
        raise_on_error=False
    ):
        if ok:
            success += 1
        else:
            failed += 1
            logging.error(f"Indexing failed: {result}")

    return success, failed

def verify_index():
    es = get_es()

    es.indices.refresh(index=ES_INDEX)

    response = es.count(index=ES_INDEX)
    count = response["count"]

    print(f"Total indexed articles: {count}")

    if count == 21578:
        print("All articles indexed successfully.")
    else:
        logging.warning(f"Expected 21578 articles, found {count}")

    return count

if __name__ == "__main__":
    articles = [
        {"id": 1, "title": "Oil prices"},
        {"id": 2, "title": "Gold prices"}
    ]

    temporal_articles = [
        {
            "article_id": 1,
            "temporal_expressions": [
                {"text": "last year", "value": "1986"}
            ]
        },
        {
            "article_id": 2,
            "temporal_expressions": []
        }
    ]

    temporal_lookup = build_temporal_lookup(temporal_articles)

    articles = merge_temporal(articles, temporal_lookup)

    print(json.dumps(articles, indent=4))


