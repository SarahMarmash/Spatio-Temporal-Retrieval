import os
from pathlib import Path

from dotenv import load_dotenv
from elasticsearch import Elasticsearch


ROOT_DIR = Path(__file__).resolve().parents[2]

load_dotenv(ROOT_DIR / ".env")


ES_URL = os.getenv("ES_URL", "http://localhost:9200")
ES_INDEX = os.getenv("ES_INDEX", "reuters")

ES_USERNAME = os.getenv("ES_USERNAME")
ES_PASSWORD = os.getenv("ES_PASSWORD")
ES_CA_CERT = os.getenv("ES_CA_CERT")


def get_es():
    """Build a client with optional credentials and a CA certificate."""
    options = {"request_timeout": 120}
    if ES_USERNAME and ES_PASSWORD:
        options["basic_auth"] = (ES_USERNAME, ES_PASSWORD)
    if ES_CA_CERT:
        options["ca_certs"] = str(Path(ES_CA_CERT).expanduser())
    return Elasticsearch(ES_URL, **options)


def test_connection():
    """Print cluster details or report a connection error."""
    try:
        with get_es() as es:
            info = es.info()
            health = es.cluster.health()

        print("=" * 50)
        print("Elasticsearch connected successfully!")
        print("=" * 50)

        print("URL:", ES_URL)
        print("Cluster:", info["cluster_name"])
        print("Version:", info["version"]["number"])
        print("Status:", health["status"])
        print("Project index:", ES_INDEX)

        print("=" * 50)

    except Exception as error:
        print("Elasticsearch connection failed!")
        print("Error:", error)
        raise


if __name__ == "__main__":
    test_connection()
