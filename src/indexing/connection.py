import os
from pathlib import Path

from dotenv import load_dotenv
from elasticsearch import Elasticsearch


# Locate the project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# Load environment variables
load_dotenv(ROOT_DIR / ".env")


# Elasticsearch configuration
ES_URL = os.getenv("ES_URL", "http://localhost:9200")
ES_INDEX = os.getenv("ES_INDEX", "reuters")

ES_USERNAME = os.getenv("ES_USERNAME")
ES_PASSWORD = os.getenv("ES_PASSWORD")
ES_CA_CERT = os.getenv("ES_CA_CERT")


def get_es():
    """
    Create and return an Elasticsearch client.
    Supports HTTP and HTTPS connections.
    """

    options = {
        "request_timeout": 120
    }

    # Authentication
    if ES_USERNAME and ES_PASSWORD:
        options["basic_auth"] = (
            ES_USERNAME,
            ES_PASSWORD
        )

    # SSL certificate
    if ES_CA_CERT:
        options["ca_certs"] = str(
            Path(ES_CA_CERT).expanduser()
        )

    # Create Elasticsearch client
    es = Elasticsearch(
        ES_URL,
        **options
    )

    return es


def test_connection():
    """
    Test the connection and display cluster information.
    """

    try:
        es = get_es()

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