import json
from pathlib import Path

from src.indexing.connection import get_es, ES_INDEX


ROOT_DIR = Path(__file__).resolve().parents[2]

SETTINGS_PATH = ROOT_DIR / "config/settings.json"
MAPPINGS_PATH = ROOT_DIR / "config/mappings.json"


def load_json(path):
    """Read a UTF-8 JSON configuration file."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def create_index(recreate=False):
    """Create the configured index, allowing replacement only for reuters_build."""
    if recreate and ES_INDEX != "reuters_build":
        raise ValueError("Recreation is restricted to reuters_build")

    settings = load_json(SETTINGS_PATH)
    mappings = load_json(MAPPINGS_PATH)

    if not settings or not mappings.get("properties"):
        raise ValueError("Settings or mappings are incomplete")

    with get_es() as es:
        if es.indices.exists(index=ES_INDEX):
            if not recreate:
                print("Index already exists.")
                return
            es.indices.delete(index="reuters_build")
        es.indices.create(index=ES_INDEX, settings=settings, mappings=mappings)

    print(f"Index '{ES_INDEX}' created successfully.")


if __name__ == "__main__":
    create_index()
