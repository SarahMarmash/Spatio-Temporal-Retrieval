import json
from pathlib import Path

from src.indexing.connection import get_es, ES_INDEX


ROOT_DIR = Path(__file__).resolve().parents[2]

SETTINGS_PATH = ROOT_DIR / "config/settings.json"
MAPPINGS_PATH = ROOT_DIR / "config/mappings.json"


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)



def create_index(recreate=False):
    es = get_es()

    settings = load_json(SETTINGS_PATH)
    mappings = load_json(MAPPINGS_PATH)

    if not settings or not mappings.get("properties"):
        raise ValueError("Settings or mappings are incomplete")

    if es.indices.exists(index=ES_INDEX):

        if recreate:
            es.indices.delete(index=ES_INDEX)
            print("Old index deleted.")

        else:
            print("Index already exists.")
            return

    es.indices.create(
        index=ES_INDEX,
        settings=settings,
        mappings=mappings
    )

    print(f"Index '{ES_INDEX}' created successfully.")


if __name__ == "__main__":
    create_index()