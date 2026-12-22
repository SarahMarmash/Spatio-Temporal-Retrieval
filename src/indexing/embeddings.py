import os
from pathlib import Path

from dotenv import load_dotenv
from functools import lru_cache


ROOT_DIR = Path(__file__).resolve().parents[2]

load_dotenv(ROOT_DIR / ".env")

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2"
)

@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def generate_embedding(text):
    vector = get_model().encode(
        text,
        normalize_embeddings=True
    )

    return vector.tolist()


def generate_embeddings(texts, batch_size=32):
    vectors = get_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True
    )

    return vectors.tolist()
