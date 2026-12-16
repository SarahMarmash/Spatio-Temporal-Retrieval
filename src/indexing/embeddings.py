import os
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


ROOT_DIR = Path(__file__).resolve().parents[2]

load_dotenv(ROOT_DIR / ".env")

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2"
)

model = SentenceTransformer(MODEL_NAME)


def generate_embedding(text):
    vector = model.encode(
        text,
        normalize_embeddings=True
    )

    return vector.tolist()


def generate_embeddings(texts, batch_size=32):
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True
    )

    return vectors.tolist()