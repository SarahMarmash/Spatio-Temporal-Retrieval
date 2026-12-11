from pathlib import Path

# Project root directory
ROOT = Path(__file__).resolve().parent

# Project directories
directories = [
    "data/raw",
    "data/processed",
    "data/cache",

    "config",

    "src/preprocessing",
    "src/extraction",
    "src/indexing",
    "src/retrieval",
    "src/analytics",

    "evaluation",
    "tests",
    "notebooks",

    "outputs/maps",
    "outputs/charts",
    "outputs/evaluation",
    "outputs/logs",

    "docs",
]

# Project files
files = [
    # Configuration
    "config/settings.json",
    "config/mappings.json",
    "config/ranking.json",

    # Source package
    "src/__init__.py",

    # Task 1: Preprocessing
    "src/preprocessing/__init__.py",
    "src/preprocessing/parser.py",

    # Task 2: Extraction
    "src/extraction/__init__.py",
    "src/extraction/nlp.py",
    "src/extraction/temporal.py",
    "src/extraction/geographic.py",
    "src/extraction/geocoder.py",
    "src/extraction/extract_entities.py",

    # Task 3 and Task 4: Indexing
    "src/indexing/__init__.py",
    "src/indexing/connection.py",
    "src/indexing/create_index.py",
    "src/indexing/embeddings.py",
    "src/indexing/indexer.py",

    # Task 5a and Task 5b: Retrieval
    "src/retrieval/__init__.py",
    "src/retrieval/autocomplete.py",
    "src/retrieval/lexical.py",
    "src/retrieval/semantic.py",
    "src/retrieval/temporal_score.py",
    "src/retrieval/spatial_score.py",
    "src/retrieval/search.py",

    # Task 5c and Task 5d: Analytics
    "src/analytics/__init__.py",
    "src/analytics/geographic.py",
    "src/analytics/temporal.py",

    # REST API
    "src/api.py",

    # Task 6: Evaluation
    "evaluation/__init__.py",
    "evaluation/evaluate_geo.py",
    "evaluation/evaluate_temporal.py",
    "evaluation/build_pool.py",
    "evaluation/evaluate_retrieval.py",
    "evaluation/training_queries.json",
    "evaluation/test_queries.json",
    "evaluation/temporal_annotations.json",
    "evaluation/judgments.csv",

    # Testing
    "tests/test_parser.py",
    "tests/test_temporal.py",
    "tests/test_geographic.py",
    "tests/test_indexing.py",
    "tests/test_retrieval.py",

    # Keep empty directories in Git
    "notebooks/.gitkeep",
    "docs/.gitkeep",

    # Root files
    ".gitignore",
    ".env.example",
    "requirements.txt",
    "README.md",
]

# Initial content for selected files
initial_content = {
    ".gitignore": """# Python
.venv/
venv/
__pycache__/
*.pyc
.pytest_cache/

# IDE
.idea/
.vscode/

# Environment variables
.env

# Operating systems
.DS_Store
Thumbs.db

# Data
data/raw/
data/processed/
data/cache/

# Generated outputs
outputs/
""",

    ".env.example": """ES_URL=https://localhost:9200
ES_INDEX=reuters
ES_USERNAME=elastic
ES_PASSWORD=
ES_CA_CERT=
""",

    "requirements.txt": """beautifulsoup4
spacy
dateparser
geopy
elasticsearch
sentence-transformers
numpy
pandas
fastapi
uvicorn
folium
matplotlib
python-dotenv
pytest
pycountry
requests
jupyter
""",

    "README.md": """# Smart Spatio-Temporal Document Retrieval

Information Retrieval Course Project
Fall 2026-2027

## Dataset

Reuters-21578

## Technologies

- Python
- Elasticsearch
- Kibana
- spaCy
- FastAPI

## Team Members

- Student 1
- Student 2
""",

    "config/settings.json": "{}\n",
    "config/mappings.json": "{}\n",

    "config/ranking.json": """{
    "alpha": 0.4,
    "beta": 0.3,
    "gamma": 0.15,
    "delta": 0.15,
    "sigma_t": 7,
    "sigma_g": 500
}
""",

    "evaluation/training_queries.json": "[]\n",
    "evaluation/test_queries.json": "[]\n",
    "evaluation/temporal_annotations.json": "[]\n",

    "evaluation/judgments.csv": "query_id,doc_id,relevance\n",
}

# Create directories
print("Creating directories...\n")

for directory in directories:
    path = ROOT / directory
    path.mkdir(parents=True, exist_ok=True)
    print(f"[DIR] {directory}")

# Create files without overwriting existing files
print("\nCreating files...\n")

created = 0
skipped = 0

for filename in files:
    path = ROOT / filename

    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        print(f"[SKIPPED] {filename}")
        skipped += 1
        continue

    content = initial_content.get(filename, "")

    path.write_text(content, encoding="utf-8")

    print(f"[CREATED] {filename}")
    created += 1

print("\n" + "=" * 50)
print("Project structure created successfully!")
print(f"Files created: {created}")
print(f"Existing files skipped: {skipped}")
print(f"Project location: {ROOT}")
print("=" * 50)