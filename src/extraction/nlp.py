import os
from functools import lru_cache

@lru_cache(maxsize=1)
def get_nlp():
    import spacy
    return spacy.load(os.environ.get("TEMPORAL_MODEL", "en_core_web_trf"))
