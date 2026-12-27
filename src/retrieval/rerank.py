"""Rerank a fixed prefix of mixed text + context results, without relevance labels."""
import re
from math import fsum

from snowballstemmer import stemmer

from src.indexing.embeddings import generate_embeddings


WINDOW = 20
RRF_K = 60


# English stop words and Porter stemming follow the index's content analyzer.
STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that "
    "the their then there these they this to was will with".split()
)


def terms(text):
    """Approximate the content analyzer locally, without an ES round trip."""
    words = set(re.findall(r"[^\W_]{3,}", (text or "").casefold()))
    # Snowball stemmers are mutable. Never share one across API requests.
    return set(stemmer("porter").stemWords(words - STOP_WORDS))


def eligible(text, weights):
    return (bool(text and text.strip()) and weights["alpha"] > 0 and weights["beta"] > 0
            and (weights["gamma"] > 0 or weights["delta"] > 0)
            and len(terms(text)) >= 2)


def rerank(text, candidates, query_vector):
    """Return (original index, fusion score) pairs for a hybrid-ranked window.

    Full matches retain their relative order. For partial matches with equal
    coverage, title similarity provides evidence beyond the shared word.
    """
    tokens = terms(text)
    coverage = [len(tokens & (terms(d.get("title")) | terms(d.get("content"))))
                for d in candidates]
    partial = [i for i, n in enumerate(coverage) if 0 < n < len(tokens)]
    similarity = {}
    if len(partial) > 1:
        headlines = [candidates[i].get("title") or candidates[i].get("content", "") or ""
                     for i in partial]
        for i, vec in zip(partial, generate_embeddings(headlines), strict=True):
            similarity[i] = fsum(a * b for a, b in zip(query_vector, vec, strict=True))

    topical = sorted(range(len(candidates)),
                     key=lambda i: (-coverage[i], -similarity.get(i, 0.0), i))
    # Equal-weight reciprocal rank fusion. Break ties by first-pass rank.
    scores = [(i, 1 / (RRF_K + i + 1) + 1 / (RRF_K + rank))
              for rank, i in enumerate(topical, 1)]
    return sorted(scores, key=lambda pair: (-pair[1], pair[0]))


def rerank_hits(text, hits, query_vector):
    """Keep the tail intact and express the fused prefix on its original score range."""
    head = hits[:WINDOW]
    if len(head) < 2:
        return hits
    order = rerank(text, [h["_source"] for h in head], query_vector)
    if all(i == j for j, (i, _) in enumerate(order)):
        return hits
    high, low = head[0]["_score"], head[-1]["_score"]
    best, worst = order[0][1], order[-1][1]
    result = []
    for i, fused in order:
        fraction = (fused - worst) / (best - worst) if best > worst else 1.0
        result.append({**head[i], "_first_pass_score": head[i]["_score"],
                       "_score": low + (high - low) * fraction})
    return result + hits[WINDOW:]
