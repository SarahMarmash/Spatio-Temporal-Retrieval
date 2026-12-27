"""Replay a fixed reranking window on saved full-corpus hybrid rankings."""
import argparse
import json
from copy import deepcopy
from pathlib import Path

from evaluation.evaluate import evaluate_variant, validate
from evaluation.pooling import OUT, load_json
from src.indexing.embeddings import generate_embedding
from src.retrieval.rerank import WINDOW, eligible, rerank
from src.retrieval.search import get_active_weights, load_ranking_config


def replay(pool, config):
    """Use only the original hybrid candidates. No grades enter the reranker."""
    updated = deepcopy(pool)
    for row in updated.values():
        q = row["query"]
        text = q["text_query"]
        weights = get_active_weights(text, q["temporal_query"], q["spatial_query"], config)
        ids = row["rankings"]["D"]
        if not eligible(text, weights):
            continue
        if len(ids) < WINDOW:
            raise ValueError("The saved pool is too small for this reranking window")
        docs = [row["documents"][uid] for uid in ids[:WINDOW]]
        order = rerank(text, docs, generate_embedding(text))
        ids[:WINDOW] = [ids[i] for i, _ in order]
        row["ranks"]["D"].update({uid: i for i, uid in enumerate(ids, 1)})
    return updated


def compare(run, qrels):
    pool, config = run["queries"], run["configs"]["D"]
    if config != load_ranking_config():
        raise ValueError("Saved ranking config differs from the current settings")
    validate(pool, qrels)
    if any(v is None for values in qrels.values() for v in values.values()):
        raise ValueError("Supply complete judgments with --qrels")
    after = replay(pool, config)
    validate(after, qrels)
    before_mean, before_rows = evaluate_variant("D", pool, qrels)
    after_mean, after_rows = evaluate_variant("D", after, qrels)
    rows = {}
    for qid, row in pool.items():
        old, new = row["rankings"]["D"], after[qid]["rankings"]["D"]
        assert set(old) == set(new)
        rows[qid] = dict(query=row["query"], before=before_rows[qid], after=after_rows[qid],
                         before_ids=old, after_ids=new, grades=[qrels[qid][uid] for uid in new])
    return dict(window=WINDOW, variant="D", before=before_mean, after=after_mean, queries=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=OUT / "pool.json")
    parser.add_argument("--qrels", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(load_json(args.pool), load_json(args.qrels)), indent=2))
