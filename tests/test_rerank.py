"""Offline checks for mixed-query reranking. No ES node or model download."""
from unittest.mock import MagicMock, patch

import pytest

from src.retrieval import rerank, search


def test_coverage_uses_porter_stems_and_distinct_terms():
    assert rerank.terms("shipping solar panels") == rerank.terms("Ship a solar panel")
    assert rerank.terms("THE market and markets") == {"market"}


def test_blending_requires_both_text_signals_and_context():
    config = search.load_ranking_config()
    assert rerank.eligible("solar panel", config)
    assert not rerank.eligible("solar", config)
    assert not rerank.eligible("solar panel", dict(config, gamma=0, delta=0))
    assert not rerank.eligible("solar panel", dict(config, beta=0))
    assert not rerank.eligible("", config)


def test_equal_coverage_uses_title_similarity_and_keeps_full_matches():
    docs = [{"title": "solar panel"}, {"title": "panel", "content": "solar"},
            {"title": "panel discussion"}, {"title": "solar cells"}, {"title": "solar modules"}]
    with patch.object(rerank, "generate_embeddings", return_value=[[0,1], [1,0], [.8,.6]]):
        order = rerank.rerank("solar panel", docs, [1,0])
    assert [i for i, _ in order][:3] == [0, 1, 3]


def test_fixed_window_same_for_api_and_full_ranks():
    # All candidates lack query words except one just outside the default top ten.
    docs = {i: {"title": "local bulletin"} for i in range(1, 24)}
    docs[11] = {"title": "Solar", "content": "Panels"}
    docs[21] = {"title": "Solar panel"}
    es = MagicMock()
    es.__enter__.return_value = es
    es.mget.return_value = {"docs": [{"_id": str(i), "found": True, "_source": docs[i]}
                                     for i in range(20, 0, -1)]}

    def scan(**kwargs):
        return [{"_source": doc, "_score": 0.7 - i / 100, "_id": str(i)}
                for i, doc in docs.items()]

    with patch.object(search, "get_es", return_value=es), patch.object(search, "scan", scan), \
            patch.object(search, "generate_embedding", return_value=[1]), \
            patch.object(search, "parse_temporal_query", return_value=("1987-01-01", None)):
        top = search.hybrid_search("solar panels", "January", top_k=10)
        all_hits = search.hybrid_search("solar panels", "January", top_k=23)
        ids = search.hybrid_search("solar panels", "January", top_k=23, ids_only=True)
        assert top == all_hits[:10]
        assert ids == [int(h["_id"]) for h in all_hits]
        assert 11 in ids[:10]
        assert ids[20:] == [21, 22, 23]
        scores = [h["_score"] for h in all_hits]
        assert scores == sorted(scores, reverse=True)
        assert all(0 <= x <= 1 for x in scores)
        es.mget.return_value = {"docs": []}
        with pytest.raises(RuntimeError, match="Incomplete"):
            search.hybrid_search("solar panels", "January", ids_only=True)
