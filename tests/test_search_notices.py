"""Search notices use archive-wide date availability and displayed text scores."""
from unittest.mock import patch

import pytest

from dispatch import archive_data as ui
from src.retrieval import search


def run_search(rows, text="wheat", period="May 1987", limit=2, context=True):
    dates = ("1987-05-01", "1987-05-31") if period else (None, None)
    hits = [{"_source": {"date": day}, "_score": score, "_id": str(i)}
            for i, (day, score) in enumerate(rows, 1)]
    with patch.object(search, "get_es"), patch.object(search, "scan", return_value=hits), \
            patch.object(search, "generate_embedding", return_value=[1.0]), \
            patch.object(search, "parse_temporal_query", return_value=dates):
        return search.hybrid_search(text, period, top_k=limit, include_context=context)


def show(response):
    with patch.object(ui, "get_json", side_effect=[response, [{"date": "1987-05-01", "count": 0}]]):
        return ui.lookup(True, "wheat", "May 1987", "Chicago", 2)


def test_absent_month_does_not_hide_results_or_change_scores():
    rows = [("1987-04-29", .45), ("1987-06-01", .50)]
    result = run_search(rows)
    assert result["hits"] == run_search(rows, context=False)
    articles, _, messages = show(result)
    assert len(articles) == 2 and len(messages) == 1
    assert "No articles were published during May 1987" in messages[0]


def test_dates_checked_beyond_top_k_and_independent_of_combined_filters():
    data = run_search([("1987-06-01", .65), ("1987-05-31", .1)], limit=1)
    assert data["context"]["has_publications"] is True
    messages = show(data)[2]
    assert len(messages) == 1 and "displayed results" in messages[0]
    assert show(run_search([("1987-05-01", .45)]))[2] == []


def test_context_cannot_mask_a_weak_topic():
    result = run_search([("1987-05-20", .21)])
    assert result["hits"][0]["_score"] > ui.WEAK_TEXT_SCORE
    assert result["context"]["best_text_score"] < ui.WEAK_TEXT_SCORE
    assert "Weak keyword matches" in show(result)[2][0]
    assert len(show(run_search([("1987-04-30", .18)]))[2]) == 2


def test_no_topic_or_one_strong_match_suppresses_weak_notice():
    assert run_search([("1987-05-01", 0)], text="")["context"]["best_text_score"] is None
    assert show(run_search([("1987-05-31", .42), ("1987-05-01", .12)]))[2] == []
    assert show(run_search([("1987-06-01", .30)], period=""))[2] == []
    assert len(show(run_search([("1987-06-01", .29)], period=""))[2]) == 1


def test_empty_results_legacy_api_and_service_errors():
    assert show(run_search([]))[2] == []
    assert show(run_search([("1987-06-01", .1)], context=False))[2] == []
    with patch.object(ui, "get_json", side_effect=ui.ServiceError("Offline")):
        assert ui.lookup(True, "x", "", "", 10) == ([], [], ["Search · Offline"])


@pytest.mark.parametrize("start,end,label", [
    ("1987-05-05", "1987-05-05", "05 May 1987"),
    ("1987-01-01", "1987-12-31", "1987"),
    ("1987-04-26", "1987-05-02", "26 Apr 1987 – 02 May 1987"),
])
def test_period_label(start, end, label):
    assert ui.period_label(start, end) == label
