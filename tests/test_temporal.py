import spacy
from spacy.tokens import Span

from src.extraction.temporal import extract_from_doc


def test_repeated_dates_keep_each_occurrence_in_reading_order():
    doc = spacy.blank("en").make_doc("March 2, then March 3, then March 2.")
    # The first mention also matches a rule, so it must be counted only once.
    doc.ents = [Span(doc, 0, 2, label="DATE")]

    assert extract_from_doc(doc, "1987-02-26") == [
        {"text": "March 2", "value": "1987-03-02"},
        {"text": "March 3", "value": "1987-03-03"},
        {"text": "March 2", "value": "1987-03-02"},
    ]
