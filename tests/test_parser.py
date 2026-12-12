import pytest
import json
from bs4 import BeautifulSoup

from src.preprocessing.parser import (
    clean_text,
    get_text,
    get_list,
    normalize_date,
    parse_authors,
    extract_content,
    parse_article,
    read_articles,
    parse_collection,
    save_collection
)
def test_clean_text_whitespace():
    assert clean_text("  Hello   World  ") == "Hello World"


def test_clean_text_control_characters():
    assert clean_text("Hello\x03 World") == "Hello World"


def test_clean_text_none():
    assert clean_text(None) == ""


def test_clean_text_empty():
    assert clean_text("") == ""


def test_clean_text_newlines():
    assert clean_text("Hello\n\tWorld") == "Hello World"

def test_get_text_html_entities():
    soup = BeautifulSoup(
        "<BODY>Oil &amp; Gas &lt;Reuters&gt;</BODY>",
        "html.parser"
    )

    assert get_text(soup, "body") == "Oil & Gas <Reuters>"


def test_get_text_no_double_decoding():
    soup = BeautifulSoup(
        "<BODY>&amp;lt;</BODY>",
        "html.parser"
    )

    assert get_text(soup, "body") == "&lt;"


def test_get_text_missing_field():
    soup = BeautifulSoup(
        "<TEXT></TEXT>",
        "html.parser"
    )

    assert get_text(soup, "title") == ""


def test_get_list_multiple_values():
    soup = BeautifulSoup(
        "<PLACES><D>usa</D><D>japan</D></PLACES>",
        "html.parser"
    )

    assert get_list(soup, "places") == ["usa", "japan"]


def test_get_list_empty():
    soup = BeautifulSoup(
        "<TOPICS></TOPICS>",
        "html.parser"
    )

    assert get_list(soup, "topics") == []


def test_get_list_missing_field():
    soup = BeautifulSoup("", "html.parser")

    assert get_list(soup, "places") == []


@pytest.mark.parametrize(
    "raw_date, expected",
    [
        (
            "26-FEB-1987 15:01:01.79",
            "1987-02-26T15:01:01"
        ),
        (
            "27-MAR-1987 00:02:59.13RM",
            "1987-03-27T00:02:59"
        ),
        (
            "27-MAR-1987 11:58:10.66F A RM",
            "1987-03-27T11:58:10"
        ),
        (
            "31-MAR-1987 605:12:19.12",
            "1987-03-31T00:00:00"
        ),
        (
            "15-jun-1987 10:30:45",
            "1987-06-15T10:30:45"
        ),
        (
            "20-Oct-1987 23:59:59",
            "1987-10-20T23:59:59"
        ),
        (
            "01-JAN-1987 00:00:00",
            "1987-01-01T00:00:00"
        )
    ]
)
def test_normalize_date(raw_date, expected):
    assert normalize_date(raw_date) == expected


@pytest.mark.parametrize(
    "raw_date",
    [
        "",
        "invalid date",
        "31-FEB-1987 10:00:00",
        "01-XYZ-1987 10:00:00",
        "01-JAN-1987 25:00:00"
    ]
)
def test_normalize_invalid_date(raw_date):

    with pytest.raises(ValueError):
        normalize_date(raw_date)

def test_parse_single_author():
    assert parse_authors("by Janie Gabbett, Reuters") == [
        {
            "first_name": "Janie",
            "last_name": "Gabbett",
            "email": None
        }
    ]


def test_parse_author_reuter():
    assert parse_authors("By Patti Domm, Reuter") == [
        {
            "first_name": "Patti",
            "last_name": "Domm",
            "email": None
        }
    ]


def test_parse_author_apostrophe():
    assert parse_authors("BY TED D'AFFLISIO, Reuters") == [
        {
            "first_name": "TED",
            "last_name": "D'AFFLISIO",
            "email": None
        }
    ]


def test_parse_author_middle_name():
    assert parse_authors("BY NAILENE CHOU WIEST, Reuters") == [
        {
            "first_name": "NAILENE CHOU",
            "last_name": "WIEST",
            "email": None
        }
    ]


def test_parse_multiple_authors():
    assert parse_authors("By John Smith and David Brown") == [
        {
            "first_name": "John",
            "last_name": "Smith",
            "email": None
        },
        {
            "first_name": "David",
            "last_name": "Brown",
            "email": None
        }
    ]


def test_parse_empty_author():
    assert parse_authors("") == []


def test_extract_normal_content():
    soup = BeautifulSoup(
        """
        <TEXT>
            <TITLE>Oil Prices</TITLE>
            <BODY>Oil prices increased today.</BODY>
        </TEXT>
        """,
        "html.parser"
    )

    assert extract_content(soup) == "Oil prices increased today."


def test_extract_brief_content():
    soup = BeautifulSoup(
        """
        <TEXT TYPE="BRIEF">
            <TITLE>Oil Prices</TITLE>
            Blah blah blah.
        </TEXT>
        """,
        "html.parser"
    )

    assert extract_content(soup) == ""


def test_extract_unprocessed_content():
    soup = BeautifulSoup(
        """
        <TEXT TYPE="UNPROC">
            Federal Reserve Weekly Report
            Interest rates remained unchanged.
        </TEXT>
        """,
        "html.parser"
    )

    assert extract_content(soup) == (
        "Federal Reserve Weekly Report "
        "Interest rates remained unchanged."
    )


def test_extract_missing_content():
    soup = BeautifulSoup(
        "<REUTERS></REUTERS>",
        "html.parser"
    )

    assert extract_content(soup) == ""

def test_parse_complete_article():

    raw_article = """
    <REUTERS NEWID="100">
        <DATE>26-FEB-1987 15:01:01.79</DATE>

        <TOPICS>
            <D>cocoa</D>
        </TOPICS>

        <PLACES>
            <D>brazil</D>
            <D>usa</D>
        </PLACES>

        <TEXT>
            <TITLE>COCOA REVIEW</TITLE>
            <AUTHOR>By John Smith, Reuters</AUTHOR>
            <DATELINE>SAO PAULO, Feb 26 -</DATELINE>
            <BODY>Cocoa prices increased.</BODY>
        </TEXT>
    </REUTERS>
    """

    article = parse_article(raw_article)

    assert article == {
        "id": "100",
        "title": "COCOA REVIEW",
        "content": "Cocoa prices increased.",
        "date": "1987-02-26T15:01:01",
        "dateline": "SAO PAULO, Feb 26 -",
        "places": ["brazil", "usa"],
        "topics": ["cocoa"],
        "authors": [
            {
                "first_name": "John",
                "last_name": "Smith",
                "email": None
            }
        ]
    }

def test_parse_article_missing_fields():

    raw_article = """
    <REUTERS NEWID="101">
        <DATE>26-FEB-1987 15:01:01.79</DATE>
    </REUTERS>
    """

    article = parse_article(raw_article)

    assert article == {
        "id": "101",
        "title": "",
        "content": "",
        "date": "1987-02-26T15:01:01",
        "dateline": "",
        "places": [],
        "topics": [],
        "authors": []
    }
def test_parse_article_missing_id():

    raw_article = """
    <REUTERS>
        <DATE>26-FEB-1987 15:01:01.79</DATE>
    </REUTERS>
    """

    with pytest.raises(ValueError):
        parse_article(raw_article)

def test_parse_article_missing_date():

    raw_article = """
    <REUTERS NEWID="102">
        <TEXT>
            <TITLE>Oil Prices</TITLE>
        </TEXT>
    </REUTERS>
    """

    with pytest.raises(ValueError):
        parse_article(raw_article)

def test_read_articles(tmp_path):

    file_path = tmp_path / "reut2-000.sgm"

    file_path.write_text(
        """
        <!DOCTYPE lewis SYSTEM "lewis.dtd">

        <REUTERS NEWID="1">
            <DATE>26-FEB-1987 10:00:00</DATE>
        </REUTERS>

        <REUTERS NEWID="2">
            <DATE>26-FEB-1987 11:00:00</DATE>
        </REUTERS>
        """,
        encoding="latin-1"
    )

    articles = list(read_articles(file_path))

    assert len(articles) == 2
    assert 'NEWID="1"' in articles[0]
    assert 'NEWID="2"' in articles[1]

def test_parse_collection(tmp_path):

    first_file = tmp_path / "reut2-000.sgm"
    second_file = tmp_path / "reut2-001.sgm"

    first_file.write_text(
        """
        <REUTERS NEWID="1">
            <DATE>26-FEB-1987 10:00:00</DATE>
        </REUTERS>
        """,
        encoding="latin-1"
    )

    second_file.write_text(
        """
        <REUTERS NEWID="2">
            <DATE>26-FEB-1987 11:00:00</DATE>
        </REUTERS>
        """,
        encoding="latin-1"
    )

    articles = list(parse_collection(tmp_path))

    assert len(articles) == 2
    assert articles[0]["id"] == "1"
    assert articles[1]["id"] == "2"

def test_parse_empty_collection(tmp_path):

    with pytest.raises(FileNotFoundError):
        list(parse_collection(tmp_path))


def test_save_collection(tmp_path):

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    input_file = raw_dir / "reut2-000.sgm"

    input_file.write_text(
        """
        <REUTERS NEWID="1">
            <DATE>26-FEB-1987 10:00:00</DATE>
            <TEXT>
                <TITLE>Oil Prices</TITLE>
            </TEXT>
        </REUTERS>

        <REUTERS NEWID="2">
            <DATE>26-FEB-1987 11:00:00</DATE>
            <TEXT>
                <TITLE>Cocoa Prices</TITLE>
            </TEXT>
        </REUTERS>
        """,
        encoding="latin-1"
    )

    output_file = tmp_path / "processed" / "articles.jsonl"

    total = save_collection(
        raw_dir,
        output_file,
        expected_count=2
    )

    assert total == 2
    assert output_file.exists()

    lines = output_file.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 2

    articles = [json.loads(line) for line in lines]

    assert articles[0]["id"] == "1"
    assert articles[1]["id"] == "2"

    assert articles[0]["title"] == "Oil Prices"
    assert articles[1]["title"] == "Cocoa Prices"

    assert not output_file.with_suffix(".jsonl.tmp").exists()


def test_save_collection_duplicate_ids(tmp_path):

    input_file = tmp_path / "reut2-000.sgm"

    input_file.write_text(
        """
        <REUTERS NEWID="1">
            <DATE>26-FEB-1987 10:00:00</DATE>
        </REUTERS>

        <REUTERS NEWID="1">
            <DATE>26-FEB-1987 11:00:00</DATE>
        </REUTERS>
        """,
        encoding="latin-1"
    )

    output_file = tmp_path / "articles.jsonl"

    with pytest.raises(ValueError, match="Duplicate article ID"):
        save_collection(
            tmp_path,
            output_file,
            expected_count=2
        )

    assert not output_file.exists()


def test_save_collection_wrong_count(tmp_path):

    input_file = tmp_path / "reut2-000.sgm"

    input_file.write_text(
        """
        <REUTERS NEWID="1">
            <DATE>26-FEB-1987 10:00:00</DATE>
        </REUTERS>
        """,
        encoding="latin-1"
    )

    output_file = tmp_path / "articles.jsonl"

    with pytest.raises(ValueError, match="Expected 2 articles"):
        save_collection(
            tmp_path,
            output_file,
            expected_count=2
        )

    assert not output_file.exists()

def test_normalize_date_with_annotation():

    raw_date = (
        "9-APR-1987 00:00:00.00 "
        "# date added by S Finch as guesswork"
    )

    assert normalize_date(raw_date) == "1987-04-09T00:00:00"