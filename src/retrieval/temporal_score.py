import math
import calendar
from datetime import datetime
from src.extraction.temporal import extract_temporal_expressions


def gaussian_decay(distance, sigma=7):
    """Convert distance in days to a Gaussian similarity score."""
    return math.exp(-distance**2 / (2 * sigma**2))


def calculate_range_distance(article_date, start_date, end_date):
    """Count days to the nearest boundary, returning zero inside the range."""
    article_date = datetime.fromisoformat(article_date).date()
    start_date = datetime.fromisoformat(start_date).date()
    end_date = datetime.fromisoformat(end_date).date()

    if article_date < start_date:
        return (start_date - article_date).days

    if article_date > end_date:
        return (article_date - end_date).days
    return 0


def calculate_distance(article_date, query_date):
    """Count calendar days between two ISO dates."""
    article_date = datetime.fromisoformat(article_date).date()
    query_date = datetime.fromisoformat(query_date).date()

    return abs((article_date - query_date).days)


def temporal_score(article_date, start_date, end_date=None, sigma=7):

    """Score an article against a single date or an inclusive range."""
    if end_date is None:
        distance = calculate_distance(article_date, start_date)
    else:
        distance = calculate_range_distance(article_date, start_date, end_date)

    return gaussian_decay(distance, sigma)


def parse_temporal_query(query, reference_date):
    """Return the first expression as a date or inclusive range."""
    if not query or not query.strip():
        return None, None

    expressions = extract_temporal_expressions(query, reference_date)
    if not expressions:
        return None, None

    expression = expressions[0]
    if "start_date" in expression and "end_date" in expression:
        return expression["start_date"], expression["end_date"]

    # Expand partial ISO dates to include the whole month or year.
    value = expression.get("value")
    if not value:
        return None, None
    if len(value) == 10:
        return value, None
    if len(value) == 7:
        year, month = value.split("-")
        last_day = calendar.monthrange(int(year), int(month))[1]
        return f"{value}-01", f"{value}-{last_day:02d}"
    if len(value) == 4:
        return f"{value}-01-01", f"{value}-12-31"
    return None, None


if __name__ == "__main__":
    query = "February 1987"
    reference_date = "1987-06-15"

    start_date, end_date = parse_temporal_query(
        query, reference_date
    )

    dates = [
        "1987-02-01",
        "1987-02-15",
        "1987-02-28",
        "1987-03-07",
        "1987-03-14"
    ]

    for article_date in dates:
        score = temporal_score(
            article_date, start_date, end_date
        )

        print(article_date, score)
