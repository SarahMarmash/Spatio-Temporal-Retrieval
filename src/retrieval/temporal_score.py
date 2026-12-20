import math
import calendar
from datetime import datetime
from src.extraction.temporal import extract_temporal_expressions



def gaussian_decay(distance, sigma=7):
    score = math.exp(-distance**2 / (2 * sigma**2))
    return score

def calculate_range_distance(article_date, start_date, end_date):
    article_date = datetime.fromisoformat(article_date).date()
    start_date = datetime.fromisoformat(start_date).date()
    end_date = datetime.fromisoformat(end_date).date()

    if article_date < start_date:
        return (start_date - article_date).days

    # If article_date is after end_date
        # Return distance from end_date
    if article_date > end_date:
        return (article_date-end_date).days

    # Otherwise
    else:
        return 0
        # Return 0

def calculate_distance(article_date, query_date):
    article_date = datetime.fromisoformat(article_date).date()
    query_date = datetime.fromisoformat(query_date).date()

    distance = abs((article_date - query_date).days)

    return distance

def temporal_score(article_date, start_date, end_date=None, sigma=7):

    if end_date is None:
        distance = calculate_distance(article_date, start_date)

    else:
        distance = calculate_range_distance(article_date, start_date, end_date)

    score = gaussian_decay(distance, sigma)

    return score

def parse_temporal_query(query, reference_date):

    # Check if query is empty
    if not query or not query.strip()  :
        return None, None

    # Extract temporal expressions
    expressions = extract_temporal_expressions(query, reference_date)



    # Check if expressions are empty
    if not expressions :
        return None, None

    # Get the first expression
    expression = expressions[0]

    if "start_date" in expression and "end_date" in expression :
        return expression["start_date"], expression["end_date"]

    value=expression.get("value")
    if not value :
        return None, None



    if len(value)==10 :##for single date
        return value, None


    elif len(value) == 7:

        year, month = value.split("-")

        last_day = calendar.monthrange(int(year), int(month))[1]

        start_date = f"{value}-01"

        end_date = f"{value}-{last_day:02d}"

        return start_date, end_date

    elif len(value) == 4:
        start_date = f"{value}-01-01"
        end_date = f"{value}-12-31"

        return start_date, end_date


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

