from src.extraction.nlp import get_nlp
import dateparser
from datetime import datetime , timedelta
import re
import json
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT_DIR / "data" / "processed" / "articles.jsonl"

OUTPUT_FILE = ROOT_DIR / "data" / "processed" / "temporal_articles.jsonl"
MONTH_PATTERN = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|"
    r"apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
def detect_temporal_expressions(text: str) -> list[str]:

    nlp = get_nlp()
    doc = nlp(text)

    matches = []

    # Detect complete week expressions using Regex
    week_pattern = (
        rf"\b(?:the\s+)?week\s+end(?:ed|ing)\s+"
        rf"(?:{MONTH_PATTERN})\.?\s+\d{{1,2}}"
        rf"(?:,?\s+\d{{4}})?\b"
    )

    for match in re.finditer(
        week_pattern,
        text,
        flags=re.IGNORECASE
    ):
        matches.append(
            (match.start(), match.end(), match.group())
        )

    # Detect other temporal expressions using spaCy
    for ent in doc.ents:

        if ent.label_ != "DATE":
            continue

        overlaps = any(
            ent.start_char < end and ent.end_char > start
            for start, end, _ in matches
        )

        if not overlaps:
            matches.append(
                (ent.start_char, ent.end_char, ent.text)
            )

    matches.sort(key=lambda item: item[0])

    return [expression for _, _, expression in matches]

def normalize_temporal_expression(
    expression: str,
    reference_date: str
) -> str | None:

    base_date = datetime.fromisoformat(reference_date)

    normalized_expression = expression.strip().lower()
    # Reject standalone numbers unless they are four-digit years
    if re.fullmatch(r"\d{1,3}", normalized_expression):
        return None
    # Reject standalone durations
    if re.fullmatch(
            r"(?:a|an|one|two|three|four|five|six|seven|"
            r"eight|nine|ten|\d+)\s+"
            r"(?:day|week|month|year)s?",
            normalized_expression
    ):
        return None
    parsed_date = dateparser.parse(
        expression,
        languages=["en"],
        settings={
            "RELATIVE_BASE": base_date
        }
    )

    if parsed_date is None:
        return None

    # Year-level expressions
    if normalized_expression in (
        "last year", "this year", "next year"
    ):
        return parsed_date.strftime("%Y")

    # Month-level expressions
    if normalized_expression in (
        "last month", "this month", "next month"
    ):
        return parsed_date.strftime("%Y-%m")

    # Absolute year
    if re.fullmatch(r"\d{4}", normalized_expression):
        return parsed_date.strftime("%Y")

    # Absolute month with optional year
    if re.fullmatch(
            rf"(?:{MONTH_PATTERN})\.?(?:\s+\d{{4}})?",
            normalized_expression
    ):
        return parsed_date.strftime("%Y-%m")
        return parsed_date.strftime("%Y-%m")

    # Day-level expressions
    return parsed_date.strftime("%Y-%m-%d")

def normalize_week(
    expression: str,
    reference_date: str
) -> dict | None:

    base_date = datetime.fromisoformat(reference_date)

    expression = expression.strip().lower()

    start_of_week = base_date - timedelta(
        days=base_date.weekday()
    )

    if expression == "last week":
        start_date = start_of_week - timedelta(weeks=1)

    elif expression == "this week":
        start_date = start_of_week

    elif expression == "next week":
        start_date = start_of_week + timedelta(weeks=1)

    else:
        return None

    end_date = start_date + timedelta(days=6)

    return {
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d")
    }

def normalize_week_ended(
    expression: str,
    reference_date: str
) -> dict | None:

    match = re.fullmatch(
        r"(?:the\s+)?week\s+end(?:ed|ing)\s+(.+)",
        expression.strip(),
        flags=re.IGNORECASE
    )

    if match is None:
        return None

    date_text = match.group(1)

    base_date = datetime.fromisoformat(reference_date)

    end_date = dateparser.parse(
        date_text,
        languages=["en"],
        settings={
            "RELATIVE_BASE": base_date
        }
    )

    if end_date is None:
        return None

    start_date = end_date - timedelta(days=6)

    return {
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d")
    }

def normalize_approximate_date(
    expression: str,
    reference_date: str
) -> str | None:
    match = re.fullmatch(
        rf"(early|mid|late)[\s-]+"
        rf"((?:{MONTH_PATTERN})\.?(?:\s+\d{{4}})?)",
        expression.strip(),
        flags=re.IGNORECASE
    )

    if match is None:
        return None

    period = match.group(1).lower()
    month_text = match.group(2)

    base_date = datetime.fromisoformat(reference_date)

    parsed_date = dateparser.parse(
        month_text,
        languages=["en"],
        settings={
            "RELATIVE_BASE": base_date
        }
    )

    if parsed_date is None:
        return None

    days = {
        "early": 5,
        "mid": 15,
        "late": 25
    }

    normalized_date = parsed_date.replace(
        day=days[period]
    )

    return normalized_date.strftime("%Y-%m-%d")

def normalize_expression(
    expression: str,
    reference_date: str
) -> dict | None:

    # 1. Weeks with explicit end dates
    result = normalize_week_ended(
        expression,
        reference_date
    )

    if result is not None:
        return {
            "text": expression,
            **result
        }

    # 2. Relative weeks
    result = normalize_week(
        expression,
        reference_date
    )

    if result is not None:
        return {
            "text": expression,
            **result
        }

    # 3. Approximate dates
    value = normalize_approximate_date(
        expression,
        reference_date
    )

    if value is not None:
        return {
            "text": expression,
            "value": value
        }

    # 4. General dates
    value = normalize_temporal_expression(
        expression,
        reference_date
    )

    if value is not None:
        return {
            "text": expression,
            "value": value
        }

    return None

def extract_temporal_expressions(
    text: str,
    reference_date: str
) -> list[dict]:

    expressions = detect_temporal_expressions(text)

    results = []

    for expression in expressions:

        result = normalize_expression(
            expression,
            reference_date
        )

        if result is not None:
            results.append(result)

    return results


def process_temporal_collection(
    input_file: Path,
    output_file: Path
) -> int:

    total_articles = 0
    total_expressions = 0
    articles_with_temporal = 0

    with input_file.open("r", encoding="utf-8") as source, \
         output_file.open("w", encoding="utf-8") as destination:

        for line in source:

            article = json.loads(line)

            text = article["title"] + "\n" + article["content"]

            expressions = extract_temporal_expressions(
                text,
                article["date"]
            )

            article["temporal_expressions"] = expressions

            destination.write(
                json.dumps(article, ensure_ascii=False) + "\n"
            )

            total_articles += 1
            total_expressions += len(expressions)

            if expressions:
                articles_with_temporal += 1

            if total_articles % 1000 == 0:
                print("Processed articles:", total_articles)

    print("\n--- Temporal Extraction Summary ---")
    print("Total articles:", total_articles)
    print("Articles with temporal expressions:", articles_with_temporal)
    print("Total temporal expressions:", total_expressions)
    print("Output file:", output_file)

    return total_articles


if __name__ == "__main__":

    process_temporal_collection(
        INPUT_FILE,
        OUTPUT_FILE
    )