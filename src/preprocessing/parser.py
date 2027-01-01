
import re
from collections import Counter
import json

from pathlib import Path
from bs4 import BeautifulSoup
from datetime import datetime
##part 1 : reading file and splitting article
ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "articles.jsonl"
# Known malformed dates and their documented fallback values
DATE_CORRECTIONS = {
    "31-MAR-1987 605:12:19.12": "31-MAR-1987 00:00:00"
}
# English month abbreviations mapped to month numbers
MONTHS = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12
}
def clean_text(text: str | None) -> str:

    # Handle missing or empty text
    if not text:
        return ""

    # Remove unwanted control characters
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
        "",
        text
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing whitespace
    return text.strip()


def get_text(soup, tag_name :str) -> str:
    tag=soup.find(tag_name)
    if tag is None:
        return ""

    return clean_text(tag.get_text(separator=" "))

def get_list(soup, tag_name: str) -> list[str]:

    parent = soup.find(tag_name)

    if parent is None:
        return []

    values = []

    for item in parent.find_all("d"):

        value = clean_text(item.get_text())

        if value:
            values.append(value)

    return values

def normalize_date(raw_date: str) -> str:

    # Validate that the date exists
    if not raw_date:
        raise ValueError("Missing date")

    # Handle known malformed dates
    if raw_date in DATE_CORRECTIONS:
        print(f"Warning: Applying date fallback for {raw_date!r}")
        raw_date = DATE_CORRECTIONS[raw_date]
    # Remove source annotations following the date
    if "#" in raw_date:
        print(f"Warning: Removing date annotation from {raw_date!r}")
        raw_date = raw_date.split("#", 1)[0].strip()

    # Extract individual date and time components
    match = re.fullmatch(
        r"(\d{1,2})-([A-Za-z]{3})-(\d{4})\s+"
        r"(\d{2}):(\d{2}):(\d{2})"
        r"(?:\.\d+)?(?:[A-Za-z\s]*)",
        raw_date
    )

    if match is None:
        raise ValueError(f"Invalid date format: {raw_date!r}")

    # Extract captured groups
    day, month, year, hour, minute, second = match.groups()

    # Convert month abbreviation to uppercase
    month = month.upper()

    # Validate month abbreviation
    if month not in MONTHS:
        raise ValueError(f"Invalid month: {month!r}")

    # Construct datetime without locale-dependent parsing
    parsed_date = datetime(
        year=int(year),
        month=MONTHS[month],
        day=int(day),
        hour=int(hour),
        minute=int(minute),
        second=int(second)
    )

    return parsed_date.isoformat(timespec="seconds")
def parse_authors(raw_author: str) -> list[dict]:

    # Clean the author text
    raw_author = clean_text(raw_author)

    # Handle missing authors
    if not raw_author:
        return []

    # Remove the leading "By"
    raw_author = re.sub(
        r"^by\s+",
        "",
        raw_author,
        flags=re.IGNORECASE
    )

    # Remove Reuters or Reuter from the end
    raw_author = re.sub(
        r",\s*Reuters?$",
        "",
        raw_author,
        flags=re.IGNORECASE
    )

    # Split multiple authors
    author_names = re.split(
        r"\s+and\s+|;",
        raw_author,
        flags=re.IGNORECASE
    )

    authors = []

    for name in author_names:

        name = name.strip()

        if not name:
            continue

        # Split the name into individual words
        parts = name.split()

        if len(parts) == 1:
            first_name = parts[0]
            last_name = ""
        else:
            first_name = " ".join(parts[:-1])
            last_name = parts[-1]

        authors.append({
            "first_name": first_name,
            "last_name": last_name,
            "email": None
        })

    return authors

def extract_content(soup) -> str:

    # Extract the normal article body
    content = get_text(soup, "body")

    if content:
        return content

    # Find the TEXT element
    text_tag = soup.find("text")

    if text_tag is None:
        return ""

    # Identify the article text type
    text_type = text_tag.get("type", "NORMAL").upper()

    # Preserve unprocessed article content
    if text_type == "UNPROC":
        return clean_text(
            text_tag.get_text(separator=" ")
        )

    # No useful body content available
    return ""

def parse_article(raw_article: str, missing=None) -> dict:

    # Parse the SGML article
    soup = BeautifulSoup(raw_article, "html.parser")

    # Find the main Reuters element
    reuters = soup.find("reuters")

    if reuters is None:
        raise ValueError("Missing REUTERS element")

    # Count source tags first. UNPROC may have useful text with no BODY tag.
    if missing is not None:
        for field in ("title", "body", "dateline"):
            if not get_text(soup, field):
                missing[field] += 1

    # Extract the unique article ID
    article_id = reuters.get("newid")

    if not article_id:
        raise ValueError("Missing article ID")

    # Extract the original date
    raw_date = get_text(soup, "date")

    if not raw_date:
        raise ValueError(f"Missing date for article {article_id}")

    # Build the structured article
    article = {
        "id": article_id,
        "title": get_text(soup, "title"),
        "content": extract_content(soup),
        "date": normalize_date(raw_date),
        "dateline": get_text(soup, "dateline"),
        "places": get_list(soup, "places"),
        "topics": get_list(soup, "topics"),
        "authors": parse_authors(get_text(soup, "author"))
    }

    return article

def read_articles(file_path: Path):

    # Read the SGML file
    raw_data = file_path.read_text(
        encoding="latin-1"
    )

    # Find individual Reuters articles
    matches = re.finditer(
        r"<REUTERS\b[^>]*>.*?</REUTERS>",
        raw_data,
        flags=re.DOTALL | re.IGNORECASE
    )

    # Yield one raw article at a time
    for match in matches:
        yield match.group(0)

def parse_collection(data_dir: Path, missing=None):

    # Find all Reuters SGML files
    files = sorted(
        data_dir.glob("reut2-*.sgm")
    )

    # Make sure dataset files exist
    if not files:
        raise FileNotFoundError(
            f"No SGML files found in {data_dir}"
        )

    # Process each SGML file
    for file_path in files:

        print("Processing:", file_path.name)

        # Read articles from the current file
        for raw_article in read_articles(file_path):

            # Parse and yield the structured article
            yield parse_article(raw_article, missing)

def save_collection(
    data_dir: Path,
    output_file: Path,
    expected_count: int = 21578
) -> int:
    # Create the output directory if it does not exist
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_articles = 0
    seen_ids = set()
    missing = Counter()

    # Use a temporary file to avoid incomplete final output
    temp_file = output_file.with_suffix(".jsonl.tmp")

    # Open the temporary output file
    with temp_file.open("w", encoding="utf-8") as file:

        # Process articles one at a time
        for article in parse_collection(data_dir, missing):

            article_id = article["id"]

            # Check for duplicate IDs
            if article_id in seen_ids:
                raise ValueError(
                    f"Duplicate article ID: {article_id}"
                )

            seen_ids.add(article_id)

            # Convert the dictionary to a JSON string
            json_line = json.dumps(
                article,
                ensure_ascii=False
            )

            # Write one article per line
            file.write(json_line + "\n")

            total_articles += 1

    # Validate the expected collection size
    if total_articles != expected_count:
        raise ValueError(
            f"Expected {expected_count} articles, found {total_articles}"
        )

    # Replace the final output only after successful processing
    temp_file.replace(output_file)

    print("SGM files:", len(list(data_dir.glob("reut2-*.sgm"))))
    for field in ("title", "body", "dateline"):
        print(f"Missing {field.upper()}: {missing[field]}")
    return total_articles
if __name__ == "__main__":

    total_articles = save_collection(
        RAW_DIR,
        OUTPUT_FILE
    )

    print("\n--- Collection Summary ---")
    print("Total articles:", total_articles)
    print("Output file:", OUTPUT_FILE)

    file_size_mb = OUTPUT_FILE.stat().st_size / (1024 ** 2)

    print(f"Output size: {file_size_mb:.2f} MB")
