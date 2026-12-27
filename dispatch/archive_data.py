"""Two independent sources: a 50-story sample, or the project's FastAPI service."""
from calendar import monthrange
from collections import Counter
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
import re

import requests

API = os.environ.get("ARCHIVE_API", "http://127.0.0.1:8000").rstrip("/")
FIRST = date(1987, 2, 26)
LAST = date(1987, 10, 20)
SAMPLE_PATH = Path(__file__).with_name("sample.json")
SAMPLE = json.loads(SAMPLE_PATH.read_text(encoding="utf-8")) if SAMPLE_PATH.exists() else []


class ServiceError(Exception):
    pass


def get_json(path, **params):
    """Send exactly the query parameters expected by src/api.py."""
    try:
        timeout = {"/health": 6, "/autocomplete": 5}.get(path, 130)
        response = requests.get(API + path, params=params, timeout=(3, timeout))
    except requests.Timeout as exc:
        raise ServiceError("The API timed out. Check the server and try again.") from exc
    except requests.RequestException as exc:
        raise ServiceError("Cannot reach FastAPI. Start the server or use Sample data.") from exc

    errors = {
        400: "Check your query. Try a date like March 1987 or 15 June 1987.",
        404: "This API route or index was not found. Check the backend and Reuters index.",
        422: "Check the input fields and the number of results.",
        501: "Location search is not ready on this server. Clear Location and retry.",
        503: "Elasticsearch is unavailable. Start it and retry.",
    }
    if not response.ok:
        raise ServiceError(errors.get(response.status_code,
                           f"Server error ({response.status_code}). Check the API and index."))
    try:
        return response.json()
    except ValueError as exc:
        raise ServiceError("The server did not return JSON. Check ARCHIVE_API.") from exc


def preview_period(text):
    """Simple local date inputs only. Live mode uses the project's own extractor."""
    if not text:
        return ""
    for fmt in ("%B %Y", "%b %Y", "%Y-%m", "%d %B %Y", "%d %b %Y", "%Y-%m-%d", "%Y"):
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if fmt == "%Y":
            return text
        return parsed.date().isoformat()[:10 if "%d" in fmt else 7]
    raise ServiceError("Sample dates can be a year, March 1987, 15 June 1987 or 1987-03-15.")


def preview(text, when, place, limit):
    """Match all keywords in the sample. No simulated Elasticsearch scores."""
    prefix = preview_period(when)
    words = text.casefold().split()
    matches = []
    for doc in SAMPLE:
        city = (doc.get("dateline") or "").split(",")[0]
        locations = " ".join([city, *doc["places"]]).replace("-", " ").casefold()
        if not doc["date"].startswith(prefix) or place.casefold().replace("-", " ") not in locations:
            continue
        title = doc["title"].casefold()
        body = doc["content"].casefold()
        if all(w in title or w in body for w in words):
            matches.append(doc)
    matches.sort(key=lambda a: sum(w in a["title"].casefold() for w in words), reverse=True)
    counts = Counter(a["date"][:10] for a in matches)
    daily = []
    for i in range((LAST - FIRST).days + 1):
        day = (FIRST + timedelta(days=i)).isoformat()
        daily.append({"date": day, "count": counts[day]})
    return matches[:limit], daily, []


# Heuristic on normalized BM25 + cosine before date, location or reranking.
# At the default weights a lexical miss with cosine < 0.4 falls below 0.30.
WEAK_TEXT_SCORE = 0.30


def period_label(start, end):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first == last:
        return first.strftime("%d %B %Y")
    if first.day == 1 and last.day == monthrange(last.year, last.month)[1]:
        if (first.year, first.month) == (last.year, last.month):
            return first.strftime("%B %Y")
        if first.year == last.year and first.month == 1 and last.month == 12:
            return str(first.year)
    return f"{first:%d %b %Y} – {last:%d %b %Y}"


def search_notices(context, articles):
    """Explain approximate live results without changing their order."""
    if not articles:
        return []
    notices = []
    start, end = context.get("period_start"), context.get("period_end")
    if start and end:
        period = period_label(start, end)
        if context.get("has_publications") is False:
            notices.append(f"No articles were published during {period}. "
                           "Showing ranked results from other dates.")
        elif context.get("has_publications") is True and not any(
                start <= (a.get("date") or "")[:10] <= end for a in articles):
            notices.append(f"None of the displayed results fall within {period}. "
                           "Try more results or broaden your search.")
    score = context.get("best_text_score")
    if score is not None and score < WEAK_TEXT_SCORE:
        notices.append("Weak keyword matches. These results may be unrelated to your topic. "
                       "Try different keywords or check the spelling.")
    return notices


def lookup(live, text, when, place, limit):
    if not live:
        return preview(text, when, place, limit)

    # /search returns ranked hits. /analytics/temporal counts matching publications.
    params = dict(text_query=text, temporal_query=when, spatial_query=place)
    articles, daily, warnings = [], [], []
    if any(params.values()):
        try:
            response = get_json("/search", **params, top_k=limit, include_context=True)
            # Also accept older servers that only return a list of hits.
            hits = response["hits"] if isinstance(response, dict) else response
            context = response.get("context", {}) if isinstance(response, dict) else {}
            for hit in hits:
                article = dict(hit["_source"])
                article.pop("content_vector", None)
                article["score"] = hit.get("_score")
                article["id"] = str(article.get("id") or hit["_id"])
                articles.append(article)
            warnings.extend(search_notices(context, articles))
        except ServiceError as exc:
            warnings.append("Search · " + str(exc))
            return [], [], warnings
        except (TypeError, KeyError, ValueError) as exc:
            raise ServiceError("Expected a list of Elasticsearch hits from /search.") from exc
    try:
        for item in get_json("/analytics/temporal", **params):
            day = date.fromisoformat(item["date"])
            daily.append({"date": day.isoformat(), "count": int(item["count"])})
    except ServiceError as exc:
        warnings.append("Timeline · " + str(exc))
    except (TypeError, KeyError, ValueError):
        daily = []
        warnings.append("Timeline · Expected a list of dates and counts.")
    return articles, daily, warnings


def headline(article):
    """Keep the source title in the reader. Soften all caps only in the list."""
    title = (article.get("title") or "").strip()
    if not title:
        return "Untitled article"
    if not title.isupper():
        return title
    preserve = {"U.S.", "U.K.", "EC", "FTC", "G-7", "ICCO", "FNMA", "CIA", "AIDS",
                "SIA", "S/P", "WTI", "LIPC", "FED", "PL"}
    def word(match):
        value = match.group()
        if value in preserve or value.startswith("<"):
            return value
        if value in {"ON", "IN", "THE", "TO", "OF", "AND", "FOR", "AT"} and match.start():
            return value.lower()
        return value.capitalize()
    return re.sub(r"<[^>]+>|[A-Za-z0-9.'/]+", word, title)
