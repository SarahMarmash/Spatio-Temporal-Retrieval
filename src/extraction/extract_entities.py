"""Run from the project root: python -m src.extraction.extract_entities"""
import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from .gazetteer import country_for_label, resolve
from .geographic import GEOGRAPHIC_LABELS
from .nlp import get_nlp

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
TOTAL = 21578


def read_articles(path, limit):
    """Pass the text and its original article together through spaCy."""
    seen = set()
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            article = json.loads(line)
            number = int(article["id"])
            if number <= 0 or number in seen:
                raise ValueError(f"Invalid or duplicate ID: {number}")
            seen.add(number)
            text = "\n".join(article.get(k) or "" for k in ("title", "content"))
            yield text, article
            if len(seen) == limit:
                break


def extract_record(article, doc):
    """Keep PLACES labels separate from mentions in the dateline and text."""
    labels = article.get("places") or []
    points, unresolved_places = [], []
    for label in labels:
        point = country_for_label(label)
        if point:
            points.append(point)
        else:
            unresolved_places.append(label)

    # The first dateline component is a city candidate even if NER missed it.
    city = (article.get("dateline") or "").partition(",")[0].strip()
    names = {}
    if city:
        names[city.casefold()] = city
    for entity in doc.ents:
        name = entity.text.strip()
        if name and entity.label_ in GEOGRAPHIC_LABELS:
            names.setdefault(name.casefold(), name)

    context = list(names.values()) + [p["name"] for p in points]
    refs, unresolved_ner = [], []
    for name in names.values():
        ref = resolve(name, context, city_only=(name == city))
        if not ref and name == city:
            ref = resolve(name, context)
        if ref:
            refs.append(ref)
        else:
            unresolved_ner.append({"text": name, "reason": "no_match"})

    return {
        "newid": int(article["id"]),
        "places": labels,
        "places_points": points,
        "unresolved_places": unresolved_places,
        "georeferences": refs,
        "unresolved_ner": unresolved_ner,
    }


def save_geography(source, output, limit=None):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose another --output.")
    if not source.is_file():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    if partial.resolve() == source.resolve():
        raise ValueError("Temporary file would overwrite input")
    nlp = get_nlp()
    print("Model:", nlp.meta.get("name"), flush=True)
    total = covered = mentions = 0
    articles = read_articles(source, limit)
    with partial.open("w", encoding="utf-8") as file:
        for doc, article in nlp.pipe(articles, as_tuples=True, batch_size=32):
            row = extract_record(article, doc)
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            total += 1
            covered += bool(row["georeferences"])
            mentions += len(row["georeferences"])
            if total % 500 == 0:
                print(f"Processed {total}/{limit or TOTAL}", flush=True)
    if total != (limit or TOTAL):
        raise ValueError(f"Expected {limit or TOTAL} articles, found {total}")
    partial.replace(output)
    print(f"Articles: {total}, with georeferences: {covered} ({covered/total:.2%}), "
          f"georeferences: {mentions}")
    print("Saved to:", output)


def read_temporal_articles(path):
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            article = json.loads(line)
            key = str(article.get("id", "")).strip()
            if not key.isdecimal() or int(key) in seen:
                raise ValueError(f"Invalid or repeated Reuters ID on line {line_no}")
            seen.add(int(key))
            if not article.get("date") or not isinstance(article.get("temporal_expressions"), list):
                raise ValueError(f"Missing date or temporal results for ID {key}")
            yield article


def enrich(source, output, geocode, expected=TOTAL):
    # Keep a resumable working file. Only publish a complete collection.
    partial = output.with_suffix(".jsonl.part")
    if output.exists() and partial.exists():
        raise FileExistsError(f"Both {output} and {partial} exist. Check them before resuming.")
    complete = output.exists()
    path = output if complete else partial
    count = found = total = reused = 0
    with path.open("rb" if complete else "a+b") as saved:
        saved.seek(0)
        for count, article in enumerate(read_temporal_articles(source), 1):
            line = saved.readline()
            if line and not complete and not line.endswith(b"\n"):
                # An interrupted write can leave an incomplete final record.
                saved.seek(-len(line), 1)
                saved.truncate()
                line = b""
            if line:
                row = json.loads(line)
                if any(k not in row or row[k] != v for k, v in article.items()):
                    raise ValueError(f"Saved output differs from input at article {count}")
                reused += 1
            else:
                if complete:
                    raise ValueError(f"Existing output is incomplete: {output}")
                row = {**article, **geocode(article)}
            refs = row.get("georeferences")
            if (not isinstance(refs, list) or not isinstance(row.get("places_points"), list)
                    or "dateline_ref" not in row):
                raise ValueError(f"Missing geographic fields for ID {article['id']}")
            if not line:
                saved.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
            found += bool(refs)
            total += len(refs)
            if count % 200 == 0:
                saved.flush()
                print(f"Processed {count}/{expected}, reused {reused}", flush=True)
        if count != expected or saved.read(1):
            raise ValueError(f"Check collection size: expected {expected}, read {count} inputs")
    if not complete:
        partial.replace(output)
    print(f"Articles: {count}, with georeferences: {found}, georeferences: {total}, reused: {reused}")
    print("Saved to:", output)


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "temporal_articles_simple_v2.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--enriched", action="store_true", help="Run the original resumable enriched export")
    args = parser.parse_args()
    if args.enriched:
        if args.limit is not None or args.output is not None:
            parser.error("--enriched uses the full input and the original enriched output path")
        from .gazetteer import geocode_article
        enrich(args.input, DATA / "enriched_articles.jsonl", geocode_article)
        raise SystemExit(0)
    if args.limit is not None and not 1 <= args.limit <= TOTAL:
        parser.error("Use a limit between 1 and 21578")
    filename = "geographic_sample.jsonl" if args.limit else "geographic_articles.jsonl"
    save_geography(args.input, args.output or DATA / filename, args.limit)
