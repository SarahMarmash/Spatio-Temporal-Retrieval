"""Extract and normalize temporal expressions from Reuters articles."""
import calendar
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

from dateparser.date import DateDataParser
from dateutil.relativedelta import relativedelta

from .nlp import get_nlp
from .patterns import MONTHS, MONTH, YEAR, DAY_WORDS, NUMBER, ORDERS, ORD, QTR, REL, UNITS, WEEKDAYS, RULES

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/processed/articles.jsonl"
OUTPUT = ROOT / "data/processed/temporal_articles_simple_v2.jsonl"
BATCH_SIZE = 32

# Ignore lists of numbers that spaCy labels as dates.
_WORD = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
WORDNUM_RE = re.compile(rf"{_WORD}(?:[\s,]+(?:and[\s,]+)?{_WORD})*$", re.I)

def number(text):
    """Convert a count written in digits or words to an integer."""
    if text.isdigit():
        return int(text)
    if text in ("a", "an"):
        return 1
    parts = text.replace("-", " ").split()
    if parts[0] in ("twenty", "thirty"):
        tens = 20 if parts[0] == "twenty" else 30
        return tens + number(parts[1]) if len(parts) > 1 else tens
    return DAY_WORDS.index(text) + 1

def month(text):
    """Return the month number for a name or abbreviation."""
    return MONTHS.index(text[:3]) + 1

def interval(start, end):
    """Format an inclusive date range unless its dates are reversed."""
    if start <= end:
        return {"start_date": start.date().isoformat(), "end_date": end.date().isoformat()}
    return None

def month_interval(year, first, size):
    """Build a range covering consecutive whole months."""
    start = datetime(year, first, 1)
    return interval(start, start + relativedelta(months=size) - timedelta(days=1))

def nearest_year(m, ref):
    """Year of month m that is nearest to the article date."""
    return ref.year - int(m - ref.month > 6) + int(ref.month - m > 6)

def normalize_rule(kind, match, ref):
    """Convert one regex match into a value or {start_date,end_date} dict."""
    g = {k: v.lower() for k, v in match.groupdict().items() if v is not None}
    y, d = int(g.get("y", ref.year)), number(g.get("d", "1"))
    m = month(g["m"]) if g.get("m", "")[:3] in MONTHS else ref.month
    r, p, u = g.get("r"), g.get("p"), g.get("u")
    if p == "middle": p = "mid"
    vague = bool("n" in g and re.fullmatch(r"(?:a\s+)?(?:few|several)", g["n"]))
    n = 3 if vague else number(g["n"]) if "n" in g else 1
    if kind == "ago" and "n" not in g and re.match(rf"(?:{UNITS})s\b", match[0], re.I): return None
    if kind in ("date", "reverse_date"):
        if "y" not in g:
            before = re.split(r"[.!?]\s+", match.string[:match.start()])[-1]
            target = datetime(y, m, d)
            future = re.search(r"\b(?:will|shall|may|must|expected|scheduled|plans?|due)\b", before, re.I)
            if future and re.search(r"\b(?:by|before|on|until)\s*$", before, re.I):
                y += int(target < ref)
            elif target > ref + timedelta(days=180):
                y -= 1
        return {"value": datetime(y, m, d).date().isoformat()}
    if kind == "past_hours" and 1 <= n <= 8760:
        return {**interval(ref - timedelta(hours=n), ref), "approx": True}
    if kind == "day_list":
        if number(g["mid"]) == d + 1 and number(g["d2"]) == d + 2:
            return interval(datetime(y, m, d), datetime(y, m, d + 2))
    if kind in ("month_year", "title_month", "prep_month", "month_ended"):
        if kind in ("title_month", "prep_month"):
            y = nearest_year(m, ref)
        elif kind == "month_ended" and "y" not in g:
            y -= int(m > ref.month)
        return {"value": f"{y:04d}-{m:02d}"}
    if kind == "fiscal_rel": return {"value": str(ref.year + REL[r])}
    if kind == "year": return {"value": str(y)}
    if kind == "decade": return interval(datetime(y, 1, 1), datetime(y + 9, 12, 31))
    if kind == "fiscal_half":
        start = datetime(y, m, d) + relativedelta(months=6 if p == "second" else 0)
        return interval(start, start + relativedelta(months=6) - timedelta(days=1))
    if kind == "month_half":
        if "y" not in g: y = nearest_year(m, ref)
        last = calendar.monthrange(y, m)[1]
        return interval(datetime(y, m, 16 if p == "second" else 1), datetime(y, m, last if p == "second" else 15))
    if kind in ("day_range", "explicit_range", "month_range", "month_range_alt"):
        m2 = month(g["m2"]) if "m2" in g else m
        if kind in ("month_range", "month_range_alt") and "y" not in g and m2 >= m:
            y = nearest_year(m, ref)
        y2 = int(g.get("y2", y + (m2 < m)))
        return interval(datetime(y, m, d), datetime(y2, m2, number(g["d2"]) if "d2" in g else calendar.monthrange(y2, m2)[1]))
    if kind == "year_range":
        y2 = int(g["y2"])
        if y2 < 100: y2 += y // 100 * 100 + (100 if y2 < y % 100 else 0)
        return interval(datetime(y, 1, 1), datetime(y2, 12, 31)) if y <= y2 <= y + 10 else None
    if kind == "year_transition" and int(g["y2"]) == y + 1:
        return {**interval(datetime(y, 10, 1), datetime(y + 1, 3, 31)), "approx": True}
    if kind == "financial":
        end = datetime(y, m, d)
        if "y" not in g and end > ref and "ending" not in match[0].lower(): end -= relativedelta(years=1)
        if "week" in p:
            count = number(p.split()[0]) if len(p.split()) > 1 else 1
            return interval(end - timedelta(days=7 * count - 1), end) if 1 <= count <= 520 else None
        count = 3 if "q" in p else 12 if p in ("year", "fiscal year", "yr", "fiscal yr") else 6 if "half" in p else number(p.split()[0])
        return interval(end + timedelta(days=1) - relativedelta(months=count), end) if 1 <= count <= 24 else None
    if kind == "quarter_year":
        order = ORDERS.get(p or g["p2"], 4)
        return month_interval(int(g.get("y2", y)), (order - 1) * 3 + 1, 3)
    if kind in ("period", "quarter", "bare_quarter", "fiscal_quarter", "bare_half"):
        size = 6 if (u == "half" or kind == "bare_half") else 3
        order = n if kind == "quarter" else ORDERS[p]
        if kind in ("bare_quarter", "fiscal_quarter", "bare_half") and datetime(y, (order - 1) * size + 1, 1) > ref:
            before = match.string[max(0, match.start() - 40):match.start()]
            if not re.search(r"\b(?:sees?|expects?|forecasts?|anticipates?|outlook|will|next|current|this|coming)\b[^.;]*$", before, re.I): y -= 1
        result = month_interval(y, (order - 1) * size + 1, size) if order * size <= 12 else None
        if result and kind == "fiscal_quarter": result["approx"] = True
        return result
    if kind == "qtr_bare":
        first = (ref.month - 1) // 3 * 3 + 1
        return {**month_interval(ref.year, first, 3), "approx": True}
    if kind in ("days_of_month", "week_of_month", "week_of_month_alt"):
        if kind != "days_of_month":
            n = 7
        elif "y" not in g:
            y = nearest_year(m, ref)
        last = calendar.monthrange(y, m)[1]
        start = last - n + 1 if p == "last" else (ORDERS[p] - 1) * n + 1
        return interval(datetime(y, m, start), datetime(y, m, min(start + n - 1, last)))
    if kind == "months_of_year" and 1 <= n <= 12:
        return month_interval(y + REL[r] if r else y, 1 if p == "first" else 13 - n, n)
    if kind == "week_to_weekday":
        end = ref - timedelta(days=(ref.weekday() - WEEKDAYS.index(g["w"])) % 7)
        return interval(end - timedelta(days=6), end)
    if kind == "relative":
        offset = REL[r]
        if u == "week":
            start = ref - timedelta(days=ref.weekday()) + timedelta(weeks=offset)
            return interval(start, start + timedelta(days=6))
        if u == "quarter":
            start = datetime(ref.year, (ref.month - 1) // 3 * 3 + 1, 1) + relativedelta(months=3 * offset)
            return month_interval(start.year, start.month, 3)
        return {"value": (ref + relativedelta(**{u + "s": offset})).strftime("%Y" if u == "year" else "%Y-%m")}
    if kind == "year_end": return {"value": f"{ref.year}-12-31", "approx": True}
    if kind == "of_the_year":
        return {"value": str(ref.year), "approx": True}
    if kind == "end_of_week":
        end = ref + timedelta(days=6 - ref.weekday())
        return {**interval(ref, end), "approx": True}
    if kind in ("within", "duration", "ago", "future", "fortnight", "latest_week", "past_unit", "business_day"):
        if kind == "business_day": n, u = 1, "day"
        if kind in ("fortnight", "latest_week"): n, u = (14 if kind == "fortnight" else 7), "day"
        if not 1 <= n <= (100 if kind in ("within", "duration", "ago", "future") else 3660): return None
        delta = relativedelta(**{u + "s": n})
        if kind == "ago": result = {"value": (ref - delta).date().isoformat()}
        elif kind == "future":
            if "n2" in g:
                n2 = 3 if re.fullmatch(r"(?:a\s+)?(?:few|several)", g["n2"]) else number(g["n2"])
                result = interval(ref + delta, ref + relativedelta(**{u + "s": n2}))
            else:
                # "lowest in six years" is a past duration, not a future date.
                before = match.string[max(0, match.start() - 40):match.start()]
                past = bool(re.search(r"\b(?:lowest|highest|first|record|since|low|high|biggest|largest|smallest|worst|best|strongest|weakest)\b[^.;]*$", before, re.I))
                result = {"value": (ref + (-delta if past else delta)).date().isoformat()}
        elif kind == "within" or r in ("next", "coming"):
            result = interval(ref + timedelta(days=1), ref + delta)
        else:
            result = interval(ref - delta, ref - timedelta(days=1))
        if isinstance(result, dict) and vague: result["approx"] = True
        return result
    if kind == "relative_month":
        if "m2" in g: y, m = ref.year + REL[g["r2"]], month(g["m2"])
        else: y += int(r == "next" and m <= ref.month) - int(r == "last" and m >= ref.month)
        return {"value": f"{y:04d}-{m:02d}"}
    if kind == "season":
        first = {"spring": 3, "summer": 6, "autumn": 9, "fall": 9, "winter": 12}[g["s"]]
        if "y" not in g and first == 12 and ref.month <= 2:
            y -= 1
        start = datetime(y, first, 1)
        end = start + relativedelta(months=3) - timedelta(days=1)
        # Shift both boundaries separately to preserve leap-day handling.
        shift = relativedelta(years={"last": -1, "past": -1, "next": 1, "coming": 1}.get(r, 0))
        start, end = start + shift, end + shift
        if p:
            if p == "early": d = start + timedelta(days=4)
            elif p == "mid": d = start + relativedelta(months=1, days=14)
            else: d = end - timedelta(days=5)
            return {"value": d.date().isoformat(), "approx": True}
        return {**interval(start, end), "approx": True}
    if kind == "approximate":
        if g.get("m") == "year" or "y2" in g:
            y, m, day = int(g.get("y2", y)), {"early": 3, "mid": 7, "late": 11, "start": 1, "beginning": 1, "end": 12}[p], 1
        else:
            if "y" not in g and g.get("m") not in (None, "month"): y = nearest_year(m, ref)
            day = {"early": 5, "mid": 15, "late": 25}.get(p, 1)
        if p == "end": day = calendar.monthrange(y, m)[1]
        elif p in ("start", "beginning"): day = 1
        value = {"value": datetime(y, m, day).date().isoformat()}
        if p not in ("end", "start", "beginning"): value["approx"] = True
        return value
    if kind == "day":
        offset = {"yesterday": -1, "last night": -1, "tomorrow": 1}.get(match[0].lower(), 0)
        return {"value": (ref + timedelta(days=offset)).date().isoformat()}
    if kind == "remaining_period":
        if u == "year":
            m = 12
        end = datetime(y, m, calendar.monthrange(y, m)[1])
        if p == "later":
            return {**interval(ref, end), "approx": True}
        return {"value": end.date().isoformat()}
    if kind == "weekday":
        return _weekday(g["w"], ref, r)

def _weekday(name, ref, direction=None):
    """Choose the previous, next or nearest occurrence of a weekday."""
    gap = WEEKDAYS.index(name) - ref.weekday()
    if direction in ("last", "past", "prior"):
        gap = gap % 7 - 7
    elif direction in ("next", "coming"):
        gap = (gap - 1) % 7 + 1
    else:
        gap = (gap + 3) % 7 - 3
    return {"value": (ref + timedelta(days=gap)).date().isoformat()}

def has_future_cue(ent):
    """Check nearby verbs for signs of a future event."""
    if getattr(ent.root, "dep_", None) in ("compound", "amod"): return False
    for verb in (ent.root, *ent.root.ancestors):
        if (any(t.lower_ in ("will", "shall") or t.tag_ == "TO" for t in verb.children)
                or any(t.tag_ == "TO" for c in verb.children for t in c.children)
                or verb.lemma_ in ("expect", "plan", "schedule", "forecast")): return True
    return False

def normalize_entity(ent, ref):
    """dateparser fallback for a spaCy DATE entity no rule covers."""
    text = re.sub(r"['’]s?$", "", ent.text.strip().lower().rstrip(".,"))
    if re.search(r"\b(?:gmt|utc|est|edt|cst|cdt|mst|pdt|pst|cet)\b", text): return None
    if text in MONTHS and (re.search(r"[<>]", ent.doc.text[max(0, ent.start_char - 1):ent.end_char + 1]) or (ent.start > 0 and ent.end < len(ent.doc) and ent.doc[ent.start - 1].pos_ == "PROPN" and ent.doc[ent.end].pos_ == "PROPN")): return None
    q = rf"(?:{NUMBER}|\d+\.\d+)"
    amounts = rf"{q}(?:\s*(?:[-–—]|,\s*(?:and\s+)?|and|to)\s*{q})*"
    if re.fullmatch(rf"(?:(?:the|about|around|approximately)\s+)?{amounts}[- ]+(?:{UNITS}|decades?)s?(?:\s+of the year|\s+\d+-\d+/\d+)?", text): return None
    if re.fullmatch(rf"(?:{UNITS})s?|\d{{1,3}}(?:st|nd|rd|th)?|{ORD}(?:\s+{QTR}|half)?|q[1-4]", text): return None
    if re.fullmatch(rf"{MONTH}\s+\d{{1,4}}", text) and re.match(r"[.,]\d|\d", ent.doc.text[ent.end_char:ent.end_char + 2]): return None
    if re.fullmatch(rf"{MONTH}\s+\d{{1,4}}\.\d+", text): return None
    if re.search(r"\d{4}/\d{2,4}|\b(?:coming|past|next|last)\s+(?:years|months|weeks|days)\b", text): return None
    if re.fullmatch(r"[a-z]{3,4}\d{1,2}|year\s+\d+\s+months?", text): return None
    if any(t.lower_ in ("may", "march") and t.pos_ in ("VERB", "AUX") for t in ent): return None
    if text in WEEKDAYS:
        return _weekday(text, ref)
    if re.fullmatch(MONTH, text):
        m = month(text)
        y = ref.year + int(m < ref.month) if has_future_cue(ent) else nearest_year(m, ref)
        return {"value": f"{y:04d}-{m:02d}"}
    data = DateDataParser(languages=["en"], settings={"RELATIVE_BASE": ref, "PREFER_DATES_FROM": "past"}).get_date_data(text)
    if data.date_obj is None or not 1800 <= data.date_obj.year <= 2100: return None
    fmt = "%Y" if data.period == "year" else "%Y-%m" if data.period == "month" else "%Y-%m-%d"
    return {"value": data.date_obj.strftime(fmt)}

def title_may_ok(title, end):
    """Check whether headline context supports reading May as a month."""
    return bool(re.match(r"\s+(?:N\.|M[0-4]\b|(?:CAR|SALES|OUTPUT|PRODUCTION|NET|LOSS|PROFIT|SHIPMENTS|ORDERS|RETAIL|HOUSING|CONSTRUCTION|FACTORY|INDUSTRIAL|LEADING|CONSUMER|PRICES|TRADE|BUDGET|DEFICIT|MONEY|SUPPLY|EMPLOYMENT|PAYROLLS|INCOME|SPENDING|INVESTMENT|EXPORTS|IMPORTS|ADJUSTED|UNEMPLOYMENT)\b)", title[end:], re.I))

def false_year(text, start, end):
    """Detect times and quantities that resemble years."""
    if not re.fullmatch(YEAR, text[start:end]): return False
    before, after = text[max(0, start - 40):start], text[end:end + 40]
    if re.match(r"\s*(?:gmt|utc|est|edt|cst|cdt|mst|mdt|pst|pdt|cet|a\.?m\.?|p\.?m\.?)\b", after, re.I): return True
    if re.search(r"\bat\s+$", before, re.I) and 1300 <= int(text[start:end]) <= 2400: return True
    if re.search(r"\b(?:in|since|during|from|until|by|of|before|after)\s*$", before, re.I): return False
    return bool(re.search(r"\bpoints?\s+(?:to|at)\s*$", before, re.I) or re.match(r"\s*(?:points?|tonnes?|shares?|dlrs|mln|bln)\b", after, re.I))

def _headline_periods(title, text, cands, ref):
    """Add headline bare-quarter / bare-year periods to cands (in place)."""
    for match in re.finditer(rf"\b(?P<p>{ORD})[\s-]+{QTR}\b", title, re.I):
        same = "|".join(k for k in ORDERS if ORDERS[k] == ORDERS[match["p"].lower()])
        anchors = {(v["start_date"], v["end_date"]) for a, b, v in cands if a > len(title) and "start_date" in v
                   and re.match(rf"(?:{same})[\s-]+{QTR}\b", text[a:b], re.I) and not re.search(YEAR, text[a:b])
                   and re.search(MONTH, text[a:b], re.I)}
        if len(anchors) > 1:
            continue
        if anchors:
            start, end = anchors.pop()
            period = {"start_date": start, "end_date": end}
        else:
            first = (ORDERS[match["p"].lower()] - 1) * 3 + 1
            period = month_interval(ref.year - int(first > ref.month), first, 3)
        cands.append((match.start(), match.end(), {**period, "approx": True}))
    ym = re.search(r"\b(?:year|yr)\b", title, re.I)
    title_wo_may = re.sub(r"\bMAY\s+(?:DEPARTMENT|STORES|CORP|CO)\b", "", title, flags=re.I)
    if ym and not re.search(YEAR, title) and not re.search(MONTH, title_wo_may, re.I):
        year = ref.year - 1
        cands.append((ym.start(), ym.end(), {"start_date": f"{year}-01-01", "end_date": f"{year}-12-31", "approx": True}))

def extract_from_doc(doc, reference_date):
    """Combine rule matches and date entities in reading order."""
    ref = datetime.fromisoformat(reference_date).replace(hour=0, minute=0, second=0, microsecond=0)
    text, candidates = doc.text, []
    title, sep, _ = text.partition("\n")
    for kind, pattern in RULES.items():
        for match in pattern.finditer(text):
            if kind == "title_month":
                near = text[max(0, match.start() - 1):match.end() + 1]
                if match.start() > len(title) or "<" in near or ">" in near: continue
                if match.group().rstrip(".").lower() == "may" and not title_may_ok(title, match.end()): continue
            if kind == "qtr_bare" and match.start() > len(title): continue
            if kind == "bare_quarter" and match.start() < len(title): continue
            if kind == "season":
                span = doc.char_span(match.start(), match.end(), alignment_mode="expand")
                s = match.group("s").lower()
                has_rel = bool(match.groupdict().get("r") or match.groupdict().get("p"))
                if span is not None:
                    if any(t.pos_ == "VERB" for t in span): continue
                    if not has_rel and span[-1].i + 1 < len(doc):
                        nxt = doc[span[-1].i + 1]
                        if nxt.pos_ in ("NOUN", "PROPN"): continue
                if s == "fall" and not has_rel and not re.search(
                        r"\b(?:in|during|until|by|for|through|over)\s+(?:the\s+)?$", text[max(0, match.start() - 20):match.start()], re.I):
                    continue
            if re.search(r"\d[.,]$", text[max(0, match.start() - 2):match.start()]): continue
            if kind == "year" and false_year(text, match.start(), match.end()): continue
            if kind in ("date", "reverse_date", "month_year", "financial", "relative_month", "prep_month"):
                tokens = doc.char_span(match.start(), match.end(), alignment_mode="expand")
                if tokens is not None and any(t.lower_ in ("may", "march") and t.pos_ in ("VERB", "AUX") for t in tokens): continue
                if re.search(r"\b\d{3,}\s+$", text[max(0, match.start() - 40):match.start()]): continue
            try:
                value = normalize_rule(kind, match, ref)
            except (ValueError, OverflowError):
                continue
            if value: candidates.append((match.start(), match.end(), value))

    quote = rf"\b(?P<m>{MONTH})\s+\d+(?:[.,]\d+)?(?:/\d+)?\s+(?:ask|bid|ba)\b"
    blocks = list(re.finditer(rf"(?:{quote}\s*){{3,}}", text, re.I))
    for block in blocks:
        candidates = [c for c in candidates if c[1] <= block.start() or c[0] >= block.end()]
        y, prev = ref.year, ref.month
        for match in re.finditer(quote, block.group(), re.I):
            m = month(match["m"].lower())
            y += int(m < prev)
            prev = m
            a, b = match.span("m")
            candidates.append((block.start() + a, block.start() + b,
                          {"value": f"{y}-{m:02d}"}))
    for ent in doc.ents:
        start, end = ent.start_char, ent.end_char
        if ent.label_ != "DATE" or WORDNUM_RE.fullmatch(ent.text.strip()): continue
        if any(start < b.end() and b.start() < end for b in blocks): continue
        if any(start < b and a < end for a, b, _ in candidates): continue
        if false_year(text, start, end): continue
        if end <= len(title) and ent.text.strip().rstrip(".").lower() == "may" and not title_may_ok(title, end): continue
        value = normalize_entity(ent, ref)
        if value: candidates.append((start, end, value))

    # Resolve headline periods after collecting dates from the body.
    if sep:
        _headline_periods(title, text, candidates, ref)

    # Prefer longer spans, breaking ties by their position in the article.
    kept = []
    for start, end, value in sorted(candidates, key=lambda span: (span[0] - span[1], span[0])):
        if all(end <= left or start >= right for left, right, _ in kept):
            kept.append((start, end, value))

    # Restore reading order and keep the first spelling of each expression.
    results = {}
    for start, end, value in sorted(kept, key=lambda span: span[0]):
        item = {"text": text[start:end].strip().rstrip(",.;:"), **value}
        key = (item["text"].lower(), tuple(sorted(value.items())))
        results.setdefault(key, item)
    return list(results.values())

def extract_temporal_expressions(text, reference_date):
    """Extract dates relative to the supplied reference date."""
    return extract_from_doc(get_nlp()(text), reference_date) if text.strip() else []

def main():
    """Process articles in batches and resume matching output."""
    with INPUT.open(encoding="utf-8") as src:
        articles = [json.loads(line) for line in src if line.strip()]
    if len({a["id"] for a in articles}) != len(articles): raise ValueError("Duplicate article IDs")
    texts = [(a.get("title") or "") + "\n" + (a.get("content") or "") for a in articles]
    total = found = done = 0
    # Resume only if the saved IDs match the beginning of the input.
    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf-8") as saved:
            for done, line in enumerate(saved, 1):
                row = json.loads(line)
                if done > len(articles) or row["id"] != articles[done - 1]["id"]:
                    raise ValueError("Output does not match input")
                total += len(row["temporal_expressions"])
                found += bool(row["temporal_expressions"])
    with OUTPUT.open("a", encoding="utf-8") as dst:
        docs = get_nlp().pipe(texts[done:], batch_size=BATCH_SIZE)
        for i, (article, doc) in enumerate(zip(articles[done:], docs), done + 1):
            expressions = extract_from_doc(doc, article["date"])
            article["temporal_expressions"] = expressions
            dst.write(json.dumps(article, ensure_ascii=False) + "\n")
            total += len(expressions)
            found += bool(expressions)
            if i % 200 == 0:
                dst.flush()
                print(f"Processed {i}/{len(articles)}", flush=True)
    print(f"Articles: {len(articles)}, with dates: {found}, expressions: {total}")
    print("Saved to:", OUTPUT)

if __name__ == "__main__":
    main()
