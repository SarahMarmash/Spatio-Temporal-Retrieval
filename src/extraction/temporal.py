"""Extract and normalize temporal expressions from Reuters articles.

Pipeline: patterns.RULES -> normalize_rule / normalize_entity -> extract_from_doc.
"""
import calendar, json, re
from datetime import datetime, timedelta
from pathlib import Path

from .nlp import get_nlp
from dateparser.date import DateDataParser
from dateutil.relativedelta import relativedelta

ROOT = Path(__file__).resolve().parents[2]
INPUT, OUTPUT, BATCH_SIZE = ROOT / "data/processed/articles.jsonl", ROOT / "data/processed/temporal_articles_simple_v2.jsonl", 32


from .patterns import MONTHS, MONTH, YEAR, DAY_WORDS, NUMBER, ORDERS, ORD, QTR, REL, UNITS, WEEKDAYS, RULES

# Pure word-number DATE entities ("two", "seven, eight, and ten") are false
# positives coming from "years one and two" style phrases, so we drop them.
WORDNUM_RE = re.compile(r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)(?:[\s,]+(?:and[\s,]+)?(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve))*$", re.I)

def number(text):
    if text.isdigit(): return int(text)
    if text in ("a", "an"): return 1
    parts = text.replace("-", " ").split()
    if parts[0] in ("twenty", "thirty"):
        return (20 if parts[0] == "twenty" else 30) + (number(parts[1]) if len(parts) > 1 else 0)
    return DAY_WORDS.index(text) + 1

def month(text):
    return MONTHS.index(text[:3]) + 1

def interval(start, end):
    return {"start_date": start.date().isoformat(), "end_date": end.date().isoformat()} if start <= end else None

def month_interval(year, first, size):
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

            future = re.search(
                r"\b(?:will|shall|may|must|expected|scheduled|plans?|due)\b",
                before, re.I
            )

            if future and re.search(r"\b(?:by|before|on|until)\s*$", before, re.I):
                y += int(target < ref)
            elif target > ref + timedelta(days=180):
                y -= 1

        return {"value": datetime(y, m, d).date().isoformat()}

    if kind == "past_hours" and 1 <= n <= 8760:
        return {
            **interval(ref - timedelta(hours=n), ref),
            "approx": True
        }

    if kind == "day_list":
        if number(g["mid"]) == d + 1 and number(g["d2"]) == d + 2:
            return interval(datetime(y, m, d), datetime(y, m, d + 2))

    if kind == "month_year": return {"value": f"{y:04d}-{m:02d}"}
    if kind in ("title_month", "prep_month"): return {"value": f"{nearest_year(m, ref):04d}-{m:02d}"}
    if kind == "month_ended":
        if "y" not in g: y = ref.year - int(m > ref.month)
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
        return {
            **interval(datetime(y, 10, 1), datetime(y + 1, 3, 31)),
            "approx": True
        }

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
        order = (ref.month - 1) // 3 + 1
        result = month_interval(ref.year, (order - 1) * 3 + 1, 3)
        result["approx"] = True
        return result
    if kind == "days_of_month":
        if "y" not in g: y = nearest_year(m, ref)
        n, last = number(g["n"]), calendar.monthrange(y, m)[1]
        start = last - n + 1 if p == "last" else ({"first": 0, "second": 1, "third": 2}[p] * n) + 1
        return interval(datetime(y, m, start), datetime(y, m, min(start + n - 1, last)))
    if kind == "months_of_year" and 1 <= n <= 12:
        return month_interval(y + REL[r] if r else y, 1 if p == "first" else 13 - n, n)
    if kind in ("week_of_month", "week_of_month_alt"):
        last = calendar.monthrange(y, m)[1]
        start = last - 6 if p == "last" else (ORDERS[p] - 1) * 7 + 1
        return interval(datetime(y, m, start), datetime(y, m, min(start + 6, last)))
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
    if kind == "within":
        if not 1 <= n <= 100: return None
        result = interval(ref + timedelta(days=1), ref + relativedelta(**{u + "s": n}))
        if result and vague: result["approx"] = True
        return result
    if kind == "year_end": return {"value": f"{ref.year}-12-31", "approx": True}
    if kind == "of_the_year":
        return {"value": str(ref.year), "approx": True}
    if kind == "end_of_week":
        result = interval(ref, ref + timedelta(days=6 - ref.weekday()))
        result["approx"] = True
        return result
    if kind in ("duration", "ago", "future", "fortnight", "latest_week", "past_unit", "business_day"):
        if kind == "business_day": n, u = 1, "day"
        if kind in ("fortnight", "latest_week"): n, u = (14 if kind == "fortnight" else 7), "day"
        if not 1 <= n <= (100 if kind in ("duration", "ago", "future") else 3660): return None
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
        else:
            result = interval(ref + timedelta(days=1), ref + delta) if r in ("next", "coming") else interval(ref - delta, ref - timedelta(days=1))
        if isinstance(result, dict) and vague: result["approx"] = True
        return result
    if kind == "relative_month":
        if "m2" in g: y, m = ref.year + REL[g["r2"]], month(g["m2"])
        else: y += int(r == "next" and m <= ref.month) - int(r == "last" and m >= ref.month)
        return {"value": f"{y:04d}-{m:02d}"}
    if kind == "season":
        s, r = g["s"].lower(), g.get("r")
        m0 = {"spring": 3, "summer": 6, "autumn": 9, "fall": 9, "winter": 12}[s]
        y = int(g["y"]) if "y" in g else ref.year - int(s == "winter" and ref.month <= 2)
        start = datetime(y, m0, 1)
        end = start + relativedelta(months=3) - timedelta(days=1)
        if r in ("last", "past"):
            start -= relativedelta(years=1); end -= relativedelta(years=1)
        elif r in ("next", "coming"):
            start += relativedelta(years=1); end += relativedelta(years=1)
        if p:
            if p == "early": d = start + timedelta(days=4)
            elif p == "mid": d = start + relativedelta(months=1, days=14)
            else: d = end - timedelta(days=5)
            return {"value": d.date().isoformat(), "approx": True}
        result = interval(start, end)
        result["approx"] = True
        return result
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
        end = datetime(y, 12, 31) if u == "year" else datetime(
            y, m, calendar.monthrange(y, m)[1]
        )

        if p == "later":
            return {**interval(ref, end), "approx": True}

        return {"value": end.date().isoformat()}

    if kind == "weekday":
        idx = WEEKDAYS.index(g["w"])
        r = g.get("r")
        base = ref - timedelta(days=ref.weekday()) + timedelta(days=idx)
        if r in ("last", "past", "prior"):
            if base >= ref: base -= timedelta(days=7)
        elif r in ("next", "coming"):
            if base <= ref: base += timedelta(days=7)
        elif (base - ref).days > 3:
            base -= timedelta(days=7)
        elif (ref - base).days > 3:
            base += timedelta(days=7)
        return {"value": base.date().isoformat()}

def has_future_cue(ent):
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
    if re.fullmatch(MONTH, text) or text in WEEKDAYS:
        if text in WEEKDAYS:
            gap = (WEEKDAYS.index(text) - ref.weekday()) % 7
            return {"value": (ref + timedelta(days=gap if gap <= 3 else gap - 7)).date().isoformat()}
        m = month(text)
        y = ref.year + int(m < ref.month) if has_future_cue(ent) else nearest_year(m, ref)
        return {"value": f"{y:04d}-{m:02d}"}
    data = DateDataParser(languages=["en"], settings={"RELATIVE_BASE": ref, "PREFER_DATES_FROM": "past"}).get_date_data(text)
    if data.date_obj is None or not 1800 <= data.date_obj.year <= 2100: return None
    fmt = "%Y" if data.period == "year" else "%Y-%m" if data.period == "month" else "%Y-%m-%d"
    return {"value": data.date_obj.strftime(fmt)}

def title_may_ok(title, end):
    return bool(re.match(r"\s+(?:N\.|M[0-4]\b|(?:CAR|SALES|OUTPUT|PRODUCTION|NET|LOSS|PROFIT|SHIPMENTS|ORDERS|RETAIL|HOUSING|CONSTRUCTION|FACTORY|INDUSTRIAL|LEADING|CONSUMER|PRICES|TRADE|BUDGET|DEFICIT|MONEY|SUPPLY|EMPLOYMENT|PAYROLLS|INCOME|SPENDING|INVESTMENT|EXPORTS|IMPORTS|ADJUSTED|UNEMPLOYMENT)\b)", title[end:], re.I))

def false_year(text, start, end):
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
        if len(anchors) == 1:
            start, end = anchors.pop()
        elif not anchors:
            order = ORDERS[match["p"].lower()]
            start = datetime(ref.year, (order - 1) * 3 + 1, 1)
            if start > ref: start = start.replace(year=ref.year - 1)
            end = start + relativedelta(months=3) - timedelta(days=1)
            start, end = start.date().isoformat(), end.date().isoformat()
        else:
            continue
        cands.append((match.start(), match.end(), {"start_date": start, "end_date": end, "approx": True}))
    ym = re.search(r"\b(?:year|yr)\b", title, re.I)
    title_wo_may = re.sub(r"\bMAY\s+(?:DEPARTMENT|STORES|CORP|CO)\b", "", title, flags=re.I)
    if ym and not re.search(YEAR, title) and not re.search(MONTH, title_wo_may, re.I):
        year = ref.year - 1
        cands.append((ym.start(), ym.end(), {"start_date": f"{year}-01-01", "end_date": f"{year}-12-31", "approx": True}))

def extract_from_doc(doc, reference_date):
    ref = datetime.fromisoformat(reference_date).replace(hour=0, minute=0, second=0, microsecond=0)
    text, cands = doc.text, []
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
            if value: cands.append((match.start(), match.end(), value))

    quote = rf"\b(?P<m>{MONTH})\s+\d+(?:[.,]\d+)?(?:/\d+)?\s+(?:ask|bid|ba)\b"
    blocks = list(re.finditer(rf"(?:{quote}\s*){{3,}}", text, re.I))

    for block in blocks:
        cands = [c for c in cands if c[1] <= block.start() or c[0] >= block.end()]
        y, prev = ref.year, ref.month

        for match in re.finditer(quote, block.group(), re.I):
            m = month(match["m"].lower())
            y += int(m < prev)
            prev = m
            a, b = match.span("m")
            cands.append((block.start() + a, block.start() + b,
                          {"value": f"{y}-{m:02d}"}))
    for ent in doc.ents:
        if any(ent.start_char < b.end() and b.start() < ent.end_char for b in blocks):
            continue
        if ent.label_ == "DATE" and not any(ent.start_char < b and a < ent.end_char for a, b, _ in cands) and not false_year(text, ent.start_char, ent.end_char):
            if ent.end_char <= len(title) and ent.text.strip().rstrip(".").lower() == "may" and not title_may_ok(title, ent.end_char): continue
            if WORDNUM_RE.fullmatch(ent.text.strip()): continue
            value = normalize_entity(ent, ref)
            if value: cands.append((ent.start_char, ent.end_char, value))

    # A bare quarter or year in a headline inherits a matching body period,
    # or falls back to the quarter (or year) that contains the article date.
    if sep:
        _headline_periods(title, text, cands, ref)

    # Regex handles explicit rules; spaCy fills gaps. Keep the longest spans.
    kept = []
    for start, end, value in sorted(cands, key=lambda c: (c[0] - c[1], c[0])):
        if all(end <= a or start >= b for a, b, _ in kept): kept.append((start, end, value))
    out, seen = [], set()
    for a, b, value in sorted(kept, key=lambda c: c[0]):
        item = {"text": text[a:b].strip().rstrip(",.;:"), **value}
        key = json.dumps({**item, "text": item["text"].lower()}, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key); out.append(item)
    return out

def extract_temporal_expressions(text, reference_date):
    return extract_from_doc(get_nlp()(text), reference_date) if text.strip() else []

def main():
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
