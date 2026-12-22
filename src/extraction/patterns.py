"""Regex rules for temporal expressions in Reuters articles.

Each key in RULES is the name of one expression family.
Groups that a rule can use:
    m, m2  = month name
    d, d2  = day (digits or number words)
    y, y2  = year
    p      = period word (first, second, last, early, late, ...)
    r      = relative word (last, this, next, ...)
    u      = time unit (day, week, month, year)
    n, n2  = count (digits, number words, or vague words like "few")
    w      = weekday name
    s      = season name
"""
import re

# Building blocks -----------------------------------------------------------

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?"
)
YEAR = r"(?:18|19|20)\d{2}\b"

WORD_NUMBERS = "one two three four five six seven eight nine ten eleven twelve".split()
DAY_WORDS = WORD_NUMBERS + "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()

# Day of month: 1-31 in digits, or as a word ("fifth", "twenty-one").
DAY = (
    r"(?:0?[1-9]|[12]\d|3[01]"
    r"|twenty(?:[- ](?:" + "|".join(WORD_NUMBERS[:9]) + r"))?"
    r"|thirty(?:[- ]one)?"
    r"|" + "|".join(DAY_WORDS) + r")\b"
)

# A count: digits, an article ("a"/"an"), or a word number.
NUMBER = r"(?:\d+|a|an|" + "|".join(WORD_NUMBERS) + r")\b"

# Vague counts ("a few", "few", "several") are treated as a count of 3.
VAGUE = r"(?:a\s+few|few|several)"
NUMLIKE = rf"(?:{NUMBER}|{VAGUE})"

# Ordinal words and their numeric value.
ORDERS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
ORD = r"(?:" + "|".join(ORDERS) + r")\b"

QTR = r"(?:qtr|quarter)"
REL = {"last": -1, "prior": -1, "this": 0, "next": 1, "current": 0, "coming": 1}
UNITS = r"day|week|month|year"
WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()

# Rules ---------------------------------------------------------------------

RULES = {
    # Period ending on a date: "fourth quarter ended Dec 31", "12 months to June".
    "financial": (
        rf"\b(?P<p>(?:{ORD}\s+)?(?:fiscal\s+)?{QTR}|half[- ]year|(?:first|second|1st|2nd)\s+half|{NUMBER}\s+(?:months?|mths?)"
        rf"|(?:fiscal\s+)?(?:year|yr)|(?:{NUMBER}\s+)?weeks?)\s+(?:(?:ended|ending|end|to)\s+)?"
        rf"(?P<m>{MONTH})\s+(?P<d>{DAY})(?:,?\s+(?P<y>{YEAR}))?"
    ),
    # "first half of the 1987 fiscal year", optionally with a start date.
    "fiscal_half": (
        rf"\b(?:the\s+)?(?P<p>first|second)\s+half\s+(?:of\s+)?(?:the\s+)?(?P<y>{YEAR})\s+(?:fiscal\s+)?year"
        rf"(?:\s+started\s+on\s+(?P<m>{MONTH})\s+(?P<d>{DAY}))?"
    ),
    # Day range: "June 1-5", "June 1 to July 2".
    "day_range": (
        rf"\b(?P<m>{MONTH})\s+(?P<d>{DAY})\s*(?:[-–—]|to)\s*(?:(?P<m2>{MONTH})\s+)?"
        rf"(?P<d2>{DAY})(?:,?\s+(?P<y>{YEAR}))?"
    ),
    # Explicit range: "between June 1 and July 2".
    "explicit_range": (
        rf"\b(?:between|from)\s+(?P<m>{MONTH})\s+(?P<d>{DAY})(?:,?\s+(?P<y>{YEAR}))?\s+(?:and|to)\s+"
        rf"(?P<m2>{MONTH})\s+(?P<d2>{DAY})(?:,?\s+(?P<y2>{YEAR}))?"
    ),

"remaining_period": r"\b(?P<p>later|end\s+of)\s+this\s+(?P<u>month|year)\b",

#like 1,2,3 april
"day_list": (
    rf"\b(?P<m>{MONTH})\s+(?P<d>{DAY}),\s*(?P<mid>{DAY})"
    rf",?\s+and\s+(?P<d2>{DAY})(?:,?\s+(?P<y>{YEAR}))?"
),



    "past_hours": rf"\b(?:past|last)\s+(?P<n>{NUMBER})\s+hours?\b",
    # Month range: "June-July".
    "month_range": rf"\b(?P<m>{MONTH})\s*(?:[-–—/]|to)\s*(?P<m2>{MONTH})(?:,?\s+(?P<y>{YEAR}))?",
    # Month range: "between June and July".
    "month_range_alt": rf"\b(?:between|from)\s+(?P<m>{MONTH})\s+(?:and|to)\s+(?P<m2>{MONTH})(?:,?\s+(?P<y>{YEAR}))?",
    # Year range: "1985-87" or "1985/1986".
    "year_range": rf"\b(?P<y>{YEAR})\s*[-–—/]\s*(?P<y2>{YEAR}|\d{{2}}\b)",
"year_transition": (
    rf"\b(?:late|end\s+of)\s+(?P<y>{YEAR})\s+or\s+"
    rf"(?:early|beginning\s+of)\s+(?P<y2>{YEAR})"
),

    # "last week of June".
    "week_of_month": rf"\b(?:the\s+)?(?P<p>last|{ORD})\s+week\s+of\s+(?P<m>{MONTH})(?:\s+(?P<y>{YEAR}))?",
    # "week ended Friday".
    "week_to_weekday": rf"\bweek\s+(?:to|ended|ending)\s+(?P<w>{'|'.join(WEEKDAYS)})\b",
    # "last June week".
    "week_of_month_alt": rf"\b(?:the\s+)?(?P<p>last|{ORD})\s+(?P<m>{MONTH})\s+week\b(?:\s+(?P<y>{YEAR}))?",
    # "fourth quarter of 1987" or "first half 1988".
    "period": (
        rf"\b(?P<p>{ORD})[- ]+(?P<u>quarter|qtr|half)\s+(?:of\s+)?(?:fiscal\s+)?"
        rf"(?P<y>{YEAR})(?!\s+fiscal\b)"
    ),
    # "fourth quarter" without a year (body text).
    "bare_quarter": rf"\b(?P<p>{ORD})[- ]+(?P<u>quarter|qtr)\b(?!\s+(?:of\s+)?(?:fiscal\s+)?{YEAR})",
    # "fourth fiscal quarter" without a year.
    "fiscal_quarter": rf"\b(?P<p>{ORD})[- ]+fiscal[- ]+{QTR}\b(?!\s+(?:of\s+)?{YEAR})",
    # "QTR" in a headline.
    "qtr_bare": r"\bQTR\b",
    # "first half" without a year.
    "bare_half": rf"\b(?P<p>first|second|1st|2nd)[- ]+half\b(?!\s+(?:of\s+)?(?:fiscal\s+)?{YEAR})",
    # "the first 10 days of June".
    "days_of_month": (
        rf"\b(?:the\s+)?(?P<p>first|second|third|last)\s+(?P<n>\d+)\s+days\s+of\s+"
        rf"(?P<m>{MONTH})(?:,?\s+(?P<y>{YEAR}))?"
    ),
    # "this fiscal year", "next fiscal year".
    "fiscal_rel": r"\b(?P<r>this|current|last|next|prior|coming)\s+fiscal\s+year\b",
    # A month name in the article headline.
    "title_month": rf"\b(?P<m>{MONTH})",
    # "first half of June".
    "month_half": rf"\b(?P<p>first|second)\s+half\s+of\s+(?P<m>{MONTH})(?:,?\s+(?P<y>{YEAR}))?",
    # "ended June" or "ending June".
    "month_ended": rf"\b(?:ended|ending)\s+(?P<m>{MONTH})\b(?!\s+\d)(?:,?\s+(?P<y>{YEAR}))?",
    # "in June", "by June", "since June".
    "prep_month": (
    rf"\b(?:as\s+(?:early|late)\s+as|around|by|until|before|after|since|during|through|from|to|in)\s+"
    rf"(?P<m>{MONTH})(?!\.?,?\s+(?:{DAY}|{YEAR}))"
),
    # "last 1987 quarter" or "1987 fourth quarter".
    "quarter_year": (
        rf"\b(?:(?P<p>last|{ORD})\s+(?P<y>{YEAR})|(?P<y2>{YEAR})\s+(?P<p2>last|{ORD}))\s+{QTR}\b"
    ),
    # "q1 1987".
    "quarter": rf"\bq(?P<n>[1-4])\s+(?P<y>{YEAR})",
    # "first three months of next year".
    "months_of_year": (
        rf"\b(?P<p>first|last)\s+(?P<n>{NUMBER})\s+months\s+of\s+"
        rf"(?:(?P<r>last|this|next)\s+year|(?P<y>{YEAR}))"
    ),
    # "last week", "next quarter", "this year".
    "relative": rf"\b(?:the\s+)?(?P<r>last|prior|this|next|current|coming)\s+(?P<u>week|month|year|quarter)\b",    # "the past few days", "the next several months".
    "duration": rf"\b(?:the\s+)?(?P<r>past|last|next|coming|previous)\s+(?P<n>{NUMLIKE})\s+(?P<u>{UNITS})s?\b",
    # "past week", "past months".
    "past_unit": rf"\b(?:the\s+)?past\s+(?P<u>{UNITS})\b",
    # "three days ago", "several years earlier".
    "ago": rf"\b(?:(?P<n>{NUMLIKE})\s+)?(?P<u>{UNITS})s?[- ]+(?:ago|earlier)\b",
    # "in six months", "in two to three weeks".
    "future": (
        rf"\bin\s+[\"']?(?:the\s+)?(?:next\s+)?(?P<n>{NUMLIKE})"
        rf"(?:\s+to\s+(?P<n2>{NUMLIKE}))?\s+(?P<u>{UNITS})s?\b"
    ),
    # "within the next few weeks".
    "within": (
        rf"\bwithin\s+(?:the\s+)?(?:(?:next|coming)\s+)?(?P<n>{NUMLIKE})\s+(?P<u>{UNITS})s?\b"
    ),
    # "next business day".
    "business_day": r"\b(?P<r>next|past|last|coming|previous)\s+business\s+day\b",
    # "by year-end".
    "year_end": r"\b(?:by|at|before)\s+(?:the\s+)?year[- ]?end\b",
    # "next fortnight".
    "fortnight": r"\b(?:the\s+)?(?P<r>next|last|past)\s+fortnight\b",
    # "latest week".
    "latest_week": r"\b(?:the\s+)?latest\s+week\b",
    # "of the year".
    "of_the_year": r"\bof\s+(?:the\s+)?year\b",
    # "by the end of the week".
    "end_of_week": r"\b(?:by\s+)?(?:the\s+)?end\s+of\s+(?:the\s+)?week\b",
    # "last June", "June of last year".
    "relative_month": (
        rf"\b(?P<r>last|next|this)\s+(?P<m>{MONTH})|"
        rf"\b(?P<m2>{MONTH})\s+(?:of\s+)?(?P<r2>last|next|this)\s+year\b"
    ),
    # "early June", "late 1987", "end of the month".
    "approximate": (
        rf"\b(?:the\s+)?(?P<p>early|middle|mid|late|start|beginning|end)[- ]+"
        rf"(?:of\s+(?:the\s+)?)?(?:(?P<m>{MONTH}|month|year)|(?P<y2>{YEAR}))(?:,?\s+(?P<y>{YEAR}))?"
    ),
    # "spring", "late summer", "winter of 1987".
    "season": (
        rf"\b(?:(?P<r>last|past|next|this|coming)\s+|(?P<p>early|mid|late)\s+)?"
        rf"(?P<s>spring|summer|autumn|fall|winter)(?:'s)?(?:\s+of\s+(?P<y>{YEAR}))?\b"
    ),
    # "the 1980s".
    "decade": rf"\b(?:the\s+)?(?P<y>(?:18|19|20)\d0)'?s\b",
    # "today", "yesterday", "tomorrow".
    "day": r"\b(?:today|tonight|yesterday|tomorrow|now|last night|this morning|this afternoon|this evening)\b",
    # "last Friday", "on Monday".
    "weekday": (
        rf"\b(?:(?P<r>last|past|prior|next|this|coming)\s+)?"
        rf"(?P<w>{'|'.join(WEEKDAYS)})(?:\s+(?:night|morning|afternoon|evening))?\b"
    ),
    # "June 5", "June 5, 1987". Not a number like "June 500".
    "date": (
        rf"\b(?:(?:{'|'.join(WEEKDAYS)})[,]?\s+)?(?P<m>{MONTH})\s+(?P<d>{DAY})"
        rf"(?![.,]\d|\s*(?:pct|mln|bln|dlrs|million|billion|percent|tonnes|shares|points)\b)"
        rf"(?:,?\s+(?P<y>{YEAR}))?"
    ),
    # "5 June" or "5-June-1987".
    "reverse_date": (
        rf"(?<![\w.,])(?<![A-Za-z]-)(?P<d>{DAY})(?:\s+(?:of\s+)?|[-])(?P<m>{MONTH})"
        rf"(?:(?:[-]|,?\s+)(?P<y>{YEAR}))?"
    ),
    # "June 1987".
    "month_year": rf"\b(?P<m>{MONTH}),?\s+(?P<y>{YEAR})",
    # A bare year: "1987", "fiscal 1987".
    "year": rf"(?<![\w.,$/-])(?:fiscal\s+(?:year\s+)?|calendar\s+)?(?P<y>{YEAR})(?![\w%/-]|[.,]\d|\s*/)",
}

RULES = {name: re.compile(pattern, re.I) for name, pattern in RULES.items()}
