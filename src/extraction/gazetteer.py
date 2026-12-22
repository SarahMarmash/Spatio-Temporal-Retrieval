"""Offline place resolution shared by raw indexing and location queries.

GeoNames via geonamescache (CC BY 4.0). Extra GeoNames features are keyed
by their public IDs, e.g. https://www.geonames.org/235616/ . CountryInfo
supplies representative country coordinates. No bulk network requests.
"""
from functools import lru_cache
import unicodedata

import pycountry
from countryinfo import CountryInfo
from geonamescache import GeonamesCache

EXTRA = {
    "persian gulf": ("Persian Gulf", "gulf", None, 235616, 27.0, 51.0),
    "bahia": ("Bahia", "state", "BR", 3471168, -12.0, -42.0),
    "california": ("California", "state", "US", 5332921, 37.25022, -119.75126),
    "georgia us": ("Georgia", "state", "US", 4197000, 32.75042, -83.50018),
}
ALIASES = {
    "u.s.": "united states", "u.s": "united states", "usa": "united states",
    "u.s.a.": "united states", "us": "united states", "uk": "united kingdom",
    "u.k.": "united kingdom", "u.k": "united kingdom", "britain": "united kingdom",
    "new york": "new york city", "washington dc": "washington",
    "washington, dc": "washington", "peking": "beijing", "bombay": "mumbai",
    "west germany": "germany", "west-germany": "germany", "holland": "netherlands",
    "south-korea": "south korea", "ivory-coast": "côte d'ivoire",
    "uae": "united arab emirates", "saudi-arabia": "saudi arabia",
}


def key(name):
    text = unicodedata.normalize("NFKD", " ".join(name.casefold().split()))
    return "".join(c for c in text if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def tables():
    source = GeonamesCache()
    countries = {key(c["name"]): c for c in source.get_countries().values()}
    cities = {}
    for city in sorted(source.get_cities().values(), key=lambda c: -c["population"]):
        cities.setdefault(key(city["name"]), []).append(city)
    return countries, cities


@lru_cache(maxsize=16384)
def lookup(name, hint="", city_only=False):
    countries, cities = tables()
    name = key(ALIASES.get(name, name))
    if not city_only:
        if name in EXTRA:
            return EXTRA[name]
        if name in countries:
            row = countries[name]
            try:
                coords = CountryInfo(row["iso"]).latlng()
            except (LookupError, ValueError):
                return None
            if not coords or len(coords) != 2:
                return None
            return (row["name"], "country_or_territory", row["iso"], row["geonameid"], *coords)
    choices = cities.get(name, [])
    if not choices:
        return None
    row = next((r for r in choices if r["countrycode"] == hint), choices[0])
    return (row["name"], "city", row["countrycode"], row["geonameid"],
            row["latitude"], row["longitude"])


def resolve(text, context=(), city_only=False):
    """Prefer a mentioned country among homonyms, then the largest city."""
    name = key(text)
    words = {key(w) for w in context}
    if name in ("georgia, usa", "georgia, us") or (
            name == "georgia" and "tbilisi" not in words and
            words.intersection({"atlanta", "united states", "usa", "u.s."})):
        name = "georgia us"
    countries, _ = tables()
    codes = {countries[key(ALIASES.get(w, w))]["iso"] for w in words
             if key(ALIASES.get(w, w)) in countries}
    hint = next(iter(codes)) if len(codes) == 1 else ""
    if name == "salvador" and "bahia" in words:
        hint = "BR"
    result = lookup(name, hint, city_only)
    if result is None:
        return None
    canonical, kind, cc, gid, lat, lon = result
    return {"text": text, "name": canonical, "kind": kind, "country_code": cc,
            "geonameid": str(gid), "location": {"lat": lat, "lon": lon}, "method": "offline"}


def country_for_label(label):
    """Use the original PLACES code only as a fallback, never as an extracted mention."""
    name = key(label)
    name = ALIASES.get(name, name)
    if name not in tables()[0]:
        try:
            code = pycountry.countries.lookup(name.replace("-", " ")).alpha_2
            name = next(key(c["name"]) for c in tables()[0].values() if c["iso"] == code)
        except (LookupError, StopIteration):
            return None
    result = resolve(name)
    if result and result["kind"] == "country_or_territory":
        return dict(result, text=label)
    return None


def geocode_article(article):
    from .geographic import extract_place_names
    text = (article.get("title") or "") + "\n" + (article.get("content") or "")
    names = list(dict.fromkeys(extract_place_names(text)))
    refs = [ref for name in names if (ref := resolve(name, names))]
    city = (article.get("dateline") or "").partition(",")[0].strip()
    places = article.get("places") or []
    fallback = country_for_label(places[0]) if places else None
    return {"georeferences": refs, "places_points": [fallback] if fallback else [],
            "dateline_ref": resolve(city, names, city_only=True) if city else None}
