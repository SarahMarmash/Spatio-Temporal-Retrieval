import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim

_CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "geocode_cache.sqlite3"
_geocoder = Nominatim(user_agent="sarah-reuters-ir-course-project", timeout=10)
_lookup = RateLimiter(
    _geocoder.geocode,
    min_delay_seconds=1.1,
    max_retries=0,
    swallow_exceptions=False,
)


@lru_cache(maxsize=2048)
def geocode_place(
    name: str, country_code: str | None = None
) -> dict[str, float] | None:
    """Look up a place and optionally restrict the search to a country."""
    cache_key = f"{country_code}:{name}" if country_code else name
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(_CACHE_PATH)) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS geocode_cache (
                name TEXT PRIMARY KEY,
                lat REAL NOT NULL,
                lon REAL NOT NULL
            )
        """)
        cached = db.execute(
            "SELECT lat, lon FROM geocode_cache WHERE name = ?",
            (cache_key,),
        ).fetchone()

        if cached is not None:
            return {"lat": cached[0], "lon": cached[1]}

        place = _lookup(name, country_codes=country_code)
        if place is None:
            return None

        db.execute(
            "INSERT OR IGNORE INTO geocode_cache (name, lat, lon) VALUES (?, ?, ?)",
            (cache_key, place.latitude, place.longitude),
        )
        db.commit()
        return {"lat": place.latitude, "lon": place.longitude}