import math
from src.extraction.geocoder import geocode_place

EARTH_RADIUS_KM = 6371.0


def _radians(point):
    """Validate coordinates and convert degrees to radians."""

    lat = float(point["lat"])
    lon = float(point["lon"])

    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Invalid coordinates")

    return math.radians(lat), math.radians(lon)


def haversine_km(point1, point2):
    """Calculate the distance between two locations in kilometers."""

    lat1, lon1 = _radians(point1)
    lat2, lon2 = _radians(point2)

    a = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin((lon2 - lon1) / 2) ** 2
    )

    a = min(1.0, max(0.0, a))

    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def spatial_score(article_point, query_point, sigma):
    """Calculate geographic relevance using Gaussian decay."""

    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")

    if not article_point or not query_point:
        return 0.0

    distance = haversine_km(article_point, query_point)

    return math.exp(-0.5 * (distance / sigma) ** 2)

def parse_spatial_query(
    spatial_query: str | None,
    country_code: str | None = None
):
    """Convert a location query into geographic coordinates."""

    name = (spatial_query or "").strip()

    if not name:
        return None

    from src.extraction.gazetteer import resolve
    ref = resolve(name)
    if ref and (not country_code or ref["country_code"] == country_code.upper()):
        point = ref["location"]
    else:
        # Only single, user-entered places may fall back to the existing cache.
        point = geocode_place(name, country_code=country_code)

    if point is None:
        raise ValueError(
            f"Could not resolve location: {name}"
        )

    _radians(point)

    return point
