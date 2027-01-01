
from .geocoder import geocode_place
from .nlp import get_nlp

GEOGRAPHIC_LABELS = {"GPE", "LOC", "FAC"}


def extract_place_names(text: str) -> list[str]:
    """Return place names detected in the text."""
    doc = get_nlp()(text)

    return [
        entity.text
        for entity in doc.ents
        if entity.label_ in GEOGRAPHIC_LABELS
    ]


def extract_georeferences(text: str) -> list[dict[str, str | dict[str, float]]]:
    """Find coordinates for the places in the text."""
    georeferences = []
    unique_places: dict[str, str] = {}

    for name in extract_place_names(text):
        unique_places.setdefault(name.casefold(), name)

    place_names = list(unique_places.values())
    normalized_names = set(unique_places.keys())

    for name in place_names:
        country_code = None

        if name.casefold() == "georgia" and "tbilisi" in normalized_names:
            country_code = "ge"
        elif name.casefold() == "salvador" and "bahia" in normalized_names:
            country_code = "br"

        coordinates = geocode_place(name, country_code=country_code)

        if coordinates is not None:
            georeferences.append({
                "text": name,
                "location": coordinates
            })

    return georeferences


def extract_article_georeferences(
    title: str | None,
    content: str | None,
    dateline: str | None = None,
) -> list[dict[str, str | dict[str, float]]]:
    """Extract georeferences from available article text fields."""
    text = "\n".join(part for part in (title, content, dateline) if part)

    return extract_georeferences(text)
