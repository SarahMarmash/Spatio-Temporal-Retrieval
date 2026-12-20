
import unittest
from unittest.mock import patch

from src.extraction.geographic import (
    extract_article_georeferences,
    extract_georeferences,
)


class GeographicExtractionTests(unittest.TestCase):

    def test_tbilisi_context_restricts_georgia_to_country(self):
        with patch(
            "src.extraction.geographic.geocode_place",
            return_value={"lat": 41.8441368, "lon": 43.8212482},
        ) as geocode_place:

            results = extract_georeferences(
                "Officials in Tbilisi discussed trade policy in Georgia."
            )

        geocode_place.assert_any_call("Georgia", country_code="ge")
        self.assertIn("Georgia", [result["text"] for result in results])

    def test_same_place_with_different_case_is_geocoded_once(self):
        with patch(
            "src.extraction.geographic.geocode_place",
            return_value={"lat": -12.285251, "lon": -41.9294776},
        ) as geocode_place:

            results = extract_georeferences(
                "BAHIA COCOA REVIEW. Exports from Bahia rose."
            )

        geocode_place.assert_called_once_with("BAHIA", country_code=None)
        self.assertEqual(
            [item["text"] for item in results],
            ["BAHIA"],
        )


    def test_salvador_dateline_uses_bahia_context(self):
        with patch(
            "src.extraction.geographic.geocode_place", return_value=None
        ) as geocode_place:
            extract_article_georeferences(
                "BAHIA COCOA REVIEW",
                "Cocoa production in Bahia increased.",
                dateline="SALVADOR, Feb 26 -",
            )

        geocode_place.assert_any_call("SALVADOR", country_code="br")


if __name__ == "__main__":
    unittest.main()
