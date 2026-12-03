from __future__ import annotations

import pytest

from br_stats_agent.text import normalize, normalize_for_search


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("São Paulo", "sao paulo"),
        ("  Bom  Jesus ", "bom jesus"),
        ("MOGI MIRIM", "mogi mirim"),
        ("Santa Bárbara d'Oeste", "santa barbara d'oeste"),
        ("Piauí", "piaui"),
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


def test_search_joins_a_hyphen_between_letter_and_digit_only() -> None:
    assert normalize_for_search("IPCA-15 de dezembro") == "ipca15 de dezembro"
    assert normalize_for_search("IPCA15") == "ipca15"
    assert normalize_for_search("Embu-Guaçu, 2010-2022") == "embu-guacu, 2010-2022"
