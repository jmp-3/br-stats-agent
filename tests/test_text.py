from __future__ import annotations

import pytest

from br_stats_agent.text import normalize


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
