"""Text normalization, shared by place lookup and full-text search."""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")
_LETTER_HYPHEN_DIGIT = re.compile(r"(?<=[a-z])-(?=\d)")


def normalize(value: str) -> str:
    """Casefold, strip accents and collapse whitespace.

    "Bom Jesus Do Oeste " and "bom jesus do oeste" both become
    "bom jesus do oeste", so a user's spelling does not decide whether a
    municipality is found.
    """
    decomposed = unicodedata.normalize("NFKD", value)
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _WHITESPACE.sub(" ", without_accents).strip().casefold()


def normalize_for_search(value: str) -> str:
    """`normalize`, and a hyphen between a letter and a digit dropped.

    IBGE titles write "IPCA15" and users type "IPCA-15". Postgres splits the
    hyphenated form into other tokens, so the two would never match.
    """
    return _LETTER_HYPHEN_DIGIT.sub("", normalize(value))
