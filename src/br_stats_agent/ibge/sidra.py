"""SIDRA values API (apisidra.ibge.gov.br/values).

The response is a JSON array: a header mapping each key to a label, then one
dictionary per row. Which dimension sits in D1, D2, D3 depends on the query, so
I do not map them to fields. I keep each dimension's own header label and let
the caller match it against the table metadata.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from br_stats_agent.http import ApiError, JsonHttpClient, JsonValue

# SIDRA writes these in the value field instead of a number.
MISSING_VALUE_REASONS: Mapping[str, str] = {
    "-": "zero, or rounded to zero",
    "..": "not applicable",
    "...": "not available",
    "X": "withheld to avoid identifying the informant",
}

_DIMENSION_CODE_KEY = re.compile(r"^D(\d+)C$")


class SidraError(ApiError):
    """SIDRA rejected the query. `detail` holds SIDRA's reason, in Portuguese."""


@dataclass(frozen=True)
class SidraQuery:
    """One /values request.

    `territorial_level` is a SIDRA level code such as "n1" (country), "n3"
    (state) or "n6" (municipality). `locations` is "all" or codes joined by
    commas.
    """

    table: str
    territorial_level: str
    locations: str
    variables: Sequence[str]
    periods: Sequence[str]
    classifications: Mapping[str, Sequence[str]] = field(default_factory=dict)

    def path(self) -> str:
        if not self.variables:
            raise ValueError("a SIDRA query needs at least one variable")
        if not self.periods:
            raise ValueError("a SIDRA query needs at least one period")

        parts = [
            "/values",
            f"/t/{self.table}",
            f"/{self.territorial_level}/{self.locations}",
            f"/v/{','.join(self.variables)}",
            f"/p/{','.join(self.periods)}",
        ]
        for classification_id, categories in sorted(self.classifications.items()):
            parts.append(f"/c{classification_id}/{','.join(categories)}")
        return "".join(parts)


@dataclass(frozen=True)
class SidraDimension:
    """One dimension of a row, with the header label SIDRA gave it."""

    label: str
    code: str
    name: str


@dataclass(frozen=True)
class SidraRow:
    """One data point.

    `value` is None exactly when SIDRA published a marker instead of a number;
    `missing_reason` then says which marker. I use Decimal, not float, so a
    tolerance check compares exact values.
    """

    value: Decimal | None
    raw_value: str
    missing_reason: str | None
    unit: str | None
    dimensions: tuple[SidraDimension, ...]

    def dimension(self, label_contains: str) -> SidraDimension | None:
        needle = label_contains.casefold()
        for dimension in self.dimensions:
            if needle in dimension.label.casefold():
                return dimension
        return None


def _parse_value(raw: str) -> tuple[Decimal | None, str | None]:
    stripped = raw.strip()
    if stripped in MISSING_VALUE_REASONS:
        return None, MISSING_VALUE_REASONS[stripped]
    try:
        return Decimal(stripped), None
    except InvalidOperation:
        return None, f"unrecognized value {stripped!r}"


def parse_values(payload: JsonValue) -> list[SidraRow]:
    """Turn a /values payload into rows.

    A header with no rows after it is a valid answer and returns an empty list. SIDRA
    sends that for a period the table does not have.
    """
    if not isinstance(payload, list) or not payload:
        raise ApiError(f"unexpected SIDRA payload: {payload!r:.200}")

    header, *data_rows = payload
    if not isinstance(header, Mapping):
        raise ApiError("the first SIDRA element was not a header object")

    rows: list[SidraRow] = []
    for raw_row in data_rows:
        if not isinstance(raw_row, Mapping):
            continue
        raw_value = str(raw_row.get("V", "")).strip()
        value, missing_reason = _parse_value(raw_value)

        dimensions: list[SidraDimension] = []
        for key in sorted(raw_row, key=_dimension_sort_key):
            match = _DIMENSION_CODE_KEY.match(key)
            if match is None:
                continue
            name_key = f"D{match.group(1)}N"
            dimensions.append(
                SidraDimension(
                    label=str(header.get(name_key, name_key)),
                    code=str(raw_row.get(key, "")),
                    name=str(raw_row.get(name_key, "")),
                )
            )

        rows.append(
            SidraRow(
                value=value,
                raw_value=raw_value,
                missing_reason=missing_reason,
                unit=_optional_str(raw_row.get("MN")),
                dimensions=tuple(dimensions),
            )
        )
    return rows


def _dimension_sort_key(key: str) -> tuple[int, str]:
    match = _DIMENSION_CODE_KEY.match(key)
    return (int(match.group(1)), key) if match else (10_000, key)


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class SidraClient:
    """Reads values from SIDRA."""

    def __init__(self, http: JsonHttpClient) -> None:
        self._http = http

    async def values(self, query: SidraQuery, *, use_cache: bool = True) -> list[SidraRow]:
        """Rows for the query, or an empty list when SIDRA has none.

        SIDRA answers a bad table, variable, place or level with HTTP 400 and a plain
        text reason. That becomes a SidraError carrying the reason.
        """
        try:
            payload = await self._http.get_json(query.path(), use_cache=use_cache)
        except ApiError as exc:
            if exc.status_code == 400:
                raise SidraError(
                    f"SIDRA rejected the query: {exc.detail}",
                    status_code=400,
                    detail=exc.detail,
                ) from exc
            raise
        return parse_values(payload)
