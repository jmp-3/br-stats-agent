"""Every number the agent states is computed here, in pandas, never by the LLM.

Values stay `Decimal`, so a difference is exact. A percent change is rounded to two
decimals, and a difference between two rates is in percentage points.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

import pandas as pd

from br_stats_agent.agent.plan import Operation
from br_stats_agent.evals.wording import Place

_CENT = Decimal("0.01")

RANKED = 3
MAX_RANKED = 30


@dataclass(frozen=True)
class Point:
    """One value the API returned."""

    place: Place | None
    period: str
    period_label: str
    value: Decimal
    unit: str


@dataclass(frozen=True)
class Fact:
    """One number the answer may state."""

    label: str
    value: Decimal
    unit: str


class ComputeError(ValueError):
    """The data does not support the operation, e.g. a comparison with one place."""


def _is_rate(unit: str) -> bool:
    return unit.strip().startswith("%")


def _frame(points: Sequence[Point]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "place": [p.place.label if p.place else "" for p in points],
            "period": [p.period for p in points],
            "period_label": [p.period_label for p in points],
            "value": pd.Series([p.value for p in points], dtype="object"),
            "unit": [p.unit for p in points],
        }
    )


def _label(row: pd.Series) -> str:
    return ", ".join(part for part in (row["place"], row["period_label"]) if part)


def compute(operation: Operation, points: Sequence[Point], top: int | None = None) -> list[Fact]:
    if not points:
        raise ComputeError("no values")
    frame = _frame(points)
    unit = str(frame["unit"].iloc[0])
    values = [Fact(_label(row), row["value"], row["unit"]) for _, row in frame.iterrows()]

    if operation == "value":
        return values
    if operation == "compare":
        if frame["place"].nunique() != 2 or len(frame) != 2:
            raise ComputeError("a comparison needs one value in each of two places")
        ordered = frame.sort_values("value", ascending=False)
        gap = ordered["value"].iloc[0] - ordered["value"].iloc[1]
        return [*values, Fact("diferença", gap, "p.p." if _is_rate(unit) else unit)]
    if operation in ("rank_highest", "rank_lowest"):
        if len(frame) < 2:
            raise ComputeError("a ranking needs at least two places")
        ordered = frame.sort_values("value", ascending=operation == "rank_lowest")
        if ordered["value"].iloc[0] == ordered["value"].iloc[1]:
            raise ComputeError("two places tie for first")
        return [
            Fact(_label(row), row["value"], row["unit"])
            for _, row in ordered.head(min(top or RANKED, MAX_RANKED)).iterrows()
        ]
    if operation == "change":
        if frame["period"].nunique() != 2 or len(frame) != 2:
            raise ComputeError("a change needs one value in each of two periods")
        ordered = frame.sort_values("period")
        start, end = ordered["value"].iloc[0], ordered["value"].iloc[1]
        facts = [*values, Fact("variação", end - start, "p.p." if _is_rate(unit) else unit)]
        if not _is_rate(unit) and start != 0:
            change = ((end - start) / start * 100).quantize(_CENT)
            facts.append(Fact("variação percentual", change, "%"))
        return facts
    if operation == "accumulate":
        if len(frame) != 2:
            raise ComputeError("an accumulation needs the index at the start and the end")
        ordered = frame.sort_values("period")
        start, end = ordered["value"].iloc[0], ordered["value"].iloc[1]
        change = ((end / start - 1) * 100).quantize(_CENT)
        return [*values, Fact("variação acumulada", change, "%")]
    raise ComputeError(f"unknown operation {operation}")
