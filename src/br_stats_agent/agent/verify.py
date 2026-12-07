"""Every number in an answer must come from the data, and every computed fact must be in it."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from br_stats_agent.agent.compute import Fact, Point
from br_stats_agent.agent.format import number
from br_stats_agent.evals.questions import ExpectedValue
from br_stats_agent.evals.scoring import matches, number_readings, numbers_in


@dataclass(frozen=True)
class Verdict:
    unsupported: list[Decimal] = field(default_factory=list)
    missing: list[Fact] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.unsupported and not self.missing

    def feedback(self) -> str:
        lines = []
        if self.unsupported:
            lines.append(
                "These numbers are not in the facts: "
                + ", ".join(number(n) for n in self.unsupported)
            )
        if self.missing:
            lines.append(
                "These facts are missing: "
                + "; ".join(f"{f.label}: {number(f.value)} {f.unit}" for f in self.missing)
            )
        return "\n".join(lines)


def verify(text: str, facts: Sequence[Fact], points: Sequence[Point], context: str) -> Verdict:
    """`context` is text whose numbers the answer may repeat: the question and the source.
    The labels of places and periods ("2º trimestre de 2025") are allowed too."""
    values = [_expected(f.value, f.unit) for f in facts]
    values += [_expected(p.value, p.unit) for p in points]
    labels = " ".join([context, *(f.label for f in facts), *(p.period_label for p in points)])
    allowed = {abs(n) for n in numbers_in(labels)}

    def supported(readings: list[Decimal]) -> bool:
        return any(abs(n) in allowed or any(matches(v, [n]) for v in values) for n in readings)

    unsupported = [r[0] for r in number_readings(text) if not supported(r)]
    found = numbers_in(text)
    missing = [f for f in facts if not matches(_expected(f.value, f.unit), found)]
    return Verdict(unsupported, missing)


def unsupported(text: str, sources: Sequence[str]) -> list[Decimal]:
    """The numbers in a chat reply that no source has: the tool results and the user's
    messages. A year or a short duration ("12 meses") is allowed: it names a period, not a
    value. A long one, as a life expectancy of 76 anos, is checked."""
    values = [_expected(n, "") for n in numbers_in(" ".join(sources))]
    text = _DURATION.sub(lambda m: "" if int(m.group(1)) <= MAX_DURATION else m.group(0), text)

    def supported(readings: list[Decimal]) -> bool:
        return any(_is_year(n) or any(matches(v, [n]) for v in values) for n in readings)

    return [r[0] for r in number_readings(text) if not supported(r)]


MAX_DURATION = 24
_DURATION = re.compile(r"\b(\d+)\s+(?:dias?|semanas?|m[eê]s(?:es)?|trimestres?|anos?)\b", re.I)


def _is_year(n: Decimal) -> bool:
    return n == n.to_integral_value() and 1900 <= n <= 2100


def template(facts: Sequence[Fact]) -> str:
    """The answer code writes when the model's fails the check twice."""
    return "; ".join(f"{f.label}: {number(f.value)} {f.unit}".strip() for f in facts) + "."


def _expected(value: Decimal, unit: str) -> ExpectedValue:
    return ExpectedValue(label="", value=value, unit=unit)
