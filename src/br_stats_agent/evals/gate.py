"""Compares a run of the CI set with the stored baseline, for the pull request gate.

The gate fails when numeric accuracy or correct refusals fall more than 2 points.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path

from br_stats_agent.evals.harness import Result
from br_stats_agent.evals.report import (
    Metric,
    accuracy,
    latency_p95,
    numeric_accuracy,
    refusal_correctness,
)

MARGIN = 0.02
GATED: tuple[tuple[str, Metric], ...] = (
    ("Numeric accuracy", numeric_accuracy),
    ("Correct refusals", refusal_correctness),
)


@dataclass(frozen=True)
class Baseline:
    model: str
    numeric_accuracy: float
    correct_refusals: float
    correct: list[str] = field(default_factory=list)
    """The ids of the questions answered right, to name the ones that changed."""

    @classmethod
    def load(cls, path: Path) -> Baseline:
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    def value(self, label: str) -> float:
        return self.numeric_accuracy if label == "Numeric accuracy" else self.correct_refusals


def baseline_of(results: Sequence[Result], model: str) -> Baseline:
    return Baseline(
        model=model,
        numeric_accuracy=round(numeric_accuracy(results) or 0.0, 4),
        correct_refusals=round(refusal_correctness(results) or 0.0, 4),
        correct=sorted(r.id for r in results if r.correct),
    )


@dataclass(frozen=True)
class Verdict:
    passed: bool
    markdown: str


def check(
    results: Sequence[Result], baseline: Baseline, model: str, margin: float = MARGIN
) -> Verdict:
    rows = ["| Metric | Baseline | This pull request | Change |", "|---|---|---|---|"]
    failed = []
    for label, metric in GATED:
        now = metric(results) or 0.0
        before = baseline.value(label)
        change = now - before
        if change < -margin:
            failed.append(label.lower())
        rows.append(
            f"| {label} | {before * 100:.1f}% | {now * 100:.1f}% | {change * 100:+.1f} points |"
        )
    cost = sum((r.cost or Decimal(0) for r in results), Decimal(0))
    rows += [
        f"| Accuracy, all questions | | {(accuracy(results) or 0.0) * 100:.1f}% | |",
        f"| Latency p95 | | {latency_p95(results) or 0.0:.2f} s | |",
        f"| Cost of this run | | ${cost:.4f} | |",
    ]
    errors = sum(r.error is not None for r in results)
    lines = ["## Evaluation gate", ""]
    if failed:
        lines.append(
            f"**Failed:** {' and '.join(failed)} fell more than {margin * 100:.0f} points."
        )
    else:
        lines.append(f"**Passed:** no gated metric fell more than {margin * 100:.0f} points.")
    lines += [
        "",
        f"{len(results)} questions of the CI set, `{model}`; the baseline is `{baseline.model}`.",
        "",
        *rows,
    ]
    if errors:
        lines += ["", f"{errors} question(s) raised an error."]
    lines += _changed(results, baseline)
    return Verdict(not failed, "\n".join(lines) + "\n")


def _changed(results: Sequence[Result], baseline: Baseline) -> list[str]:
    """The questions right in the baseline and wrong now, and the other way round."""
    if not baseline.correct:
        return []
    before = set(baseline.correct)
    changed = [r for r in results if (r.id in before) != r.correct]
    if not changed:
        return []
    rows = ["", "### Questions that changed", "", "| Question | Now | Reply |", "|---|---|---|"]
    for r in sorted(changed, key=lambda r: r.correct):
        reply = _cell(r.text or r.error or "")
        rows.append(
            f"| {r.id} {_cell(r.question)} | {'right' if r.correct else '**wrong**'} | {reply} |"
        )
    return rows


def _cell(text: str, limit: int = 200) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"
