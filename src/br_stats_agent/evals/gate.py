"""Compares a run of the CI set with the stored baseline, for the pull request gate.

The gate fails when numeric accuracy or correct refusals fall more than 2 points.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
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
    return Verdict(not failed, "\n".join(lines) + "\n")
