"""Summarizes the results of one or more runs as a Markdown report.

With several runs, each figure is the mean, with the lowest and highest run in brackets.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal

from br_stats_agent.evals.harness import Result
from br_stats_agent.evals.measures import CATEGORIES

Metric = Callable[[Sequence[Result]], float | None]


def _share(results: Sequence[Result], hit: Callable[[Result], bool]) -> float | None:
    return sum(map(hit, results)) / len(results) if results else None


def accuracy(results: Sequence[Result]) -> float | None:
    return _share(results, lambda r: r.correct)


def numeric_accuracy(results: Sequence[Result]) -> float | None:
    return accuracy([r for r in results if r.expected_behavior == "answer"])


def refusal_correctness(results: Sequence[Result]) -> float | None:
    return _share(
        [r for r in results if r.expected_behavior == "refuse"], lambda r: r.behavior == "refuse"
    )


def false_refusals(results: Sequence[Result]) -> float | None:
    return _share(
        [r for r in results if r.expected_behavior == "answer"], lambda r: r.behavior == "refuse"
    )


def clarification_precision(results: Sequence[Result]) -> float | None:
    return _share(
        [r for r in results if r.behavior == "clarify"], lambda r: r.expected_behavior == "clarify"
    )


def clarification_recall(results: Sequence[Result]) -> float | None:
    return _share(
        [r for r in results if r.expected_behavior == "clarify"], lambda r: r.behavior == "clarify"
    )


def latest_period_named(results: Sequence[Result]) -> float | None:
    return _share(
        [r for r in results if r.category == "not_available"], lambda r: bool(r.latest_period_named)
    )


def error_rate(results: Sequence[Result]) -> float | None:
    return _share(results, lambda r: r.error is not None)


def latency_p50(results: Sequence[Result]) -> float | None:
    return statistics.median(r.seconds for r in results) if results else None


def latency_p95(results: Sequence[Result]) -> float | None:
    if len(results) < 2:
        return latency_p50(results)
    return statistics.quantiles([r.seconds for r in results], n=20)[-1]


def cost_per_100(results: Sequence[Result]) -> float | None:
    if not results or any(r.cost is None for r in results if r.error is None):
        return None
    total = sum((r.cost for r in results if r.cost is not None), Decimal(0))
    return float(total) * 100 / len(results)


@dataclass(frozen=True)
class Row:
    label: str
    metric: Metric
    unit: str


HEADLINE = (
    Row("Accuracy, all questions", accuracy, "%"),
    Row("Numeric accuracy", numeric_accuracy, "%"),
    Row("Correct refusals", refusal_correctness, "%"),
    Row("False refusals", false_refusals, "%"),
    Row("Clarification precision", clarification_precision, "%"),
    Row("Clarification recall", clarification_recall, "%"),
    Row("Latest period named, data not available", latest_period_named, "%"),
    Row("Errors", error_rate, "%"),
    Row("Latency p50", latency_p50, "s"),
    Row("Latency p95", latency_p95, "s"),
    Row("Cost per 100 questions", cost_per_100, "$"),
)


def _by_run(results: Sequence[Result]) -> list[list[Result]]:
    runs: dict[int, list[Result]] = {}
    for result in results:
        runs.setdefault(result.run, []).append(result)
    return [runs[run] for run in sorted(runs)]


def _format(value: float, unit: str) -> str:
    if unit == "%":
        return f"{value * 100:.1f}%"
    if unit == "$":
        return f"${value:.4f}"
    return f"{value:.2f} s"


def _cell(runs: Sequence[Sequence[Result]], metric: Metric, unit: str) -> str:
    values = [v for v in (metric(run) for run in runs) if v is not None]
    if not values:
        return "n/a"
    mean = _format(statistics.fmean(values), unit)
    if len(values) == 1:
        return mean
    return f"{mean} ({_format(min(values), unit)} to {_format(max(values), unit)})"


def markdown(results: Sequence[Result], *, title: str, details: Sequence[str] = ()) -> str:
    runs = _by_run(results)
    lines = [f"# {title}", ""]
    lines += [f"- {detail}" for detail in details]
    lines += [f"- {len(runs[0]) if runs else 0} questions, {len(runs)} run(s)", ""]
    lines += ["| Metric | Value |", "|---|---|"]
    lines += [f"| {row.label} | {_cell(runs, row.metric, row.unit)} |" for row in HEADLINE]
    lines += ["", "| Category | Questions | Correct |", "|---|---|---|"]
    for category in CATEGORIES:
        selected = [[r for r in run if r.category == category] for run in runs]
        count = len(selected[0]) if selected else 0
        if count:
            lines.append(f"| {category} | {count} | {_cell(selected, accuracy, '%')} |")
    return "\n".join(lines) + "\n"


def failures(results: Sequence[Result], *, limit: int = 20) -> str:
    """The first wrong answers of the first run, for reading by hand."""
    first = _by_run(results)[0] if results else []
    lines = ["| id | category | question | reply |", "|---|---|---|---|"]
    for result in [r for r in first if not r.correct][:limit]:
        reply = result.error or f"[{result.behavior}] {result.text}"
        cells = (result.id, result.category, result.question, reply)
        lines.append(
            "| " + " | ".join(c.replace("|", "/").replace("\n", " ") for c in cells) + " |"
        )
    return "\n".join(lines) + "\n"
