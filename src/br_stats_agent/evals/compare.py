"""Compares runs side by side and chooses the production model with a written rule:
the cheapest model within 2 points of the best numeric accuracy.

Runs with part of the agent turned off are shown, but never chosen. The cost is
recomputed from the tokens at today's prices.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from br_stats_agent.evals.harness import Result, Usage, load_results
from br_stats_agent.evals.report import (
    Metric,
    accuracy,
    by_run,
    cell,
    cost_per_100,
    latency_p95,
    numeric_accuracy,
    refusal_correctness,
)

MARGIN = 0.02

COLUMNS: tuple[tuple[str, Metric, str], ...] = (
    ("Numeric accuracy", numeric_accuracy, "%"),
    ("Correct refusals", refusal_correctness, "%"),
    ("Accuracy, all questions", accuracy, "%"),
    ("Latency p95", latency_p95, "s"),
    ("Cost per 100 questions", cost_per_100, "$"),
)


@dataclass(frozen=True)
class RunInfo:
    """What a run folder holds, written next to its results as run.json."""

    system: str
    model: str
    question_set: str
    without: list[str] = field(default_factory=list)


def write_info(info: RunInfo, folder: Path) -> None:
    (folder / "run.json").write_text(json.dumps(asdict(info), indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Entry:
    label: str
    info: RunInfo | None
    results: list[Result]

    @property
    def ablated(self) -> bool:
        return self.info is not None and bool(self.info.without)

    def mean(self, metric: Metric) -> float | None:
        values = [metric(run) for run in by_run(self.results)]
        if not values or None in values:
            return None
        return statistics.fmean(v for v in values if v is not None)


def load_entry(folder: Path) -> Entry:
    path = folder / "run.json"
    info = RunInfo(**json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None
    label = folder.name
    if info is not None:
        label = f"`{info.model}`"
        if info.without:
            label += ", without " + " and ".join(info.without)
    results = load_results(folder / "results.jsonl")
    if info is not None:
        results = [_repriced(result, info.model) for result in results]
    return Entry(label, info, results)


def _repriced(result: Result, model: str) -> Result:
    cost = Usage(model, result.input_tokens, result.output_tokens).cost()
    if cost is None or result.error is not None:
        return result
    return result.model_copy(update={"cost": cost})


def choose(entries: Sequence[Entry], margin: float = MARGIN) -> Entry | None:
    """None when no run qualifies, or when a run that qualifies has no known cost."""
    scored = [
        (entry, accuracy_)
        for entry in entries
        if not entry.ablated and (accuracy_ := entry.mean(numeric_accuracy)) is not None
    ]
    if not scored:
        return None
    best = max(accuracy_ for _, accuracy_ in scored)
    close = [entry for entry, accuracy_ in scored if accuracy_ >= best - margin]
    costs = [(entry.mean(cost_per_100), entry) for entry in close]
    if any(cost is None for cost, _ in costs):
        return None
    return min(costs, key=lambda pair: pair[0] or 0.0)[1]


def markdown(entries: Sequence[Entry], margin: float = MARGIN) -> str:
    sets = sorted({e.info.question_set for e in entries if e.info is not None})
    lines = ["# Model comparison", ""]
    if sets:
        lines += [f"- question set: {', '.join(sets)}"]
    lines += [
        "- each figure is the mean of the runs, with the lowest and highest run in brackets",
        "",
        "| Run | Runs | " + " | ".join(name for name, _, _ in COLUMNS) + " |",
        "|---|---|" + "---|" * len(COLUMNS),
    ]
    for entry in entries:
        runs = by_run(entry.results)
        cells = [cell(runs, metric, unit) for _, metric, unit in COLUMNS]
        lines.append(f"| {entry.label} | {len(runs)} | " + " | ".join(cells) + " |")
    chosen = choose(entries, margin)
    rule = (
        f"Rule: the cheapest model within {margin * 100:.0f} points of the best numeric "
        "accuracy, among the runs of the whole agent."
    )
    lines += ["", rule, ""]
    if chosen is None:
        lines.append("Chosen: none, because a qualifying run has no accuracy or no known cost.")
    else:
        lines.append(f"Chosen: {chosen.label}.")
    return "\n".join(lines) + "\n"
