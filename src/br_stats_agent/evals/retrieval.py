"""Recall@5 and top-1 accuracy of each search mode on the retrieval set.

A case lists every document that answers its query, because several can: a
question about a city's population fits the Census table and the estimates
table. A case counts as found at rank k when any of its expected documents is
in the top k.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from br_stats_agent.search.hybrid import Mode, Searcher

DEFAULT_CASES = Path(__file__).resolve().parents[3] / "benchmark" / "retrieval.yaml"

TOP_K = 5


class RetrievalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str
    expected: list[str] = Field(min_length=1)


@dataclass(frozen=True)
class CaseResult:
    case: RetrievalCase
    ranked: tuple[str, ...]

    @property
    def rank(self) -> int | None:
        """The 1-based rank of the first expected document, or None."""
        for position, key in enumerate(self.ranked, start=1):
            if key in self.case.expected:
                return position
        return None


@dataclass(frozen=True)
class ModeReport:
    mode: Mode
    results: tuple[CaseResult, ...]

    @property
    def recall_at_5(self) -> float:
        return _share(r.rank is not None and r.rank <= TOP_K for r in self.results)

    @property
    def top_1(self) -> float:
        return _share(r.rank == 1 for r in self.results)

    def misses(self) -> list[CaseResult]:
        return [r for r in self.results if r.rank is None or r.rank > TOP_K]


def _share(flags: Iterable[bool]) -> float:
    values = list(flags)
    return sum(values) / len(values) if values else 0.0


def load_cases(path: Path = DEFAULT_CASES) -> list[RetrievalCase]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return TypeAdapter(list[RetrievalCase]).validate_python(data)


def unknown_keys(cases: Sequence[RetrievalCase], indexed: set[str]) -> list[str]:
    """Expected documents that the index does not hold, which would make a case unwinnable."""
    return sorted({key for case in cases for key in case.expected} - indexed)


async def evaluate(
    searcher: Searcher, cases: Sequence[RetrievalCase], modes: Sequence[Mode]
) -> list[ModeReport]:
    reports = []
    for mode in modes:
        results = []
        for case in cases:
            hits = await searcher.search(case.query, mode=mode, limit=TOP_K)
            results.append(CaseResult(case, tuple(hit.key for hit in hits)))
        reports.append(ModeReport(mode, tuple(results)))
    return reports


def markdown_table(reports: Sequence[ModeReport]) -> str:
    lines = ["| Method | Recall@5 | Top-1 |", "|---|---|---|"]
    for report in reports:
        lines.append(f"| {report.mode} | {report.recall_at_5:.1%} | {report.top_1:.1%} |")
    return "\n".join(lines)
