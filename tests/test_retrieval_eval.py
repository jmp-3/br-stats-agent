"""Scoring of the retrieval set."""

from __future__ import annotations

from br_stats_agent.evals.retrieval import (
    CaseResult,
    ModeReport,
    RetrievalCase,
    load_cases,
    markdown_table,
    unknown_keys,
)


def _result(expected: list[str], ranked: list[str]) -> CaseResult:
    return CaseResult(RetrievalCase(query="q", expected=expected), tuple(ranked))


def test_any_expected_document_counts_and_the_first_one_sets_the_rank() -> None:
    assert _result(["sidra:6579", "sidra:4709"], ["sidra:1", "sidra:4709", "sidra:6579"]).rank == 2
    assert _result(["sgs:432"], ["sgs:11"]).rank is None


def test_recall_at_5_and_top_1() -> None:
    report = ModeReport(
        "hybrid",
        (
            _result(["a:1"], ["a:1"]),
            _result(["a:2"], ["x:1", "x:2", "x:3", "x:4", "a:2"]),
            _result(["a:3"], ["x:1", "x:2", "x:3", "x:4", "x:5", "a:3"]),
            _result(["a:4"], []),
        ),
    )

    assert report.recall_at_5 == 0.5
    assert report.top_1 == 0.25
    assert len(report.misses()) == 2
    assert "| hybrid | 50.0% | 25.0% |" in markdown_table([report])


def test_an_expected_key_missing_from_the_index_is_reported() -> None:
    cases = [RetrievalCase(query="q", expected=["sidra:4709", "sidra:99999"])]

    assert unknown_keys(cases, {"sidra:4709"}) == ["sidra:99999"]


def test_the_retrieval_set_parses() -> None:
    cases = load_cases()

    assert len(cases) == 96
    assert len({case.query for case in cases}) == 96
    assert all(key.split(":")[0] in {"sidra", "sgs", "focus"} for c in cases for key in c.expected)
