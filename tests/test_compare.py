"""The model comparison and the rule that chooses the production model."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from br_stats_agent.evals.compare import Entry, RunInfo, choose, load_entry, markdown, write_info
from br_stats_agent.evals.harness import Result, write_results


def _result(run: int, correct: bool, cost: str | None) -> Result:
    return Result(
        run=run,
        id=f"q-{run}",
        category="single_value",
        question="pergunta",
        expected_behavior="answer",
        behavior="answer",
        text="",
        error=None,
        correct=correct,
        behavior_correct=True,
        values_found=1,
        values_expected=1,
        place_found=None,
        latest_period_named=None,
        seconds=1.0,
        input_tokens=100,
        output_tokens=10,
        cost=None if cost is None else Decimal(cost),
    )


def _entry(model: str, hits: int, cost: str | None, *, without: list[str] | None = None) -> Entry:
    """Ten answer questions, `hits` of them right, each at `cost`."""
    info = RunInfo("agent", model, "test", without or [])
    results = [_result(1, number < hits, cost) for number in range(10)]
    return Entry(model, info, results)


def test_the_cheapest_model_within_two_points_of_the_best_is_chosen() -> None:
    best = _entry("large", 10, "0.010")
    close = _entry("small", 9, "0.001")
    cheap = _entry("tiny", 7, "0.0001")

    assert choose([best, close, cheap], margin=0.10) is close
    assert choose([best, close, cheap], margin=0.02) is best


def test_a_run_with_part_of_the_agent_off_is_never_chosen() -> None:
    whole = _entry("small", 9, "0.001")
    ablated = _entry("small", 10, "0.0001", without=["verifier"])

    assert choose([whole, ablated]) is whole


def test_no_model_is_chosen_when_a_close_one_has_no_known_cost() -> None:
    assert choose([_entry("known", 9, "0.001"), _entry("unknown", 9, None)]) is None


def test_the_table_has_a_row_per_run_folder_and_names_the_choice(tmp_path: Path) -> None:
    for model, cost in (("nova", "0.001"), ("sonnet", "0.010")):
        folder = tmp_path / model
        folder.mkdir()
        entry = _entry(model, 10, cost)
        write_results(entry.results, folder / "results.jsonl")
        assert entry.info is not None
        write_info(replace(entry.info, model=f"us.{model}"), folder)

    report = markdown([load_entry(tmp_path / "nova"), load_entry(tmp_path / "sonnet")])

    assert "| `us.nova` | 1 | 100.0% |" in report
    assert "| `us.sonnet` | 1 | 100.0% |" in report
    assert "Chosen: `us.nova`." in report


def test_the_cost_is_recomputed_from_the_tokens_at_todays_prices(tmp_path: Path) -> None:
    entry = _entry("us.amazon.nova-2-lite-v1:0", 10, "99")
    write_results(entry.results, tmp_path / "results.jsonl")
    assert entry.info is not None
    write_info(entry.info, tmp_path)

    [result, *_] = load_entry(tmp_path).results

    assert result.cost == Decimal("0.0000605")
