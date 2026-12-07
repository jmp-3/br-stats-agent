"""The pull request gate: a run of the CI set against the stored baseline."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from br_stats_agent.evals.gate import Baseline, baseline_of, check
from br_stats_agent.evals.harness import Result


def _result(number: int, expected: str, correct: bool) -> Result:
    return Result(
        run=1,
        id=f"q-{number}",
        category="single_value" if expected == "answer" else "out_of_scope",
        question="pergunta",
        expected_behavior=expected,
        behavior=expected if correct else {"answer": "refuse", "refuse": "answer"}[expected],
        text="",
        error=None,
        correct=correct,
        behavior_correct=correct,
        values_found=1,
        values_expected=1,
        place_found=None,
        latest_period_named=None,
        seconds=2.0,
        input_tokens=100,
        output_tokens=10,
        cost=Decimal("0.01"),
    )


def _run(answers_right: int, refusals_right: int) -> list[Result]:
    """Ten answer questions and ten refusals, the first ones right."""
    return [_result(n, "answer", n < answers_right) for n in range(10)] + [
        _result(10 + n, "refuse", n < refusals_right) for n in range(10)
    ]


BASELINE = Baseline(model="m", numeric_accuracy=0.8, correct_refusals=0.9)


def test_a_run_as_good_as_the_baseline_passes() -> None:
    verdict = check(_run(8, 9), BASELINE, "m")

    assert verdict.passed
    assert "| Numeric accuracy | 80.0% | 80.0% | +0.0 points |" in verdict.markdown
    assert "| Cost of this run | | $0.2000 | |" in verdict.markdown


def test_a_drop_of_more_than_two_points_fails_and_is_named() -> None:
    verdict = check(_run(7, 9), BASELINE, "m")

    assert not verdict.passed
    assert "**Failed:** numeric accuracy fell more than 2 points." in verdict.markdown


def test_a_drop_within_the_margin_passes() -> None:
    assert check(_run(8, 9), Baseline("m", 0.81, 0.91), "m").passed


def test_the_baseline_survives_a_round_trip(tmp_path: Path) -> None:
    baseline = baseline_of(_run(8, 9), "m")
    baseline.save(tmp_path / "b.json")

    loaded = Baseline.load(tmp_path / "b.json")
    assert loaded == baseline
    assert (loaded.numeric_accuracy, loaded.correct_refusals) == (0.8, 0.9)
    assert loaded.correct == sorted(f"q-{n}" for n in (*range(8), *range(10, 19)))


def test_the_questions_that_changed_are_named() -> None:
    baseline = Baseline("m", 0.8, 0.9, correct=[f"q-{n}" for n in (*range(8), *range(10, 19))])
    run = _run(8, 9)
    run[7] = run[7].model_copy(update={"correct": False, "text": "Não encontrei | nada."})

    verdict = check(run, baseline, "m")

    assert "### Questions that changed" in verdict.markdown
    assert "| q-7 pergunta | **wrong** | Não encontrei \\| nada. |" in verdict.markdown
