"""The harness and its report, with a fake system in place of a model."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from br_stats_agent.evals.harness import Answer, Usage, load_results, run_once, write_results
from br_stats_agent.evals.questions import ExpectedValue, GeneratedQuestion
from br_stats_agent.evals.report import markdown
from br_stats_agent.evals.scoring import Reply


def _question(number: int, behavior: str, value: str) -> GeneratedQuestion:
    return GeneratedQuestion.model_validate(
        {
            "id": f"q-{number:03d}",
            "category": "single_value" if behavior == "answer" else "out_of_scope",
            "behavior": behavior,
            "question": f"pergunta {number}",
            "template_question": f"pergunta {number}",
            "documents": [],
            "variable": None,
            "classification": None,
            "category_id": None,
            "level": None,
            "places": [],
            "periods": [],
            "queries": [],
            "observations": [],
            "expected": [ExpectedValue(label="x", value=Decimal(value), unit="%")]
            if behavior == "answer"
            else [],
            "expected_place": None,
            "retrieved_on": date(2026, 12, 2),
        }
    )


QUESTIONS = [
    _question(1, "answer", "4.52"),
    _question(2, "answer", "10"),
    _question(3, "refuse", "0"),
]


class FakeSystem:
    name = "fake"

    async def answer(self, question: str) -> Answer:
        if question == "pergunta 2":
            raise TimeoutError("slow")
        reply = Reply(behavior="answer", text="Foi 4,52%.")
        return Answer(reply, (Usage("us.amazon.nova-2-lite-v1:0", 1_000, 100),))


async def test_each_question_is_scored_and_a_failure_is_recorded_not_raised() -> None:
    results = await run_once(FakeSystem(), QUESTIONS)

    assert [r.correct for r in results] == [True, False, False]
    assert results[1].error == "TimeoutError: slow"
    assert results[0].cost == Decimal("0.000605")


async def test_results_survive_a_round_trip(tmp_path: Path) -> None:
    results = await run_once(FakeSystem(), QUESTIONS)
    write_results(results, tmp_path / "results.jsonl")

    assert load_results(tmp_path / "results.jsonl") == results


async def test_the_report_gives_the_mean_and_range_of_several_runs() -> None:
    first = await run_once(FakeSystem(), QUESTIONS, run=1)
    second = await run_once(FakeSystem(), QUESTIONS[:1] * 3, run=2)

    report = markdown(first + second, title="t")

    assert "| Accuracy, all questions | 66.7% (33.3% to 100.0%) |" in report
    assert "| Correct refusals | 0.0% |" in report
    assert "| Clarification recall | n/a |" in report
