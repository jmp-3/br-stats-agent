"""The faithfulness judge, with a fake model, and the agreement with human labels."""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from decimal import Decimal

import pytest

from br_stats_agent.evals.harness import Result, Usage
from br_stats_agent.evals.judge import (
    Claim,
    Judgment,
    agreement,
    evidence_for,
    faithfulness,
    judge_results,
    label_sheet,
    with_section,
)
from br_stats_agent.evals.questions import (
    ExpectedValue,
    GeneratedQuestion,
    Observation,
    PlaceRef,
)

ALAGOAS = PlaceRef(level="n3", code="27", name="Alagoas")
QUESTION = GeneratedQuestion(
    id="q-006",
    category="single_value",
    behavior="answer",
    question="Qual era o PIB de Alagoas em 2020?",
    template_question="Qual era o PIB de Alagoas em 2020?",
    documents=["sidra:5938"],
    variable=37,
    classification=None,
    category_id=None,
    level="n3",
    places=[ALAGOAS],
    periods=["2020"],
    queries=[],
    observations=[
        Observation(place=ALAGOAS, period="2020", value=Decimal("63202349"), unit="Mil Reais")
    ],
    expected=[ExpectedValue(label="Alagoas", value=Decimal("63202349"), unit="Mil Reais")],
    expected_place=None,
    retrieved_on=date(2026, 12, 2),
)


def _result(run: int, text: str | None, evidence: list[str] | None = None) -> Result:
    return Result(
        run=run,
        id="q-006",
        category="single_value",
        question=QUESTION.question,
        expected_behavior="answer",
        behavior="answer" if text else None,
        text=text,
        error=None if text else "TimeoutError",
        correct=False,
        behavior_correct=bool(text),
        values_found=0,
        values_expected=1,
        place_found=None,
        latest_period_named=None,
        seconds=1.0,
        input_tokens=0,
        output_tokens=0,
        cost=None,
        evidence=evidence,
    )


class FakeVerdict:
    """Marks a claim supported when its number is in the prompt's data."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def verdict(self, system: str, prompt: str) -> tuple[list[Claim], Usage]:
        self.prompts.append(prompt)
        data, reply = prompt.split("Reply:\n", 1)
        numbers = set(re.findall(r"\d+", data))
        claims = [
            Claim(claim=part, supported=part.split()[-1] in numbers, reason="")
            for part in reply.split(";")
        ]
        return claims, Usage("us.anthropic.claude-haiku-4-5-20251001-v1:0", 1_000, 200)


def test_the_score_is_the_share_of_supported_claims() -> None:
    claims = [
        Claim(claim="a", supported=True, reason=""),
        Claim(claim="b", supported=False, reason=""),
    ]
    assert faithfulness(claims) == 0.5
    assert faithfulness([]) is None


def test_the_true_data_names_the_source_and_every_value() -> None:
    assert evidence_for(QUESTION) == [
        "Source: IBGE, SIDRA table 5938",
        "Alagoas, 2020: 63202349 Mil Reais",
        "Alagoas: 63202349 Mil Reais",
    ]


async def test_a_reply_is_judged_against_its_own_evidence_when_it_has_some() -> None:
    model = FakeVerdict()
    results = [
        _result(1, "PIB 63202349; cresceu 5"),
        _result(2, "PIB 99", evidence=["Alagoas: 99 Mil Reais"]),
        _result(3, None),
    ]

    judgments = await judge_results(model, results, [QUESTION])

    assert [j.run for j in judgments] == [1, 2]
    assert judgments[0].faithfulness == 0.5
    assert judgments[1].faithfulness == 1.0
    assert "Source: IBGE, SIDRA table 5938" in model.prompts[0]
    assert judgments[0].cost == Decimal("0.0022")


def test_the_faithfulness_section_replaces_the_old_one_before_the_wrong_answers() -> None:
    report = "# Run\n\n| a | b |\n\n## Wrong answers, first run\n\n| x |\n"
    once = with_section(report, "## Faithfulness\n\nold\n")
    twice = with_section(once, "## Faithfulness\n\nnew\n")

    assert twice.count("## Faithfulness") == 1
    assert "new" in twice and "old" not in twice
    assert twice.index("## Faithfulness") < twice.index("## Wrong answers")


def test_the_label_sheet_has_one_row_per_claim_and_an_empty_human_column() -> None:
    judgments = [
        Judgment(
            run=1,
            id="q-006",
            claims=[
                Claim(claim="PIB 63,2 bi", supported=True, reason="in the data"),
                Claim(claim="cresceu 5%", supported=False, reason="not in the data"),
            ],
            faithfulness=0.5,
            cost=None,
        )
    ]
    sheet = label_sheet(judgments, [_result(1, "PIB 63,2 bi; cresceu 5%")], count=30, seed=0)
    rows = list(csv.DictReader(io.StringIO(sheet)))

    assert [(r["claim"], r["judge"], r["human"]) for r in rows] == [
        ("PIB 63,2 bi", "yes", ""),
        ("cresceu 5%", "no", ""),
    ]


def test_agreement_and_kappa_count_only_labelled_claims() -> None:
    rows = [("yes", "yes"), ("yes", "yes"), ("no", "no"), ("no", "sim"), ("yes", "")]
    sheet = "judge,human\n" + "\n".join(f"{j},{h}" for j, h in rows) + "\n"

    result = agreement(sheet)

    assert result.labels == 4
    assert result.agreement == 0.75
    assert result.kappa == pytest.approx(0.5)
