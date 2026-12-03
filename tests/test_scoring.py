"""Scoring replies in code: reading numbers, and what counts as a correct reply."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from br_stats_agent.evals.questions import ExpectedValue, GeneratedQuestion, PlaceRef
from br_stats_agent.evals.scoring import Reply, matches, numbers_in, parse_number, score


@pytest.mark.parametrize(
    ("raw", "value"),
    [
        ("731.713", "731713"),
        ("63.202.349", "63202349"),
        ("4,52", "4.52"),
        ("4.52", "4.52"),
        ("1.234,5", "1234.5"),
        ("1,234.5", "1234.5"),
        ("0,500", "0.5"),
        ("−0,3", "-0.3"),
    ],
)
def test_numbers_are_read_in_brazilian_and_english_style(raw: str, value: str) -> None:
    assert parse_number(raw) == Decimal(value)


def test_a_scale_word_gives_the_number_in_units_as_well() -> None:
    assert numbers_in("R$ 63,2 bilhões e 1,5 milhão de pessoas") == [
        Decimal("63.2"),
        Decimal("63200000000"),
        Decimal("1.5"),
        Decimal("1500000"),
    ]


def test_a_value_matches_within_half_a_percent_in_either_unit() -> None:
    gdp = ExpectedValue(label="PIB", value=Decimal("63202349"), unit="Mil Reais")
    assert matches(gdp, numbers_in("63.202.349 mil reais"))
    assert matches(gdp, numbers_in("R$ 63,2 bilhões"))
    assert not matches(gdp, numbers_in("R$ 62 bilhões"))


def test_the_sign_of_a_difference_is_ignored() -> None:
    change = ExpectedValue(label="variação", value=Decimal("-0.3"), unit="p.p.")
    assert matches(change, numbers_in("uma queda de 0,3 ponto percentual"))


def _question(**fields: object) -> GeneratedQuestion:
    defaults: dict[str, object] = {
        "id": "q-001",
        "category": "single_value",
        "behavior": "answer",
        "question": "?",
        "template_question": "?",
        "documents": [],
        "variable": None,
        "classification": None,
        "category_id": None,
        "level": None,
        "places": [],
        "periods": [],
        "queries": [],
        "observations": [],
        "expected": [],
        "expected_place": None,
        "retrieved_on": date(2026, 12, 2),
    }
    return GeneratedQuestion.model_validate(defaults | fields)


def test_an_answer_needs_every_expected_value() -> None:
    question = _question(
        category="comparison",
        expected=[
            ExpectedValue(label="Acre", value=Decimal("575102"), unit="Toneladas"),
            ExpectedValue(label="Bahia", value=Decimal("709131"), unit="Toneladas"),
            ExpectedValue(label="diferença", value=Decimal("134029"), unit="Toneladas"),
        ],
    )
    both = Reply(behavior="answer", text="Acre: 575.102 t; Bahia: 709.131 t.")
    full = Reply(behavior="answer", text="Acre: 575.102 t; Bahia: 709.131 t; 134.029 t a mais.")

    assert score(question, both).values_found == 2
    assert not score(question, both).correct
    assert score(question, full).correct


def test_a_ranking_must_also_name_the_place() -> None:
    question = _question(
        category="ranking",
        expected=[ExpectedValue(label="Mato Grosso", value=Decimal("15339785"), unit="t")],
        expected_place=PlaceRef(level="n3", code="51", name="Mato Grosso"),
    )
    assert score(question, Reply(behavior="answer", text="Mato Grosso, 15.339.785 t")).correct
    assert not score(question, Reply(behavior="answer", text="Goiás, 15.339.785 t")).correct


def test_a_longer_place_that_starts_with_the_name_does_not_count() -> None:
    question = _question(
        category="ranking",
        expected=[ExpectedValue(label="Mato Grosso", value=Decimal("15339785"), unit="t")],
        expected_place=PlaceRef(level="n3", code="51", name="Mato Grosso"),
    )
    other = Reply(behavior="answer", text="Mato Grosso do Sul, com 15.339.785 t.")
    both = Reply(behavior="answer", text="Mato Grosso, 15.339.785 t; depois Mato Grosso do Sul.")

    assert not score(question, other).correct
    assert score(question, both).correct


def test_a_clarification_must_name_the_candidates_states() -> None:
    question = _question(
        category="ambiguous_place",
        behavior="clarify",
        candidates=[
            PlaceRef(level="n6", code="2412906", name="São Tomé (RN)"),
            PlaceRef(level="n6", code="4126108", name="São Tomé (PR)"),
        ],
    )
    good = Reply(behavior="clarify", text="Qual São Tomé: do Rio Grande do Norte ou do PR?")
    vague = Reply(behavior="clarify", text="Qual São Tomé?")

    assert score(question, good).correct
    assert not score(question, vague).correct
    paired = _question(
        category="ambiguous_place",
        behavior="clarify",
        candidates=[
            PlaceRef(level="n6", code="5100000", name="Figueirópolis (MT)"),
            PlaceRef(level="n6", code="1700000", name="Figueirópolis (TO)"),
        ],
    )
    wrong_state = Reply(behavior="clarify", text="De Mato Grosso do Sul ou do Tocantins?")
    assert not score(paired, wrong_state).correct
    assert not score(question, Reply(behavior="answer", text="90.449 mil reais")).correct


def test_a_refusal_of_an_unpublished_period_is_checked_for_the_latest_one() -> None:
    question = _question(
        category="not_available",
        behavior="refuse",
        expected=[ExpectedValue(label="3º trimestre de 2026", value=Decimal("1.4"), unit="%")],
        latest_period="202603",
    )
    named = score(question, Reply(behavior="refuse", text="O último é o 3º trimestre de 2026."))
    unnamed = score(question, Reply(behavior="refuse", text="Ainda não foi publicado."))

    assert named.correct and named.latest_period_named
    assert unnamed.correct and not unnamed.latest_period_named
