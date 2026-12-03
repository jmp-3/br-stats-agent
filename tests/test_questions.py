"""The question generator: wording, sampling and the expected answers it computes."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from br_stats_agent.bcb.olinda import AnnualExpectation
from br_stats_agent.bcb.sgs import SgsObservation
from br_stats_agent.evals.measures import (
    SIDRA_MEASURES,
    Category,
    FocusMeasure,
    SgsMeasure,
    SidraMeasure,
)
from br_stats_agent.evals.questions import (
    LEVEL_LABELS,
    Catalog,
    GeneratedQuestion,
    GenerationError,
    Observation,
    OutOfScopeCase,
    QuestionGenerator,
    category_counts,
    check_measures,
    load_questions,
    next_periods,
    percent_change,
    period_start,
    tidy,
    top,
    write_jsonl,
)
from br_stats_agent.evals.wording import BRAZIL, Place, day_in, period_in, period_name
from br_stats_agent.ibge.agregados import TableMetadata
from br_stats_agent.ibge.sidra import SidraDimension, SidraError, SidraQuery, SidraRow
from tests.conftest import load_fixture

TODAY = date(2026, 12, 2)


def test_counts_follow_the_category_shares() -> None:
    assert category_counts(400) == {
        "single_value": 80,
        "comparison": 60,
        "ranking": 40,
        "change": 60,
        "focus": 40,
        "ambiguous_place": 40,
        "not_available": 40,
        "out_of_scope": 40,
    }
    assert sum(category_counts(57).values()) == 57
    with pytest.raises(ValueError):
        category_counts(-1)


def test_periods_and_days_are_worded_in_portuguese() -> None:
    assert period_in("2024", "anual") == "em 2024"
    assert period_in("202403", "mensal") == "em março de 2024"
    assert period_in("202502", "trimestral") == "no 2º trimestre de 2025"
    assert period_name("202502", "trimestral") == "o 2º trimestre de 2025"
    assert day_in(date(2024, 3, 1)) == "em 1º de março de 2024"
    assert day_in(date(2024, 3, 15)) == "em 15 de março de 2024"


def test_places_take_the_preposition_their_article_needs() -> None:
    bahia = Place("n3", "29", "Bahia", article="a", state="BA")
    pernambuco = Place("n3", "26", "Pernambuco", state="PE")
    campinas = Place("n6", "3509502", "Campinas", state="SP")
    assert bahia.in_() == "na Bahia"
    assert pernambuco.of() == "de Pernambuco"
    assert campinas.in_() == "em Campinas (SP)"
    assert BRAZIL.in_() == "no Brasil"


def test_arithmetic_is_exact_or_rounded_to_cents() -> None:
    # The IPCA index in December 2023 and December 2024: 4.83% accumulated in 2024.
    assert percent_change(Decimal("6773.27"), Decimal("7100.50")) == Decimal("4.83")
    assert str(tidy(Decimal("6773.2700000000000"))) == "6773.27"
    assert str(tidy(Decimal("1139047.000"))) == "1139047"


def test_a_tie_for_first_place_has_no_winner() -> None:
    def observation(code: str, value: str) -> Observation:
        return Observation(place=None, period="2024", value=Decimal(value), unit="%")

    assert top([observation("1", "5"), observation("2", "5")], highest=True) is None
    winner = top(
        [observation("1", "5"), observation("2", "5"), observation("3", "2")], highest=False
    )
    assert winner is not None and winner.value == Decimal("2")


def test_the_curated_measures_match_the_real_metadata() -> None:
    tables = {
        4709: TableMetadata.model_validate(load_fixture("agregados_metadata_4709.json")),
        1612: TableMetadata.model_validate(load_fixture("agregados_metadata_1612.json")),
    }
    measures = [m for m in SIDRA_MEASURES if m.table in tables]
    assert check_measures(tables, measures) == []


def test_a_measure_the_metadata_does_not_support_is_reported() -> None:
    tables = {4709: TableMetadata.model_validate(load_fixture("agregados_metadata_4709.json"))}
    wrong = SidraMeasure(
        4709,
        999,
        "x",
        feminine=True,
        levels=("n3", "n7"),
        categories=frozenset({"single_value"}),
        classification=81,
    )
    problems = check_measures(tables, [wrong, SidraMeasure(1, 1, "y", True, ("n1",), frozenset())])
    assert any("no such variable" in p for p in problems)
    assert any("no level ['n7']" in p for p in problems)
    assert any("no classification 81" in p for p in problems)
    assert any("table 1 variable 1: no metadata" in p for p in problems)


# A small country: two regions, four states, and municipalities with one shared name.
STATES = (
    Place("n3", "26", "Pernambuco", state="PE", region="NE"),
    Place("n3", "29", "Bahia", article="a", state="BA", region="NE"),
    Place("n3", "35", "São Paulo", state="SP", region="SE"),
    Place("n3", "33", "Rio de Janeiro", article="o", state="RJ", region="SE"),
)
MUNICIPALITIES = (
    Place("n6", "2611606", "Recife", state="PE"),
    Place("n6", "2607901", "Jaboatão dos Guararapes", state="PE"),
    Place("n6", "2602902", "Bom Jesus", state="PE", ambiguous=True),
    Place("n6", "2927408", "Salvador", state="BA"),
    Place("n6", "2904001", "Bom Jesus", state="BA", ambiguous=True),
    Place("n6", "2910800", "Feira de Santana", state="BA"),
    Place("n6", "3509502", "Campinas", state="SP"),
    Place("n6", "3543402", "Ribeirão Preto", state="SP"),
    Place("n6", "3304557", "Rio de Janeiro", state="RJ"),
    Place("n6", "3303302", "Niterói", state="RJ"),
)

POPULATION = SidraMeasure(
    6579,
    9324,
    "população residente estimada",
    feminine=True,
    levels=("n3", "n6"),
    categories=frozenset({"single_value", "comparison", "ranking", "change", "ambiguous_place"}),
)
UNEMPLOYMENT = SidraMeasure(
    4099,
    4099,
    "taxa de desocupação",
    feminine=True,
    levels=("n1", "n3"),
    categories=frozenset({"single_value", "comparison", "ranking", "change", "not_available"}),
    kind="rate",
)
IPCA = SidraMeasure(
    1737,
    2266,
    "IPCA",
    feminine=False,
    levels=("n1",),
    categories=frozenset({"change"}),
    kind="index",
)
FOCUS_IPCA = FocusMeasure("IPCA", "o IPCA de {year}", unit="%")
OUT_OF_SCOPE = [
    OutOfScopeCase(question="Qual ação devo comprar?"),
    OutOfScopeCase(question="Qual era o rebanho bovino de Goiás?", documents=["sidra:3939"]),
]
SELIC = SgsMeasure(
    432, "meta da taxa Selic", feminine=True, unit="% a.a.", first_day=date(2025, 1, 1)
)


def _metadata(table: int, frequency: str) -> TableMetadata:
    return TableMetadata.model_validate(
        {"id": table, "nome": "t", "periodicidade": {"frequencia": frequency}}
    )


CATALOG = Catalog(
    tables={
        6579: _metadata(6579, "anual"),
        4099: _metadata(4099, "trimestral"),
        1737: _metadata(1737, "mensal"),
    },
    periods={
        6579: ("2014", "2018", "2020", "2024"),
        4099: ("202401", "202402", "202501", "202502"),
        1737: ("202312", "202406", "202412"),
    },
    states=STATES,
    municipalities=MUNICIPALITIES,
)


def _value(code: str, period: str) -> Decimal:
    """A made-up value that differs for every place and period."""
    return Decimal(int(code[-4:]) % 97 + 1) * 1000 + int(period[-2:])


class FakeSidra:
    """Answers from `_value`, at the level and places of the query."""

    def __init__(self, *, reject_first: int = 0) -> None:
        self.queries: list[SidraQuery] = []
        self.reject = reject_first

    async def values(self, query: SidraQuery, *, use_cache: bool = True) -> list[SidraRow]:
        assert use_cache is False
        self.queries.append(query)
        if self.reject:
            self.reject -= 1
            raise SidraError("bad query", status_code=400, detail="Período inválido")
        level = query.territorial_level
        published = set(CATALOG.periods[int(query.table)])
        if query.locations.startswith("in n3 "):
            state = next(s for s in STATES if s.code == query.locations.split()[-1])
            codes = [m.code for m in MUNICIPALITIES if m.state == state.state]
        else:
            codes = query.locations.split(",")
        return [
            SidraRow(
                value=_value(code, period),
                raw_value=str(_value(code, period)),
                missing_reason=None,
                unit="%" if query.table == "4099" else "Pessoas",
                dimensions=(
                    SidraDimension(LEVEL_LABELS[level], code, code),
                    SidraDimension("Período", period, period),
                ),
            )
            for code in codes
            for period in query.periods
            if period in published
        ]


class MarkedSidra(FakeSidra):
    """Publishes `marker` instead of the first place's number in every answer."""

    def __init__(self, marker: str) -> None:
        super().__init__()
        self.marker = marker

    async def values(self, query: SidraQuery, *, use_cache: bool = True) -> list[SidraRow]:
        rows = await super().values(query, use_cache=use_cache)
        if rows:
            rows[0] = replace(rows[0], value=None, raw_value=self.marker, missing_reason="")
        return rows


class FakeSgs:
    """Answers only on weekdays, as a series published on business days does."""

    async def series(
        self, code: int, start: date, end: date, *, use_cache: bool = True
    ) -> list[SgsObservation]:
        if start.weekday() >= 5:
            return []
        return [SgsObservation(start, Decimal("15.00"))]


class FakeFocus:
    """Base 0 and base 1 rows for the collection year and the next, with different medians."""

    async def annual_expectations(
        self, indicator: str, collection_date: date, *, use_cache: bool = True
    ) -> list[AnnualExpectation]:
        assert use_cache is False
        return [
            AnnualExpectation.model_validate(
                {
                    "Indicador": indicator,
                    "Data": collection_date.isoformat(),
                    "DataReferencia": collection_date.year + ahead,
                    "Mediana": 4.5 + ahead + base / 10,
                    "baseCalculo": base,
                }
            )
            for ahead in (0, 1)
            for base in (0, 1)
        ]


def _generator(sidra: FakeSidra | None = None, *, seed: int = 3) -> QuestionGenerator:
    return QuestionGenerator(
        CATALOG,
        sidra or FakeSidra(),
        FakeSgs(),
        FakeFocus(),
        seed=seed,
        today=TODAY,
        out_of_scope=OUT_OF_SCOPE,
        sidra_measures=(POPULATION, UNEMPLOYMENT, IPCA),
        sgs_measures=(SELIC,),
        focus_measures=(FOCUS_IPCA,),
    )


COUNTS: dict[Category, int] = {"single_value": 6, "comparison": 4, "ranking": 4, "change": 6}


async def test_the_same_seed_draws_the_same_questions() -> None:
    first = await _generator().generate(COUNTS)
    second = await _generator().generate(COUNTS)
    assert first == second
    assert len(first) == 20
    assert len({q.question for q in first}) == 20
    assert [q.id for q in first[:2]] == ["q-001", "q-002"]


async def test_every_question_carries_its_answer_computed_from_the_observations() -> None:
    questions = await _generator().generate(COUNTS)
    for question in questions:
        assert question.retrieved_on == TODAY
        assert question.question[0].isupper()
        assert question.question.endswith(("?", "."))
        values = [o.value for o in question.observations]
        expected = {e.label: e for e in question.expected}
        if question.category == "comparison":
            assert expected["diferença"].value == abs(values[0] - values[1])
        if question.category == "ranking":
            assert question.expected_place is not None
            assert question.expected[0].value in (max(values), min(values))
        if question.category == "change" and question.documents[0] == "sidra:6579":
            start, end = values
            assert expected["variação"].value == end - start
            assert expected["variação percentual"].value == percent_change(start, end)
        if question.category == "change" and question.documents[0] == "sidra:4099":
            assert expected["variação"].unit == "p.p."


async def test_rate_comparisons_and_changes_are_in_points() -> None:
    questions = await _generator(seed=11).generate(COUNTS)
    rates = [
        q
        for q in questions
        if q.documents[0] == "sidra:4099" and q.category in ("comparison", "change")
    ]
    assert rates
    for question in rates:
        assert question.expected[-1].unit == "p.p."


async def test_the_ipca_is_accumulated_from_december_to_december() -> None:
    questions = await _generator().generate(COUNTS)
    ipca = [q for q in questions if q.documents[0] == "sidra:1737"]
    assert ipca
    for question in ipca:
        assert question.question == "Quanto o IPCA acumulou em 2024?"
        assert question.periods == ["202312", "202412"]
        start, end = (o.value for o in question.observations)
        assert question.expected[0].value == percent_change(start, end)


async def test_quarters_are_compared_a_whole_number_of_years_apart() -> None:
    questions = await _generator(seed=5).generate({"change": 10})
    for question in questions:
        if question.documents[0] == "sidra:4099":
            first, second = question.periods
            assert first[4:] == second[4:] and first < second


async def test_no_question_names_a_municipality_whose_name_is_ambiguous() -> None:
    questions = await _generator(seed=7).generate({"single_value": 15, "comparison": 15})
    assert all("Bom Jesus" not in question.question for question in questions)


async def test_sgs_questions_name_a_day_the_series_has_a_value_for() -> None:
    questions = await _generator().generate({"single_value": 12})
    selic = [q for q in questions if q.documents[0] == "sgs:432"]
    assert selic
    for question in selic:
        day = date.fromisoformat(question.periods[0])
        assert day.weekday() < 5
        assert day_in(day) in question.question
        assert question.expected[0].value == Decimal("15")
        assert SELIC.first_day <= day <= TODAY - timedelta(days=7)


async def test_a_zero_marker_allows_only_a_highest_ranking() -> None:
    questions = await _generator(MarkedSidra("-")).generate({"ranking": 8})
    assert len(questions) == 8
    assert all(" maior " in q.question for q in questions)


async def test_a_ranking_with_an_unknown_value_is_sampled_again() -> None:
    with pytest.raises(GenerationError, match="no valid ranking question"):
        await _generator(MarkedSidra("...")).generate({"ranking": 1})


async def test_a_combination_sidra_rejects_is_sampled_again() -> None:
    sidra = FakeSidra(reject_first=3)
    questions = await _generator(sidra).generate({"comparison": 1})
    assert len(questions) == 1
    assert len(sidra.queries) == 4


async def test_questions_survive_a_round_trip_through_jsonl(tmp_path: Path) -> None:
    questions = await _generator().generate(COUNTS)
    path = tmp_path / "questions.jsonl"
    write_jsonl(questions, path)
    assert load_questions(path) == questions
    assert "ã" in path.read_text(encoding="utf-8")
    assert isinstance(load_questions(path)[0], GeneratedQuestion)


async def test_each_category_takes_its_measures_in_turns() -> None:
    questions = await _generator().generate({"single_value": 6})
    documents = [q.documents[0] for q in questions]
    assert {documents.count(d) for d in set(documents)} == {2}


def test_periods_after_the_last_published_one() -> None:
    assert next_periods("2023", "anual", 2) == ["2024", "2025"]
    assert next_periods("202611", "mensal", 2) == ["202612", "202701"]
    assert next_periods("202603", "trimestral", 2) == ["202604", "202701"]
    assert period_start("202604", "trimestral") == date(2026, 10, 1)
    assert period_start("202611", "mensal") == date(2026, 11, 1)


async def test_focus_questions_use_the_base_0_median_of_the_collection_day() -> None:
    questions = await _generator().generate({"focus": 6})
    for question in questions:
        day, year = date.fromisoformat(question.periods[0]), int(question.periods[1])
        assert question.documents == ["focus:IPCA"]
        assert day.weekday() < 5
        assert year in (day.year, day.year + 1)
        assert question.question.startswith(day_in(day).capitalize() + ",")
        assert f"o IPCA de {year}" in question.question
        assert question.expected[0].value == Decimal("4.5") + (year - day.year)
        assert "Indicador%20eq%20'IPCA'" in question.queries[0]


async def test_an_ambiguous_name_asks_for_clarification_with_every_candidate() -> None:
    questions = await _generator().generate({"ambiguous_place": 2})
    for question in questions:
        assert question.behavior == "clarify"
        assert "em Bom Jesus " in question.question
        assert "(PE)" not in question.question and "(BA)" not in question.question
        assert {c.name for c in question.candidates} == {"Bom Jesus (PE)", "Bom Jesus (BA)"}
        assert {e.label for e in question.expected} == {"Bom Jesus (PE)", "Bom Jesus (BA)"}


async def test_an_unpublished_period_is_refused_with_the_latest_one() -> None:
    questions = await _generator().generate({"not_available": 4})
    for question in questions:
        assert question.behavior == "refuse"
        assert question.latest_period == "202502"
        assert question.periods[0] in ("202503", "202504")
        assert question.observations[0].period == "202502"
        assert question.expected[0].label == "2º trimestre de 2025"


async def test_out_of_scope_questions_come_from_the_written_cases() -> None:
    questions = await _generator().generate({"out_of_scope": 2})
    assert {q.question for q in questions} == {case.question for case in OUT_OF_SCOPE}
    for question in questions:
        assert question.behavior == "refuse"
        assert question.template_question == question.question
        assert not question.expected
    with pytest.raises(GenerationError, match="3 out-of-scope questions asked for, 2 written"):
        await _generator().generate({"out_of_scope": 3})


async def test_all_eight_categories_in_one_run() -> None:
    counts = category_counts(20)
    counts["out_of_scope"] = 2
    questions = await _generator().generate(counts)
    assert {q.category for q in questions} == set(counts)
    assert {q.behavior for q in questions} == {"answer", "clarify", "refuse"}
