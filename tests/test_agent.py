"""The agent graph, with a fake model, fake search and fake APIs."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from typing import TypeVar

import pytest
from langgraph.types import Command
from pydantic import BaseModel

from br_stats_agent.agent.catalog import Catalog
from br_stats_agent.agent.compute import ComputeError, Fact, Point, compute
from br_stats_agent.agent.format import number
from br_stats_agent.agent.graph import (
    NO_TABLE,
    Ablation,
    Deps,
    build_graph,
    evidence,
    memory_checkpointer,
    whole_units,
)
from br_stats_agent.agent.llm import InvalidOutput
from br_stats_agent.agent.plan import QueryPlan, Route
from br_stats_agent.agent.validate import check, sidra_period
from br_stats_agent.agent.verify import template, verify
from br_stats_agent.bcb.olinda import AnnualExpectation
from br_stats_agent.bcb.sgs import SgsObservation
from br_stats_agent.evals.harness import Usage
from br_stats_agent.evals.wording import BRAZIL, Place
from br_stats_agent.ibge.agregados import TableMetadata
from br_stats_agent.ibge.sidra import SidraDimension, SidraQuery, SidraRow
from br_stats_agent.scope import Scope
from br_stats_agent.search.hybrid import SearchHit

T = TypeVar("T", bound=BaseModel)

BAHIA = Place("n3", "29", "Bahia", article="a", state="BA", region="NE")
PERNAMBUCO = Place("n3", "26", "Pernambuco", state="PE", region="NE")
PARAIBA = Place("n3", "25", "Paraíba", article="a", state="PB", region="NE")
SAO_PAULO = Place("n3", "35", "São Paulo", state="SP", region="SE")
CAMPINAS = Place("n6", "3509502", "Campinas", state="SP")
BOM_JESUS_PI = Place("n6", "2201903", "Bom Jesus", state="PI")
PARNAIBA = Place("n6", "2207702", "Parnaíba", state="PI")
BOM_JESUS_RS = Place("n6", "4302303", "Bom Jesus", state="RS")

CENSUS = TableMetadata.model_validate(
    {
        "id": 4709,
        "nome": "População residente",
        "periodicidade": {"frequencia": "anual", "inicio": "2022", "fim": "2022"},
        "nivelTerritorial": {"Administrativo": ["N1", "N3", "N6"]},
        "variaveis": [{"id": 93, "nome": "População residente", "unidade": "Pessoas"}],
    }
)
ESTIMATES = TableMetadata.model_validate(
    {
        "id": 6579,
        "nome": "População residente estimada",
        "periodicidade": {"frequencia": "anual", "inicio": "2001", "fim": "2025"},
        "nivelTerritorial": {"Administrativo": ["N1", "N3", "N6"]},
        "variaveis": [{"id": 9324, "nome": "População residente estimada", "unidade": "Pessoas"}],
    }
)
CATALOG = Catalog(
    tables={4709: CENSUS, 6579: ESTIMATES},
    states=(BAHIA, PERNAMBUCO, SAO_PAULO, PARAIBA),
    municipalities=(CAMPINAS, BOM_JESUS_PI, BOM_JESUS_RS, PARNAIBA),
    scope=Scope.model_validate({"ibge_tables": [], "sgs_series": [], "focus_indicators": []}),
)
POPULATION = {
    "29": Decimal("14141626"),
    "26": Decimal("9058931"),
    "3509502": Decimal("1139047"),
    "4302303": Decimal("12400"),
    "2201903": Decimal("25000"),
}


def _point(place: Place, period: str, value: str, unit: str = "Pessoas") -> Point:
    return Point(place, period, period, Decimal(value), unit)


def test_a_comparison_adds_the_difference() -> None:
    facts = compute("compare", [_point(BAHIA, "2022", "100"), _point(PERNAMBUCO, "2022", "70")])
    assert [(f.label, f.value) for f in facts][-1] == ("diferença", Decimal(30))


def test_a_change_in_a_rate_is_in_points_and_has_no_percent_change() -> None:
    rates = [_point(BAHIA, "202401", "12.4", "%"), _point(BAHIA, "202501", "11.1", "%")]
    facts = compute("change", rates)
    assert [(f.label, f.value, f.unit) for f in facts[2:]] == [
        ("variação", Decimal("-1.3"), "p.p.")
    ]


def test_a_change_in_a_level_has_a_percent_change() -> None:
    levels = [_point(BAHIA, "2019", "16057"), _point(BAHIA, "2024", "14143")]
    facts = compute("change", levels)
    assert (facts[-1].label, facts[-1].value) == ("variação percentual", Decimal("-11.92"))


def test_an_index_accumulates_from_december_to_december() -> None:
    index = [_point(BRAZIL, "202312", "6773.27", ""), _point(BRAZIL, "202412", "7100.50", "")]
    assert compute("accumulate", index)[-1].value == Decimal("4.83")


def test_a_ranking_is_ordered_and_a_tie_is_refused() -> None:
    points = [
        _point(BAHIA, "2022", "5"),
        _point(PERNAMBUCO, "2022", "9"),
        _point(SAO_PAULO, "2022", "7"),
    ]
    assert compute("rank_highest", points)[0].label.startswith("Pernambuco")
    assert compute("rank_lowest", points)[0].label.startswith("Bahia")
    with pytest.raises(ComputeError):
        compute("rank_highest", [_point(BAHIA, "2022", "5"), _point(SAO_PAULO, "2022", "5")])


@pytest.mark.parametrize(
    ("value", "text"),
    [("1139047", "1.139.047"), ("4.52", "4,52"), ("-1914", "-1.914"), ("6773.2700", "6.773,27")],
)
def test_numbers_are_written_in_brazilian_style(value: str, text: str) -> None:
    assert number(Decimal(value)) == text


@pytest.mark.parametrize(
    ("raw", "frequency", "period"),
    [
        ("2025Q2", "trimestral", "202502"),
        ("2T2025", "trimestral", "202502"),
        ("202502", "trimestral", "202502"),
        ("2024-03", "mensal", "202403"),
        ("2022", "anual", "2022"),
        ("2018", "mensal", "201812"),
        ("2018", "trimestral", "201804"),
        ("202309", "trimestral", "202303"),
        ("202303", "trimestral", "202303"),
    ],
)
def test_a_period_is_rewritten_as_sidra_writes_it(raw: str, frequency: str, period: str) -> None:
    assert sidra_period(raw, frequency) == period


def test_a_place_resolves_by_name_or_with_its_state() -> None:
    assert CATALOG.places("bahia", "n3") == [BAHIA]
    assert CATALOG.places("SP", "n3") == [SAO_PAULO]
    assert CATALOG.places("Campinas (SP)", "n6") == [CAMPINAS]
    assert CATALOG.places("Bom Jesus, RS", "n6") == [BOM_JESUS_RS]
    assert len(CATALOG.places("Bom Jesus", "n6")) == 2
    assert CATALOG.region_states("Nordeste") == [BAHIA, PERNAMBUCO, PARAIBA]


def test_a_misspelled_place_resolves_to_the_closest_name() -> None:
    assert CATALOG.places("Campinass", "n6") == [CAMPINAS]
    assert CATALOG.places("Pernanbuco", "n3") == [PERNAMBUCO]
    assert len(CATALOG.places("Bon Jesus", "n6")) == 2
    assert CATALOG.places("Curitiba", "n6") == []


class FakeLlm:
    """Returns the plans in order, the last one again once they run out, and answers
    with the facts it is given unless `texts` says otherwise."""

    def __init__(self, route: str, *plans: QueryPlan | None, texts: Sequence[str] = ()) -> None:
        self.route = route
        self.plans = list(plans)
        self.texts = list(texts)
        self.prompts: list[str] = []

    async def structured(self, schema: type[T], system: str, prompt: str) -> tuple[T, Usage]:
        self.prompts.append(prompt)
        if schema is Route:
            return schema.model_validate(Route(destination=self.route)), Usage("fake", 10, 5)  # type: ignore[arg-type]
        plan = self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]
        if plan is None:
            raise InvalidOutput("the model gave no valid QueryPlan: None", Usage("fake", 10, 0))
        return schema.model_validate(plan), Usage("fake", 10, 5)

    async def text(self, system: str, prompt: str) -> tuple[str, Usage]:
        self.prompts.append(prompt)
        if self.texts:
            return self.texts.pop(0), Usage("fake", 20, 10)
        facts = prompt.split("Facts:\n", 1)[1].split("\n\n", 1)[0]
        return f"Segundo o IBGE: {facts}", Usage("fake", 20, 10)


class FakeSearcher:
    def __init__(self) -> None:
        self.limits: list[int] = []
        self.modes: list[str] = []

    async def search(
        self, query: str, *, limit: int = 10, mode: str = "hybrid", **_: object
    ) -> list[SearchHit]:
        self.limits.append(limit)
        self.modes.append(mode)
        return [SearchHit("sidra", "4709", "População residente", True, False, 1.0)]


class FakeSidra:
    def __init__(self, unit: str = "Pessoas") -> None:
        self.queries: list[SidraQuery] = []
        self.unit = unit

    async def values(self, query: SidraQuery, *, use_cache: bool = True) -> list[SidraRow]:
        self.queries.append(query)
        if query.table != "4709":
            return []  # the estimates skip census years
        label = {"n3": "Unidade da Federação", "n6": "Município"}[query.territorial_level]
        return [
            SidraRow(
                value=POPULATION[code],
                raw_value=str(POPULATION[code]),
                missing_reason=None,
                unit=self.unit,
                dimensions=(
                    SidraDimension(label, code, code),
                    SidraDimension("Ano", "2022", "2022"),
                ),
            )
            for code in query.locations.split(",")
        ]


class FakeSgs:
    async def series(
        self, code: int, start: date, end: date, *, use_cache: bool = True
    ) -> list[SgsObservation]:
        return []


class FakeFocus:
    async def annual_expectations(
        self, indicator: str, collection_date: date, *, use_cache: bool = True
    ) -> list[AnnualExpectation]:
        return []


def _graph(  # type: ignore[no-untyped-def]
    llm: FakeLlm,
    sidra: FakeSidra | None = None,
    searcher: FakeSearcher | None = None,
    without: frozenset[Ablation] = frozenset(),
):
    searcher = searcher or FakeSearcher()
    deps = Deps(llm, searcher, CATALOG, sidra or FakeSidra(), FakeSgs(), FakeFocus(), without)  # type: ignore[arg-type]
    return build_graph(deps, memory_checkpointer())


THREAD = {"configurable": {"thread_id": "test"}}


def _plan(
    places: Sequence[str],
    operation: str = "value",
    level: str | None = None,
    periods: Sequence[str] = ("2022",),
    **fields: object,
) -> QueryPlan:
    return QueryPlan.model_validate(
        {
            "source": "sidra",
            "operation": operation,
            "table": 4709,
            "variable": 93,
            "level": level,
            "places": list(places),
            "periods": list(periods),
            **fields,
        }
    )


def _check(plan: QueryPlan, question: str = ""):  # type: ignore[no-untyped-def]
    return check(CATALOG, plan, date(2026, 12, 3), question)


def test_a_valid_plan_has_no_errors() -> None:
    result = _check(_plan(["Bahia"], level="n3"))
    assert result.errors == [] and result.latest is None


@pytest.mark.parametrize(
    ("plan", "error"),
    [
        (_plan(["Bahia"], variable=94), "Variable 94 is not in table 4709"),
        (_plan(["Bahia"], table=1612), "Table 1612 is not in scope"),
        (_plan(["Paraíba"], level="n6"), "'Paraíba' is a state: use level n3"),
        (_plan(["Curitiba"], level="n6"), "'Curitiba' is not a municipality name"),
        (_plan(["Bahia"], "compare", level="n3"), "compare needs exactly two places"),
        (_plan(["Campinas"], level="n1"), "Level n1 is Brasil; give the level of Campinas"),
        (_plan(["Bahia"], level="n3", periods=["ano passado"]), "not a SIDRA period of a anual"),
        (_plan(["Bahia"], level="n3", periods=["2010"]), "starts in 2022"),
    ],
)
def test_an_invalid_plan_gets_an_error_for_the_planner(plan: QueryPlan, error: str) -> None:
    assert any(error in message for message in _check(plan).errors)


def test_a_state_name_is_not_taken_for_a_close_municipality() -> None:
    assert CATALOG.places("Paraíba", "n6") == [PARNAIBA]
    assert CATALOG.places("Paraíba", "n6", fuzzy=False) == []
    errors = _check(_plan(["Paraíba"], level="n6")).errors
    assert errors == ["'Paraíba' is a state: use level n3."]


@pytest.mark.parametrize(
    ("plan", "question", "error"),
    [
        (
            _plan(["Bahia"], level="n3", periods=["2022"]),
            "População da Bahia em 2021",
            "The periods are in 2022, but the question asks about 2021.",
        ),
        (
            _plan(["Bahia"], level="n3", periods=["2022"]),
            "População da Bahia no 2º trimestre de 2022",
            "The question asks about a quarter, but table 4709 is anual",
        ),
    ],
)
def test_the_periods_must_be_the_ones_the_question_names(
    plan: QueryPlan, question: str, error: str
) -> None:
    assert any(error in message for message in _check(plan, question).errors)


def test_a_question_with_no_year_puts_no_limit_on_the_periods() -> None:
    assert _check(_plan(["Bahia"], level="n3"), "População da Bahia no último censo").errors == []


def test_brasil_written_as_a_place_becomes_the_national_level() -> None:
    result = _check(_plan(["Brasil"], level="n3"))
    assert result.errors == []
    assert (result.plan.level, result.plan.places) == ("n1", [])


def test_a_period_after_the_last_one_published_is_not_an_error() -> None:
    result = _check(_plan(["Bahia"], level="n3", periods=["2024"]))
    assert result.errors == [] and result.latest == "2022"


def test_the_verifier_finds_invented_and_missing_numbers() -> None:
    facts = [Fact("Bahia, 2022", Decimal("14141626"), "Pessoas"), Fact("diferença", Decimal(5), "")]
    points = [_point(BAHIA, "2022", "14141626")]
    good = verify(
        "A Bahia tinha 14,14 milhões de pessoas em 2022; diferença de 5.", facts, points, ""
    )
    assert good.ok
    bad = verify("A Bahia tinha 14.141.626 pessoas, 3% do país.", facts, points, "")
    assert bad.unsupported == [Decimal(3)]
    assert [f.label for f in bad.missing] == ["diferença"]
    assert template(facts) == "Bahia, 2022: 14.141.626 Pessoas; diferença: 5."


async def test_a_comparison_runs_end_to_end_with_numbers_from_code() -> None:
    llm = FakeLlm("ibge", _plan(["Bahia", "Pernambuco"], "compare"))
    sidra = FakeSidra()

    state = await _graph(llm, sidra).ainvoke(
        {"question": "Compare Bahia e Pernambuco", "usage": []}, THREAD
    )

    assert state["behavior"] == "answer"
    assert sidra.queries[0].path() == "/values/t/4709/n3/29,26/v/93/p/2022"
    assert "diferença: 5.082.695 Pessoas" in state["text"]
    assert len(state["usage"]) == 3
    assert "diferença: 5082695 Pessoas" in evidence(state)


async def test_an_ambiguous_municipality_asks_which_one_and_goes_on_with_the_choice() -> None:
    graph = _graph(FakeLlm("ibge", _plan(["Bom Jesus"], level="n6")))

    state = await graph.ainvoke({"question": "População de Bom Jesus", "usage": []}, THREAD)

    question = state["__interrupt__"][0].value
    assert question["options"] == ["Bom Jesus (PI)", "Bom Jesus (RS)"]
    assert "Qual deles?" in question["question"]

    state = await graph.ainvoke(Command(resume="RS"), THREAD)

    assert state["behavior"] == "answer"
    assert "12.400 Pessoas" in state["text"]


async def test_a_state_the_question_does_not_name_is_dropped_and_asked() -> None:
    graph = _graph(FakeLlm("ibge", _plan(["Bom Jesus (RS)"], level="n6")))

    state = await graph.ainvoke({"question": "População de Bom Jesus", "usage": []}, THREAD)

    assert state["__interrupt__"][0].value["options"] == ["Bom Jesus (PI)", "Bom Jesus (RS)"]
    assert CATALOG.state_named_in("Bom Jesus (RS)", "Bom Jesus, no RS") == "Bom Jesus (RS)"


async def test_a_query_with_no_value_is_replanned_without_asking_the_place_again() -> None:
    estimates = _plan(["Bom Jesus"], level="n6", table=6579, variable=9324)
    llm = FakeLlm("ibge", estimates, _plan(["Bom Jesus"], level="n6"))
    graph = _graph(llm)

    await graph.ainvoke({"question": "População de Bom Jesus no Censo 2022", "usage": []}, THREAD)
    state = await graph.ainvoke(Command(resume="RS"), THREAD)

    assert "__interrupt__" not in state
    assert state["behavior"] == "answer"
    assert "12.400 Pessoas" in state["text"]
    assert "Table 6579 variable 9324 has no value for 2022 in Bom Jesus (RS)" in llm.prompts[2]


async def test_a_bad_plan_is_retried_with_its_errors() -> None:
    llm = FakeLlm("ibge", _plan(["Paraíba"], level="n6"), _plan(["Bahia"], level="n3"))

    state = await _graph(llm).ainvoke({"question": "População da Bahia", "usage": []}, THREAD)

    assert state["behavior"] == "answer"
    assert state["plan_attempts"] == 2
    assert "'Paraíba' is a state: use level n3" in llm.prompts[2]


async def test_a_retry_searches_for_more_candidates() -> None:
    llm = FakeLlm("ibge", _plan(["Paraíba"], level="n6"), _plan(["Bahia"], level="n3"))
    searcher = FakeSearcher()

    await _graph(llm, searcher=searcher).ainvoke(
        {"question": "População da Bahia", "usage": []}, THREAD
    )

    assert searcher.limits == [5, 10]


async def test_a_plan_still_invalid_after_two_retries_is_refused() -> None:
    llm = FakeLlm("ibge", _plan(["Bahia"], level="n3", variable=999))

    state = await _graph(llm).ainvoke({"question": "População da Bahia", "usage": []}, THREAD)

    assert (state["behavior"], state["reason"]) == ("refuse", "plan")
    assert state["plan_attempts"] == 3


async def test_an_unpublished_period_is_refused_with_the_latest_one_and_its_value() -> None:
    llm = FakeLlm("ibge", _plan(["Bahia"], level="n3", periods=["2024"]))
    sidra = FakeSidra()

    state = await _graph(llm, sidra).ainvoke(
        {"question": "População da Bahia em 2024", "usage": []}, THREAD
    )

    assert (state["behavior"], state["reason"]) == ("refuse", "unpublished")
    assert "O período mais recente da tabela 4709 do IBGE é 2022" in state["text"]
    assert "14.141.626 Pessoas" in state["text"]
    assert sidra.queries[0].periods == ["2022"]


async def test_an_answer_with_a_number_not_in_the_data_is_rewritten() -> None:
    llm = FakeLlm("ibge", _plan(["Bahia"], level="n3"), texts=["A Bahia tinha 15 milhões."])

    state = await _graph(llm).ainvoke({"question": "População da Bahia", "usage": []}, THREAD)

    assert state["verification"] == "model retry"
    assert "These numbers are not in the facts: 15" in llm.prompts[-1]
    assert "14.141.626" in state["text"]


async def test_an_answer_wrong_twice_is_replaced_by_the_facts() -> None:
    llm = FakeLlm("ibge", _plan(["Bahia"], level="n3"), texts=["Cerca de 15 milhões."] * 2)

    state = await _graph(llm).ainvoke({"question": "População da Bahia", "usage": []}, THREAD)

    assert state["verification"] == "template"
    assert state["text"].startswith("Bahia, 2022: 14.141.626 Pessoas.")
    assert "Fonte: IBGE, SIDRA tabela 4709" in state["text"]


async def test_an_out_of_scope_question_is_refused_without_a_search() -> None:
    llm = FakeLlm("out_of_scope")

    state = await _graph(llm).ainvoke({"question": "Qual ação devo comprar?", "usage": []}, THREAD)

    assert (state["behavior"], state["reason"]) == ("refuse", "out_of_scope")
    assert len(llm.prompts) == 1


async def test_a_plan_no_candidate_measures_is_refused_as_no_table() -> None:
    llm = FakeLlm("ibge", _plan(["Bahia"], level="n3", answerable=False))

    state = await _graph(llm).ainvoke(
        {"question": "Número de bibliotecas na Bahia", "usage": []}, THREAD
    )

    assert (state["behavior"], state["reason"]) == ("refuse", "no_table")
    assert state["text"] == NO_TABLE


async def test_a_place_that_does_not_exist_is_refused_by_name() -> None:
    llm = FakeLlm("ibge", _plan(["Xyzópolis"], level="n6"))

    state = await _graph(llm).ainvoke({"question": "População de Xyzópolis", "usage": []}, THREAD)

    assert (state["behavior"], state["reason"]) == ("refuse", "place")
    assert "Xyzópolis" in state["text"]


async def test_without_the_verifier_a_wrong_number_reaches_the_reply() -> None:
    llm = FakeLlm("ibge", _plan(["Bahia"], level="n3"), texts=["A Bahia tinha 15 milhões."])

    state = await _graph(llm, without=frozenset({"verifier"})).ainvoke(
        {"question": "População da Bahia", "usage": []}, THREAD
    )

    assert state["verification"] == "unchecked"
    assert state["text"].startswith("A Bahia tinha 15 milhões.")


async def test_without_the_place_resolver_an_ambiguous_name_takes_the_first_place() -> None:
    graph = _graph(
        FakeLlm("ibge", _plan(["Bom Jesus"], level="n6")), without=frozenset({"place-resolver"})
    )

    state = await graph.ainvoke({"question": "População de Bom Jesus", "usage": []}, THREAD)

    assert "__interrupt__" not in state
    assert state["places"] == CATALOG.places("Bom Jesus", "n6")[:1]


async def test_without_the_place_resolver_a_misspelled_place_is_not_found() -> None:
    graph = _graph(
        FakeLlm("ibge", _plan(["Campinass"], level="n6")), without=frozenset({"place-resolver"})
    )

    state = await graph.ainvoke({"question": "População de Campinass", "usage": []}, THREAD)

    assert (state["behavior"], state["reason"]) == ("refuse", "place")
    assert "Campinass" in state["text"]


async def test_without_hybrid_search_the_search_uses_vectors_only() -> None:
    searcher = FakeSearcher()
    llm = FakeLlm("ibge", _plan(["Bahia"], level="n3"))

    await _graph(llm, searcher=searcher, without=frozenset({"hybrid-search"})).ainvoke(
        {"question": "População da Bahia", "usage": []}, THREAD
    )

    assert searcher.modes == ["vector"]


async def test_a_reply_that_is_not_a_plan_is_asked_again() -> None:
    llm = FakeLlm("ibge", None, _plan(["Bahia"], level="n3"))

    state = await _graph(llm).ainvoke({"question": "População da Bahia", "usage": []}, THREAD)

    assert state["behavior"] == "answer"
    assert state["plan_attempts"] == 2
    assert "Your previous reply was not a valid plan" in llm.prompts[2]
    assert Usage("fake", 10, 0) in state["usage"]


async def test_no_plan_after_every_attempt_is_refused() -> None:
    llm = FakeLlm("ibge", None)

    state = await _graph(llm).ainvoke({"question": "População da Bahia", "usage": []}, THREAD)

    assert state["behavior"] == "refuse"
    assert state["plan_attempts"] == 3


@pytest.mark.parametrize(
    ("unit", "value", "expected"),
    [
        ("Mil Reais", "72946910", ("72946910000", "reais")),
        ("Mil pessoas", "8123", ("8123000", "pessoas")),
        ("Mil litros", "2,5", ("2500", "litros")),
        ("Milhões de Reais", "2900", ("2900", "Milhões de Reais")),
        ("Pessoas", "12400", ("12400", "Pessoas")),
    ],
)
def test_values_in_thousands_are_given_whole(
    unit: str, value: str, expected: tuple[str, str]
) -> None:
    result = whole_units(Decimal(value.replace(",", ".")), unit)
    assert result == (Decimal(expected[0]), expected[1])


async def test_an_answer_in_thousands_of_reais_is_written_and_verified_in_reais() -> None:
    llm = FakeLlm("ibge", _plan(["Bahia"], level="n3"))

    state = await _graph(llm, FakeSidra("Mil Reais")).ainvoke(
        {"question": "Valor da produção na Bahia", "usage": []}, THREAD
    )

    assert state["verification"] == "model"
    assert "14.141.626.000 reais" in state["text"]
