"""The agent graph, with a fake model, fake search and fake APIs."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from typing import TypeVar

import pytest
from pydantic import BaseModel

from br_stats_agent.agent.catalog import Catalog
from br_stats_agent.agent.compute import ComputeError, Point, compute
from br_stats_agent.agent.format import number
from br_stats_agent.agent.graph import Deps, build_graph, evidence, sidra_period
from br_stats_agent.agent.plan import QueryPlan, Route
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
SAO_PAULO = Place("n3", "35", "São Paulo", state="SP", region="SE")
CAMPINAS = Place("n6", "3509502", "Campinas", state="SP")
BOM_JESUS_PI = Place("n6", "2201903", "Bom Jesus", state="PI")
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
CATALOG = Catalog(
    tables={4709: CENSUS},
    states=(BAHIA, PERNAMBUCO, SAO_PAULO),
    municipalities=(CAMPINAS, BOM_JESUS_PI, BOM_JESUS_RS),
    scope=Scope.model_validate({"ibge_tables": [], "sgs_series": [], "focus_indicators": []}),
)
POPULATION = {"29": Decimal("14141626"), "26": Decimal("9058931"), "3509502": Decimal("1139047")}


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
    assert CATALOG.region_states("Nordeste") == [BAHIA, PERNAMBUCO]


class FakeLlm:
    def __init__(self, route: str, plan: QueryPlan | None = None) -> None:
        self.route = route
        self.plan = plan
        self.prompts: list[str] = []

    async def structured(self, schema: type[T], system: str, prompt: str) -> tuple[T, Usage]:
        self.prompts.append(prompt)
        value = Route(destination=self.route) if schema is Route else self.plan  # type: ignore[arg-type]
        return schema.model_validate(value), Usage("fake", 10, 5)

    async def text(self, system: str, prompt: str) -> tuple[str, Usage]:
        self.prompts.append(prompt)
        facts = prompt.split("Facts:\n", 1)[1]
        return f"Segundo o IBGE: {facts}", Usage("fake", 20, 10)


class FakeSearcher:
    async def search(self, query: str, **_: object) -> list[SearchHit]:
        return [SearchHit("sidra", "4709", "População residente", True, False, 1.0)]


class FakeSidra:
    def __init__(self) -> None:
        self.queries: list[SidraQuery] = []

    async def values(self, query: SidraQuery, *, use_cache: bool = True) -> list[SidraRow]:
        self.queries.append(query)
        label = {"n3": "Unidade da Federação", "n6": "Município"}[query.territorial_level]
        return [
            SidraRow(
                value=POPULATION[code],
                raw_value=str(POPULATION[code]),
                missing_reason=None,
                unit="Pessoas",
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


def _graph(llm: FakeLlm, sidra: FakeSidra | None = None):  # type: ignore[no-untyped-def]
    deps = Deps(llm, FakeSearcher(), CATALOG, sidra or FakeSidra(), FakeSgs(), FakeFocus())  # type: ignore[arg-type]
    return build_graph(deps)


def _plan(places: Sequence[str], operation: str = "value", level: str | None = None) -> QueryPlan:
    return QueryPlan.model_validate(
        {
            "source": "sidra",
            "operation": operation,
            "table": 4709,
            "variable": 93,
            "level": level,
            "places": list(places),
            "periods": ["2022"],
        }
    )


async def test_a_comparison_runs_end_to_end_with_numbers_from_code() -> None:
    llm = FakeLlm("ibge", _plan(["Bahia", "Pernambuco"], "compare"))
    sidra = FakeSidra()

    state = await _graph(llm, sidra).ainvoke(
        {"question": "Compare Bahia e Pernambuco", "usage": []}
    )

    assert state["behavior"] == "answer"
    assert sidra.queries[0].path() == "/values/t/4709/n3/29,26/v/93/p/2022"
    assert "diferença: 5.082.695 Pessoas" in state["text"]
    assert len(state["usage"]) == 3
    assert "diferença: 5082695 Pessoas" in evidence(state)


async def test_an_ambiguous_municipality_asks_which_one() -> None:
    llm = FakeLlm("ibge", _plan(["Bom Jesus"], level="n6"))

    state = await _graph(llm).ainvoke({"question": "População de Bom Jesus", "usage": []})

    assert state["behavior"] == "clarify"
    assert "Bom Jesus (PI)" in state["text"] and "Bom Jesus (RS)" in state["text"]


async def test_an_out_of_scope_question_is_refused_without_a_search() -> None:
    llm = FakeLlm("out_of_scope")

    state = await _graph(llm).ainvoke({"question": "Qual ação devo comprar?", "usage": []})

    assert state["behavior"] == "refuse"
    assert len(llm.prompts) == 1
