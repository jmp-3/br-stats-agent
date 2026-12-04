"""Plan repairs and checks against real table shapes: IPCA, retail sales, herds, income."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

import pytest

from br_stats_agent.agent.catalog import Catalog
from br_stats_agent.agent.compute import Point, compute
from br_stats_agent.agent.graph import Deps, build_graph, memory_checkpointer
from br_stats_agent.agent.plan import QueryPlan
from br_stats_agent.agent.subjects import tables_for
from br_stats_agent.agent.validate import check
from br_stats_agent.evals.wording import Place
from br_stats_agent.ibge.agregados import TableMetadata
from br_stats_agent.scope import Scope
from br_stats_agent.search.hybrid import SearchHit
from tests.test_agent import (
    BAHIA,
    PERNAMBUCO,
    SAO_PAULO,
    THREAD,
    FakeFocus,
    FakeLlm,
    FakeSgs,
    FakeSidra,
)

RIO_GRANDE_DO_SUL = Place("n3", "43", "Rio Grande do Sul", article="o", state="RS", region="S")
BEZERROS = Place("n6", "2601706", "Bezerros", state="PE")
MONTHLY = {"frequencia": "mensal", "inicio": "199401", "fim": "202610"}
ANNUAL = {"frequencia": "anual", "inicio": "1974", "fim": "2024"}
LEVELS = {"Administrativo": ["N1", "N3", "N6"]}


def _table(id: int, name: str, variables: list[Any], periods: Any = ANNUAL, **rest: Any) -> Any:
    return TableMetadata.model_validate(
        {
            "id": id,
            "nome": name,
            "periodicidade": periods,
            "nivelTerritorial": LEVELS,
            "variaveis": [{"id": v, "nome": n, "unidade": u} for v, n, u in variables],
            **rest,
        }
    )


def _classification(id: int, name: str, *categories: tuple[int, str]) -> dict[str, Any]:
    return {
        "id": id,
        "nome": name,
        "categorias": [{"id": c, "nome": n, "nivel": 0} for c, n in categories],
    }


IPCA = _table(
    1737,
    "IPCA - Série histórica",
    [
        (2266, "IPCA - Número-índice (base: dezembro de 1993 = 100)", "Número-índice"),
        (63, "IPCA - Variação mensal", "%"),
        (69, "IPCA - Variação acumulada no ano", "%"),
    ],
    MONTHLY,
)
RETAIL = _table(
    8880,
    "Índice e variação do volume de vendas no comércio varejista",
    [
        (7169, "PMC - Número-índice (2022=100)", "Número-índice"),
        (11709, "PMC - Variação mês/mesmo mês do ano anterior (M/M-12)", "%"),
    ],
    MONTHLY,
    classificacoes=[
        _classification(
            11046,
            "Tipos de índice",
            (56733, "Índice de receita nominal de vendas no comércio varejista"),
            (56734, "Índice de volume de vendas no comércio varejista"),
        )
    ],
)
HERDS = _table(
    3939,
    "Efetivo dos rebanhos, por tipo de rebanho",
    [(105, "Efetivo dos rebanhos", "Cabeças")],
    classificacoes=[
        _classification(
            79, "Tipo de rebanho", (2670, "Bovino"), (32794, "Suíno - total"), (2672, "Equino")
        )
    ],
)
CATTLE_SLAUGHTER = _table(
    1092,
    "Quantidade dos bovinos abatidos no trimestre",
    [(284, "Animais abatidos", "Cabeças")],
    {"frequencia": "trimestral", "inicio": "199701", "fim": "202602"},
    classificacoes=[
        _classification(
            12716,
            "Referência temporal",
            (115236, "Total do trimestre"),
            (115233, "No 1º mês"),
            (115234, "No 2º mês"),
            (115235, "No 3º mês"),
        )
    ],
)
INCOME = _table(
    6475,
    "Rendimento médio mensal real das pessoas ocupadas",
    [(5935, "Rendimento médio mensal real", "Reais")],
)
CROPS = _table(
    1612, "Área plantada, área colhida e quantidade produzida", [(214, "Quantidade", "t")]
)

CATALOG = Catalog(
    tables={t.id: t for t in (IPCA, RETAIL, HERDS, CATTLE_SLAUGHTER, INCOME, CROPS)},
    states=(BAHIA, PERNAMBUCO, SAO_PAULO, RIO_GRANDE_DO_SUL),
    municipalities=(BEZERROS,),
    scope=Scope.model_validate({"ibge_tables": [], "sgs_series": [], "focus_indicators": []}),
)


def _plan(table: int, variable: int, **fields: Any) -> QueryPlan:
    return QueryPlan.model_validate(
        {"source": "sidra", "operation": "value", "table": table, "variable": variable, **fields}
    )


def _check(plan: QueryPlan, question: str) -> Any:
    return check(CATALOG, plan, date(2026, 12, 5), question)


def test_a_variable_already_accumulated_in_the_year_is_read_in_december() -> None:
    plan = _plan(1737, 69, operation="accumulate", periods=["2024"])

    result = _check(plan, "Quanto o IPCA acumulou em 2024?")

    assert result.errors == []
    assert (result.plan.operation, result.plan.periods) == ("value", ["202412"])


def test_accumulate_needs_the_number_index() -> None:
    result = _check(_plan(1737, 63, operation="accumulate", periods=["2024"]), "IPCA em 2024")

    assert result.errors == [
        "accumulate needs a number index variable; table 1737 has "
        "2266 IPCA - Número-índice (base: dezembro de 1993 = 100)."
    ]


def test_the_index_accumulates_to_the_published_rate() -> None:
    points = [
        Point(None, "202312", "dezembro de 2023", Decimal("6800.62"), "Número-índice"),
        Point(None, "202412", "dezembro de 2024", Decimal("7129.08"), "Número-índice"),
    ]
    assert compute("accumulate", points)[-1].value == Decimal("4.83")


def test_a_number_index_is_not_the_answer_to_a_question_about_a_rate() -> None:
    plan = _plan(1737, 2266, periods=["202412"])

    errors = _check(plan, "Qual foi o IPCA de dezembro de 2024?").errors

    assert errors == [
        "Variable 2266 is a number index, which the question does not ask for; use the "
        "variable of the change it asks about: 63 IPCA - Variação mensal; "
        "69 IPCA - Variação acumulada no ano."
    ]
    assert _check(plan, "Qual o número-índice do IPCA em dezembro de 2024?").errors == []


def test_a_category_given_as_the_classification_is_moved_to_the_category() -> None:
    plan = _plan(8880, 11709, classification=56734, level="n1", periods=["202409"])

    result = _check(plan, "Quanto variou o volume de vendas do varejo em setembro de 2024?")

    assert result.errors == []
    assert (result.plan.classification, result.plan.category) == (11046, 56734)


def test_a_missing_category_is_asked_for_with_the_categories_listed() -> None:
    plan = _plan(8880, 11709, level="n1", periods=["202409"])

    errors = _check(plan, "Vendas do varejo em setembro de 2024").errors

    assert errors == [
        "Table 8880 needs a category of classification 11046 Tipos de índice: "
        "56733 Índice de receita nominal de vendas no comércio varejista; "
        "56734 Índice de volume de vendas no comércio varejista."
    ]


def test_a_ranking_within_brasil_ranks_every_state() -> None:
    plan = _plan(3939, 105, operation="rank_highest", within="Brasil", category=2670)

    result = _check(plan.model_copy(update={"periods": ["2023"]}), "Os 5 maiores rebanhos de boi")

    assert result.errors == []
    assert result.plan.within is None


def test_a_ranking_lists_as_many_places_as_asked() -> None:
    points = [
        Point(place, "2022", "2022", Decimal(value), "Pessoas")
        for place, value in [(BAHIA, 14), (PERNAMBUCO, 9), (SAO_PAULO, 44), (RIO_GRANDE_DO_SUL, 10)]
    ]

    assert len(compute("rank_highest", points)) == 3
    assert [f.label for f in compute("rank_highest", points, top=4)][-1] == "Pernambuco, 2022"


@pytest.mark.parametrize(
    "question",
    [
        "producao de boi no rs variacao 2020 2024",
        "Quantos bovinos tem o Rio Grande do Sul em 2023?",
        "producao gado rs 2020",
        "Quantas cabeças de gado há na Bahia?",
        "Abate de bois no RS em 2024",
    ],
)
def test_a_question_about_cattle_gets_only_cattle_tables(question: str) -> None:
    tables = tables_for(question, CATALOG)

    assert set(tables) <= {3939, 1092}
    assert tables.get(3939, frozenset({2670})) == frozenset({2670})
    for table, variable in [(6475, 5935), (1612, 214)]:
        plan = _plan(table, variable, level="n3", places=["RS"], periods=["2023"])
        assert _check(plan, question).errors[0].startswith(f"Table {table} does not measure")


def test_another_animal_of_the_same_table_is_an_error() -> None:
    plan = _plan(3939, 105, category=32794, level="n3", places=["RS"], periods=["2023"])

    errors = _check(plan, "Quantos bois há no RS em 2023?").errors

    assert errors == [
        "Category 32794 of table 3939 is not what the question asks about; use one of 2670."
    ]
    assert (
        _check(plan.model_copy(update={"category": 2670}), "Quantos bois há no RS em 2023?").errors
        == []
    )


def test_a_place_named_after_an_animal_is_not_an_animal() -> None:
    assert tables_for("População de Bezerros (PE) em 2022", CATALOG) == {}
    assert tables_for("Rendimento médio na Bahia em 2023", CATALOG) == {}
    assert tables_for("Inflação da carne em 2024", CATALOG) == {}


class _Searcher:
    async def search(self, query: str, *, limit: int = 10, **_: object) -> list[SearchHit]:
        return [
            SearchHit("sidra", "6475", "Rendimento médio", True, False, 0.9),
            SearchHit("sidra", "1612", "Lavouras", True, False, 0.8),
        ][:limit]


async def test_the_planner_sees_only_tables_about_the_animal_and_a_wrong_one_is_refused() -> None:
    llm = FakeLlm("ibge", _plan(6475, 5935, level="n3", places=["RS"], periods=["2020", "2024"]))
    deps = Deps(llm, _Searcher(), CATALOG, FakeSidra(), FakeSgs(), FakeFocus())  # type: ignore[arg-type]
    graph: Any = build_graph(deps, memory_checkpointer())

    state = await graph.ainvoke(
        {"question": "producao de boi no rs variacao 2020 2024", "usage": []}, THREAD
    )

    candidates = llm.prompts[1].split("Question:")[0]
    assert "SIDRA table 3939" in candidates
    assert "6475" not in candidates and "1612" not in candidates
    assert state["behavior"] == "refuse"


def test_a_slaughter_table_is_a_candidate_only_for_slaughter() -> None:
    assert set(tables_for("Quantos bois há no RS?", CATALOG)) == {3939}
    assert set(tables_for("Quantos bois foram abatidos no RS?", CATALOG)) == {1092}


def test_a_quarter_is_not_answered_with_one_of_its_months() -> None:
    plan = _plan(1092, 284, classification=12716, category=115234, periods=["202502"])
    plan = plan.model_copy(update={"level": "n3", "places": ["Bahia"]})

    errors = _check(plan, "Bois abatidos na Bahia no 2º trimestre de 2025")

    assert errors.errors == [
        "Category 115234 No 2º mês is one month; the question asks for the whole period: "
        "use category 115236 Total do trimestre."
    ]
    assert _check(plan, "Bois abatidos na Bahia em maio de 2025").errors == []


def test_a_quarter_is_not_read_from_a_monthly_table() -> None:
    plan = _plan(8880, 11709, classification=11046, category=56734, level="n1")

    errors = _check(
        plan.model_copy(update={"periods": ["202504"]}), "Varejo no 4º trimestre de 2025"
    )

    assert "The question asks about a quarter, but table 8880 is mensal" in errors.errors[0]


def test_a_state_written_after_the_municipality_with_a_space_is_its_state() -> None:
    catalog = Catalog(CATALOG.tables, CATALOG.states, (BEZERROS,), CATALOG.scope)

    assert catalog.places("Bezerros PE", "n6") == [BEZERROS]
    assert catalog.places("Bezerros SP", "n6") == []


def test_brasil_is_not_the_answer_to_a_question_that_names_a_place() -> None:
    plan = _plan(1612, 214, level="n1", periods=["2023"])

    assert _check(plan, "Produção em Bezerros em 2023").errors == [
        "The question names Bezerros: give it in places, with its level."
    ]
    assert _check(plan, "Produção no Brasil em 2023").errors == []
