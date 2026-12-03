"""The agent as an explicit LangGraph graph: route, search, plan, fetch, compute, answer.

The LLM routes, plans and words the answer. Code resolves places, queries the APIs and
computes every number, so the answer can only state values that came from the data.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from br_stats_agent.agent.catalog import Catalog
from br_stats_agent.agent.compute import ComputeError, Fact, Point, compute
from br_stats_agent.agent.format import number
from br_stats_agent.agent.llm import Llm
from br_stats_agent.agent.plan import QueryPlan, Route
from br_stats_agent.evals.harness import Usage
from br_stats_agent.evals.questions import LEVEL_LABELS, FocusSource, SgsSource, SidraSource
from br_stats_agent.evals.wording import BRAZIL, Place, period_name
from br_stats_agent.http import ApiError
from br_stats_agent.ibge.agregados import TableMetadata
from br_stats_agent.ibge.sidra import SidraQuery
from br_stats_agent.search.hybrid import Searcher, SearchHit
from br_stats_agent.text import normalize

Behavior = Literal["answer", "clarify", "refuse"]

SEARCH_LIMIT = 5

ROUTER_PROMPT = """You route questions, written in Portuguese, for an assistant that \
answers with Brazilian official statistics. IBGE covers population, the census, \
inflation (IPCA), GDP, unemployment and agriculture. Banco Central covers the Selic, \
the dollar exchange rate and the Focus market expectations. Anything else is out of \
scope: advice, forecasts, opinions, or data from other institutions."""

PLANNER_PROMPT = """You turn a question, written in Portuguese, into one data request. \
Choose one of the candidate tables, series or indicators listed, and only ids that it \
lists. Do not compute anything: code fetches the values and does the arithmetic.

- A municipality is level n6, a state n3, Brasil n1.
- When the table has a classification, set it and one of its categories: the product, \
sector or other breakdown the question asks about, or the total when it names none.
- Write places as the question names them. Keep a municipality's state if given.
- compare: the same period in two places. change: one place in two periods.
- rank_highest or rank_lowest: leave places empty and set `within` to the region whose \
states are ranked, or to the state whose municipalities are ranked.
- accumulate: the change of a number index over one calendar year, as "IPCA acumulado \
em 2024". Use the index variable and give only the year.
- SGS: the series code and the day. Focus: the indicator as listed, the collection date \
and the target year."""

ANSWER_PROMPT = """You answer a question about Brazilian official statistics in \
Brazilian Portuguese, in one to three sentences, using only the facts given. State \
every fact, differences and changes included, and copy each number exactly as written, \
with its unit. Name the source. Add no other number, comparison or explanation."""

_FOCUS_UNITS = {"IPCA": "%", "Selic": "% a.a.", "Câmbio": "R$/US$", "PIB Total": "%"}


class AgentState(TypedDict, total=False):
    question: str
    destination: str
    hits: list[SearchHit]
    plan: QueryPlan
    points: list[Point]
    source: str
    facts: list[Fact]
    behavior: Behavior
    text: str
    usage: Annotated[list[Usage], operator.add]


@dataclass
class Deps:
    llm: Llm
    searcher: Searcher
    catalog: Catalog
    sidra: SidraSource
    sgs: SgsSource
    focus: FocusSource


class _Stop(Exception):
    """The request cannot go on: the reply says why."""

    def __init__(self, behavior: Behavior, text: str) -> None:
        super().__init__(text)
        self.behavior = behavior
        self.text = text


def build_graph(deps: Deps) -> CompiledStateGraph[Any, Any, Any, Any]:
    async def route(state: AgentState) -> AgentState:
        result, usage = await deps.llm.structured(Route, ROUTER_PROMPT, state["question"])
        return {"destination": result.destination, "usage": [usage]}

    async def refuse(state: AgentState) -> AgentState:
        return {
            "behavior": "refuse",
            "text": "Essa pergunta está fora do que eu respondo: estatísticas oficiais do "
            "IBGE e do Banco Central.",
        }

    async def search(state: AgentState) -> AgentState:
        hits = await deps.searcher.search(state["question"], limit=SEARCH_LIMIT, scope_only=True)
        return {"hits": hits}

    async def plan(state: AgentState) -> AgentState:
        candidates = deps.catalog.describe(state["hits"])
        if not candidates:
            return {
                "behavior": "refuse",
                "text": "Não encontrei uma tabela do meu escopo que responda a essa pergunta.",
            }
        prompt = (
            f"Today: {date.today().isoformat()}\n\nCandidates:\n\n"
            + "\n\n".join(candidates)
            + f"\n\nQuestion: {state['question']}"
        )
        result, usage = await deps.llm.structured(QueryPlan, PLANNER_PROMPT, prompt)
        return {"plan": result, "usage": [usage]}

    async def fetch(state: AgentState) -> AgentState:
        try:
            points, source = await _fetch(deps, state["plan"])
            facts = compute(state["plan"].operation, points)
        except _Stop as stop:
            return {"behavior": stop.behavior, "text": stop.text}
        except (ApiError, ComputeError) as exc:
            return {"behavior": "refuse", "text": f"Não consegui obter esses dados: {exc}"}
        return {"points": points, "source": source, "facts": facts}

    async def answer(state: AgentState) -> AgentState:
        lines = [f"- {fact.label}: {number(fact.value)} {fact.unit}" for fact in state["facts"]]
        prompt = (
            f"Question: {state['question']}\n\nSource: {state['source']}\n\nFacts:\n"
            + "\n".join(lines)
        )
        text, usage = await deps.llm.text(ANSWER_PROMPT, prompt)
        return {"behavior": "answer", "text": text, "usage": [usage]}

    graph = StateGraph(AgentState)
    graph.add_node("route", route)
    graph.add_node("refuse", refuse)
    graph.add_node("search", search)
    graph.add_node("plan", plan)
    graph.add_node("fetch", fetch)
    graph.add_node("answer", answer)
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        lambda s: "refuse" if s["destination"] == "out_of_scope" else "search",
        ["refuse", "search"],
    )
    graph.add_edge("search", "plan")
    graph.add_conditional_edges(
        "plan", lambda s: END if "behavior" in s else "fetch", [END, "fetch"]
    )
    graph.add_conditional_edges(
        "fetch", lambda s: END if "behavior" in s else "answer", [END, "answer"]
    )
    graph.add_edge("refuse", END)
    graph.add_edge("answer", END)
    return graph.compile()


def evidence(state: AgentState) -> list[str]:
    """The data behind an answer, one fact per line, for the faithfulness judge."""
    lines = [f"Source: {state['source']}"] if "source" in state else []
    lines += [
        f"{p.place.label + ', ' if p.place else ''}{p.period_label}: {p.value} {p.unit}"
        for p in state.get("points", [])
    ]
    lines += [f"{f.label}: {f.value} {f.unit}" for f in state.get("facts", [])]
    return lines


def sidra_period(raw: str, frequency: str) -> str:
    """A period as SIDRA writes it, from the ways a model writes one: "2025Q2",
    "2T2025" or "2025-2" for a quarter, "2024-03" or "03/2024" for a month, and a year
    alone for the year's last month or quarter."""
    text = raw.strip().upper()
    year = re.search(r"(19|20)\d{2}", text)
    if year is None:
        return raw
    rest = (text[: year.start()] + " " + text[year.end() :]).strip(" -/")
    if frequency == "anual":
        return year.group(0)
    if re.fullmatch(r"\d{6}", text):
        return text
    number = re.search(r"\d{1,2}", rest)
    if number is None:
        # A year alone in a monthly or quarterly table means its last month or quarter.
        last = {"mensal": "12", "trimestral": "04"}.get(frequency)
        return f"{year.group(0)}{last}" if last else raw
    width = 2 if frequency in ("mensal", "trimestral") else 0
    return f"{year.group(0)}{int(number.group(0)):0{width}d}"


def level_of(catalog: Catalog, plan: QueryPlan) -> str:
    """The plan's level, or the level of its first place when the model left it out."""
    if plan.level:
        return plan.level
    if plan.operation in ("rank_highest", "rank_lowest"):
        within = plan.within or ""
        return "n3" if not within or catalog.region_states(within) else "n6"
    if not plan.places:
        return "n1"
    return "n3" if catalog.places(plan.places[0], "n3") else "n6"


def _resolve(catalog: Catalog, plan: QueryPlan) -> list[Place]:
    level = level_of(catalog, plan)
    if level == "n1":
        return [BRAZIL]
    places = []
    for name in plan.places:
        found = catalog.places(name, level)
        if not found:
            raise _Stop("refuse", f"Não encontrei o lugar {name!r}.")
        if len(found) > 1:
            options = ", ".join(place.label for place in found)
            raise _Stop(
                "clarify",
                f"Há mais de um município chamado {found[0].name}: {options}. Qual deles?",
            )
        places.extend(found)
    return places


def _ranked(catalog: Catalog, plan: QueryPlan) -> tuple[str, list[Place]]:
    """The locations string of a ranking, and the places it covers."""
    within = plan.within or ""
    if level_of(catalog, plan) == "n3":
        states = catalog.region_states(within) if within else list(catalog.states)
        if not states:
            raise _Stop("refuse", f"Não reconheci a região {within!r}.")
        return ",".join(s.code for s in states), states
    state = catalog.places(within, "n3")
    if len(state) != 1:
        raise _Stop("refuse", f"Não reconheci o estado {within!r}.")
    return f"in n3 {state[0].code}", []


async def _fetch(deps: Deps, plan: QueryPlan) -> tuple[list[Point], str]:
    if plan.source == "sgs":
        return await _fetch_sgs(deps, plan)
    if plan.source == "focus":
        return await _fetch_focus(deps, plan)
    return await _fetch_sidra(deps, plan)


async def _fetch_sidra(deps: Deps, plan: QueryPlan) -> tuple[list[Point], str]:
    catalog = deps.catalog
    if plan.table not in catalog.tables or plan.variable is None or not plan.periods:
        raise _Stop("refuse", "Não consegui montar a consulta para essa pergunta.")
    level = level_of(catalog, plan)
    frequency = catalog.frequency(plan.table)
    periods = [sidra_period(period, frequency) for period in plan.periods]
    if plan.operation == "accumulate":
        year = int(periods[0][:4])
        periods = [f"{year - 1}12", f"{year}12"]
    if plan.operation in ("rank_highest", "rank_lowest"):
        locations, _ = _ranked(catalog, plan)
    else:
        locations = ",".join(place.code for place in _resolve(catalog, plan))
    classifications = _classifications(catalog.tables[plan.table], plan)
    query = SidraQuery(
        table=str(plan.table),
        territorial_level=level,
        locations=locations,
        variables=[str(plan.variable)],
        periods=periods,
        classifications=classifications,
    )
    rows = await deps.sidra.values(query)
    by_code = {(p.level, p.code): p for p in (*catalog.states, *catalog.municipalities)}
    points = []
    for row in rows:
        period = next((d.code for d in row.dimensions if d.code in periods), None)
        where = row.dimension(LEVEL_LABELS[level])
        if row.value is None or period is None or where is None:
            continue
        place = BRAZIL if level == "n1" else by_code.get((level, where.code))
        label = period_name(period, frequency).removeprefix("o ")
        points.append(Point(place, period, label, row.value, row.unit or ""))
    if not points:
        raise _Stop("refuse", "Não há dados publicados para esse período ou lugar.")
    table = catalog.tables[plan.table]
    return (
        points,
        f"IBGE, SIDRA tabela {table.id}: {table.name} (https://sidra.ibge.gov.br/tabela/{table.id})",
    )


# The category that stands for the whole when a question names no breakdown.
_WHOLE = ("total", "pib a precos de mercado")


def _classifications(table: TableMetadata, plan: QueryPlan) -> dict[str, list[str]]:
    """The table's classification with one category. A model sometimes gives the
    category's id as the classification, and sometimes no category: code repairs the
    first, and takes the total for the second."""
    if not table.classifications:
        return {}
    by_id = {c.id: c for c in table.classifications}
    classification = by_id.get(plan.classification or -1)
    category = plan.category
    for candidate in table.classifications:
        ids = {c.id for c in candidate.categories}
        for wanted in (category, plan.classification):
            if wanted in ids and (classification is None or classification is candidate):
                classification, category = candidate, wanted
    if classification is None:
        classification = table.classifications[0]
    if category not in {c.id for c in classification.categories}:
        whole = [c for c in classification.categories if normalize(c.name).startswith(_WHOLE)]
        if not whole:
            raise _Stop("refuse", f"Não sei qual categoria de {classification.name} usar.")
        category = whole[0].id
    return {str(classification.id): [str(category)]}


async def _fetch_sgs(deps: Deps, plan: QueryPlan) -> tuple[list[Point], str]:
    if plan.series is None or plan.day is None:
        raise _Stop("refuse", "Não consegui montar a consulta para essa pergunta.")
    day = date.fromisoformat(plan.day)
    found = await deps.sgs.series(plan.series, day, day)
    if not found:
        raise _Stop("refuse", f"A série {plan.series} não tem valor em {day.strftime('%d/%m/%Y')}.")
    series = next((s for s in deps.catalog.scope.sgs_series if s.code == plan.series), None)
    name = series.name if series else f"série {plan.series}"
    unit = "R$/US$" if "câmbio" in name.lower() else "% a.a."
    points = [
        Point(None, o.date.isoformat(), o.date.strftime("%d/%m/%Y"), o.value, unit) for o in found
    ]
    return points, f"Banco Central, SGS série {plan.series}: {name}"


async def _fetch_focus(deps: Deps, plan: QueryPlan) -> tuple[list[Point], str]:
    if plan.indicator is None or plan.collection_date is None or plan.target_year is None:
        raise _Stop("refuse", "Não consegui montar a consulta para essa pergunta.")
    day = date.fromisoformat(plan.collection_date)
    rows = []
    # Focus is collected on business days; a weekend date reads the Friday before.
    for back in range(4):
        rows = await deps.focus.annual_expectations(plan.indicator, day - timedelta(days=back))
        if rows:
            day -= timedelta(days=back)
            break
    row = next(
        (
            r
            for r in rows
            if r.reference_year == plan.target_year
            and r.calculation_base == 0
            and r.median is not None
        ),
        None,
    )
    if row is None or row.median is None:
        raise _Stop("refuse", "Não há expectativa Focus publicada para essa data e esse ano.")
    unit = _FOCUS_UNITS.get(plan.indicator, "")
    label = f"mediana para {plan.target_year}, coletada em {day.strftime('%d/%m/%Y')}"
    return [Point(None, day.isoformat(), label, row.median, unit)], (
        f"Banco Central, Relatório Focus: {plan.indicator}"
    )
