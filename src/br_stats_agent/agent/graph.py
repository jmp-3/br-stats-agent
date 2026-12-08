"""The agent as an explicit LangGraph graph: route, search, plan, validate, resolve,
fetch, answer, verify.

The LLM routes, plans and words the answer. Code checks the plan, resolves places,
queries the APIs, computes every number and checks every number in the answer.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from br_stats_agent.agent.catalog import Catalog
from br_stats_agent.agent.compute import ComputeError, Fact, Point, compute
from br_stats_agent.agent.format import number
from br_stats_agent.agent.llm import InvalidOutput, Llm
from br_stats_agent.agent.plan import QueryPlan, Route
from br_stats_agent.agent.subjects import tables_for
from br_stats_agent.agent.validate import WHOLE, check, level_of, sidra_period
from br_stats_agent.agent.verify import template, verify
from br_stats_agent.evals.harness import Usage
from br_stats_agent.evals.questions import LEVEL_LABELS, FocusSource, SgsSource, SidraSource
from br_stats_agent.evals.wording import BRAZIL, Place, period_name
from br_stats_agent.http import ApiError
from br_stats_agent.ibge.agregados import TableMetadata
from br_stats_agent.ibge.sidra import SidraQuery
from br_stats_agent.search.hybrid import Mode, Searcher, SearchHit
from br_stats_agent.text import normalize
from br_stats_agent.tracing import traced

Behavior = Literal["answer", "clarify", "refuse"]
Verification = Literal["model", "model retry", "template", "unchecked"]
# Why a request was refused, for a caller that explains it or suggests another question.
Reason = Literal["out_of_scope", "no_table", "unpublished", "no_data", "place", "plan", "error"]
# Parts of the graph an evaluation run can turn off, to measure what each one adds.
Ablation = Literal["verifier", "place-resolver", "hybrid-search"]

SEARCH_LIMIT = 5
# A retry sees more candidates: the table the question needs is often 6th to 10th.
RETRY_SEARCH_LIMIT = 10
WIDE_SEARCH_LIMIT = 50

# The planner's first try and two retries; the answer's first try and one retry.
PLAN_ATTEMPTS = 3
ANSWER_ATTEMPTS = 2

ROUTER_PROMPT = """You route questions, written in Portuguese, for an assistant that \
answers with Brazilian official statistics. IBGE covers population, the census, \
inflation (IPCA, IPCA-15, INPC), GDP, employment and income, agriculture, livestock, \
industry, retail and services, for Brasil, its states and its municipalities. Banco \
Central covers the Selic, the dollar exchange rate and the Focus market expectations. \
Out of scope: advice, forecasts, opinions, and data from other institutions.

Route by topic only, never by date or place: a question about a period not published \
yet goes to its institution, and code answers with the latest period published. When \
a question asks for a statistic and you are unsure whether it is published, route it \
to the institution: code refuses later when no table measures it."""

PLANNER_PROMPT = """You turn a question, written in Portuguese, into one data request. \
Choose one of the candidate tables, series or indicators listed, and only ids that it \
lists. Do not compute anything: code fetches the values and does the arithmetic. When no \
candidate measures what the question asks about, set answerable to false.

- A municipality is level n6, a state n3, Brasil n1.
- When the table has a classification, set it and one of its categories: the product, \
sector or other breakdown the question asks about, or the total when it names none.
- Write places as the question names them. Keep a municipality's state if given.
- compare: the same period in two places. change: one place in two periods.
- rank_highest or rank_lowest: leave places empty and set `within` to the region whose \
states are ranked, or to the state whose municipalities are ranked.
- A rate for one month, as "IPCA de dezembro de 2024", is the monthly change, not \
the change accumulated in the year or in 12 months.
- accumulate: the change of a number index over one calendar year, as "IPCA acumulado \
em 2024". Use the index variable and give only the year.
- SGS: the series code and the day. Focus: the indicator as listed, the collection date \
and the target year."""

ANSWER_PROMPT = """You answer a question about Brazilian official statistics in \
Brazilian Portuguese, in one to three sentences, using only the facts given. State \
every fact, differences and changes included, and copy each number exactly as written, \
with its unit. Add no other number, comparison, explanation or source: code adds the \
source."""

OUT_OF_SCOPE = (
    "Essa pergunta está fora do que eu respondo: estatísticas oficiais do IBGE e do Banco Central."
)
NO_TABLE = "Não encontrei, entre as tabelas do meu escopo, uma que meça isso."
NO_PLAN = "Não consegui montar a consulta para essa pergunta."

_FOCUS_UNITS = {"IPCA": "%", "Selic": "% a.a.", "Câmbio": "R$/US$", "PIB Total": "%"}


class AgentState(TypedDict, total=False):
    question: str
    destination: str
    hits: list[SearchHit]
    plan: QueryPlan
    plan_attempts: int
    errors: list[str]
    latest: str | None
    places: list[Place]
    chosen: dict[str, Place]
    points: list[Point]
    source: str
    facts: list[Fact]
    draft: str
    answer_attempts: int
    feedback: str
    verification: Verification
    behavior: Behavior
    reason: Reason
    text: str
    options: list[str]
    usage: Annotated[list[Usage], operator.add]


@dataclass
class Deps:
    llm: Llm
    searcher: Searcher
    catalog: Catalog
    sidra: SidraSource
    sgs: SgsSource
    focus: FocusSource
    without: frozenset[Ablation] = frozenset()

    @property
    def search_mode(self) -> Mode:
        return "vector" if "hybrid-search" in self.without else "hybrid"


# The types the graph state holds, which a checkpoint may read back.
STATE_TYPES = [
    ("br_stats_agent.search.hybrid", "SearchHit"),
    ("br_stats_agent.agent.plan", "QueryPlan"),
    ("br_stats_agent.evals.wording", "Place"),
    ("br_stats_agent.agent.compute", "Point"),
    ("br_stats_agent.agent.compute", "Fact"),
    ("br_stats_agent.evals.harness", "Usage"),
]


def serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)


def memory_checkpointer() -> InMemorySaver:
    return InMemorySaver(serde=serializer())


def _refused(reason: Reason, text: str) -> AgentState:
    return {"behavior": "refuse", "reason": reason, "text": text}


class _Stop(Exception):
    """The request cannot go on: the refusal says why."""

    def __init__(self, reason: Reason, text: str) -> None:
        super().__init__(text)
        self.reason = reason
        self.text = text


class _NoData(_Stop):
    """A valid query that SIDRA has no value for: often a neighbouring table, such as the
    population estimates for a census year. `error` tells the planner."""

    def __init__(self, error: str) -> None:
        super().__init__("no_data", "Não há dados publicados para esse período ou lugar.")
        self.error = error


def build_graph(
    deps: Deps, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """A clarification question pauses the graph with `interrupt`, which needs the
    checkpointer to resume it."""

    async def route(state: AgentState) -> AgentState:
        prompt = f"Today: {date.today().isoformat()}\n\nQuestion: {state['question']}"
        result, usage = await deps.llm.structured(Route, ROUTER_PROMPT, prompt)
        return {"destination": result.destination, "usage": [usage]}

    async def refuse(state: AgentState) -> AgentState:
        return _refused("out_of_scope", OUT_OF_SCOPE)

    async def search(state: AgentState) -> AgentState:
        return {"hits": await _search(deps, state["question"], SEARCH_LIMIT)}

    async def plan(state: AgentState) -> AgentState:
        hits = state["hits"]
        if state.get("errors") and len(hits) <= SEARCH_LIMIT:
            hits = await _search(deps, state["question"], RETRY_SEARCH_LIMIT)
        candidates = deps.catalog.describe(hits)
        if not candidates:
            return _refused("no_table", NO_TABLE)
        prompt = (
            f"Today: {date.today().isoformat()}\n\nCandidates:\n\n"
            + "\n\n".join(candidates)
            + f"\n\nQuestion: {state['question']}"
        )
        if state.get("errors"):
            prompt += (
                f"\n\nYour previous plan: {state['plan'].model_dump_json(exclude_none=True)}"
                "\nIt has these errors; correct them:\n- " + "\n- ".join(state["errors"])
            )
        attempts = state.get("plan_attempts", 0)
        usages: list[Usage] = []
        while True:
            attempts += 1
            try:
                result, usage = await deps.llm.structured(QueryPlan, PLANNER_PROMPT, prompt)
            except InvalidOutput as invalid:
                usages.append(invalid.usage)
                if attempts >= PLAN_ATTEMPTS:
                    return {
                        "plan_attempts": attempts,
                        "usage": usages,
                        **_refused("plan", NO_PLAN),
                    }
                prompt += f"\n\nYour previous reply was not a valid plan: {invalid}\nTry again."
                continue
            usages.append(usage)
            break
        update: AgentState = {
            "hits": hits,
            "plan": result,
            "plan_attempts": attempts,
            "usage": usages,
        }
        if not result.answerable:
            update.update(_refused("no_table", NO_TABLE))
        return update

    async def validate(state: AgentState) -> AgentState:
        result = check(deps.catalog, state["plan"], date.today(), state["question"])
        if result.errors and state["plan_attempts"] >= PLAN_ATTEMPTS:
            unknown = [
                name
                for name in result.plan.places
                if not any(deps.catalog.places(name, level) for level in ("n3", "n6"))
            ]
            refusal = (
                _refused(
                    "place", f"Não encontrei {', '.join(unknown)} entre os estados e municípios."
                )
                if unknown
                else _refused("plan", NO_PLAN)
            )
            return {"plan": result.plan, "errors": result.errors, **refusal}
        return {"plan": result.plan, "errors": result.errors, "latest": result.latest}

    async def resolve(state: AgentState) -> AgentState:
        plan = state["plan"]
        level = level_of(deps.catalog, plan)
        if plan.source != "sidra" or plan.operation in ("rank_highest", "rank_lowest"):
            return {"places": []}
        if level == "n1":
            return {"places": [BRAZIL]}
        places = []
        chosen = dict(state.get("chosen", {}))
        for name in plan.places:
            if "place-resolver" in deps.without:
                exact = deps.catalog.places(name, level, fuzzy=False)
                if not exact:
                    return _refused("place", f"Não encontrei {name}.")
                places.append(exact[0])
                continue
            name = deps.catalog.state_named_in(name, state["question"])
            found = deps.catalog.places(name, level)
            key = f"{level} {normalize(name)}"
            if len(found) > 1 and key in chosen:
                found = [chosen[key]]
            elif len(found) > 1:
                options = [place.label for place in found]
                choice = interrupt(
                    {
                        "question": f"Há mais de um município chamado {found[0].name}: "
                        f"{', '.join(options)}. Qual deles?",
                        "options": options,
                    }
                )
                chosen_place = _choose(deps.catalog, found, str(choice))
                if chosen_place is None:
                    return _refused(
                        "place", f"Não reconheci {choice!r} entre {', '.join(options)}."
                    )
                chosen[key] = chosen_place
                found = [chosen_place]
            places.extend(found)
        return {"places": places, "chosen": chosen}

    async def fetch(state: AgentState) -> AgentState:
        plan, places = state["plan"], state["places"]
        try:
            if state.get("latest"):
                return _refused("unpublished", await _unpublished(deps, state))
            points, source = await _fetch(deps, plan, places)
            facts = compute(plan.operation, points, plan.top)
        except _NoData as empty:
            if state["plan_attempts"] < PLAN_ATTEMPTS:
                return {"errors": [empty.error]}
            return _refused(empty.reason, empty.text)
        except _Stop as stop:
            return _refused(stop.reason, stop.text)
        except ComputeError as exc:
            return _refused("no_data", f"Não consegui calcular a resposta: {exc}")
        except ApiError as exc:
            return _refused("error", f"Não consegui obter esses dados: {exc}")
        return {"points": points, "source": source, "facts": facts}

    async def answer(state: AgentState) -> AgentState:
        lines = [f"- {fact.label}: {number(fact.value)} {fact.unit}" for fact in state["facts"]]
        prompt = f"Question: {state['question']}\n\nFacts:\n" + "\n".join(lines)
        if state.get("feedback"):
            prompt += (
                f"\n\nYour previous answer: {state['draft']}\n{state['feedback']}\nWrite it again."
            )
        text, usage = await deps.llm.text(ANSWER_PROMPT, prompt)
        attempts = state.get("answer_attempts", 0) + 1
        return {"draft": text, "answer_attempts": attempts, "usage": [usage]}

    async def check_numbers(state: AgentState) -> AgentState:
        if "verifier" in deps.without:
            return {
                "behavior": "answer",
                "text": f"{state['draft']}\n\nFonte: {state['source']}",
                "verification": "unchecked",
            }
        context = f"{state['question']} {state['source']}"
        verdict = verify(state["draft"], state["facts"], state["points"], context)
        attempts = state["answer_attempts"]
        if not verdict.ok and attempts < ANSWER_ATTEMPTS:
            return {"feedback": verdict.feedback()}
        how: Verification = "template"
        text = template(state["facts"])
        if verdict.ok:
            text, how = state["draft"], "model" if attempts == 1 else "model retry"
        return {
            "behavior": "answer",
            "text": f"{text}\n\nFonte: {state['source']}",
            "verification": how,
        }

    def stopped(state: AgentState) -> bool:
        return "behavior" in state

    graph = StateGraph(AgentState)
    nodes = {
        "route": route,
        "refuse": refuse,
        "search": search,
        "plan": plan,
        "validate": validate,
        "resolve": resolve,
        "fetch": fetch,
        "answer": answer,
        "verify": check_numbers,
    }
    for name, node in nodes.items():
        graph.add_node(name, traced(name, node))
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        lambda s: "refuse" if s["destination"] == "out_of_scope" else "search",
        ["refuse", "search"],
    )
    graph.add_edge("search", "plan")
    graph.add_conditional_edges(
        "plan", lambda s: END if stopped(s) else "validate", [END, "validate"]
    )
    graph.add_conditional_edges(
        "validate",
        lambda s: END if stopped(s) else "plan" if s["errors"] else "resolve",
        [END, "plan", "resolve"],
    )
    graph.add_conditional_edges("resolve", lambda s: END if stopped(s) else "fetch", [END, "fetch"])
    graph.add_conditional_edges(
        "fetch",
        lambda s: END if stopped(s) else "plan" if s.get("errors") else "answer",
        [END, "plan", "answer"],
    )
    graph.add_edge("answer", "verify")
    graph.add_conditional_edges(
        "verify", lambda s: END if stopped(s) else "answer", [END, "answer"]
    )
    graph.add_edge("refuse", END)
    return graph.compile(checkpointer=checkpointer)


async def _search(deps: Deps, question: str, limit: int) -> list[SearchHit]:
    tables = tables_for(question, deps.catalog)
    if not tables:
        return await deps.searcher.search(
            question, mode=deps.search_mode, limit=limit, scope_only=True
        )
    hits = await deps.searcher.search(
        question, mode=deps.search_mode, limit=WIDE_SEARCH_LIMIT, scope_only=True
    )
    found = [hit for hit in hits if hit.kind == "sidra" and int(hit.source_id) in tables]
    seen = {int(hit.source_id) for hit in found}
    found += [
        SearchHit("sidra", str(table), deps.catalog.tables[table].name, True, False, 0.0)
        for table in tables
        if table not in seen
    ]
    return found[:limit]


def _choose(catalog: Catalog, options: list[Place], choice: str) -> Place | None:
    """The option a reply names: its label, its number in the list, or its state."""
    wanted = normalize(choice).strip(" .")
    for index, place in enumerate(options, start=1):
        state = next((s for s in catalog.states if s.state == place.state), None)
        names = {normalize(place.label), str(index), normalize(place.state or "")}
        if state is not None:
            names.add(normalize(state.name))
        if wanted in names:
            return place
    return None


async def _unpublished(deps: Deps, state: AgentState) -> str:
    """A refusal that names the table's latest period, and its value where it has one."""
    plan, latest = state["plan"], state["latest"] or ""
    table = deps.catalog.tables[plan.table or 0]
    when = period_name(latest, deps.catalog.frequency(table.id))
    text = (
        "Ainda não há dados publicados para esse período. O período mais recente da "
        f"tabela {table.id} do IBGE é {when}."
    )
    if plan.operation in ("rank_highest", "rank_lowest", "accumulate"):
        return text
    try:
        latest_plan = plan.model_copy(update={"operation": "value", "periods": [latest]})
        points, _ = await _fetch_sidra(deps, latest_plan, state["places"])
    except (_Stop, ApiError):
        return text
    values = "; ".join(
        f"{p.place.label + ', ' if p.place and p.place.level != 'n1' else ''}"
        f"{number(p.value)} {p.unit}".strip()
        for p in points
    )
    return f"{text} Nele: {values}."


def evidence(state: AgentState) -> list[str]:
    """The data behind an answer, one fact per line, for the faithfulness judge."""
    lines = [f"Source: {state['source']}"] if "source" in state else []
    lines += [
        f"{p.place.label + ', ' if p.place else ''}{p.period_label}: {p.value} {p.unit}"
        for p in state.get("points", [])
    ]
    lines += [f"{f.label}: {f.value} {f.unit}" for f in state.get("facts", [])]
    return lines


def _ranked(catalog: Catalog, plan: QueryPlan) -> tuple[str, list[Place]]:
    """The locations string of a ranking, and the places it covers."""
    within = plan.within or ""
    if level_of(catalog, plan) == "n3":
        states = catalog.region_states(within) if within else list(catalog.states)
        if not states:
            raise _Stop("place", f"Não reconheci a região {within!r}.")
        return ",".join(s.code for s in states), states
    state = catalog.places(within, "n3")
    if len(state) != 1:
        raise _Stop("place", f"Não reconheci o estado {within!r}.")
    return f"in n3 {state[0].code}", []


async def _fetch(deps: Deps, plan: QueryPlan, places: list[Place]) -> tuple[list[Point], str]:
    if plan.source == "sgs":
        return await _fetch_sgs(deps, plan)
    if plan.source == "focus":
        return await _fetch_focus(deps, plan)
    return await _fetch_sidra(deps, plan, places)


async def _fetch_sidra(deps: Deps, plan: QueryPlan, places: list[Place]) -> tuple[list[Point], str]:
    catalog = deps.catalog
    if plan.table not in catalog.tables or plan.variable is None or not plan.periods:
        raise _Stop("plan", NO_PLAN)
    level = level_of(catalog, plan)
    frequency = catalog.frequency(plan.table)
    periods = [sidra_period(period, frequency) for period in plan.periods]
    if plan.operation == "accumulate":
        year = int(periods[0][:4])
        periods = [f"{year - 1}12", f"{year}12"]
    if plan.operation in ("rank_highest", "rank_lowest"):
        locations, _ = _ranked(catalog, plan)
    else:
        locations = ",".join(place.code for place in places)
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
        value, unit = whole_units(row.value, row.unit or "")
        points.append(Point(place, period, label, value, unit))
    if not points:
        asked = ", ".join(p.label for p in places) or plan.within or "Brasil"
        raise _NoData(
            f"Table {plan.table} variable {plan.variable} has no value for "
            f"{', '.join(periods)} in {asked}. Choose another candidate table or variable."
        )
    table = catalog.tables[plan.table]
    return (
        points,
        f"IBGE, SIDRA tabela {table.id}: {table.name} (https://sidra.ibge.gov.br/tabela/{table.id})",
    )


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
        whole = [c for c in classification.categories if normalize(c.name).startswith(WHOLE)]
        if not whole:
            raise _Stop("plan", f"Não sei qual categoria de {classification.name} usar.")
        category = whole[0].id
    return {str(classification.id): [str(category)]}


# SIDRA counts these in thousands; answers give them whole: "72.946.910.000 reais".
# "Milhões de Reais" stays, as its whole numbers are too long to read.
_THOUSANDS = {
    normalize("Mil Reais"): "reais",
    normalize("Mil pessoas"): "pessoas",
    normalize("Mil litros"): "litros",
}


def whole_units(value: Decimal, unit: str) -> tuple[Decimal, str]:
    whole = _THOUSANDS.get(normalize(unit))
    return (value * 1000, whole) if whole else (value, unit)


async def _fetch_sgs(deps: Deps, plan: QueryPlan) -> tuple[list[Point], str]:
    if plan.series is None or plan.day is None:
        raise _Stop("plan", NO_PLAN)
    day = date.fromisoformat(plan.day)
    found = await deps.sgs.series(plan.series, day, day)
    if not found:
        when = day.strftime("%d/%m/%Y")
        raise _Stop("no_data", f"A série {plan.series} não tem valor em {when}.")
    series = next((s for s in deps.catalog.scope.sgs_series if s.code == plan.series), None)
    name = series.name if series else f"série {plan.series}"
    unit = "R$/US$" if "câmbio" in name.lower() else "% a.a."
    points = [
        Point(None, o.date.isoformat(), o.date.strftime("%d/%m/%Y"), o.value, unit) for o in found
    ]
    return points, (
        f"Banco Central, SGS série {plan.series}: {name} "
        f"(https://api.bcb.gov.br/dados/serie/bcdata.sgs.{plan.series}/dados?formato=json)"
    )


async def _fetch_focus(deps: Deps, plan: QueryPlan) -> tuple[list[Point], str]:
    if plan.indicator is None or plan.collection_date is None or plan.target_year is None:
        raise _Stop("plan", NO_PLAN)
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
        raise _Stop("no_data", "Não há expectativa Focus publicada para essa data e esse ano.")
    unit = _FOCUS_UNITS.get(plan.indicator, "")
    label = f"mediana para {plan.target_year}, coletada em {day.strftime('%d/%m/%Y')}"
    return [Point(None, day.isoformat(), label, row.median, unit)], (
        f"Banco Central, Relatório Focus: {plan.indicator} (https://www.bcb.gov.br/publicacoes/focus)"
    )
