"""Checks a query plan against the table metadata before any API call.

An error goes back to the planner, written for the model. A period after the last one
published is not an error: the agent refuses and names the latest period instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from br_stats_agent.agent.catalog import Catalog
from br_stats_agent.agent.plan import QueryPlan
from br_stats_agent.agent.subjects import check_tables, tables_for
from br_stats_agent.evals.wording import MONTHS
from br_stats_agent.text import normalize

# The category that stands for the whole when a question names no breakdown.
WHOLE = ("total", "pib a precos de mercado")

_QUARTER = re.compile(r"\btri(mestre|m)?s?\b|\d\s*t\b")
_YEAR = re.compile(r"\b(19|20)\d{2}\b")

_LEVEL_NAMES = {"n1": "Brasil", "n3": "state", "n6": "municipality"}
_PERIOD_SHAPES = {
    "anual": r"\d{4}",
    "mensal": r"\d{4}(0[1-9]|1[0-2])",
    "trimestral": r"\d{4}0[1-4]",
}


@dataclass(frozen=True)
class Check:
    """The plan as code repaired it, what is wrong with it, and the latest period when
    the plan asks for one not yet published."""

    plan: QueryPlan
    errors: list[str] = field(default_factory=list)
    latest: str | None = None


def check(catalog: Catalog, plan: QueryPlan, today: date, question: str = "") -> Check:
    tables = tables_for(question, catalog)
    if plan.source == "sgs":
        return Check(plan, check_tables(tables, None, None) + _check_sgs(catalog, plan, today))
    if plan.source == "focus":
        return Check(plan, check_tables(tables, None, None) + _check_focus(catalog, plan, today))
    plan = _repair(catalog, plan)
    result = _check_sidra(catalog, plan, question)
    errors = check_tables(tables, plan.table, plan.category) + result.errors
    return Check(result.plan, errors, result.latest if not errors else None)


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
        # A quarter written as its last month: "202309" is the 3rd quarter of 2023.
        if frequency == "trimestral" and text[4:] in ("06", "09", "12"):
            return f"{text[:4]}{int(text[4:]) // 3:02d}"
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


def is_index(unit: str | None) -> bool:
    return normalize(unit or "").replace("-", " ").startswith("numero indice")


def _repair(catalog: Catalog, plan: QueryPlan) -> QueryPlan:
    """Fix what code can fix without asking the model: "Brasil" written as a place or as
    the area of a ranking, periods in another shape, a category's id given as the
    classification, and a variable already accumulated in the year asked to accumulate."""
    update: dict[str, object] = {}
    places = [name for name in plan.places if normalize(name) != "brasil"]
    if len(places) < len(plan.places) and not places:
        update.update(places=[], level="n1")
    if plan.within and normalize(plan.within) in ("brasil", "o brasil", "pais", "o pais"):
        update["within"] = None
    table = catalog.tables.get(plan.table or 0)
    if table is None:
        return plan.model_copy(update=update)
    frequency = catalog.frequency(table.id)
    periods = [sidra_period(p, frequency) for p in plan.periods]
    update["periods"] = periods
    classifications = {c.id for c in table.classifications}
    for classification in table.classifications:
        ids = {c.id for c in classification.categories}
        if plan.classification not in classifications and plan.classification in ids:
            category = plan.category if plan.category in ids else plan.classification
            update.update(classification=classification.id, category=category)
    variable = next((v for v in table.variables if v.id == plan.variable), None)
    year_end = {"mensal": "12", "trimestral": "04"}.get(frequency)
    if (
        plan.operation == "accumulate"
        and variable is not None
        and "acumulada no ano" in normalize(variable.name)
        and year_end
        and periods
    ):
        update.update(operation="value", periods=[f"{periods[0][:4]}{year_end}"])
    return plan.model_copy(update=update)


def _check_sidra(catalog: Catalog, plan: QueryPlan, question: str) -> Check:
    # A scope table the search did not return is still valid: the model may know it.
    table = catalog.tables.get(plan.table or 0)
    if table is None:
        return Check(
            plan, [f"Table {plan.table} is not in scope; choose one of the candidate tables."]
        )
    errors = []
    variables = {v.id for v in table.variables}
    if plan.variable not in variables:
        errors.append(
            f"Variable {plan.variable} is not in table {table.id}; its variables are "
            + ", ".join(str(v) for v in sorted(variables))
            + "."
        )
    errors += _check_variable(catalog, plan, question)
    errors += _check_category(catalog, plan)
    errors += _check_month_of_quarter(catalog, plan, question)
    level = level_of(catalog, plan)
    levels = (
        [c.lower() for c in table.territorial_levels.all_codes()]
        if table.territorial_levels
        else []
    )
    if level not in levels:
        errors.append(
            f"Table {table.id} has no level {level}; its levels are {', '.join(levels)}. "
            "Choose a candidate table that has the level the question needs."
        )
    else:
        errors += _check_places(catalog, plan, level, question)
    period_errors, latest = _check_periods(catalog, plan)
    errors += period_errors or _check_question_periods(catalog, plan, question)
    return Check(plan, errors, latest if not errors else None)


def _check_variable(catalog: Catalog, plan: QueryPlan, question: str) -> list[str]:
    """A number index answers a question about the index, a change or an accumulation;
    any other question asks for one of the table's percent changes."""
    table = catalog.tables[plan.table or 0]
    variable = next((v for v in table.variables if v.id == plan.variable), None)
    if variable is None:
        return []
    indexes = [v for v in table.variables if is_index(v.unit)]
    if plan.operation == "accumulate" and not is_index(variable.unit):
        return [
            f"accumulate needs a number index variable; table {table.id} has "
            + (", ".join(f"{v.id} {v.name}" for v in indexes) or "none")
            + "."
        ]
    if (
        is_index(variable.unit)
        and plan.operation in ("value", "compare", "rank_highest", "rank_lowest")
        and not re.search(r"\bindice\b", normalize(question))
    ):
        changes = [v for v in table.variables if (v.unit or "").strip() == "%"]
        return [
            f"Variable {variable.id} is a number index, which the question does not ask "
            "for; use the variable of the change it asks about: "
            + "; ".join(f"{v.id} {v.name}" for v in changes)
            + "."
        ]
    return []


def _check_category(catalog: Catalog, plan: QueryPlan) -> list[str]:
    table = catalog.tables[plan.table or 0]
    if not table.classifications:
        return []
    if plan.category is None:
        by_id = {c.id: c for c in table.classifications}
        classification = by_id.get(plan.classification or -1, table.classifications[0])
        if any(normalize(c.name).startswith(WHOLE) for c in classification.categories):
            return []
        return [
            f"Table {table.id} needs a category of classification {classification.id} "
            f"{classification.name}: "
            + "; ".join(f"{c.id} {c.name}" for c in classification.categories[:20])
            + "."
        ]
    ids = {c.id for classification in table.classifications for c in classification.categories}
    if plan.category in ids or plan.classification in ids:
        return []
    return [f"Category {plan.category} is not in any classification of table {table.id}."]


def _check_month_of_quarter(catalog: Catalog, plan: QueryPlan, question: str) -> list[str]:
    """A quarterly table may break a quarter into its months; a question that names no
    month asks for the whole quarter."""
    words = set(re.findall(r"[a-z]+", normalize(question)))
    if words & {"mes", *(normalize(month) for month in MONTHS)}:
        return []
    for classification in catalog.tables[plan.table or 0].classifications:
        by_id = {c.id: c for c in classification.categories}
        chosen = by_id.get(plan.category or -1)
        whole = next((c for c in by_id.values() if normalize(c.name).startswith("total do")), None)
        if (
            chosen
            and whole
            and normalize(chosen.name).startswith("no ")
            and "mes" in normalize(chosen.name)
        ):
            return [
                f"Category {chosen.id} {chosen.name} is one month; the question asks for the "
                f"whole period: use category {whole.id} {whole.name}."
            ]
    return []


def _check_places(catalog: Catalog, plan: QueryPlan, level: str, question: str) -> list[str]:
    if plan.operation in ("rank_highest", "rank_lowest"):
        within = plan.within or ""
        if level == "n3" and within and not catalog.region_states(within):
            return [f"{within!r} is not a region: Norte, Nordeste, Sudeste, Sul or Centro-Oeste."]
        if level == "n6" and len(catalog.places(within, "n3")) != 1:
            return [f"Ranking municipalities needs `within` set to their state, not {within!r}."]
        return []
    if level == "n1":
        if plan.places:
            return [f"Level n1 is Brasil; give the level of {', '.join(plan.places)}."]
        named = catalog.named_in(question)
        if named:
            return [f"The question names {', '.join(named)}: give it in places, with its level."]
        return []
    if not plan.places:
        return [f"Level {level} needs the places the question names."]
    errors = []
    other = "n3" if level == "n6" else "n6"
    for name in plan.places:
        # A name spelled exactly at the other level is not a typo: "Paraíba" is a state,
        # not the municipality Parnaíba.
        exact = catalog.places(name, level, fuzzy=False)
        if not exact and catalog.places(name, other, fuzzy=False):
            errors.append(f"{name!r} is a {_LEVEL_NAMES[other]}: use level {other}.")
        elif exact or catalog.places(name, level):
            continue
        elif catalog.places(name, other):
            errors.append(f"{name!r} is a {_LEVEL_NAMES[other]}: use level {other}.")
        else:
            errors.append(f"{name!r} is not a {_LEVEL_NAMES[level]} name.")
    if plan.operation == "compare" and len(plan.places) != 2:
        errors.append("compare needs exactly two places.")
    return errors


def _check_periods(catalog: Catalog, plan: QueryPlan) -> tuple[list[str], str | None]:
    """Errors in the periods' shape or count, and the table's latest period when one is
    after it. A period before the table starts is an error: the model chose the table."""
    table = catalog.tables[plan.table or 0]
    frequency = catalog.frequency(table.id)
    periodicity = table.periodicity
    start, end = (periodicity.start, periodicity.end) if periodicity else (None, None)
    if not plan.periods:
        return ["Give the period the question asks about."], None
    if plan.operation == "change" and len(plan.periods) != 2:
        return ["change needs exactly two periods."], None
    if plan.operation in ("rank_highest", "rank_lowest") and len(plan.periods) != 1:
        return [
            "A ranking needs exactly one period; for a whole year, choose a candidate "
            "table with annual periods."
        ], None
    if plan.operation == "accumulate":
        year = plan.periods[0][:4]
        asked = [f"{int(year) - 1}12", f"{year}12"] if frequency == "mensal" else [year]
    else:
        asked = list(plan.periods)
    shape = _PERIOD_SHAPES.get(frequency)
    errors = [
        f"Period {p!r} is not a SIDRA period of a {frequency} table."
        for p in asked
        if shape and not re.fullmatch(shape, p)
    ]
    if errors:
        return errors, None
    if start and any(len(p) == len(start) and p < start for p in asked):
        errors.append(f"Table {table.id} starts in {start}; choose another table or period.")
    latest = end if end and any(len(p) == len(end) and p > end for p in asked) else None
    return errors, latest


def _check_question_periods(catalog: Catalog, plan: QueryPlan, question: str) -> list[str]:
    """The periods must be the ones the question names: its years, and a quarter only from
    a table with quarters."""
    table = catalog.tables[plan.table or 0]
    errors = []
    frequency = catalog.frequency(table.id)
    if _QUARTER.search(normalize(question)) and frequency in ("anual", "mensal"):
        errors.append(
            f"The question asks about a quarter, but table {table.id} is {frequency}; choose "
            "a candidate table with quarters."
        )
    asked = {match.group(0) for match in _YEAR.finditer(question)}
    years = sorted({p[:4] for p in plan.periods[: 1 if plan.operation == "accumulate" else None]})
    wrong = [year for year in years if asked and year not in asked]
    if wrong:
        errors.append(
            f"The periods are in {', '.join(wrong)}, but the question asks about "
            f"{', '.join(sorted(asked))}."
        )
    return errors


def _check_sgs(catalog: Catalog, plan: QueryPlan, today: date) -> list[str]:
    if plan.series not in {s.code for s in catalog.scope.sgs_series}:
        return [f"Series {plan.series} is not in scope; choose a candidate series."]
    return _check_day("day", plan.day, today)


def _check_focus(catalog: Catalog, plan: QueryPlan, today: date) -> list[str]:
    if plan.indicator not in catalog.scope.focus_indicators:
        return [
            f"Indicator {plan.indicator!r} is not in scope; choose one of the candidate indicators."
        ]
    errors = _check_day("collection_date", plan.collection_date, today)
    if plan.target_year is None:
        errors.append("Give the target_year the expectation is for.")
    return errors


def _check_day(name: str, value: str | None, today: date) -> list[str]:
    try:
        day = date.fromisoformat(value or "")
    except ValueError:
        return [f"{name} must be a date written YYYY-MM-DD, not {value!r}."]
    if day > today:
        return [f"{name} {value} is after today, {today.isoformat()}."]
    return []
