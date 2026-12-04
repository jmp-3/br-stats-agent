"""What the agent knows before it asks an API: table metadata and every place."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import get_close_matches
from functools import cached_property

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from br_stats_agent.evals.wording import BRAZIL, REGION_NAMES, STATE_ARTICLES, Place
from br_stats_agent.ibge.agregados import TableMetadata
from br_stats_agent.scope import Scope
from br_stats_agent.search.hybrid import SearchHit
from br_stats_agent.text import normalize

LEVELS = ("n1", "n3", "n6")

# Enough of a classification for the planner to pick a category, without letting PAM's
# crop list fill the prompt.
MAX_CATEGORIES = 80

# How close a misspelled name must be to a real one, from difflib's ratio: "Ribeirao
# Pretu" finds Ribeirão Preto, "Campinas" does not find Campinas do Sul.
FUZZY_CUTOFF = 0.85

_NAME = re.compile(r"[A-ZÀ-Ý][\w'-]*(?:\s+(?:d[aeo]s?\s+)?[A-ZÀ-Ý][\w'-]*)*")
_STATE_SUFFIX = re.compile(r"^(.*?)\s*(?:\(([A-Za-z]{2})\)|[,-]\s*([A-Za-z]{2})|\s([A-Z]{2}))\s*$")


@dataclass(frozen=True)
class Catalog:
    tables: dict[int, TableMetadata]
    states: tuple[Place, ...]
    municipalities: tuple[Place, ...]
    scope: Scope

    def frequency(self, table: int) -> str:
        periodicity = self.tables[table].periodicity
        return (periodicity.frequency if periodicity else None) or "anual"

    def describe(self, hits: Sequence[SearchHit]) -> list[str]:
        """The candidates the planner may choose from: the in-scope hits, described."""
        blocks = []
        for hit in hits:
            if not hit.in_scope:
                continue
            if hit.kind == "sidra" and int(hit.source_id) in self.tables:
                blocks.append(_describe_table(self.tables[int(hit.source_id)]))
            elif hit.kind == "sgs":
                series = next(
                    (s for s in self.scope.sgs_series if str(s.code) == hit.source_id), None
                )
                if series:
                    blocks.append(f"SGS series {series.code}: {series.name}, {series.frequency}")
            elif hit.kind == "focus":
                blocks.append(
                    f"Focus indicator {hit.source_id!r}: annual market expectations by "
                    "collection date"
                )
        return blocks

    def places(self, name: str, level: str, *, fuzzy: bool = True) -> list[Place]:
        """Every place the name can mean at the level, or with `fuzzy` the closest name when
        none is spelled that way. A municipality may carry its state: "Campinas (SP)"."""
        if level == "n1":
            return [BRAZIL]
        match = _STATE_SUFFIX.match(name.strip())
        state = None
        if match:
            name, state = match.group(1), _acronym(match)
        if level == "n3":
            acronym = [s for s in self.states if s.state == name.strip().upper()]
            if acronym:
                return acronym
        by_name = self._by_name.get(level, {})
        wanted = normalize(name)
        if wanted not in by_name:
            if not fuzzy:
                return []
            close = get_close_matches(wanted, by_name, n=1, cutoff=FUZZY_CUTOFF)
            if not close:
                return []
            wanted = close[0]
        return [p for p in by_name[wanted] if state is None or p.state == state]

    @cached_property
    def _by_name(self) -> dict[str, dict[str, list[Place]]]:
        index: dict[str, dict[str, list[Place]]] = {
            "n3": defaultdict(list),
            "n6": defaultdict(list),
        }
        for place in (*self.states, *self.municipalities):
            index[place.level][normalize(place.name)].append(place)
        return {level: dict(names) for level, names in index.items()}

    def state_named_in(self, name: str, question: str) -> str:
        """The place name, without a state the question does not name. A model often
        adds the state it guesses: "Amparo (SP)" for "o PIB de Amparo"."""
        match = _STATE_SUFFIX.match(name.strip())
        if not match:
            return name
        acronym = _acronym(match)
        state = next((s for s in self.states if s.state == acronym), None)
        named = re.search(rf"\b{acronym}\b", question) or (
            state is not None and normalize(state.name) in normalize(question)
        )
        return name if named else match.group(1)

    def named_in(self, question: str) -> list[str]:
        """The states and municipalities a question writes with a capital letter."""
        return [
            match.group(0)
            for match in _NAME.finditer(question)
            if normalize(match.group(0)) != "brasil"
            and (len(match.group(0)) > 2 or match.group(0).isupper())
            and (
                self.places(match.group(0), "n3", fuzzy=False)
                or self.places(match.group(0), "n6", fuzzy=False)
            )
        ]

    def region_states(self, region: str) -> list[Place]:
        acronyms = [a for a, n in REGION_NAMES.items() if normalize(n) == normalize(region)]
        return [s for s in self.states if s.region in acronyms]


def _acronym(match: re.Match[str]) -> str:
    return (match.group(2) or match.group(3) or match.group(4)).upper()


def _describe_table(table: TableMetadata) -> str:
    periodicity = table.periodicity
    lines = [f"SIDRA table {table.id}: {table.name}"]
    if periodicity:
        lines.append(
            f"  periods: {periodicity.frequency}, {periodicity.start} to {periodicity.end}"
        )
    levels = table.territorial_levels.all_codes() if table.territorial_levels else []
    lines.append(
        "  levels: " + ", ".join(code.lower() for code in levels if code.lower() in LEVELS)
    )
    for variable in table.variables:
        lines.append(f"  variable {variable.id}: {variable.name} [{variable.unit or ''}]")
    for classification in table.classifications:
        categories = "; ".join(
            f"{c.id} {c.name}" for c in classification.categories[:MAX_CATEGORIES]
        )
        lines.append(f"  classification {classification.id} {classification.name}: {categories}")
    return "\n".join(lines)


async def load_catalog(pool: AsyncConnectionPool[AsyncConnection], scope: Scope) -> Catalog:
    async with pool.connection() as conn:
        tables = await (
            await conn.execute("SELECT table_id, metadata FROM sidra_table_metadata")
        ).fetchall()
        states = await (
            await conn.execute("SELECT id, acronym, name, region_acronym FROM state ORDER BY id")
        ).fetchall()
        municipalities = await (
            await conn.execute(
                "SELECT m.id, m.name, s.acronym FROM municipality m "
                "JOIN state s ON s.id = m.state_id ORDER BY m.id"
            )
        ).fetchall()
    return Catalog(
        tables={table_id: TableMetadata.model_validate(data) for table_id, data in tables},
        states=tuple(
            Place("n3", str(i), name, article=STATE_ARTICLES.get(a, ""), state=a, region=r)
            for i, a, name, r in states
        ),
        municipalities=tuple(Place("n6", str(i), name, state=a) for i, name, a in municipalities),
        scope=scope,
    )
