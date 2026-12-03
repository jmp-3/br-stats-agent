"""What the agent knows before it asks an API: table metadata and every place."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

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

_STATE_SUFFIX = re.compile(r"^(.*?)\s*(?:\(([A-Za-z]{2})\)|[,-]\s*([A-Za-z]{2}))\s*$")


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

    def places(self, name: str, level: str) -> list[Place]:
        """Every place the name can mean at the level. A municipality may carry its state:
        "Campinas (SP)", "Campinas, SP"."""
        if level == "n1":
            return [BRAZIL]
        match = _STATE_SUFFIX.match(name.strip())
        state = None
        if match:
            name, state = match.group(1), (match.group(2) or match.group(3)).upper()
        wanted = normalize(name)
        if level == "n3":
            return [
                s for s in self.states if normalize(s.name) == wanted or s.state == name.upper()
            ]
        return [
            m
            for m in self.municipalities
            if normalize(m.name) == wanted and (state is None or m.state == state)
        ]

    def region_states(self, region: str) -> list[Place]:
        acronyms = [a for a, n in REGION_NAMES.items() if normalize(n) == normalize(region)]
        return [s for s in self.states if s.region in acronyms]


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
