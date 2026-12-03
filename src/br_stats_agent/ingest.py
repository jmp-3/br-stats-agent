"""Loads the SIDRA catalogue, the scope tables' metadata and every place into Postgres.

Each step fetches everything from the APIs, bypassing the response cache, and
then writes it in one transaction. A step upserts every row it fetched and
deletes the rows the API no longer returns, so a rerun on a populated database
ends in the same state as a run on an empty one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from br_stats_agent.ibge.agregados import AgregadosClient, TableMetadata
from br_stats_agent.ibge.localidades import LocalidadesClient
from br_stats_agent.scope import Scope

Pool = AsyncConnectionPool[AsyncConnection]


class IngestError(RuntimeError):
    """The fetched data cannot be stored as it is."""


@dataclass(frozen=True)
class CatalogueCounts:
    surveys: int
    tables: int
    tables_with_metadata: int


@dataclass(frozen=True)
class PlaceCounts:
    states: int
    municipalities: int


@dataclass(frozen=True)
class AmbiguousName:
    normalized_name: str
    states: tuple[str, ...]
    municipalities: int


@dataclass(frozen=True)
class IngestReport:
    catalogue: CatalogueCounts
    places: PlaceCounts
    ambiguous_names: tuple[AmbiguousName, ...]


async def ingest_catalogue(
    pool: Pool, agregados: AgregadosClient, table_ids: Sequence[int]
) -> CatalogueCounts:
    """Store every survey and table, and the full metadata of `table_ids`.

    I check each id against the catalogue before asking for its metadata,
    because Agregados answers an unknown id with the same HTTP 500 as an outage.
    """
    surveys = await agregados.surveys(use_cache=False)
    catalogue_ids = {table.id for survey in surveys for table in survey.tables}
    unknown = sorted(set(table_ids) - catalogue_ids)
    if unknown:
        raise IngestError(f"tables not in the SIDRA catalogue: {unknown}")

    detailed = [await agregados.metadata(table_id, use_cache=False) for table_id in table_ids]

    survey_rows = [(survey.id, survey.name) for survey in surveys]
    table_rows = [
        (table.id, survey.id, table.name) for survey in surveys for table in survey.tables
    ]
    async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
        await cur.executemany(
            """
            INSERT INTO sidra_survey (id, name) VALUES (%s, %s)
            ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name
            """,
            survey_rows,
        )
        await cur.executemany(
            """
            INSERT INTO sidra_table (id, survey_id, name) VALUES (%s, %s, %s)
            ON CONFLICT (id) DO UPDATE
               SET survey_id = EXCLUDED.survey_id, name = EXCLUDED.name
            """,
            table_rows,
        )
        await cur.executemany(
            """
            INSERT INTO sidra_table_metadata
                   (table_id, subject, frequency, period_start, period_end,
                    territorial_levels, metadata, fetched_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, now())
            ON CONFLICT (table_id) DO UPDATE
               SET subject            = EXCLUDED.subject,
                   frequency          = EXCLUDED.frequency,
                   period_start       = EXCLUDED.period_start,
                   period_end         = EXCLUDED.period_end,
                   territorial_levels = EXCLUDED.territorial_levels,
                   metadata           = EXCLUDED.metadata,
                   fetched_at         = EXCLUDED.fetched_at
            """,
            [_metadata_row(table) for table in detailed],
        )
        await cur.execute(
            "DELETE FROM sidra_table_metadata WHERE NOT (table_id = ANY(%s))",
            (list(table_ids),),
        )
        await cur.execute(
            "DELETE FROM sidra_table WHERE NOT (id = ANY(%s))", ([row[0] for row in table_rows],)
        )
        await cur.execute(
            "DELETE FROM sidra_survey WHERE NOT (id = ANY(%s))", ([row[0] for row in survey_rows],)
        )
    return CatalogueCounts(
        surveys=len(survey_rows), tables=len(table_rows), tables_with_metadata=len(detailed)
    )


def _metadata_row(table: TableMetadata) -> tuple[object, ...]:
    periodicity = table.periodicity
    levels = table.territorial_levels.all_codes() if table.territorial_levels else []
    return (
        table.id,
        table.subject,
        periodicity.frequency if periodicity else None,
        periodicity.start if periodicity else None,
        periodicity.end if periodicity else None,
        levels,
        Jsonb(table.model_dump(mode="json")),
    )


async def ingest_places(pool: Pool, localidades: LocalidadesClient) -> PlaceCounts:
    """Store every state and every municipality with its normalized name."""
    states = await localidades.states(use_cache=False)
    municipalities = await localidades.municipalities(use_cache=False)

    state_rows = []
    for state in states:
        if state.region is None:
            raise IngestError(f"state {state.id} ({state.acronym}) has no region")
        state_rows.append(
            (state.id, state.acronym, state.name, state.region.acronym, state.region.name)
        )
    municipality_rows = []
    for municipality in municipalities:
        state_ref = municipality.state
        if state_ref is None:
            raise IngestError(f"municipality {municipality.id} ({municipality.name}) has no state")
        municipality_rows.append(
            (municipality.id, municipality.name, municipality.normalized_name, state_ref.id)
        )

    async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
        await cur.executemany(
            """
            INSERT INTO state (id, acronym, name, region_acronym, region_name)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE
               SET acronym        = EXCLUDED.acronym,
                   name           = EXCLUDED.name,
                   region_acronym = EXCLUDED.region_acronym,
                   region_name    = EXCLUDED.region_name
            """,
            state_rows,
        )
        await cur.executemany(
            """
            INSERT INTO municipality (id, name, normalized_name, state_id)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE
               SET name            = EXCLUDED.name,
                   normalized_name = EXCLUDED.normalized_name,
                   state_id        = EXCLUDED.state_id
            """,
            municipality_rows,
        )
        await cur.execute(
            "DELETE FROM municipality WHERE NOT (id = ANY(%s))",
            ([row[0] for row in municipality_rows],),
        )
        await cur.execute(
            "DELETE FROM state WHERE NOT (id = ANY(%s))", ([row[0] for row in state_rows],)
        )
    return PlaceCounts(states=len(state_rows), municipalities=len(municipality_rows))


async def ambiguous_names(pool: Pool) -> list[AmbiguousName]:
    """Names in more than one state, most states first."""
    async with pool.connection() as conn:
        rows = await (
            await conn.execute(
                """
                SELECT normalized_name, states, municipalities
                  FROM ambiguous_municipality_name
                 ORDER BY cardinality(states) DESC, normalized_name
                """
            )
        ).fetchall()
    return [AmbiguousName(name, tuple(states), count) for name, states, count in rows]


async def ingest_all(
    pool: Pool, agregados: AgregadosClient, localidades: LocalidadesClient, scope: Scope
) -> IngestReport:
    catalogue = await ingest_catalogue(pool, agregados, scope.table_ids())
    places = await ingest_places(pool, localidades)
    return IngestReport(catalogue, places, tuple(await ambiguous_names(pool)))
