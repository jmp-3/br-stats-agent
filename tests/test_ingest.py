"""Ingestion of the catalogue and the places.

The integration tests run on a scratch database, so the real ingested data in
the shared one is left alone.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

from br_stats_agent.db import open_pool
from br_stats_agent.http import JsonHttpClient
from br_stats_agent.ibge.agregados import AgregadosClient, Survey
from br_stats_agent.ibge.localidades import LocalidadesClient
from br_stats_agent.ingest import (
    AmbiguousName,
    IngestError,
    ingest_all,
    ingest_catalogue,
    scope_tables,
)
from br_stats_agent.scope import Scope, ScopeTable
from tests.conftest import SERVICODADOS_BASE_URL, load_fixture

SCOPE = Scope(
    ibge_tables=[ScopeTable(id=6381, topic="unemployment")], sgs_series=[], focus_indicators=[]
)


SURVEYS = [
    Survey.model_validate(
        {
            "id": "DD",
            "nome": "PNAD Contínua trimestral",
            "agregados": [
                {"id": 4099, "nome": "Taxas de desocupação"},
                {"id": 1234, "nome": "Uma tabela (série encerrada em 2019)"},
            ],
        }
    ),
    Survey.model_validate({"id": "PA", "nome": "PAM", "agregados": [{"id": 1612, "nome": "x"}]}),
]


def test_a_survey_brings_its_active_tables_after_the_listed_ones() -> None:
    assert scope_tables(SURVEYS, [4709, 4099], ["DD"]) == [4709, 4099]
    assert scope_tables(SURVEYS, [4709], ["DD", "PA"]) == [4709, 4099, 1612]


def test_an_unknown_survey_stops_the_ingestion() -> None:
    with pytest.raises(IngestError, match="surveys not in the SIDRA catalogue"):
        scope_tables(SURVEYS, [], ["ZZ"])


def _mock_ibge(municipalities: list[Any]) -> respx.Route:
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v3/agregados").mock(
        return_value=httpx.Response(200, json=load_fixture("agregados_surveys_p13.json"))
    )
    metadata = respx.get(f"{SERVICODADOS_BASE_URL}/api/v3/agregados/6381/metadados").mock(
        return_value=httpx.Response(200, json=load_fixture("agregados_metadata_6381.json"))
    )
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v1/localidades/estados").mock(
        return_value=httpx.Response(200, json=load_fixture("localidades_estados.json"))
    )
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v1/localidades/municipios").mock(
        return_value=httpx.Response(200, json=municipalities)
    )
    return metadata


def _ac_and_mt() -> list[Any]:
    return [
        *load_fixture("localidades_municipios_ac.json"),
        *load_fixture("localidades_municipios_mt.json"),
    ]


@respx.mock
async def test_a_table_outside_the_catalogue_is_refused_before_its_metadata_is_requested() -> None:
    metadata = _mock_ibge([])
    unknown = respx.get(f"{SERVICODADOS_BASE_URL}/api/v3/agregados/4709/metadados")

    # The pool is never opened: the check fails before any write.
    pool = open_pool("postgresql://unused@127.0.0.1:1/unused")
    async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
        with pytest.raises(IngestError, match=r"\[4709\]"):
            await ingest_catalogue(pool, AgregadosClient(http), [6381, 4709])

    assert not metadata.called
    assert not unknown.called


async def _count(pool: Any, table: str) -> int:
    async with pool.connection() as conn:
        row = await (await conn.execute(f"SELECT count(*) FROM {table}")).fetchone()
    return int(row[0])


@pytest.mark.integration
@respx.mock
async def test_ingestion_fills_an_empty_database_and_a_rerun_changes_nothing(
    scratch_database_url: str,
) -> None:
    _mock_ibge(_ac_and_mt())
    expected_municipalities = len(_ac_and_mt())

    async with (
        open_pool(scratch_database_url) as pool,
        JsonHttpClient(SERVICODADOS_BASE_URL) as http,
    ):
        clients = AgregadosClient(http), LocalidadesClient(http)
        first = await ingest_all(pool, *clients, SCOPE)
        counts = [await _count(pool, t) for t in ("sidra_table", "municipality", "state")]
        second = await ingest_all(pool, *clients, SCOPE)

        assert first == second
        assert counts == [await _count(pool, t) for t in ("sidra_table", "municipality", "state")]

        assert first.catalogue.surveys == 1
        assert first.catalogue.tables == 25
        assert first.catalogue.tables_with_metadata == 1
        assert first.places.states == 27
        assert first.places.municipalities == expected_municipalities
        assert first.ambiguous_names == (AmbiguousName("rio branco", ("AC", "MT"), 2),)

        async with pool.connection() as conn:
            levels = await (
                await conn.execute(
                    "SELECT territorial_levels FROM sidra_table_metadata WHERE table_id = 6381"
                )
            ).fetchone()
            state = await (
                await conn.execute(
                    "SELECT s.acronym FROM municipality m JOIN state s ON s.id = m.state_id"
                    " WHERE m.id = 5101837"
                )
            ).fetchone()
        assert levels is not None and levels[0] == ["N1"]
        # Boa Esperança do Norte has no microregion.
        assert state == ("MT",)


@pytest.mark.integration
@respx.mock
async def test_a_rerun_drops_what_the_api_no_longer_returns(scratch_database_url: str) -> None:
    async with open_pool(scratch_database_url) as pool:
        async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
            _mock_ibge(_ac_and_mt())
            await ingest_all(pool, AgregadosClient(http), LocalidadesClient(http), SCOPE)

        respx.reset()
        async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
            _mock_ibge(load_fixture("localidades_municipios_ac.json"))
            report = await ingest_all(pool, AgregadosClient(http), LocalidadesClient(http), SCOPE)

        assert report.places.municipalities == len(load_fixture("localidades_municipios_ac.json"))
        assert report.ambiguous_names == ()
        assert await _count(pool, "municipality") == report.places.municipalities
