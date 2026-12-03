"""The Agregados metadata client."""

from __future__ import annotations

import httpx
import respx

from br_stats_agent.http import JsonHttpClient
from br_stats_agent.ibge.agregados import AgregadosClient
from tests.conftest import SERVICODADOS_BASE_URL, load_fixture

SURVEYS = [
    {
        "id": "CD",
        "nome": "Censo Demográfico",
        "agregados": [
            {"id": "4709", "nome": "População residente e Variação absoluta e relativa"},
            {"id": "4714", "nome": "População residente, por sexo"},
        ],
    }
]


@respx.mock
async def test_metadata_maps_portuguese_keys_to_english_attributes() -> None:
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v3/agregados/4709/metadados").mock(
        return_value=httpx.Response(200, json=load_fixture("agregados_metadata_4709.json"))
    )

    async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
        table = await AgregadosClient(http).metadata(4709)

    assert table.id == 4709
    assert table.survey == "Censo Demográfico"
    assert table.url == "https://sidra.ibge.gov.br/tabela/4709"

    assert [variable.id for variable in table.variables] == [93, 5936, 10605]
    assert table.variables[0].name == "População residente"
    assert table.variables[0].unit == "Pessoas"

    assert table.periodicity is not None
    assert table.periodicity.frequency == "anual"
    # The API sends these as numbers. I keep them as str to match periodos[].id
    # and the period labels a SIDRA path needs.
    assert table.periodicity.start == "2022"
    assert table.periodicity.end == "2022"


@respx.mock
async def test_metadata_reads_territorial_levels() -> None:
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v3/agregados/4709/metadados").mock(
        return_value=httpx.Response(200, json=load_fixture("agregados_metadata_4709.json"))
    )

    async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
        table = await AgregadosClient(http).metadata(4709)

    assert table.territorial_levels is not None
    # The query validator checks a requested level against exactly this list,
    # which the API does not sort.
    assert table.territorial_levels.all_codes() == ["N1", "N2", "N6", "N3"]
    assert table.classifications == []


@respx.mock
async def test_metadata_reads_classifications_and_their_categories() -> None:
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v3/agregados/1612/metadados").mock(
        return_value=httpx.Response(200, json=load_fixture("agregados_metadata_1612.json"))
    )

    async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
        table = await AgregadosClient(http).metadata(1612)

    assert len(table.classifications) == 1
    classification = table.classifications[0]
    assert classification.id == 81
    assert classification.name == "Produto das lavouras temporárias"
    # The first category is the aggregate; a query that omits it double counts.
    assert classification.categories[0].name == "Total"
    assert len(classification.categories) == 45


@respx.mock
async def test_surveys_lists_tables_per_survey() -> None:
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v3/agregados").mock(
        return_value=httpx.Response(200, json=SURVEYS)
    )

    async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
        surveys = await AgregadosClient(http).surveys()

    assert len(surveys) == 1
    assert surveys[0].id == "CD"
    assert [table.id for table in surveys[0].tables] == [4709, 4714]
