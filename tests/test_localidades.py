"""The Localidades client, including the ambiguous-name case."""

from __future__ import annotations

import httpx
import respx

from br_stats_agent.http import JsonHttpClient
from br_stats_agent.ibge.localidades import LocalidadesClient
from tests.conftest import SERVICODADOS_BASE_URL, load_fixture


def _municipality(
    code: int, name: str, state_id: int, acronym: str, state: str
) -> dict[str, object]:
    return {
        "id": code,
        "nome": name,
        "microrregiao": {
            "id": state_id * 1000,
            "nome": name,
            "mesorregiao": {
                "id": state_id * 100,
                "nome": name,
                "UF": {"id": state_id, "sigla": acronym, "nome": state},
            },
        },
    }


# "Bom Jesus" exists in several states, which becomes a clarification question.
BOM_JESUS = [
    _municipality(4302501, "Bom Jesus", 43, "RS", "Rio Grande do Sul"),
    _municipality(2202026, "Bom Jesus", 22, "PI", "Piauí"),
    _municipality(3108255, "Bom Jesus do Amparo", 31, "MG", "Minas Gerais"),
]


@respx.mock
async def test_municipality_lookup_by_code_flattens_the_state() -> None:
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v1/localidades/municipios/3509502").mock(
        return_value=httpx.Response(200, json=load_fixture("localidades_municipio_3509502.json"))
    )

    async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
        found = await LocalidadesClient(http).municipality(3509502)

    assert found is not None
    assert found.id == 3509502
    assert found.name == "Campinas"
    assert found.state_acronym == "SP"
    assert found.label() == "Campinas (SP)"


@respx.mock
async def test_an_unknown_municipality_code_returns_none() -> None:
    # The API answers an unknown code with 200 and an empty list.
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v1/localidades/municipios/9999999").mock(
        return_value=httpx.Response(200, json=[])
    )

    async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
        found = await LocalidadesClient(http).municipality(9999999)

    assert found is None


@respx.mock
async def test_find_municipalities_ignores_case_and_accents() -> None:
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v1/localidades/municipios").mock(
        return_value=httpx.Response(200, json=BOM_JESUS)
    )

    async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
        found = await LocalidadesClient(http).find_municipalities("  BOM JESUS ")

    # An exact normalized match: "Bom Jesus do Amparo" is a different name.
    assert [item.label() for item in found] == ["Bom Jesus (RS)", "Bom Jesus (PI)"]


@respx.mock
async def test_states_reads_the_region() -> None:
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v1/localidades/estados").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": 26,
                    "sigla": "PE",
                    "nome": "Pernambuco",
                    "regiao": {"id": 2, "sigla": "NE", "nome": "Nordeste"},
                }
            ],
        )
    )

    async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
        states = await LocalidadesClient(http).states()

    assert states[0].acronym == "PE"
    assert states[0].region is not None
    assert states[0].region.name == "Nordeste"


@respx.mock
async def test_a_municipality_without_a_microregion_still_has_its_state() -> None:
    respx.get(f"{SERVICODADOS_BASE_URL}/api/v1/localidades/municipios/5101837").mock(
        return_value=httpx.Response(200, json=load_fixture("localidades_municipio_5101837.json"))
    )

    async with JsonHttpClient(SERVICODADOS_BASE_URL) as http:
        found = await LocalidadesClient(http).municipality(5101837)

    assert found is not None
    assert found.microregion is None
    assert found.label() == "Boa Esperança do Norte (MT)"
