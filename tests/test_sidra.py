"""The SIDRA values client: query building, parsing and error handling."""

from __future__ import annotations

from decimal import Decimal

import httpx
import pytest
import respx

from br_stats_agent.http import ApiError, ApiUnavailableError, JsonHttpClient
from br_stats_agent.ibge.sidra import SidraClient, SidraError, SidraQuery, parse_values
from tests.conftest import SIDRA_BASE_URL, load_fixture


def _client(**kwargs: object) -> JsonHttpClient:
    # retry_initial_wait=0 so a retry test does not sleep.
    defaults: dict[str, object] = {"retry_initial_wait": 0.0, "retry_max_wait": 0.0}
    defaults.update(kwargs)
    return JsonHttpClient(SIDRA_BASE_URL, **defaults)  # type: ignore[arg-type]


def test_path_puts_the_query_in_sidra_order() -> None:
    query = SidraQuery(
        table="4709",
        territorial_level="n6",
        locations="3509502",
        variables=["93"],
        periods=["2022"],
    )
    assert query.path() == "/values/t/4709/n6/3509502/v/93/p/2022"


def test_path_appends_classifications_in_a_stable_order() -> None:
    query = SidraQuery(
        table="1612",
        territorial_level="n3",
        locations="35,41",
        variables=["214", "215"],
        periods=["2023", "2024"],
        classifications={"81": ["2692"], "48": ["0"]},
    )
    assert query.path() == ("/values/t/1612/n3/35,41/v/214,215/p/2023,2024/c48/0/c81/2692")


def test_path_rejects_an_empty_query() -> None:
    with pytest.raises(ValueError, match="at least one variable"):
        SidraQuery("4709", "n6", "3509502", [], ["2022"]).path()
    with pytest.raises(ValueError, match="at least one period"):
        SidraQuery("4709", "n6", "3509502", ["93"], []).path()


def test_parse_values_reads_value_unit_and_dimensions() -> None:
    rows = parse_values(load_fixture("sidra_values_4709_campinas.json"))

    assert len(rows) == 1
    first = rows[0]
    assert first.value == Decimal("1139047")
    assert first.unit == "Pessoas"
    assert first.missing_reason is None

    municipality = first.dimension("Município")
    assert municipality is not None
    assert municipality.code == "3509502"
    assert municipality.name == "Campinas (SP)"

    variable = first.dimension("Variável")
    assert variable is not None
    assert variable.code == "93"


def test_parse_values_keeps_dimensions_in_d1_d2_d3_order() -> None:
    rows = parse_values(load_fixture("sidra_values_4709_campinas.json"))
    labels = [dimension.label for dimension in rows[0].dimensions]
    assert labels == ["Município", "Variável", "Ano"]


# Inline, not a fixture: a published series contains no markers, so recording one
# would never produce these cases.
@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("-", "zero, or rounded to zero"),
        ("..", "not applicable"),
        ("...", "not available"),
        ("X", "withheld to avoid identifying the informant"),
    ],
)
def test_parse_values_turns_a_marker_into_a_reason_not_a_number(raw: str, reason: str) -> None:
    payload = [
        {"V": "Valor", "MN": "Unidade de Medida", "D1C": "Município (Código)", "D1N": "Município"},
        {"V": raw, "MN": "Pessoas", "D1C": "3509502", "D1N": "Campinas (SP)"},
    ]

    row = parse_values(payload)[0]

    assert row.value is None
    assert row.raw_value == raw
    assert row.missing_reason == reason


def test_parse_values_flags_a_value_it_cannot_read() -> None:
    payload = [
        {"V": "Valor", "D1C": "Município (Código)", "D1N": "Município"},
        {"V": "not a number", "D1C": "3509502", "D1N": "Campinas (SP)"},
    ]

    row = parse_values(payload)[0]

    assert row.value is None
    assert row.missing_reason == "unrecognized value 'not a number'"


def test_parse_values_returns_no_rows_for_a_header_alone() -> None:
    # SIDRA's answer for a period the table does not have.
    header = load_fixture("sidra_values_4709_campinas.json")[0]
    assert parse_values([header]) == []


def test_parse_values_rejects_a_payload_that_is_not_a_list() -> None:
    with pytest.raises(ApiError, match="unexpected SIDRA payload") as caught:
        parse_values({"message": "not a list"})
    assert not isinstance(caught.value, SidraError)


@respx.mock
async def test_a_400_is_a_rejection_carrying_sidras_reason() -> None:
    reason = "Parâmetro V (Variável) com código 999999 inexistente na tabela"
    route = respx.get(f"{SIDRA_BASE_URL}/values/t/4709/n6/3509502/v/999999/p/2022").mock(
        return_value=httpx.Response(400, text=reason)
    )
    query = SidraQuery("4709", "n6", "3509502", ["999999"], ["2022"])

    async with _client(max_attempts=4) as http:
        with pytest.raises(SidraError) as caught:
            await SidraClient(http).values(query)

    assert caught.value.status_code == 400
    assert caught.value.detail == reason
    assert route.call_count == 1


@respx.mock
async def test_values_fetches_and_parses() -> None:
    route = respx.get(f"{SIDRA_BASE_URL}/values/t/4709/n6/3509502/v/93/p/2022").mock(
        return_value=httpx.Response(200, json=load_fixture("sidra_values_4709_campinas.json"))
    )
    query = SidraQuery("4709", "n6", "3509502", ["93"], ["2022"])

    async with _client() as http:
        rows = await SidraClient(http).values(query)

    assert route.called
    assert rows[0].value == Decimal("1139047")


@respx.mock
async def test_a_503_is_retried_and_then_succeeds() -> None:
    route = respx.get(f"{SIDRA_BASE_URL}/values/t/4709/n6/3509502/v/93/p/2022").mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(200, json=load_fixture("sidra_values_4709_campinas.json")),
        ]
    )
    query = SidraQuery("4709", "n6", "3509502", ["93"], ["2022"])

    async with _client(max_attempts=3) as http:
        rows = await SidraClient(http).values(query)

    assert route.call_count == 2
    assert rows[0].value == Decimal("1139047")


@respx.mock
async def test_a_persistent_503_raises_api_unavailable() -> None:
    route = respx.get(f"{SIDRA_BASE_URL}/values/t/4709/n6/3509502/v/93/p/2022").mock(
        return_value=httpx.Response(503)
    )
    query = SidraQuery("4709", "n6", "3509502", ["93"], ["2022"])

    async with _client(max_attempts=2) as http:
        with pytest.raises(ApiUnavailableError):
            await SidraClient(http).values(query)

    assert route.call_count == 2


@respx.mock
async def test_a_404_is_not_retried() -> None:
    route = respx.get(f"{SIDRA_BASE_URL}/values/t/4709/n6/3509502/v/93/p/2022").mock(
        return_value=httpx.Response(404, text="not found")
    )
    query = SidraQuery("4709", "n6", "3509502", ["93"], ["2022"])

    async with _client(max_attempts=4) as http:
        with pytest.raises(ApiError) as caught:
            await SidraClient(http).values(query)

    assert caught.value.status_code == 404
    assert not isinstance(caught.value, SidraError)
    assert route.call_count == 1
