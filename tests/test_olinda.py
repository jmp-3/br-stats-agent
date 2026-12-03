"""The Olinda client for the annual Focus expectations."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import httpx
import respx

from br_stats_agent.bcb.olinda import OlindaClient
from br_stats_agent.http import JsonHttpClient
from tests.conftest import OLINDA_BASE_URL, load_fixture

ANNUAL = f"{OLINDA_BASE_URL}/olinda/servico/Expectativas/versao/v1/odata/ExpectativasMercadoAnuais"


@respx.mock
async def test_the_filter_is_sent_with_spaces_as_percent_20() -> None:
    route = respx.get(ANNUAL).mock(
        return_value=httpx.Response(200, json=load_fixture("olinda_ipca_2025-03-14.json"))
    )

    async with JsonHttpClient(OLINDA_BASE_URL) as http:
        await OlindaClient(http).annual_expectations("IPCA", date(2025, 3, 14))

    query = route.calls.last.request.url.query.decode()
    # Olinda answers "+" with HTTP 400.
    assert "+" not in query
    assert "Indicador%20eq%20'IPCA'%20and%20Data%20eq%20'2025-03-14'" in query


@respx.mock
async def test_collection_date_and_reference_year_are_separate() -> None:
    respx.get(ANNUAL).mock(
        return_value=httpx.Response(200, json=load_fixture("olinda_ipca_2025-03-14.json"))
    )

    async with JsonHttpClient(OLINDA_BASE_URL) as http:
        rows = await OlindaClient(http).annual_expectations("IPCA", date(2025, 3, 14))

    assert {row.collection_date for row in rows} == {date(2025, 3, 14)}
    assert sorted({row.reference_year for row in rows}) == [2025, 2026, 2027, 2028, 2029]
    # One row per target year and calculation base.
    assert len(rows) == 10


@respx.mock
async def test_statistics_are_decimals() -> None:
    respx.get(ANNUAL).mock(
        return_value=httpx.Response(200, json=load_fixture("olinda_ipca_2025-03-14.json"))
    )

    async with JsonHttpClient(OLINDA_BASE_URL) as http:
        rows = await OlindaClient(http).annual_expectations("IPCA", date(2025, 3, 14))

    for_2025 = next(r for r in rows if r.reference_year == 2025 and r.calculation_base == 1)
    assert for_2025.indicator == "IPCA"
    assert for_2025.median == Decimal("5.678")
    assert for_2025.mean == Decimal("5.662")
    assert for_2025.minimum == Decimal("4.35")
    assert for_2025.maximum == Decimal("7.0107")
    assert for_2025.respondents == 117


@respx.mock
async def test_a_day_with_no_survey_is_an_empty_list() -> None:
    respx.get(ANNUAL).mock(
        return_value=httpx.Response(200, json=load_fixture("olinda_ipca_2025-03-15.json"))
    )

    async with JsonHttpClient(OLINDA_BASE_URL) as http:
        assert await OlindaClient(http).annual_expectations("IPCA", date(2025, 3, 15)) == []
