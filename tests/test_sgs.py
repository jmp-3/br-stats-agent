"""The SGS client: date windows, parsing and SGS's error answers."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import httpx
import pytest
import respx

from br_stats_agent.bcb.sgs import SgsClient, SgsObservation, add_years, windows
from br_stats_agent.http import ApiError, ApiUnavailableError, JsonHttpClient
from tests.conftest import BCB_API_BASE_URL, load_fixture, load_text

SERIES_1 = f"{BCB_API_BASE_URL}/dados/serie/bcdata.sgs.1/dados"
SERIES_433 = f"{BCB_API_BASE_URL}/dados/serie/bcdata.sgs.433/dados"


def _client(**kwargs: object) -> JsonHttpClient:
    defaults: dict[str, object] = {"retry_initial_wait": 0.0, "retry_max_wait": 0.0}
    defaults.update(kwargs)
    return JsonHttpClient(BCB_API_BASE_URL, **defaults)  # type: ignore[arg-type]


def test_a_short_range_is_one_window() -> None:
    assert windows(date(2024, 1, 2), date(2024, 1, 5)) == [(date(2024, 1, 2), date(2024, 1, 5))]


def test_a_single_day_is_one_window() -> None:
    assert windows(date(2024, 1, 2), date(2024, 1, 2)) == [(date(2024, 1, 2), date(2024, 1, 2))]


def test_exactly_ten_years_is_one_window() -> None:
    # SGS accepts 01/01/2010 to 01/01/2020.
    assert windows(date(2010, 1, 1), date(2020, 1, 1)) == [(date(2010, 1, 1), date(2020, 1, 1))]


def test_one_day_past_ten_years_is_two_windows() -> None:
    # SGS refuses 01/01/2010 to 02/01/2020 with HTTP 406.
    assert windows(date(2010, 1, 1), date(2020, 1, 2)) == [
        (date(2010, 1, 1), date(2020, 1, 1)),
        (date(2020, 1, 2), date(2020, 1, 2)),
    ]


def test_a_window_from_29_february_ends_on_28_february() -> None:
    # SGS accepts 29/02/2012 to 28/02/2022 and refuses 01/03/2022.
    assert windows(date(2012, 2, 29), date(2022, 3, 1)) == [
        (date(2012, 2, 29), date(2022, 2, 28)),
        (date(2022, 3, 1), date(2022, 3, 1)),
    ]


def test_windows_cover_a_long_range_without_gaps_or_overlaps() -> None:
    start, end = date(1984, 11, 28), date(2026, 11, 27)
    result = windows(start, end)

    assert result[0][0] == start
    assert result[-1][1] == end
    for (_, previous_end), (next_start, _) in zip(result, result[1:], strict=False):
        assert next_start == previous_end + timedelta(days=1)
    for window_start, window_end in result:
        assert window_end <= add_years(window_start, 10)


def test_a_reversed_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="after end"):
        windows(date(2024, 1, 5), date(2024, 1, 2))


@respx.mock
async def test_series_parses_dates_and_decimal_values() -> None:
    route = respx.get(
        SERIES_1,
        params={"formato": "json", "dataInicial": "02/01/2024", "dataFinal": "05/01/2024"},
    ).mock(return_value=httpx.Response(200, json=load_fixture("sgs_1_2024-01-02_2024-01-05.json")))

    async with _client() as http:
        observations = await SgsClient(http).series(1, date(2024, 1, 2), date(2024, 1, 5))

    assert route.call_count == 1
    assert observations[0] == SgsObservation(date(2024, 1, 2), Decimal("4.8916"))
    assert [item.date.day for item in observations] == [2, 3, 4, 5]


@respx.mock
async def test_series_over_ten_years_requests_each_window_in_order() -> None:
    first = respx.get(
        SERIES_433,
        params={"formato": "json", "dataInicial": "01/01/2010", "dataFinal": "01/01/2020"},
    ).mock(
        return_value=httpx.Response(200, json=load_fixture("sgs_433_2010-01-01_2020-01-01.json"))
    )
    second = respx.get(
        SERIES_433,
        params={"formato": "json", "dataInicial": "02/01/2020", "dataFinal": "01/01/2021"},
    ).mock(
        return_value=httpx.Response(200, json=load_fixture("sgs_433_2020-01-02_2021-01-01.json"))
    )

    async with _client() as http:
        observations = await SgsClient(http).series(433, date(2010, 1, 1), date(2021, 1, 1))

    assert first.call_count == 1
    assert second.call_count == 1
    days = [item.date for item in observations]
    # Both windows contain January 2020, because SGS returns the month that
    # contains dataInicial. The result has 133 months, each once.
    assert days[0] == date(2010, 1, 1)
    assert days[-1] == date(2021, 1, 1)
    assert len(days) == len(set(days)) == 133
    assert days == sorted(days)


@respx.mock
async def test_a_range_with_no_observations_is_an_empty_list() -> None:
    # SGS answers a weekend with HTTP 404 and "Value(s) not found".
    respx.get(SERIES_1).mock(
        return_value=httpx.Response(404, text=load_text("sgs_1_no_values.json"))
    )

    async with _client() as http:
        assert await SgsClient(http).series(1, date(2024, 1, 6), date(2024, 1, 7)) == []


@respx.mock
async def test_an_unknown_series_raises() -> None:
    respx.get(f"{BCB_API_BASE_URL}/dados/serie/bcdata.sgs.99999999/dados").mock(
        return_value=httpx.Response(404, text=load_text("sgs_unknown_series.txt"))
    )

    async with _client() as http:
        with pytest.raises(ApiError) as caught:
            await SgsClient(http).series(99999999, date(2024, 1, 2), date(2024, 1, 5))

    assert caught.value.status_code == 404
    assert caught.value.detail is not None
    assert "A serie nao existe" in caught.value.detail


@respx.mock
async def test_a_406_is_not_retried() -> None:
    route = respx.get(SERIES_1).mock(
        return_value=httpx.Response(406, text=load_text("sgs_1_more_than_10_years.json"))
    )

    async with _client(max_attempts=4) as http:
        with pytest.raises(ApiError) as caught:
            await SgsClient(http).series(1, date(2010, 1, 1), date(2020, 1, 1))

    assert route.call_count == 1
    assert caught.value.status_code == 406
    assert not isinstance(caught.value, ApiUnavailableError)
    assert caught.value.detail is not None
    assert "no máximo, 10 anos" in caught.value.detail


@respx.mock
async def test_latest_reads_the_last_observations() -> None:
    respx.get(f"{BCB_API_BASE_URL}/dados/serie/bcdata.sgs.432/dados/ultimos/2").mock(
        return_value=httpx.Response(200, json=load_fixture("sgs_432_ultimos_2.json"))
    )

    async with _client() as http:
        observations = await SgsClient(http).latest(432, 2)

    assert len(observations) == 2
    assert all(isinstance(item.value, Decimal) for item in observations)
