"""SGS time series API (api.bcb.gov.br/dados/serie).

SGS refuses a query on a daily series that spans more than 10 years, with HTTP
406. A query with no dates gets the same answer. So every range query is split
into windows of at most 10 years.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation

from br_stats_agent.http import ApiError, JsonHttpClient, JsonValue

MAX_WINDOW_YEARS = 10

_DATE_FORMAT = "%d/%m/%Y"

# SGS answers a window with no observations with HTTP 404 and this text in a
# JSON body. An unknown series is also 404, with a plain-text body.
_NO_VALUES_MARKER = "Value(s) not found"


@dataclass(frozen=True)
class SgsObservation:
    """One observation. I use Decimal, not float, so values compare exactly."""

    date: date
    value: Decimal


def add_years(day: date, years: int) -> date:
    """The same calendar day `years` later. 29 February becomes 28 February."""
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


def windows(start: date, end: date) -> list[tuple[date, date]]:
    """Split `start..end` into contiguous windows SGS accepts.

    Both ends are inclusive. SGS accepts a window from a date to the same date ten
    years later, and refuses one day more.
    """
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    result: list[tuple[date, date]] = []
    cursor = start
    while cursor <= end:
        stop = min(add_years(cursor, MAX_WINDOW_YEARS), end)
        result.append((cursor, stop))
        cursor = stop + timedelta(days=1)
    return result


def parse_observations(payload: JsonValue) -> list[SgsObservation]:
    if not isinstance(payload, list):
        raise ApiError(f"unexpected SGS payload: {payload!r:.200}")
    observations: list[SgsObservation] = []
    for row in payload:
        raw_date, raw_value = row["data"], row["valor"]
        try:
            value = Decimal(raw_value)
        except InvalidOperation as exc:
            raise ApiError(f"SGS sent a value that is not a number: {raw_value!r}") from exc
        observations.append(SgsObservation(datetime.strptime(raw_date, _DATE_FORMAT).date(), value))
    return observations


class SgsClient:
    """Reads Banco Central time series by their SGS code."""

    def __init__(self, http: JsonHttpClient) -> None:
        self._http = http

    async def series(
        self, code: int, start: date, end: date, *, use_cache: bool = True
    ) -> list[SgsObservation]:
        """Every observation from `start` to `end`, both inclusive, in date order.

        A range with no observations returns an empty list. For a monthly series,
        SGS also returns the month that contains `start`, dated the first of
        that month. Two windows can then return the same month, and I keep it
        once.
        """
        by_date: dict[date, SgsObservation] = {}
        for window_start, window_end in windows(start, end):
            params = {
                "formato": "json",
                "dataInicial": window_start.strftime(_DATE_FORMAT),
                "dataFinal": window_end.strftime(_DATE_FORMAT),
            }
            try:
                payload = await self._http.get_json(_series_path(code), params, use_cache=use_cache)
            except ApiError as exc:
                if exc.status_code == 404 and _NO_VALUES_MARKER in (exc.detail or ""):
                    continue
                raise
            for observation in parse_observations(payload):
                by_date.setdefault(observation.date, observation)
        return sorted(by_date.values(), key=lambda observation: observation.date)

    async def latest(
        self, code: int, count: int, *, use_cache: bool = True
    ) -> list[SgsObservation]:
        """The last `count` observations of the series."""
        payload = await self._http.get_json(
            f"{_series_path(code)}/ultimos/{count}", {"formato": "json"}, use_cache=use_cache
        )
        return parse_observations(payload)


def _series_path(code: int) -> str:
    return f"/dados/serie/bcdata.sgs.{code}/dados"
