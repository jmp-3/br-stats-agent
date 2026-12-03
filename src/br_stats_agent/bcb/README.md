# bcb

This bcb module contains the clients for the two Banco Central APIs the project reads
from.

`SgsClient` reads a time series by its SGS code, such as the dollar rate or the Selic
rate. `OlindaClient` reads the Focus survey, the market's annual forecasts. Both send
their requests through one `JsonHttpClient` from `http.py`, which applies the
timeouts, retries and response cache.

bcb module is structured in the following way:

    .../bcb
    ├── __init__.py
    ├── olinda.py
    ├── sgs.py
    └── README.md

Files:
- `sgs.py`: client for the SGS time series API (`api.bcb.gov.br`). Splits a date
  range into windows SGS accepts, fetches each, and parses every observation into a
  date and a `Decimal` value.
- `olinda.py`: client for the Focus expectations on the Olinda OData API
  (`olinda.bcb.gov.br`). Builds the `$filter` query string itself, fetches the
  annual expectations of one indicator on one collection date, and parses each row.

Classes and functions:
- `sgs.SgsClient`: `series(code, start, end)` reads a date range, and
  `latest(code, count)` reads the last observations.
- `sgs.SgsObservation`: one observation, a `date` and a `Decimal` `value`.
- `sgs.windows(start, end)`: the list of windows of at most 10 years that cover the
  range.
- `olinda.OlindaClient`: `annual_expectations(indicator, collection_date)` reads one
  Focus survey day.
- `olinda.AnnualExpectation`: one forecast, with `collection_date`, `reference_year`
  and the median, mean, minimum, maximum and respondent count.

## Series in scope

`scope.yaml` lists the series in version 1 scope. SGS has no metadata endpoint, so
the titles there come from [dadosabertos.bcb.gov.br](https://dadosabertos.bcb.gov.br).

| Code | Series | Frequency |
|---|---|---|
| 1 | Dólar americano (venda) | daily |
| 10813 | Dólar americano (compra) | daily |
| 432 | Meta Selic definida pelo Copom | daily |
| 11 | Taxa de juros - Selic | daily |

I use SGS series 1 and 10813 for the dollar instead of a PTAX client. They carry the
PTAX rates: on 2 January 2024 both SGS and the PTAX service give 4.8916 (venda) and
4.8910 (compra).

## SGS windows

SGS refuses a query on a daily series longer than 10 years, with HTTP 406. A query
with no dates gets the same refusal. `series()` therefore always sends dates, one
window at a time.

A window runs from a date to the same date ten years later, both inclusive. SGS accepts
01/01/2010 to 01/01/2020 and refuses 01/01/2010 to 02/01/2020. A window that starts on
29 February ends on 28 February. The next window starts the day after.

For a monthly series, SGS returns the month that contains the start date. Two
windows can then return the same month, and `series()` keeps it once.

SGS reports problems in three ways:

| Situation | SGS sends | This module returns |
|---|---|---|
| a range longer than 10 years, or no dates | HTTP 406 with a JSON reason | `ApiError`, not retried |
| a range with no observations, such as a weekend | HTTP 404, "Value(s) not found" | an empty list |
| a series code that does not exist | HTTP 404, "A serie nao existe!" | `ApiError` |

## Focus dates

A Focus row has two dates. `collection_date` (`Data`) is the day the survey was
taken. `reference_year` (`DataReferencia`) is the year the forecast is about. "In
March 2025, what IPCA did the market expect for 2025?" fixes both.

Olinda sends two rows for each target year, one for each value of
`calculation_base` (`baseCalculo`, 0 or 1). The two differ in respondent count. The
Olinda documentation does not define the field.

Olinda answers an unknown indicator and a day with no survey with HTTP 200 and an
empty list. It rejects a `$filter` whose spaces arrive as `+` with HTTP 400. httpx
encodes `params` that way, so `olinda.py` builds the query string with `%20`.

## Example Usage

```python
import asyncio
from datetime import date

from br_stats_agent.bcb.olinda import OlindaClient
from br_stats_agent.bcb.sgs import SgsClient
from br_stats_agent.http import JsonHttpClient


async def main() -> None:
    async with JsonHttpClient("https://api.bcb.gov.br") as bcb:
        # Twenty years of the dollar rate, fetched in two windows.
        dollar = await SgsClient(bcb).series(1, date(2005, 1, 3), date(2024, 12, 31))
        print(dollar[0].date, dollar[0].value)  # 2005-01-03 2.6682
        print(len(dollar))  # 5021

    async with JsonHttpClient("https://olinda.bcb.gov.br") as olinda:
        rows = await OlindaClient(olinda).annual_expectations("IPCA", date(2025, 3, 14))
        for row in rows:
            if row.calculation_base == 1:
                # 2025 5.678, then one line per year up to 2029
                print(row.reference_year, row.median)


asyncio.run(main())
```
