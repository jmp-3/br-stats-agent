"""Olinda OData API for the Focus market expectations (olinda.bcb.gov.br).

Olinda rejects a `$filter` whose spaces are encoded as `+`, which is what httpx
does with `params`. So this module builds the query string itself, with `%20`.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from urllib.parse import quote, urlencode

from pydantic import BaseModel, ConfigDict, Field

from br_stats_agent.http import ApiError, JsonHttpClient

_EXPECTATIONS = "/olinda/servico/Expectativas/versao/v1/odata"


class AnnualExpectation(BaseModel):
    """The market's expectation, on one collection date, for one target year.

    `collection_date` is the day the survey was taken. `reference_year` is the
    year the forecast is about. A March 2025 answer for 2025 and a March 2025
    answer for 2026 share the first and differ in the second.

    Olinda sends one row per value of `calculation_base` (0 or 1), with
    different respondent counts. Its documentation does not define the field.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore", frozen=True)

    indicator: str = Field(alias="Indicador")
    indicator_detail: str | None = Field(default=None, alias="IndicadorDetalhe")
    collection_date: date = Field(alias="Data")
    reference_year: int = Field(alias="DataReferencia")
    # Olinda sends these as JSON numbers, which arrive as float. Pydantic turns a
    # float into Decimal through its shortest repr, and the API's values have
    # at most four decimal places, so no digits are lost.
    mean: Decimal | None = Field(default=None, alias="Media")
    median: Decimal | None = Field(default=None, alias="Mediana")
    standard_deviation: Decimal | None = Field(default=None, alias="DesvioPadrao")
    minimum: Decimal | None = Field(default=None, alias="Minimo")
    maximum: Decimal | None = Field(default=None, alias="Maximo")
    respondents: int | None = Field(default=None, alias="numeroRespondentes")
    calculation_base: int = Field(alias="baseCalculo")


def odata_query(params: dict[str, str]) -> str:
    """A query string with spaces as `%20` and quotes left readable."""
    return urlencode(params, quote_via=quote, safe="'")


def annual_expectations_path(indicator: str, collection_date: date) -> str:
    """The path of one indicator's annual expectations collected on one date."""
    # Single quotes delimit an OData string literal and are escaped by doubling.
    literal = indicator.replace("'", "''")
    query = odata_query(
        {
            "$filter": f"Indicador eq '{literal}' and Data eq '{collection_date.isoformat()}'",
            "$format": "json",
        }
    )
    return f"{_EXPECTATIONS}/ExpectativasMercadoAnuais?{query}"


class OlindaClient:
    """Reads the annual Focus expectations."""

    def __init__(self, http: JsonHttpClient) -> None:
        self._http = http

    async def annual_expectations(
        self, indicator: str, collection_date: date, *, use_cache: bool = True
    ) -> list[AnnualExpectation]:
        """Every expectation for `indicator` collected on `collection_date`.

        `indicator` is Olinda's Portuguese name, such as "IPCA", "Selic" or
        "PIB Total". An unknown name and a day with no survey both return an
        empty list.
        """
        payload = await self._http.get_json(
            annual_expectations_path(indicator, collection_date), use_cache=use_cache
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("value"), list):
            raise ApiError(f"unexpected Olinda payload: {payload!r:.200}")
        rows = [AnnualExpectation.model_validate(item) for item in payload["value"]]
        return sorted(
            rows,
            key=lambda row: (row.indicator_detail or "", row.reference_year, row.calculation_base),
        )
