"""Agregados v3 metadata API (servicodados.ibge.gov.br/api/v3/agregados).

Attribute names are English; the wire format's Portuguese keys stay as aliases,
so the models read as code and still parse the API verbatim.

The API answers a table id that does not exist with HTTP 500 and the same body as a
real outage. No client can tell those apart, so a table id should come from
`surveys()` before it is passed to `metadata()` or `periods()`.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from br_stats_agent.http import JsonHttpClient

_BASE = "/api/v3/agregados"


class _ApiModel(BaseModel):
    """Base for every Agregados response model.

    The API mixes types for the same kind of field: `periodicidade.inicio` is
    the number 2022, `periodos[].id` the string "2022". A SIDRA path needs
    strings, so I coerce once here instead of at each use.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore", coerce_numbers_to_str=True)


class TableSummary(_ApiModel):
    id: int
    name: str = Field(alias="nome")


class Survey(_ApiModel):
    """A survey (pesquisa) and the tables it publishes."""

    id: str
    name: str = Field(alias="nome")
    tables: list[TableSummary] = Field(default_factory=list, alias="agregados")


class Variable(_ApiModel):
    id: int
    name: str = Field(alias="nome")
    unit: str | None = Field(default=None, alias="unidade")
    summarization: list[str] = Field(default_factory=list, alias="sumarizacao")


class Category(_ApiModel):
    id: int
    name: str = Field(alias="nome")
    unit: str | None = Field(default=None, alias="unidade")
    level: int | None = Field(default=None, alias="nivel")


class Classification(_ApiModel):
    id: int
    name: str = Field(alias="nome")
    categories: list[Category] = Field(default_factory=list, alias="categorias")


class Periodicity(_ApiModel):
    frequency: str | None = Field(default=None, alias="frequencia")
    start: str | None = Field(default=None, alias="inicio")
    end: str | None = Field(default=None, alias="fim")


class TerritorialLevels(_ApiModel):
    """SIDRA level codes ("N1", "N3", "N6") the table can be queried at."""

    administrative: list[str] = Field(default_factory=list, alias="Administrativo")
    special: list[str] = Field(default_factory=list, alias="Especial")
    ibge: list[str] = Field(default_factory=list, alias="IBGE")

    def all_codes(self) -> list[str]:
        return [*self.administrative, *self.special, *self.ibge]


class TableMetadata(_ApiModel):
    id: int
    name: str = Field(alias="nome")
    url: str | None = Field(default=None, alias="URL")
    survey: str | None = Field(default=None, alias="pesquisa")
    subject: str | None = Field(default=None, alias="assunto")
    periodicity: Periodicity | None = Field(default=None, alias="periodicidade")
    territorial_levels: TerritorialLevels | None = Field(default=None, alias="nivelTerritorial")
    variables: list[Variable] = Field(default_factory=list, alias="variaveis")
    classifications: list[Classification] = Field(default_factory=list, alias="classificacoes")


class Period(_ApiModel):
    id: str
    modified: str | None = Field(default=None, alias="modificacao")


class AgregadosClient:
    """Reads table metadata: what exists, and what a valid query looks like."""

    def __init__(self, http: JsonHttpClient) -> None:
        self._http = http

    async def surveys(self, *, use_cache: bool = True) -> list[Survey]:
        """Every survey with its tables. One call returns the whole catalogue."""
        payload = await self._http.get_json(_BASE, use_cache=use_cache)
        return [Survey.model_validate(item) for item in payload]

    async def metadata(self, table_id: int | str, *, use_cache: bool = True) -> TableMetadata:
        payload = await self._http.get_json(f"{_BASE}/{table_id}/metadados", use_cache=use_cache)
        return TableMetadata.model_validate(payload)

    async def periods(self, table_id: int | str, *, use_cache: bool = True) -> list[Period]:
        payload = await self._http.get_json(f"{_BASE}/{table_id}/periodos", use_cache=use_cache)
        return [Period.model_validate(item) for item in payload]
