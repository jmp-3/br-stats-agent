"""Localidades v1 API (servicodados.ibge.gov.br/api/v1/localidades)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from br_stats_agent.http import JsonHttpClient
from br_stats_agent.text import normalize

_BASE = "/api/v1/localidades"


class _ApiModel(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class Region(_ApiModel):
    id: int
    acronym: str = Field(alias="sigla")
    name: str = Field(alias="nome")


class State(_ApiModel):
    id: int
    acronym: str = Field(alias="sigla")
    name: str = Field(alias="nome")
    region: Region | None = Field(default=None, alias="regiao")


class _StateRef(_ApiModel):
    id: int
    acronym: str = Field(alias="sigla")
    name: str = Field(alias="nome")


class _Mesoregion(_ApiModel):
    state: _StateRef | None = Field(default=None, alias="UF")


class _Microregion(_ApiModel):
    mesoregion: _Mesoregion | None = Field(default=None, alias="mesorregiao")


class _IntermediateRegion(_ApiModel):
    state: _StateRef | None = Field(default=None, alias="UF")


class _ImmediateRegion(_ApiModel):
    intermediate_region: _IntermediateRegion | None = Field(
        default=None, alias="regiao-intermediaria"
    )


class Municipality(_ApiModel):
    """A municipality. The state arrives nested; `state` flattens it.

    I read the state from the immediate region first. Every municipality has
    one. Some have no microregion: Boa Esperança do Norte (MT) arrives with
    `microrregiao` null.
    """

    id: int
    name: str = Field(alias="nome")
    microregion: _Microregion | None = Field(default=None, alias="microrregiao")
    immediate_region: _ImmediateRegion | None = Field(default=None, alias="regiao-imediata")

    @property
    def state(self) -> _StateRef | None:
        immediate = self.immediate_region
        if immediate is not None and immediate.intermediate_region is not None:
            return immediate.intermediate_region.state
        if self.microregion is None or self.microregion.mesoregion is None:
            return None
        return self.microregion.mesoregion.state

    @property
    def state_acronym(self) -> str | None:
        state = self.state
        return state.acronym if state is not None else None

    @property
    def normalized_name(self) -> str:
        return normalize(self.name)

    def label(self) -> str:
        """The name with its state acronym, such as "Campinas (SP)"."""
        acronym = self.state_acronym
        return f"{self.name} ({acronym})" if acronym else self.name


class LocalidadesClient:
    """Resolves states and municipalities to IBGE codes."""

    def __init__(self, http: JsonHttpClient) -> None:
        self._http = http

    async def states(self, *, use_cache: bool = True) -> list[State]:
        payload = await self._http.get_json(f"{_BASE}/estados", use_cache=use_cache)
        return [State.model_validate(item) for item in payload]

    async def municipalities(self, *, use_cache: bool = True) -> list[Municipality]:
        """All ~5,570 municipalities in one call."""
        payload = await self._http.get_json(f"{_BASE}/municipios", use_cache=use_cache)
        return [Municipality.model_validate(item) for item in payload]

    async def municipality(
        self, municipality_id: int | str, *, use_cache: bool = True
    ) -> Municipality | None:
        """The municipality with this code, or None. The API sends [] for an unknown code."""
        payload = await self._http.get_json(
            f"{_BASE}/municipios/{municipality_id}", use_cache=use_cache
        )
        if payload == []:
            return None
        return Municipality.model_validate(payload)

    async def find_municipalities(self, name: str, *, use_cache: bool = True) -> list[Municipality]:
        """Every municipality whose name matches, ignoring case and accents.

        More than one result is the normal case for names like "Bom Jesus",
        which the agent turns into a clarification question.
        """
        target = normalize(name)
        return [
            municipality
            for municipality in await self.municipalities(use_cache=use_cache)
            if municipality.normalized_name == target
        ]
