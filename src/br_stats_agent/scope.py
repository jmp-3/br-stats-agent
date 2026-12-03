"""The scope, read from the scope.yaml that ships with the package."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _ScopeModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScopeTable(_ScopeModel):
    id: int
    topic: str


class ScopeSurvey(_ScopeModel):
    """A SIDRA survey whose active tables are all in scope."""

    id: str
    topic: str


class ScopeSeries(_ScopeModel):
    code: int
    topic: str
    name: str
    frequency: Literal["daily", "monthly"]


class Scope(_ScopeModel):
    ibge_surveys: list[ScopeSurvey] = Field(default_factory=list)
    ibge_tables: list[ScopeTable]
    sgs_series: list[ScopeSeries]
    focus_indicators: list[str]

    def table_ids(self) -> list[int]:
        return [table.id for table in self.ibge_tables]

    def survey_ids(self) -> list[str]:
        return [survey.id for survey in self.ibge_surveys]


def parse_scope(text: str) -> Scope:
    return Scope.model_validate(yaml.safe_load(text))


@lru_cache(maxsize=1)
def load_scope() -> Scope:
    return parse_scope(files("br_stats_agent").joinpath("scope.yaml").read_text(encoding="utf-8"))
