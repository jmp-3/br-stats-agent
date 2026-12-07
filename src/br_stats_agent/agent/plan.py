"""What the router and the planner return. The LLM fills these; code checks and runs them."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Operation = Literal["value", "compare", "rank_highest", "rank_lowest", "change", "accumulate"]


class Route(BaseModel):
    """Where a question goes."""

    destination: Literal["ibge", "bcb", "out_of_scope"] = Field(
        description="ibge for IBGE statistics of Brasil, its states or its municipalities, "
        "bcb for Banco Central series and Focus expectations, out_of_scope for advice, "
        "forecasts, opinions and other institutions"
    )


class QueryPlan(BaseModel):
    """One request for data, and what to compute from it."""

    answerable: bool = Field(
        default=True,
        description="false when no candidate measures what the question asks about",
    )
    source: Literal["sidra", "sgs", "focus"]
    operation: Operation = Field(
        description="value: one number per place and period. compare: the same period in "
        "two places. rank_highest or rank_lowest: the first of several places. change: "
        "one place in two periods. accumulate: the change of a number index over a year."
    )
    table: int | None = Field(default=None, description="SIDRA table id")
    variable: int | None = Field(default=None, description="SIDRA variable id")
    classification: int | None = Field(default=None, description="SIDRA classification id")
    category: int | None = Field(default=None, description="SIDRA category id")
    level: Literal["n1", "n3", "n6"] | None = Field(
        default=None, description="n1 Brasil, n3 state, n6 municipality"
    )
    places: list[str] = Field(
        default_factory=list,
        description="Place names as the question writes them, with the state of a "
        'municipality if given: "Bahia", "Campinas (SP)". Empty for Brasil.',
    )
    within: str | None = Field(
        default=None,
        description="For a ranking: the region whose states are ranked (Norte, Nordeste, "
        "Sudeste, Sul, Centro-Oeste) or the state whose municipalities are ranked",
    )
    top: int | None = Field(
        default=None, description='For a ranking: how many places it asks for, 5 in "os 5 maiores"'
    )
    periods: list[str] = Field(
        default_factory=list,
        description='SIDRA period ids: "2022" for a year, "202403" for March 2024 in a '
        'monthly table, "202402" for the 2nd quarter of 2024 in a quarterly table. For '
        "accumulate, only the year.",
    )
    series: int | None = Field(default=None, description="SGS series code")
    day: str | None = Field(default=None, description="SGS date, YYYY-MM-DD")
    indicator: str | None = Field(default=None, description="Focus indicator")
    collection_date: str | None = Field(default=None, description="Focus collection date")
    target_year: int | None = Field(default=None, description="Focus target year")
