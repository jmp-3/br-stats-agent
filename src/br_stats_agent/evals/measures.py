"""What the question generator may ask of each table and series, and how to say it.

A measure is one variable of a scope table, one SGS series or one Focus indicator, with
the Portuguese noun a question uses for it. Most variables are left out on purpose:
coefficients of variation and shares of a total make poor questions, and table 5938
alone has 46.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

Category = Literal[
    "single_value",
    "comparison",
    "ranking",
    "change",
    "focus",
    "ambiguous_place",
    "not_available",
    "out_of_scope",
]
CATEGORIES: tuple[Category, ...] = (
    "single_value",
    "comparison",
    "ranking",
    "change",
    "focus",
    "ambiguous_place",
    "not_available",
    "out_of_scope",
)

# level: a quantity. A change is a difference in its unit and a percent change.
# rate: already a percentage. A change or comparison is a difference in points.
# index: a number index, asked about only as the change accumulated over a calendar year.
Kind = Literal["level", "rate", "index"]

_STANDARD: frozenset[Category] = frozenset({"single_value", "comparison", "ranking", "change"})


def _categories(*names: Category) -> frozenset[Category]:
    return frozenset(names)


@dataclass(frozen=True)
class SidraMeasure:
    """One variable of a SIDRA table.

    `noun` has no article and may hold "{category}", filled from `category_labels`.
    `levels` are the SIDRA level codes questions use. A comparison or ranking needs a
    level below the country, and an ambiguous place needs municipalities.
    `period_phrase` replaces the usual "em 2022" wording.
    """

    table: int
    variable: int
    noun: str
    feminine: bool
    levels: tuple[str, ...]
    categories: frozenset[Category]
    kind: Kind = "level"
    classification: int | None = None
    category_labels: Mapping[int, str] = field(default_factory=dict)
    period_phrase: str | None = None

    @property
    def national(self) -> bool:
        return self.levels == ("n1",)


@dataclass(frozen=True)
class SgsMeasure:
    """One SGS series, asked about only as a single value on one day."""

    code: int
    noun: str
    feminine: bool
    unit: str
    first_day: date


@dataclass(frozen=True)
class FocusMeasure:
    """One Focus indicator. `phrase` names the target, with "{year}" for the target year."""

    indicator: str
    phrase: str
    unit: str


SIDRA_MEASURES: tuple[SidraMeasure, ...] = (
    SidraMeasure(
        4709,
        93,
        "população residente",
        feminine=True,
        levels=("n3", "n6"),
        categories=_categories("single_value", "comparison", "ranking", "ambiguous_place"),
        period_phrase="no Censo {year}",
    ),
    SidraMeasure(
        6579,
        9324,
        "população residente estimada",
        feminine=True,
        levels=("n3", "n6"),
        categories=_STANDARD | {"ambiguous_place"},
    ),
    SidraMeasure(
        5938,
        37,
        "PIB a preços correntes",
        feminine=False,
        levels=("n1", "n3", "n6"),
        categories=_STANDARD | {"ambiguous_place", "not_available"},
    ),
    SidraMeasure(
        4099,
        4099,
        "taxa de desocupação",
        feminine=True,
        levels=("n1", "n3"),
        categories=_STANDARD | {"not_available"},
        kind="rate",
    ),
    SidraMeasure(
        1612,
        214,
        "quantidade produzida de {category}",
        feminine=True,
        levels=("n1", "n3"),
        categories=_STANDARD | {"not_available"},
        classification=81,
        category_labels={
            2713: "soja",
            2711: "milho",
            2696: "cana-de-açúcar",
            2702: "feijão",
            2692: "arroz",
            2708: "mandioca",
            2716: "trigo",
            2689: "algodão herbáceo",
        },
    ),
    SidraMeasure(
        1737,
        63,
        "variação mensal do IPCA",
        feminine=True,
        levels=("n1",),
        categories=_categories("single_value", "not_available"),
        kind="rate",
    ),
    SidraMeasure(
        1737,
        2265,
        "variação do IPCA acumulada em 12 meses",
        feminine=True,
        levels=("n1",),
        categories=_categories("single_value"),
        kind="rate",
    ),
    SidraMeasure(
        1737,
        2266,
        "IPCA",
        feminine=False,
        levels=("n1",),
        categories=_categories("change"),
        kind="index",
    ),
    SidraMeasure(
        5932,
        6561,
        "variação {category} em relação ao mesmo trimestre do ano anterior",
        feminine=True,
        levels=("n1",),
        categories=_categories("single_value", "not_available"),
        kind="rate",
        classification=11255,
        category_labels={
            90707: "do PIB",
            90687: "da agropecuária",
            90691: "da indústria",
            90696: "dos serviços",
        },
    ),
    SidraMeasure(
        1846,
        585,
        "PIB a preços correntes",
        feminine=False,
        levels=("n1",),
        categories=_categories("single_value", "change", "not_available"),
        classification=11255,
        category_labels={90707: "PIB a preços de mercado"},
    ),
)

SGS_MEASURES: tuple[SgsMeasure, ...] = (
    SgsMeasure(432, "meta da taxa Selic", feminine=True, unit="% a.a.", first_day=date(2015, 1, 1)),
    SgsMeasure(
        1,
        "taxa de câmbio do dólar para venda",
        feminine=True,
        unit="R$/US$",
        first_day=date(2015, 1, 1),
    ),
    SgsMeasure(
        10813,
        "taxa de câmbio do dólar para compra",
        feminine=True,
        unit="R$/US$",
        first_day=date(2015, 1, 1),
    ),
)

FOCUS_MEASURES: tuple[FocusMeasure, ...] = (
    FocusMeasure("IPCA", "o IPCA de {year}", unit="%"),
    FocusMeasure("Selic", "a Selic no fim de {year}", unit="% a.a."),
    FocusMeasure("Câmbio", "o dólar no fim de {year}", unit="R$/US$"),
    FocusMeasure("PIB Total", "o crescimento do PIB em {year}", unit="%"),
)
