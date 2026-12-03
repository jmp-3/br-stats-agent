"""Portuguese wording of places, periods and dates in generated questions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

MONTHS = (
    "janeiro",
    "fevereiro",
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
)

# The article a state's name takes: "na Bahia", "no Pará", "em Pernambuco".
STATE_ARTICLES = {
    "AC": "o",
    "AL": "",
    "AP": "o",
    "AM": "o",
    "BA": "a",
    "CE": "o",
    "DF": "o",
    "ES": "o",
    "GO": "",
    "MA": "o",
    "MT": "",
    "MS": "",
    "MG": "",
    "PA": "o",
    "PB": "a",
    "PR": "o",
    "PE": "",
    "PI": "o",
    "RJ": "o",
    "RN": "o",
    "RS": "o",
    "RO": "",
    "RR": "",
    "SC": "",
    "SP": "",
    "SE": "",
    "TO": "o",
}

REGION_NAMES = {
    "N": "Norte",
    "NE": "Nordeste",
    "SE": "Sudeste",
    "S": "Sul",
    "CO": "Centro-Oeste",
}

_CONTRACTIONS = {
    ("em", "o"): "no",
    ("em", "a"): "na",
    ("de", "o"): "do",
    ("de", "a"): "da",
}


def contract(preposition: str, article: str) -> str:
    return _CONTRACTIONS.get((preposition, article), preposition)


@dataclass(frozen=True)
class Place:
    """A place a SIDRA query can name.

    `state` is the acronym of a municipality's state, or of the state itself.
    `region` is the acronym of a state's region. `ambiguous` marks a municipality
    whose name exists in another state too.
    """

    level: str
    code: str
    name: str
    article: str = ""
    state: str | None = None
    region: str | None = None
    ambiguous: bool = False

    @property
    def label(self) -> str:
        if self.level == "n6" and self.state:
            return f"{self.name} ({self.state})"
        return self.name

    def in_(self) -> str:
        return f"{contract('em', self.article)} {self.label}"

    def of(self) -> str:
        return f"{contract('de', self.article)} {self.label}"


BRAZIL = Place("n1", "1", "Brasil", article="o")


def subject(noun: str, *, feminine: bool) -> str:
    return f"{'a' if feminine else 'o'} {noun}"


def period_name(period: str, frequency: str) -> str:
    """A SIDRA period id as a noun phrase: "2024", "março de 2024", "o 2º trimestre de 2024"."""
    year = period[:4]
    if frequency == "mensal":
        return f"{MONTHS[int(period[4:]) - 1]} de {year}"
    if frequency == "trimestral":
        return f"o {int(period[4:])}º trimestre de {year}"
    return year


def period_in(period: str, frequency: str) -> str:
    """The same period after "em": "em 2024", "em março de 2024", "no 2º trimestre de 2024"."""
    name = period_name(period, frequency)
    if name.startswith("o "):
        return f"no {name[2:]}"
    return f"em {name}"


def day_in(day: date) -> str:
    ordinal = "1º" if day.day == 1 else str(day.day)
    return f"em {ordinal} de {MONTHS[day.month - 1]} de {day.year}"


def sentence(*parts: str) -> str:
    """Join the non-empty parts and capitalize the first letter."""
    text = " ".join(part for part in parts if part)
    return text[:1].upper() + text[1:]
