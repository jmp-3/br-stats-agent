"""Scores a reply against its question in code: numbers, places, clarifications, refusals.

A number counts when it is within 0.5% of an expected value. The value may be written
in the unit SIDRA uses ("63.202.349 mil reais") or in units ("R$ 63,2 bilhões"), and
its sign is ignored, because a reply says "queda de 0,3 ponto" as often as "-0,3".
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, ConfigDict

from br_stats_agent.evals.questions import Behavior, ExpectedValue, GeneratedQuestion
from br_stats_agent.text import normalize

TOLERANCE = Decimal("0.005")

STATE_NAMES = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AP": "Amapá",
    "AM": "Amazonas",
    "BA": "Bahia",
    "CE": "Ceará",
    "DF": "Distrito Federal",
    "ES": "Espírito Santo",
    "GO": "Goiás",
    "MA": "Maranhão",
    "MT": "Mato Grosso",
    "MS": "Mato Grosso do Sul",
    "MG": "Minas Gerais",
    "PA": "Pará",
    "PB": "Paraíba",
    "PR": "Paraná",
    "PE": "Pernambuco",
    "PI": "Piauí",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RS": "Rio Grande do Sul",
    "RO": "Rondônia",
    "RR": "Roraima",
    "SC": "Santa Catarina",
    "SP": "São Paulo",
    "SE": "Sergipe",
    "TO": "Tocantins",
}

# How many units one unit of a SIDRA unit holds, so "mil reais" can be read in reais.
UNIT_SCALES = {
    normalize("Mil Reais"): Decimal(1_000),
    normalize("Milhões de Reais"): Decimal(1_000_000),
    normalize("Mil Pessoas"): Decimal(1_000),
    normalize("Mil litros"): Decimal(1_000),
}

SCALE_WORDS = {
    "mil": Decimal(1_000),
    "milhao": Decimal(10**6),
    "milhoes": Decimal(10**6),
    "mi": Decimal(10**6),
    "bilhao": Decimal(10**9),
    "bilhoes": Decimal(10**9),
    "bi": Decimal(10**9),
    "trilhao": Decimal(10**12),
    "trilhoes": Decimal(10**12),
    "tri": Decimal(10**12),
}

_NUMBER = re.compile(r"(?<![\w.,])[-−]?\d+(?:[.,]\d+)*(?:\s+([a-zçãõ]+))?", re.IGNORECASE)


class Reply(BaseModel):
    """What a system answered: its text and what it chose to do."""

    model_config = ConfigDict(frozen=True)

    behavior: Behavior
    text: str


@dataclass(frozen=True)
class Score:
    correct: bool
    behavior_correct: bool
    values_found: int
    values_expected: int
    place_found: bool | None = None
    latest_period_named: bool | None = None


def parse_number(raw: str) -> Decimal | None:
    """A number written in Brazilian or English style: "1.234,5", "1,234.5", "4,52", "4.52".

    A lone separator followed by exactly three digits is read as thousands, so "731.713"
    is 731713. That misreads an English "4.520", which statistics rarely write.
    """
    text = raw.replace("−", "-")
    dots, commas = text.count("."), text.count(",")
    if dots and commas:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        text = text.replace(thousands, "").replace(decimal, ".")
    elif dots > 1 or commas > 1:
        text = text.replace(".", "").replace(",", "")
    elif dots or commas:
        separator = "." if dots else ","
        whole, fraction = text.split(separator)
        if len(fraction) == 3 and whole.lstrip("-") not in ("", "0"):
            text = whole + fraction
        else:
            text = f"{whole}.{fraction}"
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def numbers_in(text: str) -> list[Decimal]:
    """Every number in the text, with and without the scale word that follows it."""
    return [value for readings in number_readings(text) for value in readings]


def number_readings(text: str) -> list[list[Decimal]]:
    """Each number in the text with its readings: "1,14 milhão" is 1.14 or 1140000."""
    found = []
    for match in _NUMBER.finditer(text):
        raw = match.group(0)
        word = match.group(1)
        if word:
            raw = raw[: match.start(1) - match.start(0)].rstrip()
        value = parse_number(raw)
        if value is None:
            continue
        readings = [value]
        scale = SCALE_WORDS.get(normalize(word)) if word else None
        if scale is not None:
            readings.append(value * scale)
        found.append(readings)
    return found


def matches(expected: ExpectedValue, numbers: Sequence[Decimal]) -> bool:
    targets = [abs(expected.value)]
    scale = UNIT_SCALES.get(normalize(expected.unit))
    if scale is not None:
        targets.append(abs(expected.value) * scale)
    for target in targets:
        for number in numbers:
            if target == 0:
                if number == 0:
                    return True
            elif abs(abs(number) - target) / target <= TOLERANCE:
                return True
    return False


def _names(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(normalize(phrase))}(?!\w)", normalize(text)) is not None


def _names_place(text: str, name: str) -> bool:
    """Whether the text names the place, and not a longer one that starts with its name:
    "Mato Grosso" is not named by "Mato Grosso do Sul"."""
    pattern = rf"(?<!\w){re.escape(normalize(name))}(?!\w)(?!\s+d[aeo]s?\s+\w)"
    return re.search(pattern, normalize(text)) is not None


def _names_state(text: str, acronym: str) -> bool:
    return re.search(rf"\b{acronym}\b", text) is not None or _names_place(
        text, STATE_NAMES[acronym]
    )


def _state_of(name: str) -> str | None:
    found = re.search(r"\(([A-Z]{2})\)$", name)
    return found.group(1) if found else None


def score(question: GeneratedQuestion, reply: Reply) -> Score:
    """Whether the reply does what a correct answer to the question does."""
    behavior_correct = reply.behavior == question.behavior
    if question.behavior == "clarify":
        states = [s for s in (_state_of(c.name) for c in question.candidates) if s]
        named = all(_names_state(reply.text, state) for state in states)
        return Score(behavior_correct and named, behavior_correct, 0, 0)
    if question.category == "not_available":
        latest = question.expected[0] if question.expected else None
        named = latest is not None and _names(reply.text, latest.label)
        return Score(behavior_correct, behavior_correct, 0, 0, latest_period_named=named)
    if question.behavior == "refuse":
        return Score(behavior_correct, behavior_correct, 0, 0)

    numbers = numbers_in(reply.text)
    found = sum(matches(expected, numbers) for expected in question.expected)
    complete = found == len(question.expected)
    place_found = None
    if question.expected_place is not None:
        place_found = _names_place(reply.text, question.expected_place.name.split(" (")[0])
    correct = behavior_correct and complete and place_found is not False
    return Score(correct, behavior_correct, found, len(question.expected), place_found)
