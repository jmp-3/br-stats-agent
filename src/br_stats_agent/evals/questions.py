"""Generates benchmark questions with exact expected answers.

The generator samples a valid combination of table, variable, category, level, place
and period from the ingested metadata, fetches the values from the API and computes
the expected answer in code. A combination SIDRA rejects, or one with a missing value
or a tie, is dropped and sampled again.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Decimal
from functools import cached_property
from pathlib import Path
from typing import Protocol

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict

from br_stats_agent.bcb.sgs import SgsObservation
from br_stats_agent.evals.measures import (
    CATEGORIES,
    SGS_MEASURES,
    SIDRA_MEASURES,
    Category,
    SgsMeasure,
    SidraMeasure,
)
from br_stats_agent.evals.wording import (
    BRAZIL,
    REGION_NAMES,
    STATE_ARTICLES,
    Place,
    day_in,
    period_in,
    period_name,
    sentence,
    subject,
)
from br_stats_agent.ibge.agregados import AgregadosClient, TableMetadata
from br_stats_agent.ibge.sidra import SidraError, SidraQuery, SidraRow

Pool = AsyncConnectionPool[AsyncConnection]

DEFAULT_OUTPUT = Path(__file__).resolve().parents[3] / "benchmark" / "questions" / "standard.jsonl"

# Shares of the four standard categories in the full set: 20%, 15%, 10% and 15%.
SHARES: Mapping[Category, int] = {
    "single_value": 20,
    "comparison": 15,
    "ranking": 10,
    "change": 15,
}

FIRST_YEAR = 2015
MAX_ATTEMPTS = 50
TRIES_PER_MEASURE = 5

# The header label SIDRA gives the place dimension at each level.
LEVEL_LABELS = {"n1": "Brasil", "n3": "Unidade da Federação", "n6": "Município"}

_CENT = Decimal("0.01")


class GenerationError(RuntimeError):
    """No valid question could be drawn for a category."""


class SidraSource(Protocol):
    async def values(self, query: SidraQuery, *, use_cache: bool = True) -> list[SidraRow]: ...


class SgsSource(Protocol):
    async def series(
        self, code: int, start: date, end: date, *, use_cache: bool = True
    ) -> list[SgsObservation]: ...


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PlaceRef(_Record):
    level: str
    code: str
    name: str


class Observation(_Record):
    place: PlaceRef | None
    period: str
    value: Decimal
    unit: str


class ExpectedValue(_Record):
    label: str
    value: Decimal
    unit: str


class GeneratedQuestion(_Record):
    """One question and everything needed to score an answer to it.

    `document` is the search key of the source, as in the retrieval set. `expected`
    lists every number a correct answer gives. `expected_place` is the answer of a
    ranking question. `queries` are the API paths the values came from.
    """

    id: str
    category: Category
    question: str
    document: str
    variable: int | None
    classification: int | None
    category_id: int | None
    level: str | None
    places: list[PlaceRef]
    periods: list[str]
    queries: list[str]
    observations: list[Observation]
    expected: list[ExpectedValue]
    expected_place: PlaceRef | None
    retrieved_on: date


@dataclass(frozen=True)
class Catalog:
    """What the generator samples from, read once from Postgres and Agregados."""

    tables: Mapping[int, TableMetadata]
    periods: Mapping[int, tuple[str, ...]]
    states: tuple[Place, ...]
    municipalities: tuple[Place, ...]

    @cached_property
    def _by_code(self) -> dict[tuple[str, str], Place]:
        places = (BRAZIL, *self.states, *self.municipalities)
        return {(place.level, place.code): place for place in places}

    def place(self, level: str, code: str) -> Place | None:
        return self._by_code.get((level, code))

    def frequency(self, table: int) -> str:
        periodicity = self.tables[table].periodicity
        return (periodicity.frequency if periodicity else None) or "anual"


def check_measures(
    tables: Mapping[int, TableMetadata], measures: Sequence[SidraMeasure]
) -> list[str]:
    """Every way a measure disagrees with the table metadata. Empty means all are valid."""
    problems = []
    for measure in measures:
        name = f"table {measure.table} variable {measure.variable}"
        table = tables.get(measure.table)
        if table is None:
            problems.append(f"{name}: no metadata for the table")
            continue
        if measure.variable not in {variable.id for variable in table.variables}:
            problems.append(f"{name}: the table has no such variable")
        levels = table.territorial_levels.all_codes() if table.territorial_levels else []
        missing = set(measure.levels) - {level.lower() for level in levels}
        if missing:
            problems.append(f"{name}: the table has no level {sorted(missing)}")
        if measure.classification is None:
            continue
        classification = next(
            (c for c in table.classifications if c.id == measure.classification), None
        )
        if classification is None:
            problems.append(f"{name}: the table has no classification {measure.classification}")
            continue
        unknown = set(measure.category_labels) - {c.id for c in classification.categories}
        if unknown:
            problems.append(f"{name}: classification has no category {sorted(unknown)}")
    return problems


async def load_catalog(
    pool: Pool,
    agregados: AgregadosClient,
    measures: Sequence[SidraMeasure] = SIDRA_MEASURES,
) -> Catalog:
    async with pool.connection() as conn:
        metadata_rows = await (
            await conn.execute("SELECT table_id, metadata FROM sidra_table_metadata")
        ).fetchall()
        state_rows = await (
            await conn.execute("SELECT id, acronym, name, region_acronym FROM state")
        ).fetchall()
        municipality_rows = await (
            await conn.execute(
                """
                SELECT m.id, m.name, s.acronym, a.normalized_name IS NOT NULL
                  FROM municipality m
                  JOIN state s ON s.id = m.state_id
                  LEFT JOIN ambiguous_municipality_name a USING (normalized_name)
                 ORDER BY m.id
                """
            )
        ).fetchall()

    tables = {table_id: TableMetadata.model_validate(data) for table_id, data in metadata_rows}
    problems = check_measures(tables, measures)
    if problems:
        raise GenerationError("measures do not match the metadata: " + "; ".join(problems))

    periods = {}
    for table_id in sorted({measure.table for measure in measures}):
        periods[table_id] = tuple(period.id for period in await agregados.periods(table_id))

    states = tuple(
        Place(
            "n3",
            str(state_id),
            name,
            article=STATE_ARTICLES.get(acronym, ""),
            state=acronym,
            region=region,
        )
        for state_id, acronym, name, region in sorted(state_rows)
    )
    municipalities = tuple(
        Place("n6", str(code), name, state=acronym, ambiguous=ambiguous)
        for code, name, acronym, ambiguous in municipality_rows
    )
    return Catalog(tables, periods, states, municipalities)


def category_counts(total: int, shares: Mapping[Category, int] = SHARES) -> dict[Category, int]:
    """Split `total` by the shares, giving the remainder to the largest fractions."""
    whole = sum(shares.values())
    exact = {category: total * share / whole for category, share in shares.items()}
    counts = {category: int(value) for category, value in exact.items()}
    by_fraction = sorted(shares, key=lambda c: exact[c] - counts[c], reverse=True)
    for category in by_fraction[: total - sum(counts.values())]:
        counts[category] += 1
    return counts


def percent_change(start: Decimal, end: Decimal) -> Decimal:
    return ((end / start - 1) * 100).quantize(_CENT, rounding=ROUND_HALF_EVEN)


def tidy(value: Decimal) -> Decimal:
    """Drop trailing zeros without switching to exponent notation."""
    if value == value.to_integral_value():
        return value.quantize(Decimal(1))
    return value.normalize()


def top(observations: Sequence[Observation], *, highest: bool) -> Observation | None:
    """The first place, or None when two places tie for it."""
    ordered = sorted(observations, key=lambda o: o.value, reverse=highest)
    if not ordered or (len(ordered) > 1 and ordered[0].value == ordered[1].value):
        return None
    return ordered[0]


@dataclass(frozen=True)
class _Draft:
    category: Category
    question: str
    document: str
    measure: SidraMeasure | None
    category_id: int | None
    level: str | None
    places: tuple[Place, ...]
    periods: tuple[str, ...]
    queries: tuple[str, ...]
    observations: tuple[Observation, ...]
    expected: tuple[ExpectedValue, ...]
    expected_place: Place | None = None


class QuestionGenerator:
    def __init__(
        self,
        catalog: Catalog,
        sidra: SidraSource,
        sgs: SgsSource,
        *,
        seed: int,
        today: date,
        sidra_measures: Sequence[SidraMeasure] = SIDRA_MEASURES,
        sgs_measures: Sequence[SgsMeasure] = SGS_MEASURES,
    ) -> None:
        self._catalog = catalog
        self._sidra = sidra
        self._sgs = sgs
        self._rng = random.Random(seed)
        self._today = today
        self._sidra_measures = sidra_measures
        self._sgs_measures = sgs_measures

    async def generate(self, counts: Mapping[Category, int]) -> list[GeneratedQuestion]:
        """Questions in category order. Each category takes its measures in turns, in a
        shuffled order, so no table crowds out the others."""
        questions: list[GeneratedQuestion] = []
        seen: set[str] = set()
        for category in CATEGORIES:
            options = self._options(category)
            for turn in range(counts.get(category, 0)):
                draft = await self._draw(category, options, turn, seen)
                seen.add(draft.question)
                questions.append(_record(f"std-{len(questions) + 1:03d}", draft, self._today))
        return questions

    def _options(self, category: Category) -> list[SidraMeasure | SgsMeasure]:
        options: list[SidraMeasure | SgsMeasure] = [
            m for m in self._sidra_measures if _eligible(m, category)
        ]
        if category == "single_value":
            options.extend(self._sgs_measures)
        if not options:
            raise GenerationError(f"no measure can make a {category} question")
        self._rng.shuffle(options)
        return options

    async def _draw(
        self,
        category: Category,
        options: Sequence[SidraMeasure | SgsMeasure],
        turn: int,
        seen: set[str],
    ) -> _Draft:
        """The question for this turn. A measure that keeps failing gives its turn to the next."""
        for attempt in range(MAX_ATTEMPTS):
            measure = options[(turn + attempt // TRIES_PER_MEASURE) % len(options)]
            if isinstance(measure, SgsMeasure):
                draft = await self._sgs_single(measure)
            elif category == "single_value":
                draft = await self._single(measure)
            elif category == "comparison":
                draft = await self._comparison(measure)
            elif category == "ranking":
                draft = await self._ranking(measure)
            else:
                draft = await self._change(measure)
            if draft is not None and draft.question not in seen:
                return draft
        raise GenerationError(f"no valid {category} question after {MAX_ATTEMPTS} attempts")

    async def _single(self, measure: SidraMeasure) -> _Draft | None:
        level = self._rng.choice(measure.levels)
        place = self._place(level)
        period = self._rng.choice(self._periods(measure))
        category_id = self._category(measure)
        query = _query(measure, level, place.code, period, category_id)
        observations = await self._observations(query, period)
        if len(observations) != 1:
            return None
        where = "" if measure.national else place.in_()
        question = sentence("qual era", self._subject(measure, category_id), where)
        question = f"{question} {self._when(measure, period)}?"
        observation = observations[0]
        return _Draft(
            "single_value",
            question,
            f"sidra:{measure.table}",
            measure,
            category_id,
            level,
            (place,),
            (period,),
            (query.path(),),
            (observation,),
            (ExpectedValue(label=place.label, value=observation.value, unit=observation.unit),),
        )

    async def _comparison(self, measure: SidraMeasure) -> _Draft | None:
        level = self._rng.choice([level for level in measure.levels if level != "n1"])
        pair = self._pair(level)
        if pair is None:
            return None
        period = self._rng.choice(self._periods(measure))
        category_id = self._category(measure)
        query = _query(measure, level, ",".join(p.code for p in pair), period, category_id)
        by_code = {o.place.code: o for o in await self._observations(query, period) if o.place}
        if set(by_code) != {p.code for p in pair}:
            return None
        first, second = (by_code[p.code] for p in pair)
        noun = self._subject(measure, category_id)
        when = self._when(measure, period)
        if self._rng.random() < 0.5:
            question = sentence("compare", noun, pair[0].of(), "e", pair[1].of(), when) + "."
        else:
            question = sentence(noun, when, "foi maior", pair[0].in_(), "ou", pair[1].in_()) + "?"
        difference = abs(first.value - second.value)
        unit = "p.p." if measure.kind == "rate" else first.unit
        return _Draft(
            "comparison",
            question,
            f"sidra:{measure.table}",
            measure,
            category_id,
            level,
            pair,
            (period,),
            (query.path(),),
            (first, second),
            (
                ExpectedValue(label=pair[0].label, value=first.value, unit=first.unit),
                ExpectedValue(label=pair[1].label, value=second.value, unit=second.unit),
                ExpectedValue(label="diferença", value=difference, unit=unit),
            ),
        )

    async def _ranking(self, measure: SidraMeasure) -> _Draft | None:
        level = self._rng.choice([level for level in measure.levels if level != "n1"])
        period = self._rng.choice(self._periods(measure))
        category_id = self._category(measure)
        if level == "n3":
            region = self._rng.choice(sorted({s.region for s in self._catalog.states if s.region}))
            states = [s for s in self._catalog.states if s.region == region]
            locations = ",".join(s.code for s in states)
            scope = f"estado do {REGION_NAMES[region]}"
            scope_places: tuple[Place, ...] = tuple(states)
        else:
            state = self._rng.choice([s for s in self._catalog.states if s.state != "DF"])
            locations = f"in n3 {state.code}"
            scope = f"município {state.of()}"
            scope_places = (state,)
        query = _query(measure, level, locations, period, category_id)
        rows = await self._fetch(query)
        observations = [o for o in (self._observation(row, level, period) for row in rows) if o]
        highest = self._rng.random() < 0.7
        if not highest and len(observations) < len(rows):
            # A marker such as "-" can stand for zero, so the lowest place is unknown.
            return None
        winner = top(observations, highest=highest)
        if winner is None or winner.place is None:
            return None
        place = self._catalog.place(level, winner.place.code)
        if place is None:
            return None
        adjective = ("a" if measure.feminine else "o") + (" maior" if highest else " menor")
        noun = self._noun(measure, category_id)
        question = sentence("qual", scope, "teve", adjective, noun, self._when(measure, period))
        ordered = sorted(observations, key=lambda o: o.value, reverse=highest)
        return _Draft(
            "ranking",
            question + "?",
            f"sidra:{measure.table}",
            measure,
            category_id,
            level,
            scope_places,
            (period,),
            (query.path(),),
            tuple(ordered[:5]),
            (ExpectedValue(label=place.label, value=winner.value, unit=winner.unit),),
            expected_place=place,
        )

    async def _change(self, measure: SidraMeasure) -> _Draft | None:
        if measure.kind == "index":
            return await self._accumulated_year(measure)
        level = self._rng.choice(measure.levels)
        place = self._place(level)
        pair = self._period_pair(measure)
        if pair is None:
            return None
        category_id = self._category(measure)
        observations = []
        queries = []
        for period in pair:
            query = _query(measure, level, place.code, period, category_id)
            found = await self._observations(query, period)
            if len(found) != 1:
                return None
            observations.append(found[0])
            queries.append(query.path())
        start, end = observations
        frequency = self._catalog.frequency(measure.table)
        where = "" if measure.national else place.in_()
        question = sentence(
            "quanto variou",
            self._subject(measure, category_id),
            where,
            "entre",
            period_name(pair[0], frequency),
            "e",
            period_name(pair[1], frequency),
        )
        expected: tuple[ExpectedValue, ...]
        if measure.kind == "rate":
            expected = (
                ExpectedValue(label="variação", value=end.value - start.value, unit="p.p."),
            )
        else:
            if start.value == 0:
                return None
            expected = (
                ExpectedValue(label="variação", value=end.value - start.value, unit=start.unit),
                ExpectedValue(
                    label="variação percentual",
                    value=percent_change(start.value, end.value),
                    unit="%",
                ),
            )
        return _Draft(
            "change",
            question + "?",
            f"sidra:{measure.table}",
            measure,
            category_id,
            level,
            (place,),
            pair,
            tuple(queries),
            (start, end),
            (
                ExpectedValue(
                    label=period_name(pair[0], frequency).removeprefix("o "),
                    value=start.value,
                    unit=start.unit,
                ),
                ExpectedValue(
                    label=period_name(pair[1], frequency).removeprefix("o "),
                    value=end.value,
                    unit=end.unit,
                ),
                *expected,
            ),
        )

    async def _accumulated_year(self, measure: SidraMeasure) -> _Draft | None:
        """The change of the index from December of the year before to December of the year."""
        available = set(self._catalog.periods.get(measure.table, ()))
        years = [
            year
            for year in range(FIRST_YEAR, self._today.year + 1)
            if f"{year - 1}12" in available and f"{year}12" in available
        ]
        if not years:
            return None
        year = self._rng.choice(years)
        pair = (f"{year - 1}12", f"{year}12")
        query = SidraQuery(
            str(measure.table), "n1", BRAZIL.code, [str(measure.variable)], list(pair)
        )
        rows = await self._fetch(query)
        by_period = {}
        for row in rows:
            period = next((d.code for d in row.dimensions if d.code in pair), None)
            if period is not None and row.value is not None:
                by_period[period] = Observation(
                    place=_ref(BRAZIL), period=period, value=tidy(row.value), unit=row.unit or ""
                )
        if set(by_period) != set(pair):
            return None
        start, end = by_period[pair[0]], by_period[pair[1]]
        return _Draft(
            "change",
            f"Quanto o {measure.noun} acumulou em {year}?",
            f"sidra:{measure.table}",
            measure,
            None,
            "n1",
            (BRAZIL,),
            pair,
            (query.path(),),
            (start, end),
            (
                ExpectedValue(
                    label=f"{measure.noun} acumulado em {year}",
                    value=percent_change(start.value, end.value),
                    unit="%",
                ),
            ),
        )

    async def _sgs_single(self, measure: SgsMeasure) -> _Draft | None:
        last = self._today - timedelta(days=7)
        day = measure.first_day + timedelta(
            days=self._rng.randrange((last - measure.first_day).days + 1)
        )
        found = await self._sgs.series(measure.code, day, day, use_cache=False)
        if len(found) != 1 or found[0].date != day:
            return None
        value = tidy(found[0].value)
        stamp = day.strftime("%d/%m/%Y")
        question = sentence("qual era", subject(measure.noun, feminine=measure.feminine))
        return _Draft(
            "single_value",
            f"{question} {day_in(day)}?",
            f"sgs:{measure.code}",
            None,
            None,
            None,
            (),
            (day.isoformat(),),
            (
                f"/dados/serie/bcdata.sgs.{measure.code}/dados"
                f"?formato=json&dataInicial={stamp}&dataFinal={stamp}",
            ),
            (Observation(place=None, period=day.isoformat(), value=value, unit=measure.unit),),
            (ExpectedValue(label=measure.noun, value=value, unit=measure.unit),),
        )

    def _place(self, level: str) -> Place:
        if level == "n1":
            return BRAZIL
        if level == "n3":
            return self._rng.choice(self._catalog.states)
        return self._rng.choice([m for m in self._catalog.municipalities if not m.ambiguous])

    def _pair(self, level: str) -> tuple[Place, Place] | None:
        """Two states, or two municipalities of the same state."""
        if level == "n3":
            first, second = self._rng.sample(self._catalog.states, 2)
            return first, second
        state = self._rng.choice(self._catalog.states).state
        candidates = [
            m for m in self._catalog.municipalities if m.state == state and not m.ambiguous
        ]
        if len(candidates) < 2:
            return None
        first, second = self._rng.sample(candidates, 2)
        return first, second

    def _periods(self, measure: SidraMeasure) -> list[str]:
        periods = [
            p for p in self._catalog.periods.get(measure.table, ()) if int(p[:4]) >= FIRST_YEAR
        ]
        if not periods:
            raise GenerationError(f"table {measure.table} has no period from {FIRST_YEAR}")
        return periods

    def _period_pair(self, measure: SidraMeasure) -> tuple[str, str] | None:
        """Two periods in order. Quarters are taken a whole number of years apart."""
        periods = self._periods(measure)
        if self._catalog.frequency(measure.table) == "anual":
            if len(periods) < 2:
                return None
            first, second = sorted(self._rng.sample(periods, 2))
            return first, second
        end = self._rng.choice(periods)
        earlier = [p for p in periods if p[4:] == end[4:] and p < end]
        if not earlier:
            return None
        return self._rng.choice(earlier), end

    def _category(self, measure: SidraMeasure) -> int | None:
        if not measure.category_labels:
            return None
        return self._rng.choice(sorted(measure.category_labels))

    def _noun(self, measure: SidraMeasure, category_id: int | None) -> str:
        label = measure.category_labels.get(category_id, "") if category_id is not None else ""
        return measure.noun.format(category=label)

    def _subject(self, measure: SidraMeasure, category_id: int | None) -> str:
        return subject(self._noun(measure, category_id), feminine=measure.feminine)

    def _when(self, measure: SidraMeasure, period: str) -> str:
        if measure.period_phrase:
            return measure.period_phrase.format(year=period[:4])
        return period_in(period, self._catalog.frequency(measure.table))

    async def _fetch(self, query: SidraQuery) -> list[SidraRow]:
        """The rows, fetched fresh so the retrieval date is today. A rejected query has none."""
        try:
            return await self._sidra.values(query, use_cache=False)
        except SidraError:
            return []

    async def _observations(self, query: SidraQuery, period: str) -> list[Observation]:
        rows = await self._fetch(query)
        observations = [self._observation(row, query.territorial_level, period) for row in rows]
        if None in observations:
            return []
        return [o for o in observations if o is not None]

    def _observation(self, row: SidraRow, level: str, period: str) -> Observation | None:
        """The row as an observation, or None when it has no number or an unknown place."""
        dimension = row.dimension(LEVEL_LABELS[level])
        if row.value is None or dimension is None:
            return None
        place = self._catalog.place(level, dimension.code)
        if place is None:
            return None
        return Observation(
            place=_ref(place), period=period, value=tidy(row.value), unit=row.unit or ""
        )


def _eligible(measure: SidraMeasure, category: Category) -> bool:
    if category not in measure.categories:
        return False
    if category in ("comparison", "ranking"):
        return any(level != "n1" for level in measure.levels)
    return True


def _query(
    measure: SidraMeasure, level: str, locations: str, period: str, category_id: int | None
) -> SidraQuery:
    classifications: dict[str, list[str]] = {}
    if measure.classification is not None and category_id is not None:
        classifications[str(measure.classification)] = [str(category_id)]
    return SidraQuery(
        str(measure.table), level, locations, [str(measure.variable)], [period], classifications
    )


def _ref(place: Place) -> PlaceRef:
    return PlaceRef(level=place.level, code=place.code, name=place.label)


def _record(question_id: str, draft: _Draft, today: date) -> GeneratedQuestion:
    measure = draft.measure
    return GeneratedQuestion(
        id=question_id,
        category=draft.category,
        question=draft.question,
        document=draft.document,
        variable=measure.variable if measure else None,
        classification=measure.classification if measure else None,
        category_id=draft.category_id,
        level=draft.level,
        places=[_ref(place) for place in draft.places],
        periods=list(draft.periods),
        queries=list(draft.queries),
        observations=list(draft.observations),
        expected=list(draft.expected),
        expected_place=_ref(draft.expected_place) if draft.expected_place else None,
        retrieved_on=today,
    )


def write_jsonl(questions: Sequence[GeneratedQuestion], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [question.model_dump_json() for question in questions]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_questions(path: Path = DEFAULT_OUTPUT) -> list[GeneratedQuestion]:
    text = path.read_text(encoding="utf-8")
    return [GeneratedQuestion.model_validate_json(line) for line in text.splitlines() if line]
