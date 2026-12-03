"""The development, test and CI sets, and the hand-check sheet."""

from __future__ import annotations

import csv
import io
from collections import Counter
from datetime import date
from decimal import Decimal

import pytest

from br_stats_agent.evals.dataset import ci_subset, facts, review_sheet, split
from br_stats_agent.evals.measures import CATEGORIES, Category
from br_stats_agent.evals.questions import GeneratedQuestion, Observation, PlaceRef


def _question(
    number: int, category: Category, document: str, place: str, period: str
) -> GeneratedQuestion:
    ref = PlaceRef(level="n3", code=place, name=place)
    return GeneratedQuestion(
        id=f"q-{number:03d}",
        category=category,
        behavior="answer",
        question=f"pergunta {number}",
        template_question=f"pergunta {number}",
        documents=[document],
        variable=None,
        classification=None,
        category_id=None,
        level="n3",
        places=[ref],
        periods=[period],
        queries=[],
        observations=[Observation(place=ref, period=period, value=Decimal(1), unit="%")],
        expected=[],
        expected_place=None,
        retrieved_on=date(2026, 12, 2),
    )


def _questions() -> list[GeneratedQuestion]:
    """Ten questions per category over two sources, with some shared values."""
    questions = []
    for index in range(80):
        category = CATEGORIES[index % 8]
        document = "sidra:4099" if (index // 8) % 2 else "sidra:6579"
        # Every fourth question repeats the value of the one before it.
        place = str(index - 1 if index % 4 == 3 else index)
        questions.append(_question(index + 1, category, document, place, "2024"))
    return questions


def test_questions_that_share_a_value_land_on_the_same_side() -> None:
    questions = _questions()
    halves = split(questions, seed=0)
    dev_facts = {fact for q in halves.dev for fact in facts(q)}
    test_facts = {fact for q in halves.test for fact in facts(q)}
    assert not dev_facts & test_facts
    assert len(halves.dev) + len(halves.test) == len(questions)


def test_the_split_is_balanced_by_category() -> None:
    halves = split(_questions(), seed=0)
    dev = Counter(q.category for q in halves.dev)
    test = Counter(q.category for q in halves.test)
    for category in CATEGORIES:
        assert abs(dev[category] - test[category]) <= 2
    assert abs(len(halves.dev) - len(halves.test)) <= 2


def test_the_same_seed_gives_the_same_split() -> None:
    assert split(_questions(), seed=4) == split(_questions(), seed=4)


def test_the_ci_set_takes_the_same_count_from_each_category() -> None:
    dev = split(_questions(), seed=0).dev
    ci = ci_subset(dev, per_category=2, seed=0)
    assert Counter(q.category for q in ci) == {category: 2 for category in CATEGORIES}
    assert {q.id for q in ci} <= {q.id for q in dev}
    # Each category alternates between its two sources.
    for category in CATEGORIES:
        assert len({q.documents[0] for q in ci if q.category == category}) == 2


def test_the_review_sheet_spreads_its_rows_over_the_categories() -> None:
    rows = list(csv.DictReader(io.StringIO(review_sheet(_questions(), count=10, seed=0))))
    assert len(rows) == 10
    counts = Counter(row["category"] for row in rows)
    assert set(counts) == set(CATEGORIES)
    assert sorted(counts.values()) == [1] * 6 + [2] * 2
    assert all(row["ok"] == "" for row in rows)


def test_asking_for_more_questions_than_a_category_has_is_an_error() -> None:
    with pytest.raises(ValueError, match="11 single_value questions asked for, 10 available"):
        ci_subset(_questions(), per_category=11, seed=0)
