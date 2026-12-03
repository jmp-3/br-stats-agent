"""Splits the generated questions into development, test and CI sets.

The split is stratified by category and source. Two questions that rest on the same
value, the same source at the same place and period, always land on the same side, so
no number seen while tuning on the development set reappears in the test set.
"""

from __future__ import annotations

import csv
import io
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from br_stats_agent.evals.measures import CATEGORIES
from br_stats_agent.evals.questions import GeneratedQuestion


@dataclass(frozen=True)
class Split:
    dev: list[GeneratedQuestion]
    test: list[GeneratedQuestion]


def facts(question: GeneratedQuestion) -> set[str]:
    """The values a question rests on: source, place and period."""
    documents = question.documents or [question.id]
    places = [place.code for place in (*question.places, *question.candidates)] or [""]
    result = {f"{d}|{p}|{period}" for d in documents for p in places for period in question.periods}
    for observation in question.observations:
        place = observation.place.code if observation.place else ""
        result.update(f"{d}|{place}|{observation.period}" for d in documents)
    return result or {question.id}


def _stratum(question: GeneratedQuestion) -> str:
    return f"{question.category}|{question.documents[0] if question.documents else ''}"


def _groups(questions: Sequence[GeneratedQuestion]) -> list[list[GeneratedQuestion]]:
    """Questions joined whenever they share a fact."""
    parent = list(range(len(questions)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[str, int] = {}
    for index, question in enumerate(questions):
        for fact in facts(question):
            if fact in owner:
                parent[root(index)] = root(owner[fact])
            else:
                owner[fact] = index
    groups: dict[int, list[GeneratedQuestion]] = {}
    for index, question in enumerate(questions):
        groups.setdefault(root(index), []).append(question)
    return list(groups.values())


def split(questions: Sequence[GeneratedQuestion], *, seed: int) -> Split:
    """Halve the questions, balancing every stratum, then every category, largest
    groups first."""
    rng = random.Random(seed)
    groups = _groups(questions)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    counts = {"dev": Counter[str](), "test": Counter[str]()}
    by_category = {"dev": Counter[str](), "test": Counter[str]()}
    sides: dict[str, list[GeneratedQuestion]] = {"dev": [], "test": []}
    for group in groups:
        strata = Counter(_stratum(q) for q in group)
        categories = Counter(q.category for q in group)

        def load(side: str) -> tuple[int, int, int]:
            stratum_load = sum(counts[side][s] * n for s, n in strata.items())
            category_load = sum(by_category[side][c] * n for c, n in categories.items())
            return stratum_load, category_load, len(sides[side])

        side = min(("dev", "test"), key=load)
        counts[side].update(strata)
        by_category[side].update(categories)
        sides[side].extend(group)
    order = {question.id: index for index, question in enumerate(questions)}
    return Split(
        dev=sorted(sides["dev"], key=lambda q: order[q.id]),
        test=sorted(sides["test"], key=lambda q: order[q.id]),
    )


def _pick(
    questions: Sequence[GeneratedQuestion], category: str, count: int, rng: random.Random
) -> list[GeneratedQuestion]:
    """`count` questions of one category, taking its sources in turns."""
    by_source: dict[str, list[GeneratedQuestion]] = {}
    for question in questions:
        if question.category == category:
            by_source.setdefault(_stratum(question), []).append(question)
    queues = [rng.sample(items, len(items)) for _, items in sorted(by_source.items())]
    rng.shuffle(queues)
    picked: list[GeneratedQuestion] = []
    available = sum(len(queue) for queue in queues)
    if count > available:
        raise ValueError(f"{count} {category} questions asked for, {available} available")
    while len(picked) < count:
        for queue in queues:
            if queue and len(picked) < count:
                picked.append(queue.pop())
    return picked


def _in_order(
    chosen: Sequence[GeneratedQuestion], reference: Sequence[GeneratedQuestion]
) -> list[GeneratedQuestion]:
    order = {question.id: index for index, question in enumerate(reference)}
    return sorted(chosen, key=lambda q: order[q.id])


def ci_subset(
    dev: Sequence[GeneratedQuestion], *, per_category: int, seed: int
) -> list[GeneratedQuestion]:
    """`per_category` questions of each category, taking its sources in turns."""
    rng = random.Random(seed)
    chosen = [q for category in CATEGORIES for q in _pick(dev, category, per_category, rng)]
    return _in_order(chosen, dev)


def review_sheet(questions: Sequence[GeneratedQuestion], *, count: int, seed: int) -> str:
    """A CSV of `count` questions, spread evenly over the categories, for checking by hand."""
    rng = random.Random(seed)
    base, extra = divmod(count, len(CATEGORIES))
    chosen = [
        q
        for index, category in enumerate(CATEGORIES)
        for q in _pick(questions, category, base + (index < extra), rng)
    ]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["id", "category", "template_question", "question", "ok", "note"])
    for question in _in_order(chosen, questions):
        writer.writerow(
            [question.id, question.category, question.template_question, question.question, "", ""]
        )
    return out.getvalue()
