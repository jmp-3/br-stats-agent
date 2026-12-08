"""Sends a question set through a system and records each reply, its score, latency and cost."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from br_stats_agent.evals.questions import GeneratedQuestion
from br_stats_agent.evals.scoring import Reply, score

# US dollars per million tokens, input and output, for the us. cross-region profiles.
PRICES: dict[str, tuple[Decimal, Decimal]] = {
    "us.amazon.nova-2-lite-v1:0": (Decimal("0.33"), Decimal("2.75")),
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": (Decimal("1.10"), Decimal("5.50")),
    "us.anthropic.claude-sonnet-4-6": (Decimal("3.30"), Decimal("16.50")),
    "openai.gpt-oss-120b-1:0": (Decimal("0.15"), Decimal("0.60")),
}


@dataclass(frozen=True)
class Usage:
    model: str
    input_tokens: int
    output_tokens: int

    def cost(self) -> Decimal | None:
        price = PRICES.get(self.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1_000_000


@dataclass(frozen=True)
class Answer:
    """A reply, the usage of each model call, and the data the system based it on, one
    fact per line. A system that retrieves nothing has no evidence."""

    reply: Reply
    usage: tuple[Usage, ...]
    evidence: tuple[str, ...] | None = None


class System(Protocol):
    """Anything that answers a question, such as the baseline or the agent."""

    name: str

    async def answer(self, question: str) -> Answer: ...


class Result(BaseModel):
    """One question of one run."""

    model_config = ConfigDict(frozen=True)

    run: int
    id: str
    category: str
    question: str
    expected_behavior: str
    behavior: str | None
    text: str | None
    error: str | None
    correct: bool
    behavior_correct: bool
    values_found: int
    values_expected: int
    place_found: bool | None
    latest_period_named: bool | None
    seconds: float
    input_tokens: int
    output_tokens: int
    cost: Decimal | None
    evidence: list[str] | None = None


async def run_once(
    system: System,
    questions: Sequence[GeneratedQuestion],
    *,
    run: int = 1,
    concurrency: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> list[Result]:
    """Every question through the system, at most `concurrency` at a time, in input order."""
    slots = asyncio.Semaphore(concurrency)
    done = 0

    async def one(question: GeneratedQuestion) -> Result:
        nonlocal done
        async with slots:
            result = await _answer(system, question, run)
        done += 1
        if progress is not None:
            progress(done, len(questions))
        return result

    return list(await asyncio.gather(*(one(q) for q in questions)))


async def _answer(system: System, question: GeneratedQuestion, run: int) -> Result:
    start = time.perf_counter()
    try:
        answer = await system.answer(question.question)
    except Exception as exc:  # noqa: BLE001 - one failed question must not end the run
        return Result(
            run=run,
            id=question.id,
            category=question.category,
            question=question.question,
            expected_behavior=question.behavior,
            behavior=None,
            text=None,
            error=f"{type(exc).__name__}: {exc}",
            correct=False,
            behavior_correct=False,
            values_found=0,
            values_expected=len(question.expected),
            place_found=None,
            latest_period_named=None,
            seconds=time.perf_counter() - start,
            input_tokens=0,
            output_tokens=0,
            cost=None,
        )
    seconds = time.perf_counter() - start
    result = score(question, answer.reply)
    costs = [usage.cost() for usage in answer.usage]
    return Result(
        run=run,
        id=question.id,
        category=question.category,
        question=question.question,
        expected_behavior=question.behavior,
        behavior=answer.reply.behavior,
        text=answer.reply.text,
        error=None,
        correct=result.correct,
        behavior_correct=result.behavior_correct,
        values_found=result.values_found,
        values_expected=result.values_expected,
        place_found=result.place_found,
        latest_period_named=result.latest_period_named,
        seconds=seconds,
        input_tokens=sum(usage.input_tokens for usage in answer.usage),
        output_tokens=sum(usage.output_tokens for usage in answer.usage),
        cost=None if None in costs else sum((c for c in costs if c is not None), Decimal(0)),
        evidence=list(answer.evidence) if answer.evidence is not None else None,
    )


def write_results(results: Sequence[Result], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in results), encoding="utf-8")


def load_results(path: Path) -> list[Result]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Result.model_validate_json(line) for line in lines if line]
