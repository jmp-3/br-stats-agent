"""An LLM judge of faithfulness: is every claim in a reply supported by the data behind it?

Code scores the numbers. The judge reads the rest of the text, where a reply can add a
source, a comparison or a trend that no data supports. It lists the reply's claims and
marks each one, and the score is the share supported. A reply with no claims, such as a
question back to the user, has no score.
"""

from __future__ import annotations

import asyncio
import csv
import io
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import boto3
from botocore.config import Config
from pydantic import BaseModel, ConfigDict

from br_stats_agent.evals.harness import Result, Usage
from br_stats_agent.evals.measures import CATEGORIES
from br_stats_agent.evals.questions import GeneratedQuestion

if TYPE_CHECKING:
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient

SYSTEM_PROMPT = """You check whether a reply about Brazilian official statistics says \
only what its data supports. The reply is in Portuguese.

List every factual claim in the reply: a number, a place, a period, a source, a \
comparison, a ranking or a trend. Split a sentence with several facts into one claim \
per fact. Questions to the user, offers of help and statements that data is not \
available are not claims.

A claim is supported when the data states it, or states it rounded or in another unit \
("63,2 bilhões de reais" for 63202349 Mil Reais). A difference or percentage is \
supported only when the data lists it. Anything else is not supported, even if it is \
true.

Reply by calling the tool `verdict`."""

VERDICT_TOOL: dict[str, Any] = {
    "toolSpec": {
        "name": "verdict",
        "description": "The claims in the reply, each marked supported or not.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "claim": {
                                    "type": "string",
                                    "description": "The claim, quoted or close",
                                },
                                "supported": {"type": "boolean"},
                                "reason": {"type": "string", "description": "One short sentence"},
                            },
                            "required": ["claim", "supported", "reason"],
                        },
                    }
                },
                "required": ["claims"],
            }
        },
    }
}

_SOURCES = {
    "sidra": "IBGE, SIDRA table {}",
    "sgs": "Banco Central, SGS series {}",
    "focus": "Banco Central, Focus market expectations for {}",
}


class Claim(BaseModel):
    model_config = ConfigDict(frozen=True)

    claim: str
    supported: bool
    reason: str


class _Verdict(BaseModel):
    claims: list[Claim]


class Judgment(BaseModel):
    """The judge's verdict on one result."""

    model_config = ConfigDict(frozen=True)

    run: int
    id: str
    claims: list[Claim]
    faithfulness: float | None
    cost: Decimal | None


def faithfulness(claims: Sequence[Claim]) -> float | None:
    return sum(c.supported for c in claims) / len(claims) if claims else None


def evidence_for(question: GeneratedQuestion) -> list[str]:
    """The true data behind a question, for a system that retrieved none of its own."""
    lines = []
    for document in question.documents:
        kind, _, source_id = document.partition(":")
        if kind in _SOURCES:
            lines.append("Source: " + _SOURCES[kind].format(source_id))
    for observation in question.observations:
        place = f"{observation.place.name}, " if observation.place else ""
        lines.append(f"{place}{observation.period}: {observation.value} {observation.unit}")
    for expected in question.expected:
        lines.append(f"{expected.label}: {expected.value} {expected.unit}")
    if question.candidates:
        names = ", ".join(candidate.name for candidate in question.candidates)
        lines.append(f"Municipalities with this name: {names}")
    if question.latest_period:
        lines.append(f"Latest published period: {question.latest_period}")
    return lines


class VerdictModel(Protocol):
    async def verdict(self, system: str, prompt: str) -> tuple[list[Claim], Usage]: ...


class BedrockVerdict:
    """A Bedrock model, through the Converse API, made to answer through the `verdict` tool."""

    def __init__(self, client: BedrockRuntimeClient, model: str, *, max_tokens: int = 1500) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    @classmethod
    def for_region(cls, region: str, model: str) -> BedrockVerdict:
        config = Config(retries={"mode": "adaptive", "max_attempts": 10})
        return cls(boto3.client("bedrock-runtime", region_name=region, config=config), model)

    async def verdict(self, system: str, prompt: str) -> tuple[list[Claim], Usage]:
        response = await asyncio.to_thread(self._converse, system, prompt)
        usage = Usage(
            self._model, response["usage"]["inputTokens"], response["usage"]["outputTokens"]
        )
        for block in response["output"]["message"]["content"]:
            if "toolUse" in block:
                return _Verdict.model_validate(block["toolUse"]["input"]).claims, usage
        raise ValueError(f"the judge called no tool (stop reason {response['stopReason']})")

    def _converse(self, system: str, prompt: str) -> Any:
        return self._client.converse(
            modelId=self._model,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            toolConfig={"tools": [VERDICT_TOOL], "toolChoice": {"tool": {"name": "verdict"}}},  # type: ignore[list-item]
            inferenceConfig={"maxTokens": self._max_tokens, "temperature": 0},
        )


def prompt_for(question: str, reply: str, evidence: Sequence[str]) -> str:
    data = "\n".join(f"- {line}" for line in evidence) or "- (none)"
    return f"Question:\n{question}\n\nData:\n{data}\n\nReply:\n{reply}"


async def judge_results(
    model: VerdictModel,
    results: Sequence[Result],
    questions: Sequence[GeneratedQuestion],
    *,
    concurrency: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> list[Judgment]:
    """A judgment for every result with a reply. A result's own evidence is used when it
    has some; otherwise the question's true data."""
    by_id = {question.id: question for question in questions}
    todo = [r for r in results if r.text]
    slots = asyncio.Semaphore(concurrency)
    done = 0

    async def one(result: Result) -> Judgment:
        nonlocal done
        evidence = result.evidence
        if evidence is None:
            evidence = evidence_for(by_id[result.id])
        async with slots:
            claims, usage = await model.verdict(
                SYSTEM_PROMPT, prompt_for(result.question, result.text or "", evidence)
            )
        done += 1
        if progress is not None:
            progress(done, len(todo))
        return Judgment(
            run=result.run,
            id=result.id,
            claims=claims,
            faithfulness=faithfulness(claims),
            cost=usage.cost(),
        )

    return list(await asyncio.gather(*(one(r) for r in todo)))


def markdown(judgments: Sequence[Judgment], model: str) -> str:
    scored = [j.faithfulness for j in judgments if j.faithfulness is not None]
    claims = [c for j in judgments for c in j.claims]
    costs = [j.cost for j in judgments]
    cost = "n/a" if None in costs else f"${sum(c for c in costs if c is not None):.4f}"
    mean = f"{sum(scored) / len(scored) * 100:.1f}%" if scored else "n/a"
    lines = [
        "## Faithfulness",
        "",
        f"Judged by `{model}`, which lists each claim in a reply and checks it against the data.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Mean faithfulness | {mean} |",
        f"| Replies judged | {len(judgments)} |",
        f"| Replies with claims | {len(scored)} |",
        f"| Claims supported | {sum(c.supported for c in claims)} of {len(claims)} |",
        f"| Cost of judging | {cost} |",
    ]
    return "\n".join(lines) + "\n"


def with_section(report: str, section: str) -> str:
    """The report with its faithfulness section replaced, placed before the wrong answers."""
    heading = section.split("\n", 1)[0]
    parts = report.split("\n## ")
    kept = [parts[0]] + [p for p in parts[1:] if not ("## " + p).startswith(heading)]
    report = "\n## ".join(kept)
    marker = "\n## Wrong answers"
    if marker in report:
        head, tail = report.split(marker, 1)
        return f"{head.rstrip()}\n\n{section}{marker}{tail}"
    return f"{report.rstrip()}\n\n{section}"


def write_judgments(judgments: Sequence[Judgment], path: Path) -> None:
    path.write_text("".join(j.model_dump_json() + "\n" for j in judgments), encoding="utf-8")


def load_judgments(path: Path) -> list[Judgment]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Judgment.model_validate_json(line) for line in lines if line]


def label_sheet(
    judgments: Sequence[Judgment],
    results: Sequence[Result],
    *,
    count: int,
    seed: int,
) -> str:
    """A CSV of `count` judged replies with claims, spread over the categories, one row
    per claim, with an empty `human` column to fill with yes or no."""
    by_key = {(r.run, r.id): r for r in results}
    with_claims = [j for j in judgments if j.claims]
    rng = random.Random(seed)
    rng.shuffle(with_claims)
    by_category: dict[str, list[Judgment]] = {}
    for judgment in with_claims:
        category = by_key[(judgment.run, judgment.id)].category
        by_category.setdefault(category, []).append(judgment)
    queues = [by_category[c] for c in CATEGORIES if c in by_category]
    chosen: list[Judgment] = []
    while len(chosen) < count and any(queues):
        for queue in queues:
            if queue and len(chosen) < count:
                chosen.append(queue.pop())
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["run", "id", "question", "reply", "claim", "judge", "human", "reason"])
    for judgment in chosen:
        result = by_key[(judgment.run, judgment.id)]
        for claim in judgment.claims:
            writer.writerow(
                [
                    judgment.run,
                    judgment.id,
                    result.question,
                    result.text,
                    claim.claim,
                    "yes" if claim.supported else "no",
                    "",
                    claim.reason,
                ]
            )
    return out.getvalue()


@dataclass(frozen=True)
class Agreement:
    labels: int
    agreement: float
    kappa: float | None


def _yes(value: str) -> bool | None:
    text = value.strip().casefold()
    if text in ("yes", "y", "sim", "s", "1", "true"):
        return True
    if text in ("no", "n", "nao", "não", "0", "false"):
        return False
    return None


def agreement(sheet: str) -> Agreement:
    """How often the judge matches the human labels, and Cohen's kappa, which discounts
    the agreement two raters would reach by chance."""
    pairs = []
    for row in csv.DictReader(io.StringIO(sheet)):
        judge, human = _yes(row["judge"]), _yes(row["human"])
        if judge is not None and human is not None:
            pairs.append((judge, human))
    if not pairs:
        return Agreement(0, 0.0, None)
    total = len(pairs)
    observed = sum(j == h for j, h in pairs) / total
    judge_yes = sum(j for j, _ in pairs) / total
    human_yes = sum(h for _, h in pairs) / total
    chance = judge_yes * human_yes + (1 - judge_yes) * (1 - human_yes)
    kappa = None if chance == 1 else (observed - chance) / (1 - chance)
    return Agreement(total, observed, kappa)
