"""Rewrites template questions the way a person would ask them.

An LLM writes each paraphrase, and code checks that it kept every number, month,
place and state of the template, added no state or number, and is at most twice as long.
A paraphrase that fails the check is asked for once more, then the template is kept.
Paraphrases are cached in a JSON file in the repository, so a rerun repeats them
without a request.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from anthropic import AsyncAnthropicBedrock, RateLimitError

from br_stats_agent.evals.questions import QUESTIONS_DIR, GeneratedQuestion
from br_stats_agent.evals.wording import MONTHS
from br_stats_agent.text import normalize

DEFAULT_CACHE = QUESTIONS_DIR / "paraphrases.json"

STYLES = {
    "plain": "a direct, natural question",
    "casual": "informal and conversational, as typed in a chat",
    "terse": "short, like a query typed in a search box; articles and verbs may be dropped",
    "formal": "formal, as a journalist or a civil servant would write it",
}

SYSTEM_PROMPT = """You rewrite benchmark questions about Brazilian official statistics \
the way a real person would ask them, in Brazilian Portuguese.

Rules:
- Keep the meaning exactly. The rewritten question must have the same answer.
- Keep every place name, state, date, period and number. Write every number in \
digits, ordinals included: "2º trimestre", never "segundo trimestre".
- Add nothing: no state, place, source, year or detail that the question does not have.
- You may change the wording, the word order and the vocabulary, for example \
"taxa de desocupação" to "desemprego".

Reply with the rewritten question only."""

# Full state names that are also common words once accents are dropped.
_ACCENT_SENSITIVE_STATES = {"Pará"}


class ChatModel(Protocol):
    async def complete(self, system: str, prompt: str) -> str | None:
        """The model's reply, or None when it declines."""
        ...


@dataclass(frozen=True)
class StateName:
    acronym: str
    name: str


def style_for(template: str) -> str:
    """The style of a template's paraphrase, fixed by the template text."""
    return sorted(STYLES)[random.Random(template).randrange(len(STYLES))]


def missing_terms(
    template: str, paraphrase: str, places: Sequence[str], states: Sequence[StateName]
) -> list[str]:
    """What the paraphrase lost or added. Empty means it passes."""
    problems = []
    kept = normalize(paraphrase)
    template_numbers = set(re.findall(r"\d+", template))
    paraphrase_numbers = set(re.findall(r"\d+", paraphrase))
    for number in sorted(template_numbers - paraphrase_numbers):
        problems.append(f"number {number}")
    for number in sorted(
        paraphrase_numbers - template_numbers - _implied_numbers(template, places)
    ):
        problems.append(f"added number {number}")
    for month in MONTHS:
        if _has_word(normalize(template), normalize(month)) and not _has_word(
            kept, normalize(month)
        ):
            problems.append(f"month {month}")
    for place in places:
        if not _has_word(kept, normalize(place)):
            problems.append(f"place {place}")
    template_states = _states_in(template, states)
    for state in sorted(_states_in(paraphrase, states) - template_states):
        problems.append(f"added state {state}")
    for state in sorted(template_states - _states_in(paraphrase, states)):
        problems.append(f"state {state}")
    if len(paraphrase) > 2 * len(template):
        problems.append("more than twice as long as the question")
    return problems


def _implied_numbers(template: str, places: Sequence[str]) -> set[str]:
    """Numbers a faithful rewrite may add: the year before a year the template compares
    with "o ano anterior", and how many places it compares."""
    implied = set()
    if "ano anterior" in normalize(template):
        implied |= {str(int(year) - 1) for year in re.findall(r"\b\d{4}\b", template)}
    if len(places) > 1:
        implied.add(str(len(places)))
    return implied


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) is not None


def _states_in(text: str, states: Sequence[StateName]) -> set[str]:
    """The acronyms of the states the text names, by acronym or by full name."""
    found = set()
    normalized = normalize(text)
    for state in states:
        if re.search(rf"\b{state.acronym}\b", text):
            found.add(state.acronym)
        elif state.name in _ACCENT_SENSITIVE_STATES:
            if re.search(rf"(?<!\w){state.name}(?!\w)", text, flags=re.IGNORECASE):
                found.add(state.acronym)
        elif _has_word(normalized, normalize(state.name)):
            found.add(state.acronym)
    return found


def _place_names(question: GeneratedQuestion) -> list[str]:
    """Place names the template wrote, without the "(UF)" of a municipality.

    A national question keeps Brazil as its place without naming it, so only the names
    in the template text count.
    """
    names = {place.name.split(" (")[0] for place in question.places}
    if question.candidates:
        names.add(question.candidates[0].name.split(" (")[0])
    template = normalize(question.template_question)
    return sorted(name for name in names if _has_word(template, normalize(name)))


class Paraphraser:
    def __init__(
        self,
        model: ChatModel,
        model_name: str,
        states: Sequence[StateName],
        *,
        cache_path: Path = DEFAULT_CACHE,
        concurrency: int = 2,
    ) -> None:
        self._model = model
        self._model_name = model_name
        self._states = states
        self._cache_path = cache_path
        self._cache: dict[str, str | None] = (
            json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        )
        self._limit = asyncio.Semaphore(concurrency)

    async def paraphrase_all(
        self, questions: Sequence[GeneratedQuestion]
    ) -> list[GeneratedQuestion]:
        try:
            results = await asyncio.gather(*(self._one(q) for q in questions))
        finally:
            self._save()
        return list(results)

    async def _one(self, question: GeneratedQuestion) -> GeneratedQuestion:
        template = question.template_question
        style = style_for(template)
        key = f"{self._model_name}|{style}|{template}"
        if key not in self._cache:
            async with self._limit:
                self._cache[key] = await self._ask(question, style)
        paraphrase = self._cache[key]
        if paraphrase is None:
            return question.model_copy(update={"question": template, "paraphrase_style": None})
        return question.model_copy(update={"question": paraphrase, "paraphrase_style": style})

    async def _ask(self, question: GeneratedQuestion, style: str) -> str | None:
        template = question.template_question
        prompt = f"Style: {STYLES[style]}.\n\nQuestion: {template}"
        for _ in range(2):
            reply = await self._model.complete(SYSTEM_PROMPT, prompt)
            if reply is None:
                return None
            paraphrase = " ".join(reply.split()).strip('"')
            problems = missing_terms(template, paraphrase, _place_names(question), self._states)
            if not problems:
                return paraphrase
            prompt = (
                f"Style: {STYLES[style]}.\n\nQuestion: {template}\n\n"
                f"A previous rewrite was rejected: {paraphrase}\n"
                f"It lost or added: {', '.join(problems)}."
            )
        return None

    def _save(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self._cache, ensure_ascii=False, indent=1, sort_keys=True)
        self._cache_path.write_text(text + "\n", encoding="utf-8")


class BedrockChat:
    """A Claude model on Amazon Bedrock, as a `ChatModel`."""

    def __init__(self, client: AsyncAnthropicBedrock, model: str, *, max_tokens: int = 400) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    async def complete(self, system: str, prompt: str) -> str | None:
        wait = 10.0
        while True:
            try:
                response = await self._client.messages.create(
                    model=self._model,
                    max_tokens=self._max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                )
                break
            except RateLimitError:
                # Bedrock's on-demand quota for a model can be a few requests a minute.
                if wait > 120:
                    raise
                await asyncio.sleep(wait)
                wait *= 2
        if response.stop_reason == "refusal":
            return None
        text = "".join(block.text for block in response.content if block.type == "text")
        return text or None
