"""The agent as a harness `System`, with the connections it holds for a whole run."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Literal, Self
from uuid import uuid4

from langgraph.types import Command

from br_stats_agent.agent.catalog import load_catalog
from br_stats_agent.agent.chat import build_chat, stream_chat
from br_stats_agent.agent.graph import (
    Ablation,
    AgentState,
    Deps,
    build_graph,
    evidence,
    memory_checkpointer,
    serializer,
)
from br_stats_agent.agent.llm import ChatLlm, ChatModel, Llm
from br_stats_agent.bcb.olinda import OlindaClient
from br_stats_agent.bcb.sgs import SgsClient
from br_stats_agent.cache import PostgresResponseCache
from br_stats_agent.config import Settings
from br_stats_agent.db import open_checkpointer, open_pool
from br_stats_agent.evals.harness import Answer
from br_stats_agent.evals.scoring import Reply
from br_stats_agent.http import JsonHttpClient
from br_stats_agent.ibge.sidra import SidraClient
from br_stats_agent.scope import load_scope
from br_stats_agent.search.embeddings import TitanEmbedder
from br_stats_agent.search.hybrid import Searcher, SearchHit
from br_stats_agent.tracing import finish, request_span, setup_tracing


@dataclass(frozen=True)
class Event:
    """One server-sent event: a finished step, then the answer or a clarification
    question. `data` is what the client receives as JSON."""

    kind: Literal["step", "answer", "clarify", "error"]
    data: dict[str, Any]


class AgentSystem:
    """Use as `async with AgentSystem(settings) as agent: await agent.answer(question)`.
    With `durable`, conversations are checkpointed in Postgres and survive a restart.
    `without` turns parts of the graph off, for an evaluation run."""

    def __init__(
        self,
        settings: Settings,
        llm: Llm | None = None,
        *,
        chat_model: ChatModel | None = None,
        durable: bool = False,
        without: frozenset[Ablation] = frozenset(),
    ) -> None:
        self.model = settings.agent_model
        self.name = f"agent {self.model}"
        self._settings = settings
        if llm is None or chat_model is None:
            model = ChatLlm(settings.agent_model, settings.llm_region)
            llm, chat_model = llm or model, chat_model or model
        self._llm = llm
        self._chat_model = chat_model
        self._durable = durable
        self._without = without
        self._stack = AsyncExitStack()
        self._graph: Any = None
        self._chat: Any = None

    async def __aenter__(self) -> Self:
        settings = self._settings
        if settings.tracing:
            setup_tracing(settings.aws_region)
        pool = await self._stack.enter_async_context(open_pool(settings.database_url))
        cache = PostgresResponseCache(pool, ttl_seconds=settings.cache_ttl_seconds)

        def http(base_url: str) -> JsonHttpClient:
            return JsonHttpClient(
                base_url,
                timeout=settings.http_timeout_seconds,
                max_attempts=settings.http_max_attempts,
                user_agent=settings.user_agent,
                cache=cache,
            )

        ibge = await self._stack.enter_async_context(http(settings.sidra_base_url))
        bcb = await self._stack.enter_async_context(http(settings.bcb_api_base_url))
        olinda = await self._stack.enter_async_context(http(settings.olinda_base_url))
        embedder = TitanEmbedder.for_region(settings.aws_region, settings.embedding_model)
        deps = Deps(
            llm=self._llm,
            searcher=Searcher(pool, embedder),
            catalog=await load_catalog(pool, load_scope()),
            sidra=SidraClient(ibge),
            sgs=SgsClient(bcb),
            focus=OlindaClient(olinda),
            without=self._without,
        )
        if self._durable:
            checkpointer: Any = await self._stack.enter_async_context(
                open_checkpointer(settings.database_url, serializer())
            )
        else:
            checkpointer = memory_checkpointer()
        self._deps = deps
        self._graph = build_graph(deps, checkpointer)
        self._chat = build_chat(self._chat_model, self, checkpointer)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._stack.aclose()

    async def run(self, question: str, thread_id: str | None = None) -> AgentState:
        """The final state, or, when the graph asks which place was meant, the state so
        far with the question in `text` and the choices in `options`."""
        thread_id = thread_id or uuid4().hex
        config = {"configurable": {"thread_id": thread_id}}
        with request_span(thread_id, question=question) as span:
            state = await self._graph.ainvoke({"question": question, "usage": []}, config)
            finish(span, state)
        return _settled(state)

    async def search(self, query: str, limit: int) -> list[SearchHit]:
        """Every SIDRA table, SGS series and Focus indicator, in scope or not."""
        return await self._deps.searcher.search(query, limit=limit)

    def describe_table(self, table_id: int) -> str | None:
        """A scope table's variables, categories, levels and periods, as the planner reads
        them; None for a table outside the scope."""
        if table_id not in self._deps.catalog.tables:
            return None
        hit = SearchHit("sidra", str(table_id), "", True, False, 0.0)
        return self._deps.catalog.describe([hit])[0]

    async def resume(self, thread_id: str, choice: str) -> AgentState:
        """Go on after a clarification question with the user's choice."""
        config = {"configurable": {"thread_id": thread_id}}
        with request_span(thread_id, choice=choice) as span:
            state = await self._graph.ainvoke(Command(resume=choice), config)
            finish(span, state)
        return _settled(state)

    def stream(
        self, thread_id: str, *, question: str | None = None, choice: str | None = None
    ) -> AsyncIterator[Event]:
        """Start a conversation with `question`, or go on after a clarification with
        `choice`, and yield an event as each step finishes."""
        payload: Any = Command(resume=choice) if question is None else {"question": question}
        if question is not None:
            payload["usage"] = []
        return stream_events(self._graph, payload, thread_id)

    async def chat(self, thread_id: str, message: str) -> AsyncIterator[Event]:
        """One message of a conversation: a `step` for each tool the model calls, then
        the `answer`."""
        async for event in stream_chat(self._chat, thread_id, message):
            kind = event.pop("kind")
            yield Event(kind, event)

    async def answer(self, question: str) -> Answer:
        state = await self.run(question)
        reply = Reply(behavior=state["behavior"], text=state["text"])
        return Answer(reply, tuple(state.get("usage", [])), tuple(evidence(state)))


async def stream_events(graph: Any, payload: Any, thread_id: str) -> AsyncIterator[Event]:
    """The graph's steps as events, then the verified answer. The answer's text is not
    streamed token by token: the verifier may still reject it."""
    config = {"configurable": {"thread_id": thread_id}}
    asked = (
        {"choice": payload.resume}
        if isinstance(payload, Command)
        else {"question": payload["question"]}
    )
    with request_span(thread_id, **asked) as span:
        async for update in graph.astream(payload, config, stream_mode="updates"):
            for node, values in update.items():
                if node == "__interrupt__":
                    span.set_attribute("bsa.behavior", "clarify")
                    question = values[0].value
                    yield Event("clarify", {"thread_id": thread_id, **question})
                    return
                yield Event("step", {"node": node, **_step_detail(node, values or {})})
        state = (await graph.aget_state(config)).values
        finish(span, state)
    yield Event(
        "answer",
        {
            "thread_id": thread_id,
            "behavior": state.get("behavior"),
            "reason": state.get("reason"),
            "text": state.get("text", ""),
            "source": state.get("source"),
        },
    )


def _step_detail(node: str, values: dict[str, Any]) -> dict[str, Any]:
    """What a client may show of a step: never the model's draft, which is unverified."""
    if node == "route":
        return {"destination": values.get("destination")}
    if node == "plan" and values.get("plan") is not None:
        plan = values["plan"]
        return {"source": plan.source, "table": plan.table or plan.series or plan.indicator}
    if node == "validate" or (node == "fetch" and values.get("errors")):
        return {"errors": values.get("errors", [])}
    return {}


def _settled(state: dict[str, Any]) -> AgentState:
    interrupts = state.pop("__interrupt__", None)
    if interrupts:
        question = interrupts[0].value
        state.update(behavior="clarify", text=question["question"], options=question["options"])
    return state  # type: ignore[return-value]
