"""The agent as a harness `System`, with the connections it holds for a whole run."""

from __future__ import annotations

from contextlib import AsyncExitStack
from types import TracebackType
from typing import Any, Self

from br_stats_agent.agent.catalog import load_catalog
from br_stats_agent.agent.graph import AgentState, Deps, build_graph, evidence
from br_stats_agent.agent.llm import ChatLlm, Llm
from br_stats_agent.bcb.olinda import OlindaClient
from br_stats_agent.bcb.sgs import SgsClient
from br_stats_agent.cache import PostgresResponseCache
from br_stats_agent.config import Settings
from br_stats_agent.db import open_pool
from br_stats_agent.evals.harness import Answer
from br_stats_agent.evals.scoring import Reply
from br_stats_agent.http import JsonHttpClient
from br_stats_agent.ibge.sidra import SidraClient
from br_stats_agent.scope import load_scope
from br_stats_agent.search.embeddings import TitanEmbedder
from br_stats_agent.search.hybrid import Searcher


class AgentSystem:
    """Use as `async with AgentSystem(settings) as agent: await agent.answer(question)`."""

    def __init__(self, settings: Settings, llm: Llm | None = None) -> None:
        self.model = settings.agent_model
        self.name = f"agent {self.model}"
        self._settings = settings
        self._llm = llm or ChatLlm(settings.agent_model, settings.llm_region)
        self._stack = AsyncExitStack()
        self._graph: Any = None

    async def __aenter__(self) -> Self:
        settings = self._settings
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
        )
        self._graph = build_graph(deps)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._stack.aclose()

    async def run(self, question: str) -> AgentState:
        state: AgentState = await self._graph.ainvoke({"question": question, "usage": []})
        return state

    async def answer(self, question: str) -> Answer:
        state = await self.run(question)
        reply = Reply(behavior=state["behavior"], text=state["text"])
        return Answer(reply, tuple(state.get("usage", [])), tuple(evidence(state)))
