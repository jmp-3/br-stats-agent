"""The search, the scope tables and the agent as MCP tools, for other agents."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, Literal, Protocol
from uuid import uuid4

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from br_stats_agent.agent.graph import AgentState, Reason, evidence
from br_stats_agent.search.hybrid import SearchHit

INSTRUCTIONS = """Brazilian official statistics from IBGE and Banco Central. \
`ask` answers a question in Portuguese with numbers checked against the source, asks \
which place was meant, or refuses. `search_tables` finds SIDRA tables, SGS series and \
Focus indicators; `describe_table` lists what a scope table holds."""

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=True)


class Agent(Protocol):
    async def run(self, question: str, thread_id: str | None = None) -> AgentState: ...

    async def resume(self, thread_id: str, choice: str) -> AgentState: ...

    async def search(self, query: str, limit: int) -> list[SearchHit]: ...

    def describe_table(self, table_id: int) -> str | None: ...


class Table(BaseModel):
    kind: Literal["sidra", "sgs", "focus"]
    id: str
    title: str
    in_scope: bool = Field(description="Whether `ask` can answer from it")
    discontinued: bool


class Reply(BaseModel):
    behavior: Literal["answer", "clarify", "refuse"]
    text: str
    reason: Reason | None = Field(default=None, description="With `refuse`: why")
    options: list[str] = Field(
        default_factory=list, description="With `clarify`: the places to choose from"
    )
    thread_id: str = Field(description="Pass to `choose` to answer a clarification")
    evidence: list[str] = Field(
        default_factory=list, description="The values and computed facts behind the answer"
    )


def create_server(open_agent: Callable[[], AbstractAsyncContextManager[Agent]]) -> MCPServer[Agent]:
    @asynccontextmanager
    async def lifespan(_: MCPServer[Agent]) -> AsyncIterator[Agent]:
        async with open_agent() as agent:
            yield agent

    server: MCPServer[Agent] = MCPServer(
        "br-stats-agent", instructions=INSTRUCTIONS, lifespan=lifespan
    )

    def agent_of(ctx: Context[Agent, Any]) -> Agent:
        return ctx.request_context.lifespan_context

    @server.tool(annotations=READ_ONLY)
    async def ask(question: str, ctx: Context[Agent, Any]) -> Reply:
        """Answer a question about Brazilian official statistics, in Portuguese, e.g.
        "Qual a população de Campinas no Censo 2022?"."""
        thread_id = uuid4().hex
        return _reply(await agent_of(ctx).run(question, thread_id), thread_id)

    @server.tool(annotations=READ_ONLY)
    async def choose(thread_id: str, choice: str, ctx: Context[Agent, Any]) -> Reply:
        """Answer a clarification from `ask` with one of its options."""
        return _reply(await agent_of(ctx).resume(thread_id, choice), thread_id)

    @server.tool(annotations=READ_ONLY)
    async def search_tables(
        query: str, ctx: Context[Agent, Any], limit: int = Field(default=10, ge=1, le=50)
    ) -> list[Table]:
        """Find the SIDRA tables, SGS series and Focus indicators about a topic."""
        hits = await agent_of(ctx).search(query, limit)
        return [
            Table(
                kind=hit.kind,  # type: ignore[arg-type]
                id=hit.source_id,
                title=hit.title,
                in_scope=hit.in_scope,
                discontinued=hit.discontinued,
            )
            for hit in hits
        ]

    @server.tool(annotations=READ_ONLY)
    def describe_table(table_id: int, ctx: Context[Agent, Any]) -> str:
        """The variables, categories, territorial levels and periods of a SIDRA table in
        scope."""
        description = agent_of(ctx).describe_table(table_id)
        if description is None:
            raise ToolError(
                f"Table {table_id} is not in scope; search_tables lists the ones that are."
            )
        return description

    return server


def _reply(state: AgentState, thread_id: str) -> Reply:
    behavior = state.get("behavior", "refuse")
    return Reply(
        behavior=behavior,
        text=state.get("text", ""),
        reason=state.get("reason"),
        options=state.get("options", []),
        thread_id=thread_id,
        evidence=evidence(state) if behavior == "answer" else [],
    )
