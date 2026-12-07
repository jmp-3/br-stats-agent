"""The HTTP API: a conversation message or a question in, the steps and the answer out as
server-sent events."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from importlib.resources import files
from typing import Any, Protocol
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from br_stats_agent.agent.system import AgentSystem, Event
from br_stats_agent.config import get_settings

log = logging.getLogger(__name__)

PAGE = files("br_stats_agent").joinpath("web/index.html").read_text(encoding="utf-8")


class Agent(Protocol):
    def stream(
        self, thread_id: str, *, question: str | None = None, choice: str | None = None
    ) -> AsyncIterator[Event]: ...

    def chat(self, thread_id: str, message: str) -> AsyncIterator[Event]: ...


# A thread id is the server's: 32 random hex digits. One the client made up, as "t1",
# could be another client's conversation.
THREAD_ID = r"^[0-9a-f]{32}$"


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    thread_id: str | None = Field(
        default=None,
        pattern=THREAD_ID,
        description="Omit to start a conversation; the reply gives one",
    )


class Chat(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    thread_id: str | None = Field(
        default=None,
        pattern=THREAD_ID,
        description="Omit to start a conversation; the reply gives one",
    )


class Resume(BaseModel):
    thread_id: str = Field(pattern=THREAD_ID)
    choice: str = Field(min_length=1, max_length=200, description="One of the options")


def _durable_agent() -> AbstractAsyncContextManager[Any]:
    return AgentSystem(get_settings(), durable=True)


def create_app(agent: Callable[[], AbstractAsyncContextManager[Any]] = _durable_agent) -> FastAPI:
    """`agent` opens the agent for the app's lifetime; tests pass a fake."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with agent() as opened:
            app.state.agent = opened
            yield

    app = FastAPI(title="Brazilian Statistics Assistant", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def page() -> str:
        return PAGE

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_class=EventSourceResponse)
    async def chat(body: Chat, request: Request) -> AsyncIterator[ServerSentEvent]:
        """One message of a conversation: a `step` for each tool the assistant calls,
        then its `answer`. Send the next message with the same thread_id."""
        thread_id = body.thread_id or uuid4().hex
        stream = request.app.state.agent.chat(thread_id, body.message)
        async for event in _guarded(stream, thread_id):
            yield event

    @app.post("/ask", response_class=EventSourceResponse)
    async def ask(body: Ask, request: Request) -> AsyncIterator[ServerSentEvent]:
        """Stream the steps, then an `answer` or a `clarify` event. Answer a `clarify`
        event with /resume and the same thread_id."""
        thread_id = body.thread_id or uuid4().hex
        stream = request.app.state.agent.stream(thread_id, question=body.question)
        async for event in _guarded(stream, thread_id):
            yield event

    @app.post("/resume", response_class=EventSourceResponse)
    async def resume(body: Resume, request: Request) -> AsyncIterator[ServerSentEvent]:
        """Go on after a clarification with the option the user chose."""
        stream = request.app.state.agent.stream(body.thread_id, choice=body.choice)
        async for event in _guarded(stream, body.thread_id):
            yield event

    return app


async def _guarded(stream: AsyncIterator[Event], thread_id: str) -> AsyncIterator[ServerSentEvent]:
    """The events, and an `error` event in place of a failure halfway through the stream,
    when the status code has already been sent."""
    try:
        async for event in stream:
            yield _event(event.kind, event.data)
    except Exception:
        log.exception("thread %s failed", thread_id)
        yield _event("error", {"thread_id": thread_id, "text": "Algo deu errado. Tente de novo."})


def _event(kind: str, data: dict[str, Any]) -> ServerSentEvent:
    # JSON written by hand to keep accents readable: "desocupação", not "desocupa\u00e7\u00e3o".
    return ServerSentEvent(event=kind, raw_data=json.dumps(data, ensure_ascii=False))
