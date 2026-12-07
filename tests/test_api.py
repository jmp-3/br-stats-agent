"""The HTTP API with a fake agent, and the event stream of the real graph with fakes."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi.testclient import TestClient

from br_stats_agent.agent.system import Event, stream_events
from br_stats_agent.api import create_app
from tests.test_agent import FakeLlm, _graph, _plan

C1, T1, T2 = "c" * 32, "a" * 32, "b" * 32


class FakeAgent:
    def __init__(self, events: list[Event] | None = None, fail: bool = False) -> None:
        self.events = events or []
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    async def stream(
        self, thread_id: str, *, question: str | None = None, choice: str | None = None
    ) -> AsyncIterator[Event]:
        self.calls.append({"thread_id": thread_id, "question": question, "choice": choice})
        for event in self.events:
            yield event
        if self.fail:
            raise RuntimeError("Bedrock is down")

    async def chat(self, thread_id: str, message: str) -> AsyncIterator[Event]:
        self.calls.append({"thread_id": thread_id, "message": message})
        for event in self.events:
            yield event


def _client(agent: FakeAgent) -> TestClient:
    @asynccontextmanager
    async def opened() -> AsyncIterator[FakeAgent]:
        yield agent

    return TestClient(create_app(opened))


def _events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """(event, data) pairs from a text/event-stream body."""
    found = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            found.append((fields["event"], json.loads(fields["data"])))
    return found


def test_ask_streams_the_steps_and_the_answer_with_a_new_thread() -> None:
    agent = FakeAgent(
        [
            Event("step", {"node": "route", "destination": "ibge"}),
            Event("answer", {"behavior": "answer", "text": "14.141.626 pessoas"}),
        ]
    )
    with _client(agent) as client:
        response = client.post("/ask", json={"question": "População da Bahia"})

    assert response.headers["content-type"].startswith("text/event-stream")
    assert _events(response.text) == [
        ("step", {"node": "route", "destination": "ibge"}),
        ("answer", {"behavior": "answer", "text": "14.141.626 pessoas"}),
    ]
    assert len(agent.calls[0]["thread_id"]) == 32


def test_chat_streams_the_tools_and_the_reply_and_keeps_the_thread() -> None:
    agent = FakeAgent(
        [
            Event("step", {"tool": "ask", "question": "PIB de Campinas em 2021"}),
            Event("answer", {"thread_id": C1, "text": "72.946.910 mil reais"}),
        ]
    )
    with _client(agent) as client:
        response = client.post("/chat", json={"message": "e em 2021?", "thread_id": C1})

    assert [kind for kind, _ in _events(response.text)] == ["step", "answer"]
    assert agent.calls == [{"thread_id": C1, "message": "e em 2021?"}]


def test_a_thread_id_the_client_made_up_is_rejected() -> None:
    with _client(FakeAgent()) as client:
        assert client.post("/chat", json={"message": "oi", "thread_id": "c1"}).status_code == 422
        assert client.post("/resume", json={"thread_id": "t1", "choice": "RS"}).status_code == 422


def test_resume_goes_on_with_the_choice_in_the_same_thread() -> None:
    agent = FakeAgent([Event("answer", {"behavior": "answer", "text": "12.400"})])
    with _client(agent) as client:
        client.post("/resume", json={"thread_id": T1, "choice": "RS"})

    assert agent.calls == [{"thread_id": T1, "question": None, "choice": "RS"}]


def test_a_failure_midway_ends_the_stream_with_an_error_event() -> None:
    agent = FakeAgent([Event("step", {"node": "route"})], fail=True)
    with _client(agent) as client:
        response = client.post("/ask", json={"question": "x", "thread_id": T2})

    assert response.status_code == 200
    assert [kind for kind, _ in _events(response.text)] == ["step", "error"]
    assert "Bedrock" not in response.text


def test_the_page_is_served_at_the_root() -> None:
    with _client(FakeAgent()) as client:
        response = client.get("/")

    assert response.headers["content-type"].startswith("text/html")
    assert 'fetch("/chat"' in response.text


def test_an_empty_question_is_rejected() -> None:
    with _client(FakeAgent()) as client:
        assert client.post("/ask", json={"question": ""}).status_code == 422


async def _collect(stream: AsyncIterator[Event]) -> list[Event]:
    return [event async for event in stream]


async def test_the_graph_streams_each_step_then_the_verified_answer() -> None:
    graph = _graph(FakeLlm("ibge", _plan(["Bahia"], level="n3")))

    events = await _collect(
        stream_events(graph, {"question": "População da Bahia", "usage": []}, "t3")
    )

    steps = [e.data["node"] for e in events if e.kind == "step"]
    assert steps == ["route", "search", "plan", "validate", "resolve", "fetch", "answer", "verify"]
    assert events[2].data == {"node": "plan", "source": "sidra", "table": 4709}
    assert events[-1].kind == "answer"
    assert "14.141.626" in events[-1].data["text"]
    assert "draft" not in json.dumps([e.data for e in events])


async def test_the_graph_stream_stops_at_a_clarification_and_resumes() -> None:
    from langgraph.types import Command

    graph = _graph(FakeLlm("ibge", _plan(["Bom Jesus"], level="n6")))

    first = await _collect(
        stream_events(graph, {"question": "População de Bom Jesus", "usage": []}, "t4")
    )
    second = await _collect(stream_events(graph, Command(resume="RS"), "t4"))

    assert first[-1].kind == "clarify"
    assert first[-1].data["options"] == ["Bom Jesus (PI)", "Bom Jesus (RS)"]
    assert second[-1].kind == "answer" and "12.400" in second[-1].data["text"]
