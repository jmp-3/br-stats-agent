"""The spans of a request and of each graph step, and the signing of the export."""

from __future__ import annotations

from typing import Any

import pytest
import requests
from botocore.credentials import Credentials
from langgraph.types import Command
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from br_stats_agent.agent.system import stream_events
from br_stats_agent.evals.harness import Usage
from br_stats_agent.tracing import SigV4, request_span, traced
from tests.test_agent import FakeLlm, _graph, _plan

_exporter = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_exporter))
trace.set_tracer_provider(_provider)


@pytest.fixture
def spans() -> InMemorySpanExporter:
    _exporter.clear()
    return _exporter


def _by_name(found: tuple[ReadableSpan, ...]) -> dict[str, ReadableSpan]:
    return {span.name: span for span in found}


async def _drain(graph: Any, payload: Any, thread_id: str) -> None:
    async for _ in stream_events(graph, payload, thread_id):
        pass


async def test_a_question_is_one_trace_with_a_span_per_step(spans: InMemorySpanExporter) -> None:
    graph = _graph(FakeLlm("ibge", _plan(["Bahia"], level="n3")))

    await _drain(graph, {"question": "População da Bahia", "usage": []}, "t1")

    found = _by_name(spans.get_finished_spans())
    root = found["agent request"]
    steps = ["route", "search", "plan", "validate", "resolve", "fetch", "answer", "verify"]
    assert set(found) == {"agent request", *steps}
    assert {span.context.trace_id for span in found.values()} == {root.context.trace_id}
    assert all(found[step].parent == root.context for step in steps)
    assert root.attributes is not None
    assert root.attributes["bsa.thread_id"] == "t1"
    assert root.attributes["bsa.question"] == "População da Bahia"
    assert root.attributes["bsa.destination"] == "ibge"
    assert root.attributes["bsa.behavior"] == "answer"
    # route and plan 10 + 10, answer 20
    assert root.attributes["gen_ai.usage.input_tokens"] == 40
    assert found["plan"].attributes == {
        "gen_ai.request.model": "fake",
        "gen_ai.usage.input_tokens": 10,
        "gen_ai.usage.output_tokens": 5,
    }


async def test_a_clarification_is_not_an_error(spans: InMemorySpanExporter) -> None:
    graph = _graph(FakeLlm("ibge", _plan(["Bom Jesus"], level="n6")))

    await _drain(graph, {"question": "População de Bom Jesus", "usage": []}, "t2")
    first = _by_name(spans.get_finished_spans())
    spans.clear()
    await _drain(graph, Command(resume="RS"), "t2")
    second = _by_name(spans.get_finished_spans())

    assert first["resolve"].attributes == {"bsa.clarify": True}
    assert first["resolve"].status.status_code is StatusCode.UNSET
    assert first["agent request"].attributes["bsa.behavior"] == "clarify"  # type: ignore[index]
    assert second["agent request"].attributes["bsa.choice"] == "RS"  # type: ignore[index]
    assert second["agent request"].attributes["bsa.behavior"] == "answer"  # type: ignore[index]


async def test_the_request_span_adds_up_the_cost_of_every_call(
    spans: InMemorySpanExporter,
) -> None:
    usage = Usage("us.amazon.nova-2-lite-v1:0", 1_000_000, 0)

    async def call(state: dict[str, Any]) -> dict[str, Any]:
        return {"usage": [usage]}

    node = traced("call", call)
    with request_span("t3", question="x"):
        await node({})
        await node({})

    root = _by_name(spans.get_finished_spans())["agent request"]
    assert root.attributes is not None
    assert root.attributes["gen_ai.usage.input_tokens"] == 2_000_000
    assert root.attributes["bsa.cost_usd"] == 2 * float(usage.cost() or 0)


async def test_a_failing_step_is_marked_as_an_error(spans: InMemorySpanExporter) -> None:
    async def broken(state: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("Bedrock is down")

    with pytest.raises(RuntimeError):
        await traced("route", broken)({})

    assert spans.get_finished_spans()[0].status.status_code is StatusCode.ERROR


def test_the_export_is_signed_for_xray() -> None:
    request = requests.Request(
        "POST",
        "https://xray.us-east-1.amazonaws.com/v1/traces",
        data=b"spans",
        headers={"Content-Type": "application/x-protobuf"},
    ).prepare()

    SigV4(Credentials("AKIDEXAMPLE", "secret"), "us-east-1")(request)

    authorization = request.headers["Authorization"]
    assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "/us-east-1/xray/aws4_request" in authorization
