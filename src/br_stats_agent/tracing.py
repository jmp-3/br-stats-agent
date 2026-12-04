"""OpenTelemetry traces sent to AWS X-Ray: one span per request to the agent, and one per
graph step, with the tokens and cost of each model call."""

from __future__ import annotations

import functools
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from decimal import Decimal
from typing import Any, cast

import boto3
import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from langgraph.errors import GraphInterrupt
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, Status, StatusCode

from br_stats_agent.evals.harness import Usage

tracer = trace.get_tracer("br_stats_agent")

# The model calls of the current request, so its span can add up their tokens and cost.
_calls: ContextVar[list[Usage] | None] = ContextVar("calls", default=None)
_configured = False


def setup_tracing(region: str) -> None:
    """Send spans to X-Ray's OTLP endpoint. Needs CloudWatch Transaction Search turned on
    in the account. Spans are a no-op until this is called."""
    global _configured
    if _configured:
        return
    session = requests.Session()
    session.auth = SigV4(boto3.Session().get_credentials(), region)
    exporter = OTLPSpanExporter(
        endpoint=f"https://xray.{region}.amazonaws.com/v1/traces", session=session
    )
    provider = TracerProvider(resource=Resource.create({"service.name": "br-stats-agent"}))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _configured = True


class SigV4(requests.auth.AuthBase):
    """Signs each export request with the AWS credentials, as X-Ray requires."""

    def __init__(self, credentials: Credentials | None, region: str) -> None:
        if credentials is None:
            raise RuntimeError("tracing needs AWS credentials")
        self._signer = SigV4Auth(credentials, "xray", region)

    def __call__(self, request: requests.PreparedRequest) -> requests.PreparedRequest:
        signed = AWSRequest(
            method=request.method,
            url=request.url,
            data=request.body,
            headers={"Content-Type": request.headers.get("Content-Type", "")},
        )
        self._signer.add_auth(signed)
        request.headers.update(dict(signed.headers))
        return request


@contextmanager
def request_span(thread_id: str, **attributes: str | None) -> Iterator[Span]:
    """The span of one request: a question, or the choice after a clarification. Its
    duration is the latency; on exit it carries the tokens and cost of every model call."""
    calls: list[Usage] = []
    token = _calls.set(calls)
    with tracer.start_as_current_span("agent request") as span:
        span.set_attribute("bsa.thread_id", thread_id)
        for key, value in attributes.items():
            if value is not None:
                span.set_attribute(f"bsa.{key}", value)
        try:
            yield span
        finally:
            _record(span, calls)
            # A stream the client dropped is closed from another context.
            with suppress(ValueError):
                _calls.reset(token)


def finish(span: Span, state: dict[str, Any]) -> None:
    """What the request ended in: the route taken and the behavior of the reply."""
    for key in ("destination", "behavior"):
        if state.get(key):
            span.set_attribute(f"bsa.{key}", state[key])


def traced[N: Callable[[Any], Awaitable[Any]]](name: str, node: N) -> N:
    """A graph node in a span of its own. A clarification question stops the graph by
    raising, which is not an error."""

    @functools.wraps(node)
    async def run(state: Any) -> Any:
        with tracer.start_as_current_span(
            name, record_exception=False, set_status_on_exception=False
        ) as span:
            try:
                update = await node(state)
            except GraphInterrupt:
                span.set_attribute("bsa.clarify", True)
                raise
            except Exception as error:
                span.record_exception(error)
                span.set_status(Status(StatusCode.ERROR, type(error).__name__))
                raise
            usage = update.get("usage", []) if isinstance(update, dict) else []
            _record(span, usage)
            calls = _calls.get()
            if calls is not None:
                calls.extend(usage)
            return update

    return cast(N, run)


def _record(span: Span, usage: list[Usage]) -> None:
    if not usage:
        return
    span.set_attribute("gen_ai.request.model", usage[0].model)
    span.set_attribute("gen_ai.usage.input_tokens", sum(u.input_tokens for u in usage))
    span.set_attribute("gen_ai.usage.output_tokens", sum(u.output_tokens for u in usage))
    costs = [cost for u in usage if (cost := u.cost()) is not None]
    if len(costs) == len(usage):
        span.set_attribute("bsa.cost_usd", float(sum(costs, Decimal(0))))
