"""Reading a model's structured reply."""

from __future__ import annotations

from br_stats_agent.agent.llm import _written_json
from br_stats_agent.agent.plan import Route


def test_an_object_written_as_text_is_read() -> None:
    text = 'Here is the route:\n```json\n{"destination": "ibge"}\n```'

    assert _written_json(Route, text) == Route(destination="ibge")


def test_text_with_no_valid_object_is_not_read() -> None:
    assert _written_json(Route, "I think it is IBGE.") is None
    assert _written_json(Route, '{"destination": "somewhere"}') is None
