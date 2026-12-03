"""The packaged scope.yaml."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from br_stats_agent.scope import load_scope, parse_scope


def test_the_packaged_scope_loads() -> None:
    scope = load_scope()

    assert 4709 in scope.table_ids()
    assert len(scope.table_ids()) == len(set(scope.table_ids()))
    assert {series.code for series in scope.sgs_series} == {1, 10813, 432, 11}
    assert "IPCA" in scope.focus_indicators


def test_an_unknown_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        parse_scope("ibge_tables: []\nsgs_series: []\nfocus_indicators: []\nextra: 1\n")
