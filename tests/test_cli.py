"""The CLI's choice of response cache and its checks of the options."""

from __future__ import annotations

import re

import pytest
from typer.testing import CliRunner

from br_stats_agent.cache import PostgresResponseCache
from br_stats_agent.cli import app, response_cache
from br_stats_agent.config import Settings
from br_stats_agent.http import NullCache


async def test_an_unreachable_database_falls_back_to_no_cache() -> None:
    # Port 1 refuses connections, so the pool times out instead of hanging.
    settings = Settings(database_url="postgresql://bsa:bsa@127.0.0.1:1/bsa")

    async with response_cache(settings, open_timeout=0.3) as cache:
        assert isinstance(cache, NullCache)


@pytest.mark.integration
async def test_a_reachable_database_gives_the_postgres_cache(database_url: str) -> None:
    async with response_cache(Settings(database_url=database_url)) as cache:
        assert isinstance(cache, PostgresResponseCache)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--last", "5", "--end", "2024-01-31"], "--end goes with --start"),
        (["--start", "2024-02-01", "--end", "2024-01-31"], "is after the last day"),
        (["--last", "0"], "--last"),
    ],
)
def test_sgs_refuses_inconsistent_options_before_any_request(
    arguments: list[str], message: str
) -> None:
    result = CliRunner().invoke(app, ["sgs", "1", *arguments])

    assert result.exit_code == 2
    assert message in _plain(result.output)


def _plain(output: str) -> str:
    """The error text without the colors and box Typer adds, which it forces on in CI."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", output)
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", text).split())
