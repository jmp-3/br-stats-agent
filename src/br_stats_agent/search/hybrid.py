"""Vector search, Portuguese full-text search, and their merge by reciprocal rank fusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from br_stats_agent.search.embeddings import Embedder
from br_stats_agent.search.index import vector_literal
from br_stats_agent.text import normalize_for_search

Mode = Literal["vector", "text", "hybrid"]
MODES: tuple[Mode, ...] = ("vector", "text", "hybrid")

# The constant from the original RRF paper (Cormack et al., 2009).
RRF_K = 60


@dataclass(frozen=True)
class SearchHit:
    kind: str
    source_id: str
    title: str
    in_scope: bool
    discontinued: bool
    score: float

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.source_id}"


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[SearchHit]], *, k: int = RRF_K
) -> list[SearchHit]:
    """Score each hit by the sum of 1 / (k + rank) over the lists it appears in.

    Only ranks count, so the cosine similarity of one list and the text rank of
    the other need no common scale.
    """
    scores: dict[str, float] = {}
    hits: dict[str, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.key] = scores.get(hit.key, 0.0) + 1.0 / (k + rank)
            hits.setdefault(hit.key, hit)
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    return [replace(hits[key], score=scores[key]) for key in ordered]


class Searcher:
    """Discontinued tables are left out unless `include_discontinued` is set, and tables
    outside the scope when `scope_only` is."""

    def __init__(
        self,
        pool: AsyncConnectionPool[AsyncConnection],
        embedder: Embedder,
        *,
        candidates: int = 50,
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._candidates = candidates

    async def search(
        self,
        query: str,
        *,
        mode: Mode = "hybrid",
        limit: int = 10,
        include_discontinued: bool = False,
        scope_only: bool = False,
    ) -> list[SearchHit]:
        if limit < 1:
            raise ValueError(f"limit must be at least 1, not {limit}")
        if mode == "vector":
            return await self.by_vector(query, limit, include_discontinued, scope_only)
        if mode == "text":
            return await self.by_text(query, limit, include_discontinued, scope_only)
        vector = await self.by_vector(query, self._candidates, include_discontinued, scope_only)
        text = await self.by_text(query, self._candidates, include_discontinued, scope_only)
        return reciprocal_rank_fusion([vector, text])[:limit]

    async def by_vector(
        self,
        query: str,
        limit: int,
        include_discontinued: bool = False,
        scope_only: bool = False,
    ) -> list[SearchHit]:
        [embedding] = await self._embedder.embed([query])
        async with self._pool.connection() as conn, conn.transaction():
            # HNSW finds ef_search candidates before the WHERE clause filters them.
            # An iterative scan keeps fetching until enough survive the filter.
            await conn.execute(f"SET LOCAL hnsw.ef_search = {max(2 * limit, 100):d}")
            await conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            rows = await (
                await conn.execute(
                    """
                    SELECT kind, source_id, title, in_scope, discontinued,
                           1 - (embedding <=> %(e)s::vector)
                      FROM search_document
                     WHERE (%(all)s OR NOT discontinued) AND (in_scope OR NOT %(scope)s)
                     ORDER BY embedding <=> %(e)s::vector
                     LIMIT %(n)s
                    """,
                    {
                        "e": vector_literal(embedding),
                        "n": limit,
                        "all": include_discontinued,
                        "scope": scope_only,
                    },
                )
            ).fetchall()
        return [SearchHit(*row) for row in rows]

    async def by_text(
        self,
        query: str,
        limit: int,
        include_discontinued: bool = False,
        scope_only: bool = False,
    ) -> list[SearchHit]:
        # plainto_tsquery joins the words with AND, which a whole question rarely
        # satisfies. Joining them with OR lets the ranking decide instead.
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    """
                    WITH q AS (
                        SELECT replace(plainto_tsquery('portuguese', %(q)s)::text, '&', '|')
                               ::tsquery AS query
                    )
                    SELECT kind, source_id, title, in_scope, discontinued,
                           ts_rank_cd(search_vector, q.query)
                      FROM search_document, q
                     WHERE search_vector @@ q.query
                       AND (%(all)s OR NOT discontinued) AND (in_scope OR NOT %(scope)s)
                     ORDER BY 6 DESC, kind, source_id
                     LIMIT %(n)s
                    """,
                    {
                        "q": normalize_for_search(query),
                        "n": limit,
                        "all": include_discontinued,
                        "scope": scope_only,
                    },
                )
            ).fetchall()
        return [SearchHit(*row) for row in rows]
