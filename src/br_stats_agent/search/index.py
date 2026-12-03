"""Writes the search documents and their embeddings to Postgres.

Only a new or changed document is embedded, or every document when the model
changes, so a rerun costs no Bedrock calls. Embedded documents are written in
batches, each in its own transaction, so an interrupted build resumes where it
stopped.

An unchanged row is not rewritten. Each rewrite leaves a dead row version that the
HNSW index still visits until autovacuum removes it, so rewriting every row
degrades vector search for a while.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from br_stats_agent.search.documents import SearchDocument
from br_stats_agent.search.embeddings import Embedder
from br_stats_agent.text import normalize_for_search

Pool = AsyncConnectionPool[AsyncConnection]

BATCH_SIZE = 200


@dataclass(frozen=True)
class IndexCounts:
    documents: int
    embedded: int
    removed: int


async def build_index(
    pool: Pool,
    embedder: Embedder,
    documents: Sequence[SearchDocument],
    *,
    progress: Callable[[int, int], None] | None = None,
) -> IndexCounts:
    async with pool.connection() as conn:
        rows = await (
            await conn.execute(
                "SELECT kind, source_id, content, embedding_model FROM search_document"
            )
        ).fetchall()
    stored = {f"{kind}:{source_id}": (content, model) for kind, source_id, content, model in rows}

    stale = [doc for doc in documents if stored.get(doc.key) != (doc.content, embedder.model)]
    current = [doc for doc in documents if stored.get(doc.key) == (doc.content, embedder.model)]

    for start in range(0, len(stale), BATCH_SIZE):
        batch = stale[start : start + BATCH_SIZE]
        embeddings = await embedder.embed([doc.content for doc in batch])
        await _upsert(pool, batch, embedder.model, embeddings)
        if progress is not None:
            progress(start + len(batch), len(stale))

    async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
        await cur.executemany(
            """
            UPDATE search_document SET title = %(title)s, in_scope = %(in_scope)s,
                   discontinued = %(discontinued)s, search_text = %(search_text)s
             WHERE kind = %(kind)s AND source_id = %(source_id)s
               AND (title, in_scope, discontinued, search_text)
                   IS DISTINCT FROM (%(title)s, %(in_scope)s, %(discontinued)s, %(search_text)s)
            """,
            [
                {
                    "title": doc.title,
                    "in_scope": doc.in_scope,
                    "discontinued": doc.discontinued,
                    "search_text": normalize_for_search(doc.content),
                    "kind": doc.kind,
                    "source_id": doc.source_id,
                }
                for doc in current
            ],
        )
        await cur.execute(
            "DELETE FROM search_document WHERE NOT (kind || ':' || source_id = ANY(%s))",
            ([doc.key for doc in documents],),
        )
        removed = cur.rowcount
    return IndexCounts(documents=len(documents), embedded=len(stale), removed=removed)


async def _upsert(
    pool: Pool,
    documents: Sequence[SearchDocument],
    model: str,
    embeddings: Sequence[Sequence[float]],
) -> None:
    async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
        await cur.executemany(
            """
            INSERT INTO search_document
                   (kind, source_id, title, content, in_scope, discontinued, search_text,
                    embedding_model, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (kind, source_id) DO UPDATE
               SET title           = EXCLUDED.title,
                   content         = EXCLUDED.content,
                   in_scope        = EXCLUDED.in_scope,
                   discontinued    = EXCLUDED.discontinued,
                   search_text     = EXCLUDED.search_text,
                   embedding_model = EXCLUDED.embedding_model,
                   embedding       = EXCLUDED.embedding
            """,
            [
                (
                    doc.kind,
                    doc.source_id,
                    doc.title,
                    doc.content,
                    doc.in_scope,
                    doc.discontinued,
                    normalize_for_search(doc.content),
                    model,
                    vector_literal(embedding),
                )
                for doc, embedding in zip(documents, embeddings, strict=True)
            ],
        )


def vector_literal(embedding: Sequence[float]) -> str:
    """pgvector's text form, so no adapter package is needed."""
    return "[" + ",".join(repr(float(x)) for x in embedding) + "]"
