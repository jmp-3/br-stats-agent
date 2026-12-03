"""Reciprocal rank fusion, the index build and the three search modes.

The integration tests run on a scratch database with a word-hash embedder.
"""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from br_stats_agent.db import open_pool
from br_stats_agent.search.documents import SearchDocument, catalogue_document
from br_stats_agent.search.embeddings import DIMENSIONS, TitanEmbedder
from br_stats_agent.search.hybrid import Searcher, SearchHit, reciprocal_rank_fusion
from br_stats_agent.search.index import build_index
from tests.search_fakes import WordHashEmbedder


def _hit(key: str) -> SearchHit:
    kind, source_id = key.split(":")
    return SearchHit(kind, source_id, key, in_scope=False, discontinued=False, score=0.0)


def test_fusion_ranks_a_hit_found_by_both_lists_above_a_hit_found_by_one() -> None:
    vector = [_hit("sidra:1"), _hit("sidra:2")]
    text = [_hit("sidra:3"), _hit("sidra:2")]

    fused = reciprocal_rank_fusion([vector, text])

    assert [hit.key for hit in fused] == ["sidra:2", "sidra:1", "sidra:3"]
    assert fused[0].score == pytest.approx(2 / 62)


def test_fusion_breaks_ties_by_key() -> None:
    fused = reciprocal_rank_fusion([[_hit("sidra:9")], [_hit("sidra:1")]])

    assert [hit.key for hit in fused] == ["sidra:1", "sidra:9"]


class _StubBedrock:
    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def invoke_model(self, *, modelId: str, body: str) -> dict[str, Any]:
        self.bodies.append(json.loads(body))
        payload = json.dumps({"embedding": [0.5] * DIMENSIONS, "inputTextTokenCount": 3})
        return {"body": io.BytesIO(payload.encode())}


async def test_titan_asks_for_normalized_vectors_of_the_schema_width() -> None:
    stub = _StubBedrock()
    embedder = TitanEmbedder(stub)  # type: ignore[arg-type]

    vectors = await embedder.embed(["população", "IPCA"])

    assert [len(v) for v in vectors] == [DIMENSIONS, DIMENSIONS]
    assert stub.bodies[0] == {"inputText": "população", "dimensions": DIMENSIONS, "normalize": True}


async def test_a_model_that_returns_another_width_is_refused() -> None:
    class _Titan1Stub(_StubBedrock):
        def invoke_model(self, *, modelId: str, body: str) -> dict[str, Any]:
            payload = json.dumps({"embedding": [0.5] * 1536})
            return {"body": io.BytesIO(payload.encode())}

    embedder = TitanEmbedder(_Titan1Stub(), "amazon.titan-embed-text-v1")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="returned 1536 dimensions"):
        await embedder.embed(["IPCA"])


async def test_a_limit_below_one_is_refused() -> None:
    searcher = Searcher(None, WordHashEmbedder())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="limit must be at least 1"):
        await searcher.search("IPCA", limit=0)


DOCUMENTS = [
    catalogue_document(4709, "Censo Demográfico", "População residente"),
    catalogue_document(3939, "Pesquisa da Pecuária Municipal", "Efetivo dos rebanhos"),
    catalogue_document(
        1737, "Índice Nacional de Preços ao Consumidor Amplo", "IPCA - Série histórica"
    ),
]


async def _keys(searcher: Searcher, query: str, mode: Any) -> list[str]:
    return [hit.key for hit in await searcher.search(query, mode=mode, limit=3)]


@pytest.mark.integration
async def test_each_mode_finds_the_table_that_shares_the_query_words(
    scratch_database_url: str,
) -> None:
    embedder = WordHashEmbedder()
    async with open_pool(scratch_database_url) as pool:
        await build_index(pool, embedder, DOCUMENTS)
        searcher = Searcher(pool, embedder)

        # No accents in the query: the index and the query are normalized alike.
        assert (await _keys(searcher, "populacao residente", "text"))[0] == "sidra:4709"
        assert (await _keys(searcher, "rebanhos", "vector"))[0] == "sidra:3939"
        assert (await _keys(searcher, "ipca historica", "hybrid"))[0] == "sidra:1737"
        # Full text joins the words with OR, so one unknown word does not empty the list.
        assert (await _keys(searcher, "rebanhos xyzzy", "text")) == ["sidra:3939"]


@pytest.mark.integration
async def test_a_rebuild_embeds_only_what_changed_and_drops_what_is_gone(
    scratch_database_url: str,
) -> None:
    embedder = WordHashEmbedder()
    async with open_pool(scratch_database_url) as pool:
        first = await build_index(pool, embedder, DOCUMENTS)
        unchanged = await build_index(pool, embedder, DOCUMENTS)
        async with pool.connection() as conn:
            rows = await (await conn.execute("SELECT xmin::text FROM search_document")).fetchall()
            versions = sorted(row[0] for row in rows)
        await build_index(pool, embedder, DOCUMENTS)
        async with pool.connection() as conn:
            rows = await (await conn.execute("SELECT xmin::text FROM search_document")).fetchall()
            assert sorted(row[0] for row in rows) == versions

        edited = SearchDocument("sidra", "4709", "População", "Censo 2022", in_scope=True)
        changed = await build_index(pool, embedder, [edited, DOCUMENTS[1]])
        new_model = await build_index(pool, WordHashEmbedder("other"), [edited, DOCUMENTS[1]])

        async with pool.connection() as conn:
            in_scope = await (
                await conn.execute("SELECT in_scope FROM search_document WHERE source_id = '4709'")
            ).fetchone()

    assert (first.documents, first.embedded, first.removed) == (3, 3, 0)
    assert (unchanged.embedded, unchanged.removed) == (0, 0)
    assert (changed.embedded, changed.removed) == (1, 1)
    assert new_model.embedded == 2
    assert in_scope == (True,)


@pytest.mark.integration
async def test_a_discontinued_table_is_found_only_when_asked_for(
    scratch_database_url: str,
) -> None:
    ended = catalogue_document(
        2291, "Pesquisa Industrial Mensal", "Produção física industrial (série encerrada em 2014)"
    )
    current = catalogue_document(8888, "Pesquisa Industrial Mensal", "Produção Física Industrial")
    embedder = WordHashEmbedder()
    async with open_pool(scratch_database_url) as pool:
        await build_index(pool, embedder, [ended, current])
        searcher = Searcher(pool, embedder)

        for mode in ("vector", "text", "hybrid"):
            default = await searcher.search("produção física industrial", mode=mode)
            everything = await searcher.search(
                "produção física industrial", mode=mode, include_discontinued=True
            )
            assert [hit.key for hit in default] == ["sidra:8888"]
            assert {hit.key for hit in everything} == {"sidra:2291", "sidra:8888"}


@pytest.mark.integration
async def test_a_hyphenated_index_name_finds_the_unhyphenated_title(
    scratch_database_url: str,
) -> None:
    ipca15 = catalogue_document(3065, "IPCA 15", "IPCA15 - Série histórica")
    embedder = WordHashEmbedder()
    async with open_pool(scratch_database_url) as pool:
        await build_index(pool, embedder, [ipca15, *DOCUMENTS])

        hits = await Searcher(pool, embedder).search("IPCA-15 de dezembro", mode="text")

    assert hits[0].key == "sidra:3065"
