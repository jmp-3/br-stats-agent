# search

This search module finds the SIDRA table, SGS series or Focus indicator that answers
a question.

One index holds every SIDRA table, the SGS series and the Focus indicators in
`scope.yaml`, so the agent can find a table outside its scope and say so instead of
guessing. `load_documents` turns the ingested catalogue and the scope into one
Portuguese document per item. `build_index` embeds each document with Titan v2 through
a `TitanEmbedder` and writes it to the `search_document` table in Postgres, next to a
full-text vector. `Searcher` queries both and merges the two rankings.

search module is structured in the following way:

    .../search
    ├── __init__.py
    ├── documents.py
    ├── embeddings.py
    ├── hybrid.py
    ├── index.py
    └── README.md

Files:
- `documents.py`: builds the text that represents each item, from the catalogue rows
  and the stored metadata of the scope tables, and flags discontinued tables.
- `embeddings.py`: embeds text through Bedrock. Titan v2 takes one text per request,
  so requests run concurrently, with boto3's adaptive retries on throttling.
- `index.py`: writes documents and embeddings to Postgres, embedding only what
  changed.
- `hybrid.py`: vector search, Portuguese full-text search, and their merge by
  reciprocal rank fusion.

Classes and functions:
- `documents.SearchDocument`: one item, with `kind` (`sidra`, `sgs` or `focus`),
  `source_id`, `title`, `content`, `in_scope`, `discontinued`, and `key`, such as
  `sidra:4709`, `sgs:432` or `focus:IPCA`.
- `documents.load_documents(pool, scope)`: every document, read from the ingested
  catalogue and from the scope.
- `documents.is_discontinued(title)`: whether IBGE's title marks the table as ended.
- `embeddings.Embedder`: the protocol an embedder follows, a `model` name and
  `embed(texts)`. Tests use a word-hash embedder in its place.
- `embeddings.TitanEmbedder`: Titan Text Embeddings v2, 1,024 normalized dimensions.
  `for_region(region)` builds one with its own boto3 client.
- `index.build_index(pool, embedder, documents)`: writes the index and returns
  `IndexCounts` (documents, embedded, removed).
- `hybrid.Searcher`: `search(query, *, mode, limit, include_discontinued=False,
  scope_only=False)` returns `SearchHit` objects, best first. The agent searches with
  `scope_only`, so tables it cannot query do not crowd out the ones it can.
- `hybrid.reciprocal_rank_fusion(rankings, *, k=60)`: merges ranked lists.

## Documents

| Item | Text |
|---|---|
| a SIDRA table outside the scope | survey and title, all the catalogue holds |
| a scope table | survey, title, subject, periods, variables and categories |
| an SGS series | its title from `scope.yaml` and its frequency |
| a Focus indicator | its name and what the Focus survey reports |

Only the 171 scope tables get their full metadata, so their documents are longer and
richer than the rest. That tilts the search towards the tables the agent can query,
and among those towards the longest documents, such as the PNAD income tables.

## Search modes

| Mode | How it ranks |
|---|---|
| `vector` | cosine distance to the query's embedding, through an HNSW index |
| `text` | `ts_rank_cd` over Portuguese stems |
| `hybrid` | the top 50 of each, merged by reciprocal rank fusion |

Hybrid is the default. `../evals/README.md` has the measurements that chose it.

Reciprocal rank fusion scores each document by the sum of 1 / (60 + rank) over the
lists it appears in. Only ranks count, so a cosine similarity and a text rank need no
common scale.

Full-text search runs the query and the documents through
`text.normalize_for_search`. Accents and case do not matter, and a hyphen between a
letter and a digit is dropped, so "IPCA-15" matches the title "IPCA15". The query
words are joined with OR, because a whole question rarely matches with AND.

## Discontinued tables

IBGE keeps a table online after it stops updating, and an old table often ranks
above the current one that replaced it. Its title says so, either "série encerrada"
or a closed range such as "(de janeiro/2012 até dezembro/2019)". 258 tables matched
on 1 December 2026.

They stay in the index, so the agent can still say a series ended, but search leaves
them out unless `include_discontinued=True` (`bsa search --all`).

## Rebuilding

`bsa ingest` builds the index after the catalogue. The first build embeds every
document and took about 15 minutes for 9,359 documents.

A rerun embeds a document again only when its text or the embedding model changed,
so it costs no Bedrock calls. It also leaves an unchanged row alone. Every rewrite
leaves a dead row version that the HNSW scan still visits until autovacuum removes
it, and rewriting all rows once made vector search worse for several minutes.

Embedded documents are written in batches of 200, each in its own transaction, so an
interrupted build resumes where it stopped.

## Example Usage

```python
import asyncio

from br_stats_agent.config import get_settings
from br_stats_agent.db import open_pool
from br_stats_agent.search.embeddings import TitanEmbedder
from br_stats_agent.search.hybrid import Searcher


async def main() -> None:
    settings = get_settings()
    embedder = TitanEmbedder.for_region(settings.aws_region)
    async with open_pool(settings.database_url) as pool:
        hits = await Searcher(pool, embedder).search("taxa de desemprego na Bahia", limit=3)
    for hit in hits:
        # sidra:4099 True Taxas de desocupação e de subutilização da força de trabalho, ...
        print(hit.key, hit.in_scope, hit.title)


asyncio.run(main())
```
