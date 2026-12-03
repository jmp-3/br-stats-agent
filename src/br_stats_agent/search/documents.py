"""The text that represents each SIDRA table, SGS series and Focus indicator in the index.

A table outside the scope is described by its survey and its title, which is all
the catalogue holds. A scope table adds its subject, periods, variables and
categories from the stored metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from br_stats_agent.ibge.agregados import TableMetadata
from br_stats_agent.scope import Scope, ScopeSeries

Kind = Literal["sidra", "sgs", "focus"]

# Enough to name every crop in the PAM product list without letting one
# classification dominate a document.
MAX_CATEGORIES = 60

_FREQUENCY_PT = {"daily": "diária", "monthly": "mensal"}

# IBGE marks a table that stopped updating in its title: "(série encerrada em
# janeiro de 2022)", sometimes misspelt "encerada", or a closed range such as
# "(de janeiro/2012 até dezembro/2019)".
_DISCONTINUED = re.compile(r"encer+ad|até [a-zç]+/\d{4}", re.IGNORECASE)


def is_discontinued(title: str) -> bool:
    return _DISCONTINUED.search(title) is not None


@dataclass(frozen=True)
class SearchDocument:
    kind: Kind
    source_id: str
    title: str
    content: str
    in_scope: bool
    discontinued: bool = False

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.source_id}"


def catalogue_document(table_id: int, survey: str, name: str) -> SearchDocument:
    content = f"Pesquisa: {survey}\nTabela {table_id}: {name}"
    return SearchDocument(
        "sidra", str(table_id), name, content, in_scope=False, discontinued=is_discontinued(name)
    )


def scope_table_document(survey: str, table: TableMetadata) -> SearchDocument:
    lines = [f"Pesquisa: {survey}", f"Tabela {table.id}: {table.name}"]
    if table.subject:
        lines.append(f"Assunto: {table.subject}")
    periodicity = table.periodicity
    if periodicity and periodicity.frequency:
        lines.append(
            f"Periodicidade: {periodicity.frequency}, de {periodicity.start} a {periodicity.end}"
        )
    if table.variables:
        lines.append("Variáveis: " + "; ".join(variable.name for variable in table.variables))
    for classification in table.classifications:
        names = [category.name for category in classification.categories[:MAX_CATEGORIES]]
        lines.append(f"{classification.name}: " + ", ".join(names))
    return SearchDocument(
        "sidra",
        str(table.id),
        table.name,
        "\n".join(lines),
        in_scope=True,
        discontinued=is_discontinued(table.name),
    )


def series_document(series: ScopeSeries) -> SearchDocument:
    content = (
        "Banco Central do Brasil, Sistema Gerenciador de Séries Temporais (SGS)\n"
        f"Série {series.code}: {series.name}\n"
        f"Periodicidade: {_FREQUENCY_PT[series.frequency]}"
    )
    return SearchDocument("sgs", str(series.code), series.name, content, in_scope=True)


def focus_document(indicator: str) -> SearchDocument:
    content = (
        "Banco Central do Brasil, Relatório Focus: expectativas de mercado anuais\n"
        f"Indicador: {indicator}\n"
        "Mediana, média, mínimo e máximo das projeções do mercado para cada ano, "
        "por data de coleta"
    )
    title = f"Expectativas de mercado Focus: {indicator}"
    return SearchDocument("focus", indicator, title, content, in_scope=True)


async def load_documents(
    pool: AsyncConnectionPool[AsyncConnection], scope: Scope
) -> list[SearchDocument]:
    """Every document, built from the ingested catalogue and from the scope."""
    async with pool.connection() as conn:
        rows = await (
            await conn.execute(
                """
                SELECT t.id, s.name, t.name, m.metadata
                  FROM sidra_table t
                  JOIN sidra_survey s ON s.id = t.survey_id
                  LEFT JOIN sidra_table_metadata m ON m.table_id = t.id
                 ORDER BY t.id
                """
            )
        ).fetchall()
    documents = [_table_document(*row) for row in rows]
    documents += [series_document(series) for series in scope.sgs_series]
    documents += [focus_document(indicator) for indicator in scope.focus_indicators]
    return documents


def _table_document(
    table_id: int, survey: str, name: str, metadata: dict[str, Any] | None
) -> SearchDocument:
    if metadata is None:
        return catalogue_document(table_id, survey, name)
    return scope_table_document(survey, TableMetadata.model_validate(metadata))
