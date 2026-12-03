"""The text that represents each table, series and indicator in the search index."""

from __future__ import annotations

from br_stats_agent.ibge.agregados import TableMetadata
from br_stats_agent.scope import ScopeSeries
from br_stats_agent.search.documents import (
    catalogue_document,
    focus_document,
    is_discontinued,
    scope_table_document,
    series_document,
)
from tests.conftest import load_fixture


def test_a_catalogue_table_is_described_by_its_survey_and_title() -> None:
    document = catalogue_document(3939, "Pesquisa da Pecuária Municipal", "Efetivo dos rebanhos")

    assert document.key == "sidra:3939"
    assert (
        document.content
        == "Pesquisa: Pesquisa da Pecuária Municipal\nTabela 3939: Efetivo dos rebanhos"
    )
    assert not document.in_scope


def test_a_scope_table_adds_its_variables_and_categories() -> None:
    table = TableMetadata.model_validate(load_fixture("agregados_metadata_1612.json"))

    document = scope_table_document("Produção Agrícola Municipal", table)

    assert document.in_scope
    assert "Quantidade produzida" in document.content
    assert "Soja (em grão)" in document.content
    assert "Periodicidade: anual" in document.content


def test_a_discontinued_scope_table_is_marked() -> None:
    table = TableMetadata.model_validate(load_fixture("agregados_metadata_1612.json"))
    ended = table.model_copy(update={"name": f"{table.name} (série encerrada em 2019)"})

    assert not scope_table_document("PAM", table).discontinued
    assert scope_table_document("PAM", ended).discontinued


def test_the_stored_metadata_rebuilds_the_same_document() -> None:
    # load_documents reads the metadata back from the JSON that ingestion stored.
    table = TableMetadata.model_validate(load_fixture("agregados_metadata_1612.json"))
    stored = TableMetadata.model_validate(table.model_dump(mode="json"))

    assert scope_table_document("PAM", stored) == scope_table_document("PAM", table)


def test_series_and_focus_documents_are_in_scope() -> None:
    series = ScopeSeries(code=432, topic="interest_rate", name="Meta Selic", frequency="daily")

    assert series_document(series).key == "sgs:432"
    assert "Periodicidade: diária" in series_document(series).content
    assert focus_document("PIB Total").key == "focus:PIB Total"
    assert focus_document("PIB Total").in_scope


def test_ibge_title_markers_flag_a_discontinued_table() -> None:
    assert is_discontinued("Produção física industrial (série encerrada em fevereiro de 2014)")
    assert is_discontinued("Custo de projeto m² (série encerada em dezembro de 1998)")
    assert is_discontinued("IPCA - Variação mensal (de janeiro/2012 até dezembro/2019)")
    assert not is_discontinued("IPCA - Série histórica (a partir de dezembro/1979)")
    assert not is_discontinued("Pessoas de 10 anos ou mais, segundo a idade até 14 anos")
    assert catalogue_document(2291, "PIM", "Produção (série encerrada em 2014)").discontinued
