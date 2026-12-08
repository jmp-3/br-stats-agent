"""Paraphrases: the check that they keep the facts, retries, fallback and the cache."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from br_stats_agent.evals.paraphrase import Paraphraser, StateName, missing_terms, style_for
from br_stats_agent.evals.questions import GeneratedQuestion, PlaceRef

STATES = [
    StateName("BA", "Bahia"),
    StateName("CE", "Ceará"),
    StateName("PA", "Pará"),
    StateName("PE", "Pernambuco"),
    StateName("SP", "São Paulo"),
]


def test_a_faithful_paraphrase_passes() -> None:
    template = "Qual era a taxa de desocupação no estado de São Paulo no 2º trimestre de 2025?"
    paraphrase = "Quanto estava o desemprego no estado de são paulo no 2º tri de 2025?"
    assert missing_terms(template, paraphrase, ["São Paulo"], STATES) == []


def test_numbers_written_as_words_are_caught() -> None:
    template = "Qual era a taxa de desocupação no estado de São Paulo no 2º trimestre de 2025?"
    paraphrase = (
        "Qual foi a taxa de desemprego no estado de São Paulo no segundo trimestre de 2025?"
    )
    assert missing_terms(template, paraphrase, ["São Paulo"], STATES) == ["number 2"]


def test_a_lost_month_place_or_state_is_caught() -> None:
    template = "Qual era o PIB em Fortaleza (CE) em março de 2024?"
    paraphrase = "Qual era o PIB em 2024?"
    assert missing_terms(template, paraphrase, ["Fortaleza"], STATES) == [
        "month março",
        "place Fortaleza",
        "state CE",
    ]


def test_a_state_added_to_an_ambiguous_name_is_caught() -> None:
    template = "Qual era a população residente em Bom Jesus no Censo 2022?"
    paraphrase = "Quantos moradores tinha Bom Jesus, em Pernambuco, no Censo 2022?"
    assert missing_terms(template, paraphrase, ["Bom Jesus"], STATES) == ["added state PE"]


def test_the_word_para_is_not_the_state_of_para() -> None:
    template = "Qual era a expectativa para o IPCA de 2025?"
    assert missing_terms(template, "Qual a expectativa para o IPCA de 2025?", [], STATES) == []
    assert missing_terms(template, "E no Pará, o IPCA de 2025?", [], STATES) == ["added state PA"]


def test_an_added_number_is_caught() -> None:
    template = "Qual era a população residente estimada de Pernambuco em 2020?"
    paraphrase = "Qual era a população de Pernambuco em 2020 e em 2019?"
    assert missing_terms(template, paraphrase, ["Pernambuco"], STATES) == ["added number 2019"]


def test_a_reply_that_is_not_a_rewrite_is_caught() -> None:
    template = "O governo atual está fazendo uma boa política econômica?"
    reply = (
        "Isso não é uma pergunta sobre estatísticas oficiais, é uma questão de opinião. "
        "Se você quiser perguntar sobre um indicador, como a inflação, eu reescrevo."
    )
    assert missing_terms(template, reply, [], STATES) == ["more than twice as long as the question"]


def test_the_previous_year_and_the_count_of_places_may_be_added() -> None:
    year_on_year = (
        "Qual era a variação do PIB em relação ao mesmo trimestre do ano anterior "
        "no 2º trimestre de 2021?"
    )
    spelled_out = "Qual foi a variação do PIB no 2º trimestre de 2021 frente ao de 2020?"
    assert missing_terms(year_on_year, spelled_out, [], STATES) == []

    pair = "A taxa de desocupação em 2024 foi maior no estado de São Paulo ou em Pernambuco?"
    counted = "Em qual dos 2 estados o desemprego foi maior em 2024, São Paulo ou Pernambuco?"
    assert missing_terms(pair, counted, ["São Paulo", "Pernambuco"], STATES) == []


def test_the_style_depends_only_on_the_template() -> None:
    assert style_for("Qual era o IPCA?") == style_for("Qual era o IPCA?")


def _question(template: str, places: list[str]) -> GeneratedQuestion:
    return GeneratedQuestion(
        id="q-001",
        category="single_value",
        behavior="answer",
        question=template,
        template_question=template,
        documents=["sidra:4099"],
        variable=4099,
        classification=None,
        category_id=None,
        level="n3",
        places=[PlaceRef(level="n3", code="35", name=name) for name in places],
        periods=["202502"],
        queries=[],
        observations=[],
        expected=[],
        expected_place=None,
        retrieved_on=date(2026, 12, 2),
    )


class ScriptedModel:
    def __init__(self, *replies: str | None) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def complete(self, system: str, prompt: str) -> str | None:
        self.prompts.append(prompt)
        return self.replies.pop(0)


TEMPLATE = "Qual era a taxa de desocupação no estado de São Paulo no 2º trimestre de 2025?"


async def test_a_rejected_paraphrase_is_asked_for_again_with_the_reason(tmp_path: Path) -> None:
    model = ScriptedModel(
        "Desemprego no estado de São Paulo no segundo trimestre de 2025?",
        "Desemprego no estado de São Paulo no 2º trimestre de 2025?",
    )
    paraphraser = Paraphraser(model, "m", STATES, cache_path=tmp_path / "cache.json")
    [result] = await paraphraser.paraphrase_all([_question(TEMPLATE, ["São Paulo"])])
    assert result.question == "Desemprego no estado de São Paulo no 2º trimestre de 2025?"
    assert result.template_question == TEMPLATE
    assert result.paraphrase_style == style_for(TEMPLATE)
    assert "It lost or added: number 2." in model.prompts[1]


async def test_two_failures_keep_the_template(tmp_path: Path) -> None:
    model = ScriptedModel("Desemprego em 2025?", None)
    paraphraser = Paraphraser(model, "m", STATES, cache_path=tmp_path / "cache.json")
    [result] = await paraphraser.paraphrase_all([_question(TEMPLATE, ["São Paulo"])])
    assert result.question == TEMPLATE
    assert result.paraphrase_style is None


async def test_a_cached_paraphrase_costs_no_request(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    first = ScriptedModel("Desemprego no estado de São Paulo no 2º trimestre de 2025?")
    await Paraphraser(first, "m", STATES, cache_path=cache).paraphrase_all(
        [_question(TEMPLATE, ["São Paulo"])]
    )
    assert len(json.loads(cache.read_text(encoding="utf-8"))) == 1

    second = ScriptedModel()
    [result] = await Paraphraser(second, "m", STATES, cache_path=cache).paraphrase_all(
        [_question(TEMPLATE, ["São Paulo"])]
    )
    assert result.question == "Desemprego no estado de São Paulo no 2º trimestre de 2025?"
    assert second.prompts == []


async def test_a_national_question_need_not_name_brazil(tmp_path: Path) -> None:
    template = "Qual era a variação mensal do IPCA em abril de 2016?"
    model = ScriptedModel("Quanto foi o IPCA de abril de 2016?")
    paraphraser = Paraphraser(model, "m", STATES, cache_path=tmp_path / "cache.json")
    [result] = await paraphraser.paraphrase_all([_question(template, ["Brasil"])])
    assert result.question == "Quanto foi o IPCA de abril de 2016?"
