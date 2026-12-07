"""The conversation graph, with a scripted model and a fake agent behind the tools."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from br_stats_agent.agent.chat import (
    FALLBACK,
    MAX_ASKS,
    MAX_ROUNDS,
    build_chat,
    stream_chat,
    turn,
)
from br_stats_agent.agent.compute import Fact
from br_stats_agent.agent.graph import AgentState, memory_checkpointer
from br_stats_agent.agent.verify import unsupported
from br_stats_agent.evals.harness import Usage
from br_stats_agent.search.hybrid import SearchHit

SOURCE = "Fonte: IBGE, SIDRA tabela 4709 (https://sidra.ibge.gov.br/tabela/4709)"
CAMPINAS = f"Campinas tinha 1.139.047 pessoas em 2022.\n\n{SOURCE}"


def _call(name: str, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


class ScriptedModel:
    """Replies with the messages it is given, in order."""

    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, list[BaseMessage]]] = []

    async def respond(
        self, system: str, messages: Sequence[BaseMessage], tools: Sequence[dict[str, Any]]
    ) -> tuple[AIMessage, Usage]:
        self.calls.append((system, list(messages)))
        return self.replies.pop(0), Usage("fake", 10, 5)


class FakeBackend:
    def __init__(self) -> None:
        self.resumed: list[tuple[str, str]] = []
        self.asked: list[str] = []

    async def run(self, question: str, thread_id: str | None = None) -> AgentState:
        self.asked.append(question)
        if "desemprego" in question:
            return {"behavior": "refuse", "reason": "no_table", "text": "Não encontrei."}
        if "Bom Jesus" in question:
            return {
                "behavior": "clarify",
                "text": "Há mais de um município chamado Bom Jesus. Qual deles?",
                "options": ["Bom Jesus (PI)", "Bom Jesus (RS)"],
            }
        return {
            "behavior": "answer",
            "text": CAMPINAS,
            "facts": [Fact("Campinas, 2022", Decimal(1139047), "Pessoas")],
        }

    async def resume(self, thread_id: str, choice: str) -> AgentState:
        self.resumed.append((thread_id, choice))
        return {"behavior": "answer", "text": "Bom Jesus (PI) tinha 25.000 pessoas."}

    async def search(self, query: str, limit: int) -> list[SearchHit]:
        return [SearchHit("sidra", "4099", "Taxas de desocupação", True, False, 1.0)]

    def describe_table(self, table_id: int) -> str | None:
        return None


async def _say(model: ScriptedModel, *messages: str, backend: FakeBackend | None = None) -> str:
    graph = build_chat(model, backend or FakeBackend(), memory_checkpointer())
    config: RunnableConfig = {"configurable": {"thread_id": "t"}}
    state: dict[str, Any] = {}
    for message in messages:
        state = await graph.ainvoke(turn(message), config)
    return str(state["messages"][-1].text)


async def test_a_reply_with_no_number_needs_no_tool() -> None:
    reply = await _say(ScriptedModel(AIMessage("Olá! Respondo sobre o IBGE.")), "oi")

    assert reply == "Olá! Respondo sobre o IBGE."


async def test_a_number_from_ask_reaches_the_reply() -> None:
    model = ScriptedModel(
        _call("ask", question="População de Campinas em 2022"),
        AIMessage("Campinas tinha 1.139.047 pessoas em 2022 (IBGE, tabela 4709)."),
    )

    reply = await _say(model, "quantas pessoas moram em Campinas?")

    assert reply.startswith("Campinas tinha 1.139.047 pessoas")
    tool_result = model.calls[1][1][-1]
    assert isinstance(tool_result, ToolMessage)
    assert '"behavior": "answer"' in str(tool_result.content)


async def test_the_source_is_added_when_the_reply_leaves_its_link_out() -> None:
    def model(reply: str) -> ScriptedModel:
        return ScriptedModel(_call("ask", question="População de Campinas"), AIMessage(reply))

    left_out = await _say(model("Campinas tinha 1.139.047 pessoas."), "Campinas?")
    linked = "1.139.047 pessoas (https://sidra.ibge.gov.br/tabela/4709)."
    kept = await _say(model(linked), "Campinas?")

    assert left_out == f"Campinas tinha 1.139.047 pessoas.\n\n{SOURCE}"
    assert kept == linked


async def test_a_source_line_the_model_wrote_without_its_link_is_replaced() -> None:
    model = ScriptedModel(
        _call("ask", question="População de Campinas"),
        AIMessage("Campinas tinha 1.139.047 pessoas.\n\n**Fonte:** IBGE, SIDRA tabela 4709"),
    )

    reply = await _say(model, "Campinas?")

    assert reply == f"Campinas tinha 1.139.047 pessoas.\n\n{SOURCE}"


async def test_a_number_no_tool_gave_is_written_again() -> None:
    model = ScriptedModel(
        _call("ask", question="População de Campinas em 2022"),
        AIMessage("Campinas tem uns 2,5 milhões de pessoas."),
        AIMessage("Campinas tinha 1.139.047 pessoas em 2022."),
    )

    reply = await _say(model, "quantas pessoas moram em Campinas?")

    assert reply == f"Campinas tinha 1.139.047 pessoas em 2022.\n\n{SOURCE}"
    assert "numbers no tool returned: 2.5" in model.calls[2][0]


async def test_a_reply_wrong_twice_is_replaced_by_the_verified_answer() -> None:
    model = ScriptedModel(
        _call("ask", question="População de Campinas em 2022"),
        AIMessage("Uns 2,5 milhões."),
        AIMessage("Uns 3 milhões."),
    )

    assert await _say(model, "quantas pessoas moram em Campinas?") == CAMPINAS


async def test_with_no_verified_answer_a_wrong_reply_is_replaced_by_an_apology() -> None:
    model = ScriptedModel(AIMessage("O IPCA foi 4,5%."), AIMessage("O IPCA foi 4,5%."))

    assert await _say(model, "qual foi o IPCA?") == FALLBACK


async def test_a_follow_up_sees_the_conversation_and_the_numbers_the_user_wrote() -> None:
    model = ScriptedModel(
        AIMessage("Claro, de qual ano?"),
        _call("ask", question="População de Campinas em 2022"),
        AIMessage("Em 2022, Campinas tinha 1.139.047 pessoas."),
    )

    await _say(model, "quero a população de Campinas", "de 2022")

    seen = model.calls[1][1]
    assert [m.text for m in seen if isinstance(m, HumanMessage)] == [
        "quero a população de Campinas",
        "de 2022",
    ]


async def test_a_clarification_is_answered_with_choose_on_the_graphs_thread() -> None:
    backend = FakeBackend()
    model = ScriptedModel(
        _call("ask", question="População de Bom Jesus"),
        AIMessage("Qual Bom Jesus: o do Piauí ou o do Rio Grande do Sul?"),
    )
    await _say(model, "população de Bom Jesus", backend=backend)
    asked = model.calls[1][1][-1]
    thread_id = str(asked.content).split('"thread_id": "')[1].split('"')[0]
    model.replies += [
        _call("choose", thread_id=thread_id, choice="Bom Jesus (PI)"),
        AIMessage("Bom Jesus (PI) tinha 25.000 pessoas."),
    ]

    graph_reply = await _say(model, "o do Piauí", backend=backend)

    assert backend.resumed == [(thread_id, "Bom Jesus (PI)")]
    assert graph_reply == "Bom Jesus (PI) tinha 25.000 pessoas."


async def test_a_refusal_comes_back_with_its_reason() -> None:
    model = ScriptedModel(
        _call("ask", question="Taxa de desemprego em Bom Jesus do Piauí"),
        AIMessage("Não há essa taxa por município. Quer a do Piauí?"),
    )

    await _say(model, "desemprego em Bom Jesus do Piauí")

    assert '"reason": "no_table"' in str(model.calls[1][1][-1].content)


async def test_the_stream_has_a_step_for_each_tool_then_the_answer() -> None:
    model = ScriptedModel(
        _call("ask", question="População de Campinas em 2022"),
        AIMessage("Campinas tinha 1.139.047 pessoas em 2022."),
    )
    graph = build_chat(model, FakeBackend(), memory_checkpointer())

    events = [e async for e in stream_chat(graph, "t", "população de Campinas")]

    assert events == [
        {"kind": "step", "tool": "ask", "question": "População de Campinas em 2022"},
        {"kind": "answer", "thread_id": "t", "text": CAMPINAS},
    ]


async def test_one_message_runs_the_graph_at_most_max_asks_times() -> None:
    backend = FakeBackend()
    asks = [
        AIMessage(
            "",
            tool_calls=[
                {"name": "ask", "args": {"question": f"População de Campinas {i}"}, "id": f"c{i}"}
                for i in range(MAX_ASKS + 2)
            ],
        )
    ]
    model = ScriptedModel(*asks, AIMessage("Campinas tinha 1.139.047 pessoas em 2022."))

    await _say(model, "população de Campinas, várias vezes", backend=backend)

    assert len(backend.asked) == MAX_ASKS
    limited = [m for m in model.calls[1][1] if isinstance(m, ToolMessage)][-1]
    assert "may ask 3 questions" in str(limited.content)


async def test_a_model_that_keeps_calling_tools_is_stopped_with_the_answers_so_far() -> None:
    calls = [_call("search_tables", query="população") for _ in range(MAX_ROUNDS + 2)]
    model = ScriptedModel(_call("ask", question="População de Campinas em 2022"), *calls)

    reply = await _say(model, "população de Campinas")

    assert reply == CAMPINAS
    assert len(model.calls) == MAX_ROUNDS + 2


def test_a_rounded_or_scaled_number_from_a_source_is_supported() -> None:
    sources = ["Campinas tinha 1.139.047 pessoas.", "PIB: 72.946.910 mil reais"]

    assert unsupported("Cerca de 1,14 milhão de pessoas em 2022.", sources) == []
    assert unsupported("R$ 72,9 bilhões.", sources) == []
    assert unsupported("Uns 2 milhões.", sources) == [Decimal(2)]


def test_a_short_duration_is_not_a_value_but_a_long_one_is() -> None:
    assert unsupported("O IPCA acumulado em 12 meses.", []) == []
    assert unsupported("A expectativa de vida é de 76 anos.", []) == [Decimal(76)]
