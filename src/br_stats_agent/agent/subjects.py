from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from br_stats_agent.agent.catalog import Catalog
from br_stats_agent.text import normalize

Tables = dict[int, frozenset[int] | None]

_ABATE_TABLES = (41, 42, 43, 44, 45, 46, 47, 48, 19, 20, 1092, 1093, 1094, 6829)
_HERDS = (3939, 94, 95)
_MILK = (74, 94, 1086, 6830, 104, 151, 152, 153, 100, 101)
_FISH = range(32861, 32882)
_PRICES = {"preco", "precos", "inflacao", "ipca", "inpc", "custo"}


def _only(*ids: int) -> frozenset[int]:
    return frozenset(ids)


@dataclass(frozen=True)
class _Group:
    words: tuple[str, ...]
    tables: Tables
    rank: int


_ABATE = _Group(
    ("abate", "abatido", "abatida", "abater", "abateu", "abateram", "abatem", "carcaca")
    + ("carne", "frigorifico"),
    {t: None for t in _ABATE_TABLES},
    0,
)

_GROUPS = (
    _Group(
        ("leite", "laticinio", "ordenhada", "ordenha"),
        {74: _only(2682), **{t: None for t in _MILK if t != 74}},
        2,
    ),
    _Group(("ovo",), {74: _only(2685, 2686)}, 2),
    _Group(("mel", "abelha", "apicultura"), {74: _only(2687)}, 2),
    _Group(("casulo", "seda"), {74: _only(2683)}, 2),
    _Group(("tosquia", "tosquiado", "tosquiada"), {95: None, 74: _only(2684)}, 2),
    _Group(
        ("boi", "gado", "bovino", "bovina", "vaca", "novilho", "novilha", "bezerro", "bezerra")
        + ("vitelo", "vitela", "bovinocultura"),
        {3939: _only(2670), 94: None, 41: None, 45: None, 1092: None, 6829: _only(41107)},
        1,
    ),
    _Group(
        ("porco", "porca", "suino", "suina", "leitao", "leitoa", "suinocultura"),
        {3939: _only(32794, 32795), 42: None, 46: None, 1093: None, 6829: _only(41108)},
        1,
    ),
    _Group(
        ("frango", "franga", "galinha", "galo", "ave", "galinaceo", "avicultura"),
        {3939: _only(32796, 32793), 44: None, 48: None, 1094: None, 6829: _only(41109)},
        1,
    ),
    _Group(("pato", "marreco", "ganso", "peru"), {44: _only(65, 63), 48: _only(65, 63)}, 1),
    _Group(("codorna",), {3939: _only(2680), 74: _only(2686)}, 1),
    _Group(
        ("cavalo", "egua", "potro", "burro", "mula", "jumento", "jegue", "equino", "equideo")
        + ("asinino", "muar"),
        {3939: _only(2672), 43: None, 47: None},
        1,
    ),
    _Group(("bufalo", "bufala", "bubalino"), {3939: _only(2675)}, 1),
    _Group(
        ("cabra", "bode", "cabrito", "caprino", "caprinocultura"),
        {3939: _only(2681), 19: _only(68), 20: _only(68)},
        1,
    ),
    _Group(
        ("ovelha", "carneiro", "cordeiro", "ovino", "ovinocultura"),
        {3939: _only(2677), 95: None, 19: _only(67), 20: _only(67)},
        1,
    ),
    _Group(("coelho",), {19: _only(69), 20: _only(69)}, 1),
    _Group(("tilapia",), {3940: _only(32877)}, 1),
    _Group(("tambaqui",), {3940: _only(32876)}, 1),
    _Group(("pirarucu",), {3940: _only(32874)}, 1),
    _Group(("carpa",), {3940: _only(32861)}, 1),
    _Group(("pacu",), {3940: _only(32870)}, 1),
    _Group(("truta",), {3940: _only(32879)}, 1),
    _Group(("tucunare",), {3940: _only(32880)}, 1),
    _Group(("camarao",), {3940: _only(32887, 32888)}, 1),
    _Group(("ostra", "mexilhao", "vieira", "molusco"), {3940: _only(32889, 32890)}, 1),
    _Group(
        ("peixe", "pescado", "piscicultura", "alevino"),
        {3940: frozenset({0, 79366, 32886, *_FISH})},
        1,
    ),
    _Group(("aquicultura", "carcinicultura"), {3940: None}, 1),
    _ABATE,
    _Group(
        ("rebanho", "pecuaria", "pecuario", "animal"),
        {t: None for t in (*_HERDS, 74, 3940, *_ABATE_TABLES)},
        0,
    ),
)


def _forms(word: str) -> set[str]:
    forms = {word, word + "s"}
    if word.endswith("ao"):
        forms |= {word[:-2] + "oes", word[:-2] + "aes"}
    if word.endswith(("r", "z")):
        forms.add(word + "es")
    if word.endswith("l"):
        forms |= {word[:-1] + "is", word[:-1] + "es"}
    return forms


_WORDS = {form: group for group in _GROUPS for word in group.words for form in _forms(word)}


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _without_places(question: str, catalog: Catalog) -> str:
    plain = _plain(question)
    for place in catalog.municipalities:
        name = _plain(place.name)
        if set(re.findall(r"[a-z]+", name.lower())) & _WORDS.keys():
            plain = re.sub(rf"\b{re.escape(name)}\b", " ", plain)
    return plain


def tables_for(question: str, catalog: Catalog) -> Tables:
    words = re.findall(r"[a-z]+", normalize(_without_places(question, catalog)))
    groups = [_WORDS[word] for word in words if word in _WORDS]
    if not groups or _PRICES & set(words):
        return {}
    top = max(group.rank for group in groups)
    tables: Tables = {}
    for group in groups:
        if group.rank == top:
            for table, categories in group.tables.items():
                tables[table] = _union(tables.get(table, frozenset()), categories)
    for group in groups:
        if group.rank < top:
            narrowed = {t: c for t, c in tables.items() if t in group.tables}
            tables = narrowed or tables
    if _ABATE not in groups:
        tables = {t: c for t, c in tables.items() if t not in _ABATE_TABLES} or tables
    return {t: c for t, c in tables.items() if t in catalog.tables}


def _union(a: frozenset[int] | None, b: frozenset[int] | None) -> frozenset[int] | None:
    return None if a is None or b is None else a | b


def check_tables(tables: Tables, table: int | None, category: int | None) -> list[str]:
    if not tables:
        return []
    if table not in tables:
        return [
            f"Table {table} does not measure what the question asks about; choose one of "
            "the candidate tables."
        ]
    allowed = tables[table]
    if allowed is not None and category not in allowed:
        return [
            f"Category {category} of table {table} is not what the question asks about; "
            f"use one of {', '.join(str(c) for c in sorted(allowed))}."
        ]
    return []
