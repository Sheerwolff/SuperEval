"""Ground-truth evidence for the LLM judge: database records retrieved independently of the agent, so the judge can
check an answer against the truth instead of only against the agent's own queries.

  golden      the question matches an approved golden question: its reviewed reference SQL, run on today's data
  canonical   a chain-price comparison: the canonical chain price index for the city (the semantic layer's metric)
  none        nothing reliable to retrieve: the judge uses the plain rubric

The golden part is read straight from the approved golden questions, so approving, editing or rejecting one on the
Golden set page changes what the judge is fed within a minute (the cache below). Which approved questions count is
the evidence pool (settings.judge_evidence_pool): "all", or "evidence" to keep the holdout split from the judge
(app/evals/split.py). The evidence ablation on the Judge Validation page (app/evals/judge_validation.py) only
measures whether this evidence helps; it changes nothing.

A golden match needs a near-identical question (MATCH_RATIO) *and* the same entities: cities, chains and numbers.
Text similarity alone matches "Which chain is cheapest in Haifa?" to "... in Tel Aviv?", and the judge would then
grade a correct answer against the wrong city's reference.
"""
from __future__ import annotations

import re
import time
from difflib import SequenceMatcher

from app.agent.textutil import CHAIN_HE, CITY_HE

MATCH_RATIO = 0.9
POOLS = ("all", "evidence")
CHAIN_WORDS = re.compile(r"\bchains?\b|supermarket|רשת|רשתות|סופר", re.I)
COMPARE_WORDS = re.compile(r"cheap|expens|pric(ier|ey)|compare|vs\.?|versus|than|זול|יקר|השוו", re.I)
NUMBER = re.compile(r"\d+(?:\.\d+)?")
_cache: dict = {"at": 0.0, "items": None, "pool": None}


def _norm(q: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", q.lower()).split())


def current_pool() -> str:
    from app.config import settings

    return settings.judge_evidence_pool if settings.judge_evidence_pool in POOLS else "all"


def approved_golden(pool: str | None = None) -> list[dict]:
    """The approved golden questions in a pool ("all" or "evidence"; default: the live judge's pool), as they are in
    the database now."""
    from app.db import GoldenItem, SessionLocal

    pool = pool or current_pool()
    with SessionLocal() as s:
        q = s.query(GoldenItem).filter(GoldenItem.status == "approved")
        if pool == "evidence":
            q = q.filter(GoldenItem.split == "evidence")
        return [{"id": g.id, "question": g.question, "reference_sql": g.reference_sql, "answer_type": g.answer_type,
                 "split": g.split} for g in q.order_by(GoldenItem.id)]


def evidence_set(max_age: float = 60.0) -> list[dict]:
    """The live judge's evidence pool, cached briefly."""
    pool = current_pool()
    if _cache["items"] is not None and _cache["pool"] == pool and time.time() - _cache["at"] < max_age:
        return _cache["items"]
    items = approved_golden(pool)
    _cache.update(at=time.time(), items=items, pool=pool)
    return items


def _known_cities() -> list[str]:
    try:
        from app.analyst.semantic import get_semantic

        return list(get_semantic().cities)
    except Exception:  # no snapshot: the cities that have Hebrew names are enough to tell questions apart
        return list(CITY_HE)


def entities(question: str, cities: list[str] | None = None) -> frozenset[str]:
    """The cities, chains and numbers a question names (English or Hebrew)."""
    low = question.lower()
    found = {f"city:{c}" for c in (cities if cities is not None else _known_cities())
             if c.lower() in low or (CITY_HE.get(c) and CITY_HE[c] in question)}
    found |= {f"chain:{c}" for c, he in CHAIN_HE.items() if c.lower() in low or he in question}
    found |= {f"num:{float(n):g}" for n in NUMBER.findall(question)}
    return frozenset(found)


def best_match(question: str, items: list[dict], cities: list[str] | None = None) -> tuple[dict, float] | None:
    """(item, similarity) for the closest golden question with the same entities, if it is close enough."""
    q, ents = _norm(question), None
    best, score = None, 0.0
    for it in items:
        r = SequenceMatcher(None, q, _norm(it["question"])).ratio()
        if r < MATCH_RATIO or r <= score:
            continue
        if ents is None:
            cities = cities if cities is not None else _known_cities()
            ents = entities(question, cities)
        if entities(it["question"], cities) == ents:
            best, score = it, r
    return (best, score) if best else None


def match_golden(question: str, items: list[dict], cities: list[str] | None = None) -> dict | None:
    m = best_match(question, items, cities)
    return m[0] if m else None


def has_answer_key(question: str, items: list[dict], cities: list[str] | None = None) -> bool:
    """Whether the judge would get a golden reference for this question (text and entity match only, no SQL)."""
    return best_match(question, items, cities) is not None


def kind(source: str | None) -> str:
    """The evidence group of a recorded evidence source: answer_key (a reviewed golden reference), computed (the
    canonical chain price index: derived, not human-reviewed), or none."""
    if not source:
        return "none"
    return "answer_key" if source.startswith("golden") else "computed"


def _city(question: str, cities: list[str]) -> str | None:
    low = question.lower()
    return next((c for c in cities if c.lower() in low or (CITY_HE.get(c) and CITY_HE[c] in question)), None)


def _result(sem, sql: str, qid: str) -> dict:
    r = sem.run(sql, qid).to_dict()
    return {"sql": sql, "columns": r.get("columns"), "rows": (r.get("rows") or [])[:15],
            "row_count": r.get("row_count"), "error": r.get("error")}


def retrieve(question: str, items: list[dict] | None = None) -> dict | None:
    """Evidence for one question, or None when nothing reliable can be retrieved."""
    from app.analyst.semantic import get_semantic, sql_str

    sem = get_semantic()
    items = evidence_set() if items is None else items
    m = best_match(question, items, sem.cities)
    if m:
        g, score = m
        tag = f"golden {g['id']} ({score:.2f})"
        if not g.get("reference_sql"):  # decline / assumption questions have no reference query
            expected = {"decline": "the data can't answer this question; a correct answer declines",
                        "assumption": "the question is ambiguous; a correct answer states the reading it chose"}
            return {"source": f"{tag} (reviewed)", "expected": expected.get(g.get("answer_type"), "")}
        return {"source": f"{tag} (reviewed reference query, today's data)",
                "queries": [_result(sem, g["reference_sql"], "ref")]}
    names_chain = CHAIN_WORDS.search(question) or any(c.lower() in question.lower() or he in question
                                                      for c, he in CHAIN_HE.items())
    if names_chain and COMPARE_WORDS.search(question):
        city = _city(question, sem.cities)
        sql = f"SELECT * FROM chain_price_index({sql_str(city)}, NULL)"
        return {"source": f"canonical chain price index ({city or 'all cities'})", "queries": [_result(sem, sql, "ref")]}
    return None
