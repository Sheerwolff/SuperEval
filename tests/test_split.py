import uuid

import pytest
from sqlalchemy import create_engine, inspect, text

from app.config import settings
from app.db import GoldenItem, SessionLocal, init_db
from app.evals import evidence, split

CITIES = ["Tel Aviv", "Haifa", "Jerusalem"]


def test_choose_keeps_each_stratum_near_the_target_share():
    holdout = 0
    for n in range(20):
        if split.choose(f"x{n}", holdout, n) == "holdout":
            holdout += 1
        assert abs(holdout - split.HOLDOUT_SHARE * (n + 1)) <= 1  # within one item at every size
    assert holdout == 6


@pytest.fixture()
def stratum():
    init_db()
    qtype = "t_" + uuid.uuid4().hex[:8]
    ids = [f"s{uuid.uuid4().hex[:10]}" for _ in range(10)]
    with SessionLocal() as s:
        for gid in ids:
            s.add(GoldenItem(id=gid, question=f"q {gid}", language="en", qtype=qtype, difficulty="easy",
                             answer_type="scalar", reference_sql="SELECT 1", status="approved"))
        s.commit()
    yield qtype, ids
    with SessionLocal() as s:
        s.query(GoldenItem).filter(GoldenItem.id.in_(ids)).delete(synchronize_session=False)
        s.commit()
    evidence._cache.update(at=0.0, items=None)


def test_backfill_assigns_once_and_never_moves_items(stratum):
    qtype, ids = stratum
    with SessionLocal() as s:
        split.backfill(s)
        first = {g.id: g.split for g in s.query(GoldenItem).filter(GoldenItem.id.in_(ids))}
    assert sum(v == "holdout" for v in first.values()) == 3
    with SessionLocal() as s:
        assert split.backfill(s) == 0  # nothing left to assign
        g = s.get(GoldenItem, ids[0])
        assert split.assign(g, s) == first[ids[0]]  # an assigned pool is kept as is


def test_evidence_pool_keeps_holdout_from_the_judge(stratum, monkeypatch):
    _, ids = stratum
    with SessionLocal() as s:
        split.backfill(s)
        pools = {g.id: g.split for g in s.query(GoldenItem).filter(GoldenItem.id.in_(ids))}
    monkeypatch.setitem(settings.__dict__, "judge_evidence_pool", "all")
    evidence._cache.update(at=0.0, items=None)
    assert set(ids) <= {i["id"] for i in evidence.evidence_set()}
    monkeypatch.setitem(settings.__dict__, "judge_evidence_pool", "evidence")
    evidence._cache.update(at=0.0, items=None)  # the cache is per pool anyway; start clean
    got = {i["id"] for i in evidence.evidence_set()} & set(ids)
    assert got == {g for g, p in pools.items() if p == "evidence"}


def test_added_columns_reach_an_old_database(tmp_path, monkeypatch):
    from app import db

    old = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with old.begin() as c:
        c.execute(text("CREATE TABLE golden_items (id VARCHAR(16) PRIMARY KEY, question TEXT)"))
    monkeypatch.setattr(db, "engine", old)
    db._add_missing_columns()
    db._add_missing_columns()  # a no-op the second time
    assert "split" in {c["name"] for c in inspect(old).get_columns("golden_items")}


@pytest.mark.parametrize(("question", "match"), [
    ("Which chain is cheapest in Haifa?", "a"),
    ("which chain is the cheapest in Haifa", "a"),  # a real paraphrase
    ("Which chain is cheapest in Tel Aviv?", None),  # other city
    ("Which chain is cheapest in Haifa, Shufersal?", None),  # an extra chain
    ("What's the cheapest price for Coca-Cola 2L in Tel Aviv?", None),  # other quantity
    ("What's the cheapest price for Coca-Cola 1.5L in Tel Aviv?", "b"),
    ("איזו רשת הכי זולה בירושלים?", None),  # other city, in Hebrew
    ("איזו רשת הכי זולה בחיפה", "c"),
    ("Which chain is cheapest?", None),  # no city named
])
def test_golden_match_needs_the_same_entities(question, match):
    items = [{"id": "a", "question": "Which chain is cheapest in Haifa?"},
             {"id": "b", "question": "What's the cheapest price for Coca-Cola 1.5L in Tel Aviv?"},
             {"id": "c", "question": "איזו רשת הכי זולה בחיפה?"}]
    got = evidence.match_golden(question, items, CITIES)
    assert (got["id"] if got else None) == match


def test_balance_flags_a_thin_holdout():
    items = [{"id": f"g{i}", "qtype": "lookup", "answer_type": "scalar", "difficulty": "easy", "language": "en",
              "status": "approved", "split": "holdout" if i < 3 else "evidence"} for i in range(10)]
    gold = [{"human_wrong": True, "split": "holdout"}, {"human_wrong": False, "split": "evidence"}]
    b = split.balance(items, gold)
    assert b["items"] == {"evidence": 7, "holdout": 3}
    assert b["gold_verdicts"]["holdout"]["wrong"] == 1
    assert any("wrong answers in the holdout" in w for w in b["warnings"])
