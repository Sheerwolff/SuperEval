import uuid

import pytest

from app.db import EvalResult, EvidenceAblation, GoldenItem, HumanJudgment, SessionLocal, Trace, init_db
from app.evals import evidence, judge_validation
from app.evals.analyst_judge import AnalystVerdict


def test_confusion_is_recall_first_on_wrong_answers():
    m = judge_validation.confusion([(True, True), (True, False), (False, True), (False, False), (False, False)])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 2)
    assert m["recall"] == 0.5 and m["precision"] == 0.5 and m["agreement"] == 0.6
    assert judge_validation.confusion([])["recall"] is None


def test_evidence_retrieval():
    items = [{"id": "gX", "question": "Which chain is cheapest in Haifa?",
              "reference_sql": "SELECT * FROM chain_price_index('Haifa', NULL)", "answer_type": "ranking"},
             {"id": "gY", "question": "How did milk prices change over the last year?", "reference_sql": None,
              "answer_type": "decline"}]
    g = evidence.retrieve("which chain is cheapest in Haifa", items)
    assert g["source"].startswith("golden gX") and g["queries"][0]["rows"]
    assert "declines" in evidence.retrieve("How did milk prices change over the last year?", items)["expected"]
    canon = evidence.retrieve("Is Rami Levy cheaper than Shufersal in Jerusalem?", [])
    assert canon["source"].startswith("canonical") and "Jerusalem" in canon["queries"][0]["sql"]
    assert evidence.retrieve("How much is a liter of milk?", []) is None


@pytest.fixture()
def gold():
    init_db()
    ids = []
    with SessionLocal() as s:
        for q, wrong in [("Which chain is cheapest in Haifa?", True), ("Which chain is cheapest in Tel Aviv?", False)]:
            tid = str(uuid.uuid4())
            s.add(Trace(id=tid, agent_version="a2", model="m", prompt_hash="h", question=q, language="en", answer="a",
                        tool_calls=[], analysis={"headline": "a", "claims": [], "declined": False}))
            s.flush()
            s.add(HumanJudgment(trace_id=tid, role="owner", correct="no" if wrong else "yes", tags=[]))
            ids.append(tid)
        s.commit()
    before = {c for (c,) in SessionLocal().query(EvidenceAblation.id)}
    yield ids
    with SessionLocal() as s:
        s.query(HumanJudgment).filter(HumanJudgment.trace_id.in_(ids)).delete()
        s.query(EvalResult).filter(EvalResult.trace_id.in_(ids)).delete()
        s.query(Trace).filter(Trace.id.in_(ids)).delete()
        s.query(EvidenceAblation).filter(~EvidenceAblation.id.in_(before)).delete(synchronize_session=False)
        s.commit()
    evidence._cache.update(at=0.0, items=None)


def latest_rows(run_id):
    latest = judge_validation.latest_ablation()
    assert latest["id"] == run_id
    return latest["rows"]


def test_ablation_with_stub_judge(gold, monkeypatch):
    wrong_tid, _ = gold
    real = judge_validation.gold_set
    monkeypatch.setattr(judge_validation, "gold_set", lambda session=None: [g for g in real() if g["trace_id"] in gold])

    def stub(question, queries, analysis, ev):
        # without evidence the stub passes everything; with evidence it fails the Haifa answer
        fail = ev is not None and "Haifa" in question
        v = AnalystVerdict(reasoning="stub", answers_question=2 if fail else 5, method_validity=5, caveats_quality=5,
                           clarity=5, grounded=not fail)
        return v, {"cost_usd": 0.01}

    calls = []
    res = judge_validation.run_ablation(judge_fn=stub, on_progress=calls.append)
    w, wo = res["summary"]["with"], res["summary"]["without"]
    assert res["n"] == 2 and wo["recall"] == 0.0 and w["recall"] == 1.0 and w["fp"] == 0
    assert len(calls) == 4 and abs(res["cost_usd"] - 0.04) < 1e-9  # both answers get canonical evidence
    assert res["summary"]["modes"] == ["without", "with", "with_evidence_pool"]  # live pool "all": three columns
    # canonical evidence is the same in both pools, so no extra judge call was paid for it
    assert all(r["with_evidence_pool"] == r["with"] for r in latest_rows(res["id"]))
    views = res["summary"]["views"]
    assert views["honest"]["with"]["n"] == 2 and views["answer_key"]["with"]["n"] == 0  # computed evidence only
    latest = judge_validation.latest_ablation()
    assert latest["id"] == res["id"] and any(r["trace_id"] == wrong_tid and r["with"] for r in latest["rows"])


def test_live_judge_reads_approved_golden_without_an_ablation():
    init_db()
    gid = "t" + uuid.uuid4().hex[:12]
    q = f"Which chain is cheapest in Haifa for test {gid}?"
    evidence._cache.update(at=0.0, items=None)
    before = {i["id"] for i in evidence.evidence_set()}
    with SessionLocal() as s:
        s.add(GoldenItem(id=gid, question=q, language="en", qtype="ranking", difficulty="easy", answer_type="ranking",
                         reference_sql="SELECT 1", status="approved"))
        s.commit()
    try:
        assert gid not in before
        evidence._cache.update(at=0.0, items=None)  # past the cache window
        assert gid in {i["id"] for i in evidence.evidence_set()}
        with SessionLocal() as s:
            s.get(GoldenItem, gid).status = "rejected"
            s.commit()
        evidence._cache.update(at=0.0, items=None)
        assert gid not in {i["id"] for i in evidence.evidence_set()}
    finally:
        with SessionLocal() as s:
            s.query(GoldenItem).filter(GoldenItem.id == gid).delete()
            s.commit()
        evidence._cache.update(at=0.0, items=None)


def test_ablation_endpoint_is_owner_only(monkeypatch):
    from fastapi.testclient import TestClient

    from app.api import main
    from app.config import settings

    monkeypatch.setitem(settings.__dict__, "admin_key", "secret-test-key")  # frozen dataclass: patch the instance
    monkeypatch.setattr(type(settings), "live_llm", property(lambda self: False))
    with TestClient(main.app) as client:
        assert client.post("/judge/ablation", json={"user_key": "t"}).status_code == 403
        assert client.post("/judge/ablation", json={"user_key": "t"},
                           headers={"X-Admin-Key": "wrong"}).status_code == 403
        ok = client.post("/judge/ablation", json={"user_key": "t"}, headers={"X-Admin-Key": "secret-test-key"})
        assert ok.status_code == 400 and "API key" in ok.json()["detail"]  # past the owner check
