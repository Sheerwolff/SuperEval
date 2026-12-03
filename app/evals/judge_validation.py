"""Judge validation: the LLM judge's verdicts against a human-annotated gold set.

Gold set = the owner's latest judgment of each answer on the Golden set page ("is the answer correct?" yes/no).
The judge 'fails' an answer when any of its dimensions fails (grounded, method, answers the question, caveats).
Positive class = a wrong answer, so recall is the share of human-flagged wrong answers the judge also failed.

The evidence ablation (owner) re-judges the gold set without and with ground-truth evidence (evidence.py) and stores
both confusion matrices. It is a measurement only: the live judge reads the approved golden questions directly, so
nothing here changes what the judge is fed.
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import select

from app.config import settings
from app.db import EvalResult, EvidenceAblation, HumanJudgment, SessionLocal, Trace
from app.evals.calibration import cohen_kappa

JUDGE_DIMS = ["judge_groundedness", "judge_method", "judge_helpfulness", "judge_caveats"]


def gold_set(session=None) -> list[dict]:
    """Answers the owner judged correct or wrong (latest judgment per answer) that have a structured answer."""
    own = session is None
    s = session or SessionLocal()
    try:
        rows = s.execute(
            select(HumanJudgment.trace_id, HumanJudgment.created_at, HumanJudgment.id, HumanJudgment.correct,
                   HumanJudgment.note, Trace.question, Trace.tool_calls, Trace.analysis)
            .join(Trace, Trace.id == HumanJudgment.trace_id)
            .where(HumanJudgment.role == "owner", Trace.analysis.is_not(None))
            .order_by(HumanJudgment.created_at, HumanJudgment.id)).all()
    finally:
        if own:
            s.close()
    latest = {r.trace_id: r for r in rows}  # later judgments overwrite earlier ones
    return [{"trace_id": r.trace_id, "question": r.question, "tool_calls": r.tool_calls or [], "analysis": r.analysis,
             "human_wrong": r.correct == "no", "note": r.note}
            for r in latest.values() if r.correct in ("yes", "no")]


def confusion(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs of (human says wrong, judge failed it). Wrong answers are the positive class."""
    tp = sum(h and j for h, j in pairs)
    fn = sum(h and not j for h, j in pairs)
    fp = sum((not h) and j for h, j in pairs)
    tn = sum((not h) and (not j) for h, j in pairs)
    n = len(pairs)
    return {"n": n, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": tp / (tp + fn) if tp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "agreement": (tp + tn) / n if n else None,
            "kappa": cohen_kappa([h for h, _ in pairs], [j for _, j in pairs]) if n else None}


def judge_failed(outcomes) -> bool | None:
    """Any judge dimension failed; None when the judge didn't produce verdicts (e.g. an error)."""
    verdicts = [o.passed for o in outcomes if o.evaluator in JUDGE_DIMS and o.passed is not None]
    return (not all(verdicts)) if verdicts else None


def production_matrix() -> dict:
    """The live judge's stored verdicts on the gold set (only answers the judge sampled)."""
    gold = {g["trace_id"]: g["human_wrong"] for g in gold_set()}
    if not gold:
        return confusion([])
    with SessionLocal() as s:
        ev = pd.DataFrame(s.execute(select(EvalResult.trace_id, EvalResult.evaluator, EvalResult.passed)
                                    .where(EvalResult.trace_id.in_(list(gold)),
                                           EvalResult.evaluator.in_(JUDGE_DIMS))).all())
    if ev.empty:
        return confusion([])
    failed = ev.groupby("trace_id").passed.apply(lambda p: not p.dropna().astype(bool).all())
    return confusion([(gold[t], bool(f)) for t, f in failed.items()])


def run_ablation(judge_fn=None, on_progress=None, max_cost: float | None = None) -> dict:
    """Re-judge the gold set without and with evidence and store the result. Changes nothing the live judge uses.
    `judge_fn(question, queries, analysis, evidence)` returns (verdict, meta) and defaults to the live judge.

    Summary: "without" / "with" on the whole gold set, and "evidence_only" ({"without", "with"}) on just the answers
    that had evidence. Elsewhere the "with" verdict is copied from "without", which dilutes the whole-set difference."""
    from app.evals import evidence as ev
    from app.evals.analyst_judge import judge_live, outcomes

    judge_fn = judge_fn or (lambda q, qs, a, e: judge_live(q, qs, a, evidence=e))
    items = ev.approved_golden()  # the same set the live judge reads now
    gold = gold_set()
    rows, spent = [], 0.0
    for g in gold:
        evid = ev.retrieve(g["question"], items)
        out = {"trace_id": g["trace_id"], "question": g["question"], "human_wrong": g["human_wrong"],
               "note": g["note"], "evidence": (evid or {}).get("source")}
        for mode, e in (("without", None), ("with", evid)):
            if mode == "with" and e is None:  # nothing to add: same verdict as without
                out["with"], out["with_reasoning"] = out["without"], out["without_reasoning"]
                continue
            v, meta = judge_fn(g["question"], g["tool_calls"], g["analysis"], e)
            spent += meta.get("cost_usd") or 0.0
            out[mode] = judge_failed(outcomes(v, meta))
            out[f"{mode}_reasoning"] = v.reasoning
            if on_progress:
                on_progress(meta.get("cost_usd") or 0.0)
        rows.append(out)
        if max_cost is not None and spent > max_cost:
            break

    def matrices(rs):
        return {mode: confusion([(r["human_wrong"], bool(r[mode])) for r in rs if r[mode] is not None])
                for mode in ("without", "with")}

    summary = {**matrices(rows), "evidence_only": matrices([r for r in rows if r["evidence"]])}
    with SessionLocal() as s:
        run = EvidenceAblation(judge_model=settings.judge_model, evidence=items, summary=summary, rows=rows,
                               cost_usd=round(spent, 4))
        s.add(run)
        s.commit()
        run_id = run.id
    return {"id": run_id, "n": len(rows), "evidence_items": len(items), "summary": summary, "cost_usd": spent}


def latest_ablation() -> dict | None:
    with SessionLocal() as s:
        c = s.execute(select(EvidenceAblation).order_by(EvidenceAblation.created_at.desc())).scalars().first()
        if c is None:
            return None
        return {"id": c.id, "created_at": c.created_at, "judge_model": c.judge_model, "evidence": c.evidence,
                "summary": c.summary, "rows": c.rows, "cost_usd": c.cost_usd}
