"""Judge validation: the LLM judge's verdicts against a human-annotated gold set.

Gold set = the owner's latest judgment of each answer on the Golden set page ("is the answer correct?" yes/no).
The judge 'fails' an answer when any of its dimensions fails (grounded, method, answers the question, caveats).
Positive class = a wrong answer, so recall is the share of human-flagged wrong answers the judge also failed.

Rows are grouped by what the judge was given and where the answer came from:
  evidence kind   answer_key (a reviewed golden reference) | computed (canonical chain price index) | none
  origin          traffic (real questions) | golden_test (golden-set test runs)
The honest measure is no answer key on real traffic: the judge has no memory across calls, so a question can only
"leak" through evidence passed in that call. Answer-key rows are a sanity check (should be near-perfect).

The evidence ablation (owner) re-judges the gold set without evidence, with the live judge's evidence pool, and (when
the live pool is "all") with the evidence-only pool, so the cost of keeping the holdout from the judge is measured
before JUDGE_EVIDENCE_POOL is switched. It is a measurement only: nothing here changes what the judge is fed.
"""
from __future__ import annotations

from sqlalchemy import select

from app.config import settings
from app.db import EvalResult, EvidenceAblation, GoldenItem, HumanJudgment, SessionLocal, Trace
from app.evals.calibration import cohen_kappa
from app.evals.evidence import kind as evidence_kind

JUDGE_DIMS = ["judge_groundedness", "judge_method", "judge_helpfulness", "judge_caveats"]
VIEWS = {
    "honest": "No answer key · real traffic",
    "no_key": "No answer key · all answers",
    "answer_key": "Answer key given (sanity check)",
    "all": "All gold-set answers",
}


def gold_set(session=None) -> list[dict]:
    """Answers the owner judged correct or wrong (latest judgment per answer) that have a structured answer, with
    their origin and, when the verdict is linked to a golden item, that item's id and split."""
    own = session is None
    s = session or SessionLocal()
    try:
        rows = s.execute(
            select(HumanJudgment.trace_id, HumanJudgment.created_at, HumanJudgment.id, HumanJudgment.correct,
                   HumanJudgment.note, HumanJudgment.promoted_to, Trace.question, Trace.tool_calls, Trace.analysis,
                   Trace.source)
            .join(Trace, Trace.id == HumanJudgment.trace_id)
            .where(HumanJudgment.role == "owner", Trace.analysis.is_not(None))
            .order_by(HumanJudgment.created_at, HumanJudgment.id)).all()
        latest = {r.trace_id: r for r in rows}  # later judgments overwrite earlier ones
        tested = {t: (d or {}).get("golden_id") for t, d in s.execute(
            select(EvalResult.trace_id, EvalResult.details).where(EvalResult.evaluator == "golden_match",
                                                                  EvalResult.trace_id.in_(list(latest)))).all()}
        made = dict(s.execute(select(GoldenItem.source_trace_id, GoldenItem.id)
                              .where(GoldenItem.source_trace_id.in_(list(latest)))).all())
        links = {t: tested.get(t) or r.promoted_to or made.get(t) for t, r in latest.items()}
        splits = dict(s.execute(select(GoldenItem.id, GoldenItem.split)
                                .where(GoldenItem.id.in_([g for g in links.values() if g]))).all())
    finally:
        if own:
            s.close()
    return [{"trace_id": r.trace_id, "question": r.question, "tool_calls": r.tool_calls or [], "analysis": r.analysis,
             "human_wrong": r.correct == "no", "note": r.note,
             "origin": "golden_test" if r.source == "golden" else "traffic",
             "golden_id": links[r.trace_id], "split": splits.get(links[r.trace_id])}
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


def in_view(row: dict, view: str) -> bool:
    """Whether a gold row belongs to a view (VIEWS). Rows from older runs have no origin: counted as traffic."""
    k = evidence_kind(row.get("evidence"))
    if view == "answer_key":
        return k == "answer_key"
    if view == "no_key":
        return k != "answer_key"
    if view == "honest":
        return k != "answer_key" and row.get("origin", "traffic") == "traffic"
    return True


def matrix(rows: list[dict], mode: str, view: str = "all") -> dict:
    """Confusion matrix of the verdicts in column `mode` over the rows in a view."""
    return confusion([(r["human_wrong"], bool(r[mode])) for r in rows
                      if in_view(r, view) and r.get(mode) is not None])


def judge_failed(outcomes) -> bool | None:
    """Any judge dimension failed; None when the judge didn't produce verdicts (e.g. an error)."""
    verdicts = [o.passed for o in outcomes if o.evaluator in JUDGE_DIMS and o.passed is not None]
    return (not all(verdicts)) if verdicts else None


def production_rows() -> list[dict]:
    """The live judge's stored verdicts on the gold set (only answers it sampled), with the evidence it was given."""
    gold = {g["trace_id"]: g for g in gold_set()}
    if not gold:
        return []
    with SessionLocal() as s:
        ev = s.execute(select(EvalResult.trace_id, EvalResult.passed, EvalResult.details)
                       .where(EvalResult.trace_id.in_(list(gold)), EvalResult.evaluator.in_(JUDGE_DIMS))).all()
    per: dict[str, dict] = {}
    for t, passed, details in ev:
        p = per.setdefault(t, {"passed": [], "evidence": (details or {}).get("evidence")})
        if passed is not None:
            p["passed"].append(bool(passed))
    return [{"trace_id": t, "question": gold[t]["question"], "human_wrong": gold[t]["human_wrong"],
             "origin": gold[t]["origin"], "evidence": p["evidence"], "with": not all(p["passed"])}
            for t, p in per.items() if p["passed"]]


def production_matrix(view: str = "all") -> dict:
    return matrix(production_rows(), "with", view)

def run_ablation(judge_fn=None, on_progress=None, max_cost: float | None = None) -> dict:
    """Re-judge the gold set and store the result. Changes nothing the live judge uses.
    `judge_fn(question, queries, analysis, evidence)` returns (verdict, meta) and defaults to the live judge.

    Columns per row: `without` (plain rubric), `with` (the live judge's evidence pool), and, when that pool is "all",
    `with_evidence_pool` (holdout kept from the judge). A column whose evidence is the same as one already judged
    reuses that verdict instead of paying for another call. `evidence` is the live pool's evidence source (the row's
    group), `evidence_pool_source` the evidence-only pool's."""
    from app.evals import evidence as ev
    from app.evals.analyst_judge import judge_live, outcomes

    judge_fn = judge_fn or (lambda q, qs, a, e: judge_live(q, qs, a, evidence=e))
    pool = ev.current_pool()
    items = ev.approved_golden(pool)
    pool_items = ev.approved_golden("evidence") if pool != "evidence" else None
    gold = gold_set()
    rows, spent = [], 0.0
    for g in gold:
        live_ev = ev.retrieve(g["question"], items)
        out = {"trace_id": g["trace_id"], "question": g["question"], "human_wrong": g["human_wrong"],
               "note": g["note"], "origin": g["origin"], "golden_id": g["golden_id"], "split": g["split"],
               "evidence": (live_ev or {}).get("source")}
        columns = [("without", None), ("with", live_ev)]
        if pool_items is not None:
            pool_ev = ev.retrieve(g["question"], pool_items)
            out["evidence_pool_source"] = (pool_ev or {}).get("source")
            columns.append(("with_evidence_pool", pool_ev))
        judged: dict = {}  # evidence source -> column already judged with it
        for mode, e in columns:
            key = (e or {}).get("source")
            if key in judged:
                out[mode], out[f"{mode}_reasoning"] = out[judged[key]], out[f"{judged[key]}_reasoning"]
                continue
            v, meta = judge_fn(g["question"], g["tool_calls"], g["analysis"], e)
            spent += meta.get("cost_usd") or 0.0
            out[mode] = judge_failed(outcomes(v, meta))
            out[f"{mode}_reasoning"] = v.reasoning
            judged[key] = mode
            if on_progress:
                on_progress(meta.get("cost_usd") or 0.0)
        rows.append(out)
        if max_cost is not None and spent > max_cost:
            break
    modes = [m for m, _ in columns] if gold else ["without", "with"]
    summary = {"pool": pool, "modes": modes, **{m: matrix(rows, m) for m in modes},
               "views": {v: {m: matrix(rows, m, v) for m in modes} for v in VIEWS}}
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
