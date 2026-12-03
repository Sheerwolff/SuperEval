"""Evidence / holdout split of the golden set.

  evidence   the live judge may get the item's reviewed reference as ground truth (app/evals/evidence.py)
  holdout    the judge never gets it, so Judge Validation can test the judge on questions it has no answer key for

Each item is assigned once, when it is created (or by the backfill for older rows), and never moves. Assignment is
stratified by question type: an item goes to whichever pool keeps its qtype's holdout share closest to
HOLDOUT_SHARE, with a hash of the id breaking ties. Never re-assigning matters more than perfect balance: an item
that moved from evidence to holdout would have leaked its answer key into earlier judge verdicts.
"""
from __future__ import annotations

import hashlib
from collections import Counter

from sqlalchemy import func, select

HOLDOUT_SHARE = 0.3
POOLS = ("evidence", "holdout")
MIN_WRONG_IN_HOLDOUT = 5  # below this, holdout recall can't be estimated


def _unit(gid: str) -> float:
    """A stable number in [0, 1) for an id (sha256, not hash(): that one changes between processes)."""
    return int(hashlib.sha256(gid.encode()).hexdigest()[:8], 16) / 0x100000000


def choose(gid: str, n_holdout: int, n_total: int) -> str:
    """The pool for a new item in a stratum that already has n_total items, n_holdout of them in holdout."""
    to_holdout = abs((n_holdout + 1) / (n_total + 1) - HOLDOUT_SHARE)
    to_evidence = abs(n_holdout / (n_total + 1) - HOLDOUT_SHARE)
    if abs(to_holdout - to_evidence) < 1e-9:
        return "holdout" if _unit(gid) < HOLDOUT_SHARE else "evidence"
    return "holdout" if to_holdout < to_evidence else "evidence"


def assign(item, session) -> str:
    """Give a GoldenItem its pool if it has none yet (flushes so items added in the same session count)."""
    from app.db import GoldenItem

    if item.split:
        return item.split
    session.flush()
    counts = dict(session.execute(
        select(GoldenItem.split, func.count()).where(GoldenItem.qtype == item.qtype, GoldenItem.split.is_not(None),
                                                     GoldenItem.id != item.id)
        .group_by(GoldenItem.split)).all())
    item.split = choose(item.id, counts.get("holdout", 0), counts.get("holdout", 0) + counts.get("evidence", 0))
    return item.split


def backfill(session) -> int:
    """Assign a pool to every item that has none, in id order (deterministic). Returns how many were assigned."""
    from app.db import GoldenItem

    todo = session.execute(select(GoldenItem).where(GoldenItem.split.is_(None)).order_by(GoldenItem.id)).scalars().all()
    for g in todo:
        assign(g, session)
    if todo:
        session.commit()
    return len(todo)


def balance(items: list[dict], gold: list[dict] | None = None) -> dict:
    """How the pools compare: counts per pool by qtype, answer_type, difficulty and language (items not rejected),
    and the gold-set verdicts per pool (gold rows carry `split` and `human_wrong`). `warnings` lists what makes the
    holdout unreliable."""
    live = [i for i in items if i.get("status") != "rejected"]
    out: dict = {"items": {p: sum(i.get("split") == p for i in live) for p in POOLS}, "by": {}, "warnings": []}
    for field in ("qtype", "answer_type", "difficulty", "language"):
        table = {p: Counter(i.get(field) for i in live if i.get("split") == p) for p in POOLS}
        out["by"][field] = {v: {p: table[p][v] for p in POOLS} for v in sorted({i.get(field) for i in live})}
    for qtype, n in out["by"]["qtype"].items():
        if n["evidence"] + n["holdout"] >= 2 and not n["holdout"]:
            out["warnings"].append(f"no holdout items of type {qtype}")
    gold = gold or []
    verdicts = {p: {"wrong": 0, "correct": 0} for p in (*POOLS, "unlinked")}
    for g in gold:
        verdicts[g.get("split") or "unlinked"]["wrong" if g["human_wrong"] else "correct"] += 1
    out["gold_verdicts"] = verdicts
    if verdicts["holdout"]["wrong"] < MIN_WRONG_IN_HOLDOUT:
        out["warnings"].append(f"only {verdicts['holdout']['wrong']} wrong answers in the holdout gold set "
                               f"(need {MIN_WRONG_IN_HOLDOUT}+ to estimate recall)")
    return out
