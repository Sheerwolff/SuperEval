"""What keeping the holdout split from the live judge would cost, before switching JUDGE_EVIDENCE_POOL to "evidence".
Read-only, no LLM calls.

    python -m app.evals.split_impact [--days 30]

Prints: approved golden questions per pool; the share of recent live questions (everything but golden-set test runs)
that get a golden reference as evidence under "all" vs "evidence" (coverage the live judge would lose), per topic;
and how the holdout's topic mix compares with live traffic (is holdout recall representative?).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import timedelta

from sqlalchemy import select


def recent_questions(days: int = 30) -> list[tuple[str, str]]:
    """(question, topic) of live traffic in the last `days` days, golden-set test runs excluded."""
    from app.db import SessionLocal, Trace, utcnow

    with SessionLocal() as s:
        return [(q, t or "unknown") for q, t in s.execute(
            select(Trace.question, Trace.topic).where(Trace.source != "golden",
                                                      Trace.created_at >= utcnow() - timedelta(days=days))).all()]


def topic_gap(holdout_questions: list[str], traffic_topics: list[str], cities: list[str]) -> dict:
    """Share of each topic in the holdout vs in live traffic, both classified by the same classifier."""
    from app.analyst.topics import classify

    hold = Counter(classify(q, cities) for q in holdout_questions)
    live = Counter(traffic_topics)
    nh, nl = sum(hold.values()) or 1, sum(live.values()) or 1
    return {t: {"holdout": round(hold[t] / nh, 3), "traffic": round(live[t] / nl, 3),
                "gap": round(hold[t] / nh - live[t] / nl, 3)}
            for t in sorted(set(hold) | set(live), key=lambda t: -live[t])}


def impact(days: int = 30) -> dict:
    from app.analyst.semantic import get_semantic
    from app.config import settings
    from app.db import init_db
    from app.evals.evidence import approved_golden, has_answer_key

    init_db()
    cities = list(get_semantic().cities)
    pools = {"all": approved_golden("all"), "evidence": approved_golden("evidence")}
    holdout = [g for g in pools["all"] if g["split"] == "holdout"]
    traffic = recent_questions(days)
    distinct = {}
    for q, t in traffic:
        distinct.setdefault(q, t)
    keyed = {p: {q for q in distinct if has_answer_key(q, items, cities)} for p, items in pools.items()}
    n = len(traffic) or 1
    covered = {p: sum(q in keyed[p] for q, _ in traffic) for p in pools}
    by_topic = {}
    for t in sorted({t for _, t in traffic}):
        qs = [q for q, tt in traffic if tt == t]
        by_topic[t] = {"questions": len(qs), "all": sum(q in keyed["all"] for q in qs),
                       "evidence": sum(q in keyed["evidence"] for q in qs)}
    return {
        "live_pool": settings.judge_evidence_pool,
        "approved": {"all": len(pools["all"]), "evidence": len(pools["evidence"]), "holdout": len(holdout)},
        "traffic": {"days": days, "questions": len(traffic), "distinct": len(distinct)},
        "golden_evidence_share": {p: round(covered[p] / n, 4) for p in pools},
        "questions_losing_golden_evidence": covered["all"] - covered["evidence"],
        "by_topic": {t: v for t, v in by_topic.items() if v["all"] != v["evidence"] or v["all"]},
        "holdout_vs_traffic_topics": topic_gap([g["question"] for g in holdout], [t for _, t in traffic], cities),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    print(json.dumps(impact(ap.parse_args().days), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
