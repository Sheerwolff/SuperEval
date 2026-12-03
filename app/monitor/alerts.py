"""Evaluate rules and keep the alerts table in sync (open new, resolve cleared)."""
from __future__ import annotations

import json
import logging
import urllib.request
from datetime import datetime, timedelta

from sqlalchemy import func, or_, select

from app.config import settings
from app.db import Alert, IngestRun, SessionLocal, Trace, utcnow
from app.evals.calibration import agreement
from app.evals.judge_monitor import load_canaries, load_judge_frame
from app.monitor.aggregates import load_evals, load_traces
from app.monitor.rules import DEFAULT_RULES, Context, Firing

log = logging.getLogger("monitor")


def freshness_as_of(session, now: datetime) -> dict:
    """chain -> publish time of the prices being served. A chain carried forward from an earlier snapshot is recorded
    with ok=False but still serves price rows, so it counts with its original (older) publish time."""
    rows = session.execute(
        select(IngestRun.chain, func.max(IngestRun.latest_price_update))
        .where(or_(IngestRun.ok.is_(True), IngestRun.price_rows > 0), IngestRun.created_at <= now)
        .group_by(IngestRun.chain)
    ).all()
    chains = {c for (c,) in session.execute(select(IngestRun.chain).distinct()).all()}
    out = {c: None for c in chains}
    for chain, published in rows:
        out[chain] = datetime.fromisoformat(published[:16]) if published else None
    return out


def current_freshness(session, now: datetime) -> dict:
    """freshness_as_of, limited to the chains served today (app.data.freshness.CHAINS). A chain that was dropped
    from the list never publishes again, so it would otherwise stay stale forever. The replay in
    app.traffic.backfill uses freshness_as_of directly, since its seeded month has its own chains."""
    from app.data.freshness import CHAINS

    current = set(CHAINS.values())
    return {c: p for c, p in freshness_as_of(session, now).items() if c in current}


def spend_since(session, since: datetime, until: datetime | None = None) -> float:
    q = select(func.coalesce(func.sum(Trace.cost_usd), 0.0)).where(Trace.created_at >= since, Trace.model != "sim")
    if until is not None:
        q = q.where(Trace.created_at < until)
    return float(session.execute(q).scalar_one())


def build_context(session, now: datetime) -> Context:
    since = now - timedelta(days=8)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return Context(
        now=now,
        traces=load_traces(since, now, session=session),
        evals=load_evals(since, now, session=session),
        freshness=current_freshness(session, now),
        spend_today=spend_since(session, day_start, now),
        budget=settings.daily_budget_usd,
        freshness_sla_hours=settings.freshness_sla_hours,
        judge=load_judge_frame(now - timedelta(days=8), now, session=session),
        canaries=load_canaries(now - timedelta(days=2), now, session=session),
        kappa=agreement(),
        data=served_data(),
    )


def served_data() -> dict | None:
    """Freshness and completeness of the snapshot this process serves (None if it can't be loaded)."""
    try:
        from app.data.catalog import get_catalog
        from app.data.freshness import assess

        return assess(get_catalog().meta).as_dict()
    except Exception:  # noqa: BLE001 - a missing snapshot is reported by the other rules
        log.exception("could not assess the served snapshot")
        return None


def run_monitors(now: datetime | None = None, notify: bool = True, ctx: Context | None = None) -> dict:
    """`ctx` lets the backfill pass pre-sliced in-memory frames instead of re-querying."""
    now = now or utcnow()
    with SessionLocal() as s:
        ctx = ctx or build_context(s, now)
        firing: dict[tuple, Firing] = {}
        for rule in DEFAULT_RULES:
            try:
                for f in rule.check(ctx):
                    firing[f.key] = f
            except Exception:
                log.exception("rule %s failed", getattr(rule, "name", rule))
        open_alerts = s.execute(select(Alert).where(Alert.status == "open")).scalars().all()
        open_by_key = {(a.rule, a.metric, a.agent_version): a for a in open_alerts}
        opened, resolved = [], []
        for key, f in firing.items():
            if key in open_by_key:
                a = open_by_key[key]
                a.value, a.message = f.value, f.message
                continue
            a = Alert(created_at=now, rule=f.rule, severity=f.severity, metric=f.metric, layer=f.layer,
                      agent_version=f.agent_version, value=f.value, threshold=f.threshold, message=f.message)
            s.add(a)
            opened.append(a)
        for key, a in open_by_key.items():
            if key not in firing:
                a.status, a.resolved_at = "resolved", now
                resolved.append(a)
        s.commit()
    if notify and settings.alert_webhook_url:
        for a in opened:
            _notify(a)
    return {"opened": len(opened), "resolved": len(resolved), "firing": len(firing)}


def _notify(alert: Alert) -> None:
    """Slack- and Discord-compatible payload."""
    text = f"[{alert.severity.upper()}] {alert.message}"
    body = json.dumps({"text": text, "content": text}).encode()
    req = urllib.request.Request(settings.alert_webhook_url, data=body, headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5)
    except Exception:
        log.warning("alert webhook failed", exc_info=True)
