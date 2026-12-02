from datetime import UTC, datetime, timedelta

import pandas as pd

from app.monitor.rules import BudgetRule, Context, FreshnessRule, PSIDriftRule, ThresholdRule, ZScoreRule, psi, wilson

NOW = datetime(2026, 10, 25, 12)


def frames(n_traces, pass_rate, version="v1", start=timedelta(hours=2), latency=3000.0, topic="price_lookup"):
    ts = [NOW - start + timedelta(minutes=i * (start.total_seconds() / 60) / max(n_traces, 1))
          for i in range(n_traces)]
    traces = pd.DataFrame({"id": [f"t{i}" for i in range(n_traces)], "created_at": ts, "agent_version": version,
                           "latency_ms": latency, "cost_usd": 0.001, "error": None, "topic": topic, "language": "en"})
    n_pass = round(n_traces * pass_rate)
    evals = pd.DataFrame({"trace_id": traces.id, "created_at": ts, "evaluator": "grounding",
                          "score": [1.0] * n_pass + [0.0] * (n_traces - n_pass),
                          "passed": [True] * n_pass + [False] * (n_traces - n_pass),
                          "agent_version": version, "topic": topic, "language": "en"})
    return traces, evals


def ctx(traces, evals, **kw):
    base = dict(now=NOW, traces=traces, evals=evals, freshness={}, spend_today=0.0, budget=0.0,
                freshness_sla_hours=36)
    base.update(kw)
    return Context(**base)


def test_wilson_bounds():
    lo, hi = wilson(0.5, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61
    assert wilson(1.0, 10)[1] == 1.0


def test_threshold_ignores_single_miss_on_small_sample():
    tr, ev = frames(15, 14 / 15)  # 93% on n=15: below the 95% SLO, but not significantly
    assert ThresholdRule("grounding", "<", 0.95).check(ctx(tr, ev)) == []


def test_threshold_fires_on_clear_regression():
    tr, ev = frames(30, 0.3)
    fired = ThresholdRule("grounding", "<", 0.95).check(ctx(tr, ev))
    assert len(fired) == 1 and fired[0].severity == "critical"


def test_latency_threshold():
    tr, ev = frames(20, 1.0, latency=12000)
    assert ThresholdRule("latency_p95_ms", ">", 8000).check(ctx(tr, ev))


def test_zscore_needs_effect_size():
    hist_t, hist_e = frames(7 * 24 * 4, 1.0, start=timedelta(days=7), latency=5000)
    hist_t["latency_ms"] = 5000 + (hist_t.index % 7) * 50  # some natural variance
    cur_t, cur_e = frames(20, 1.0, start=timedelta(hours=2), latency=15000)
    tr = pd.concat([hist_t[hist_t.created_at < NOW - timedelta(hours=3)], cur_t])
    ev = pd.concat([hist_e[hist_e.created_at < NOW - timedelta(hours=3)], cur_e])
    assert ZScoreRule("latency_p95_ms", direction="up").check(ctx(tr, ev))
    cur_t["latency_ms"] = 5400  # statistically odd maybe, but not a 30% change
    tr = pd.concat([hist_t[hist_t.created_at < NOW - timedelta(hours=3)], cur_t])
    assert ZScoreRule("latency_p95_ms", direction="up").check(ctx(tr, ev)) == []


def test_psi():
    a = pd.Series(["x"] * 60 + ["y"] * 40)
    assert psi(a, a) < 1e-9
    assert psi(a, pd.Series(["x"] * 20 + ["y"] * 80)) > 0.2


def test_psi_rule_fires_on_mix_shift():
    base_t, base_e = frames(800, 1.0, start=timedelta(days=8), topic="price_lookup")
    cur_t, cur_e = frames(200, 1.0, start=timedelta(hours=20), topic="basket")
    tr = pd.concat([base_t[base_t.created_at < NOW - timedelta(hours=24)], cur_t])
    assert PSIDriftRule("topic").check(ctx(tr, base_e))


def test_freshness_and_budget():
    c = ctx(*frames(1, 1.0), freshness={"Victory": NOW - timedelta(hours=50), "Shufersal": NOW - timedelta(hours=3),
                                        "Yohananof": None})
    fired = {f.metric for f in FreshnessRule().check(c)}
    assert fired == {"freshness_Victory", "freshness_Yohananof"}
    assert BudgetRule().check(ctx(*frames(1, 1.0), spend_today=1.7, budget=2.0))
    assert BudgetRule().check(ctx(*frames(1, 1.0), spend_today=0.5, budget=2.0)) == []


def test_freshness_counts_carried_forward_chains():
    """A chain carried forward from an earlier snapshot (ok=False, but serving price rows) keeps its real publish
    time; a chain that failed with nothing to carry is judged by its last good run."""
    from app.db import IngestRun, SessionLocal, init_db
    from app.monitor.alerts import freshness_as_of

    init_db()
    old, carried_pub = datetime(2026, 10, 1, 3, 30), "2026-10-24T12:15"
    with SessionLocal() as s:
        s.add_all([
            IngestRun(created_at=old, chain="T-Carried", ok=True, price_rows=10, latest_price_update=old.isoformat()),
            IngestRun(created_at=NOW, chain="T-Carried", ok=False, price_rows=10, latest_price_update=carried_pub),
            IngestRun(created_at=old, chain="T-Failed", ok=True, price_rows=10, latest_price_update=old.isoformat()),
            IngestRun(created_at=NOW, chain="T-Failed", ok=False, price_rows=0, latest_price_update=None),
            IngestRun(created_at=NOW, chain="T-Never", ok=False, price_rows=0, latest_price_update=None),
        ])
        s.commit()
        f = freshness_as_of(s, NOW)
    assert f["T-Carried"] == datetime.fromisoformat(carried_pub)
    assert f["T-Failed"] == old
    assert f["T-Never"] is None


def test_live_freshness_ignores_chains_no_longer_served():
    """A chain removed from CHAINS has old ingest runs but never publishes again: the live monitor skips it."""
    from app.data.freshness import CHAINS
    from app.db import IngestRun, SessionLocal, init_db
    from app.monitor.alerts import current_freshness

    init_db()
    served = next(iter(CHAINS.values()))
    with SessionLocal() as s:
        s.add_all([
            IngestRun(created_at=NOW, chain="T-Removed", ok=True, price_rows=10, latest_price_update="2026-09-01T08:00"),
            IngestRun(created_at=NOW, chain=served, ok=True, price_rows=10, latest_price_update="2026-10-25T08:00"),
        ])
        s.commit()
        f = current_freshness(s, NOW)
    assert "T-Removed" not in f
    assert served in f
    assert set(f) <= set(CHAINS.values())


def test_completeness_flags_missing_and_dropped_chains_and_few_products():
    from app.data import freshness as fr
    from app.monitor.rules import CompletenessRule

    now = datetime.now(UTC)
    chains = {c: {"ok": True, "price_rows": 10, "published_at": (now - timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M")}
              for c in fr.CHAINS.values()}
    chains["Super Yuda"] = {"ok": False, "price_rows": 0, "error": "store list: no Stores file published"}
    chains["Yellow"]["published_at"] = (now - timedelta(hours=50)).strftime("%Y-%m-%dT%H:%M")
    data = fr.assess({"fetched_at": now.isoformat(), "chains": chains, "n_products": 5900}, now).as_dict()
    fired = {f.metric for f in CompletenessRule().check(ctx(*frames(1, 1.0), data=data))}
    assert fired == {"served_Super Yuda", "served_Yellow", "products"}
    assert CompletenessRule().check(ctx(*frames(1, 1.0), data={**data, "sample": True})) == []
    assert CompletenessRule().check(ctx(*frames(1, 1.0))) == []
