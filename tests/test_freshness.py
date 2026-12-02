"""The data policy: every chain, 6,000 products, nothing older than 45h; when to ingest and when to publish."""
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.data import freshness as f

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


def meta(ages: dict, products: int = f.MAX_PRODUCTS, fetched_hours_ago: float = 1.0, **extra) -> dict:
    """ages: chain -> hours since its prices were published (None: no prices)."""
    chains = {}
    for chain in f.CHAINS.values():
        age = ages.get(chain, 5.0)
        chains[chain] = ({"ok": False, "price_rows": 0} if age is None else
                         {"ok": True, "price_rows": 100,
                          "published_at": (NOW - timedelta(hours=age)).strftime("%Y-%m-%dT%H:%M")})
    return {"fetched_at": (NOW - timedelta(hours=fetched_hours_ago)).isoformat(), "chains": chains,
            "n_products": products, **extra}


def test_a_fresh_complete_snapshot_is_full():
    r = f.assess(meta({}), NOW)
    assert r.full and r.problems == [] and len(r.served) == len(f.CHAINS) and r.expired == []


def test_statuses_by_age():
    r = f.assess(meta({"Shufersal": 10, "Yellow": 30, "Super Yuda": 46, "King Store": None}), NOW)
    status = {c: s.status for c, s in r.chains.items()}
    assert status["Shufersal"] == "fresh" and status["Yellow"] == "aging"
    assert status["Super Yuda"] == "expired" and status["King Store"] == "missing"
    assert r.expired == ["Super Yuda"] and "Yellow" in r.served and "Super Yuda" not in r.served
    assert not r.full and any("King Store: missing" in p for p in r.problems)


def test_too_few_products_is_not_full():
    r = f.assess(meta({}, products=5000), NOW)
    assert not r.full and r.problems == [f"5000 products (target {f.MAX_PRODUCTS})"]


def test_the_sample_is_never_expired():
    old = meta({"Shufersal": 100})
    assert f.expired_chains(old, NOW) == ("Shufersal",)
    assert f.expired_chains({**old, "sample": True}, NOW) == ()
    committed = json.loads((SAMPLE / "meta.json").read_text(encoding="utf-8"))
    assert f.expired_chains(committed, NOW + timedelta(days=365)) == ()


def test_needs_ingest():
    assert f.needs_ingest(None, NOW)[0]
    assert not f.needs_ingest(meta({}), NOW)[0]  # all fresh, fetched an hour ago
    assert f.needs_ingest(meta({}, fetched_hours_ago=13), NOW)[0]  # refetch at least twice a day
    assert f.needs_ingest(meta({"Yellow": 21}, fetched_hours_ago=4), NOW)[0]  # a chain is aging
    assert not f.needs_ingest(meta({"Yellow": 21}, fetched_hours_ago=1), NOW)[0]  # but not more than every 3h
    assert f.needs_ingest(meta({"Super Yuda": None}, fetched_hours_ago=3.5), NOW)[0]


def test_publish_only_when_at_least_as_good():
    good, worse = meta({}), meta({"Super Yuda": None})
    assert f.should_publish(good, None, NOW)[0]
    assert f.should_publish(good, worse, NOW)[0]
    assert f.should_publish(good, good, NOW)[0]  # same quality, newer
    assert not f.should_publish(worse, good, NOW)[0]
    assert not f.should_publish(meta({}, products=4000), good, NOW)[0]
    # the current one has a chain past 45h: it no longer counts, so an otherwise equal snapshot wins
    assert f.should_publish(worse, meta({"Super Yuda": 50}), NOW)[0]


def test_cli_check_writes_the_github_output(tmp_path, monkeypatch, capsys):
    (tmp_path / "meta.json").write_text(json.dumps(meta({}, fetched_hours_ago=30)), encoding="utf-8")
    out = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert f.main(["check", str(tmp_path)]) == 0
    assert "needs_ingest=true" in out.read_text()
