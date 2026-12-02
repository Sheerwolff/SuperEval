"""Ingest resilience: retries, and carrying failed chains forward from the previous snapshot."""
import json
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from app.data import ingest

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


@pytest.fixture
def previous(tmp_path):
    """The committed sample as the last published snapshot: fetched 12h ago, prices published 20h ago."""
    prev = tmp_path / "previous"
    shutil.copytree(SAMPLE, prev)
    meta = json.loads((prev / "meta.json").read_text(encoding="utf-8"))
    now = datetime.now(UTC)
    meta["fetched_at"] = (now - timedelta(hours=12)).isoformat(timespec="seconds")
    for m in meta["chains"].values():  # every chain with prices fetched in that snapshot (none carried)
        m.pop("carried_from", None)
        if m.get("price_rows"):
            m.update(ok=True, published_at=(now - timedelta(hours=20)).strftime("%Y-%m-%dT%H:%M"))
    (prev / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return prev


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)


def test_with_retries_retries_then_succeeds():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("server down")
        return "ok"

    assert ingest._with_retries("x", flaky) == "ok" and len(calls) == 3


def test_with_retries_gives_up_with_the_last_error():
    calls = []

    def broken():
        calls.append(1)
        raise RuntimeError(f"attempt {len(calls)}")

    with pytest.raises(RuntimeError, match="attempt 3"):
        ingest._with_retries("x", broken)
    assert len(calls) == len(ingest.RETRY_BACKOFF_S) + 1


def _scraper_down(monkeypatch):
    def scraper_down(*a, **k):
        raise RuntimeError("no Stores file published")

    monkeypatch.setattr(ingest, "_scrape", scraper_down)
    # CI doesn't install the scraper (requirements-ingest.txt); run() only needs its file-type names
    file_types = SimpleNamespace(**{n: SimpleNamespace(name=n) for n in ("STORE_FILE", "PRICE_FULL_FILE", "PROMO_FULL_FILE")})
    monkeypatch.setitem(sys.modules, "il_supermarket_scarper", SimpleNamespace(FileTypesFilters=file_types))


def test_failed_chains_are_carried_forward(previous, tmp_path, monkeypatch):
    _scraper_down(monkeypatch)
    meta = ingest.run(tmp_path / "out", previous=previous)

    prev_meta = json.loads((previous / "meta.json").read_text(encoding="utf-8"))
    before = pd.read_parquet(previous / "prices.parquet")
    for chain, m in meta["chains"].items():
        assert m["ok"] is False and ("store list" in m["error"] or "prices" in m["error"]), chain
        if chain in set(before.chain):
            assert m["carried_from"] == prev_meta["fetched_at"] and m["price_rows"] > 0, chain
        else:  # nothing to carry (the sample has no Hazi Hinam prices): the chain stays out
            assert "carried_from" not in m and m["price_rows"] == 0, chain
    # the same prices come back out; the product filter can only drop items
    after = pd.read_parquet(tmp_path / "out" / "prices.parquet")
    assert set(after.chain) == set(before.chain)
    assert 0.9 * len(before) <= len(after) <= len(before)
    assert len(pd.read_parquet(tmp_path / "out" / "promos.parquet")) > 0
    assert pd.read_parquet(tmp_path / "out" / "products.parquet").item_name.notna().all()


def test_a_carry_is_limited_by_the_age_of_the_prices(previous):
    """Carried prices keep their original publish time, and are not carried once past MAX_AGE_HOURS."""
    meta = json.loads((previous / "meta.json").read_text(encoding="utf-8"))
    now = datetime.now(UTC)
    old_fetch = (now - timedelta(days=2)).isoformat(timespec="seconds")
    meta["chains"]["Yellow"].update(ok=False, carried_from=old_fetch,
                                    published_at=(now - timedelta(hours=46)).strftime("%Y-%m-%dT%H:%M"))
    (previous / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    prev = ingest.Previous(previous)
    assert prev.carried_from("Yellow") == old_fetch and not prev.usable("Yellow", now)
    assert 45 < prev.age_hours("Yellow", now) < 47
    assert prev.usable("Shufersal", now)
    assert not ingest.Previous(None).ok


def test_store_lists_are_reused_for_up_to_a_month(previous):
    prev = ingest.Previous(previous)
    now = datetime.now(UTC)
    assert prev.store_list_usable("Shufersal", now)
    assert not prev.store_list_usable("Shufersal", now + timedelta(days=ingest.STORE_LIST_MAX_DAYS))
    assert not prev.store_list_usable("Hazi Hinam", now)  # never had stores


def test_a_chain_past_45h_is_dropped_not_carried(previous, tmp_path, monkeypatch):
    meta = json.loads((previous / "meta.json").read_text(encoding="utf-8"))
    meta["chains"]["Yellow"]["published_at"] = (datetime.now(UTC) - timedelta(hours=50)).strftime("%Y-%m-%dT%H:%M")
    (previous / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _scraper_down(monkeypatch)
    out = ingest.run(tmp_path / "out", previous=previous)

    assert out["chains"]["Yellow"]["price_rows"] == 0 and "dropped" in out["chains"]["Yellow"]["error"]
    assert out["chains"]["Shufersal"]["price_rows"] > 0
    assert "Yellow" not in set(pd.read_parquet(tmp_path / "out" / "prices.parquet").chain)
    assert out["freshness"]["full"] is False and "Shufersal" in out["freshness"]["served"]


def test_newest_picks_by_the_time_in_the_file_name():
    files = [Path("Stores7290058140886-000-202612020300.xml"), Path("Stores7290058140886-000-202612011200.xml")]
    assert ingest.newest(files).name.endswith("202612020300.xml")


def test_store_files_are_limited_to_the_last_week():
    import re

    rx = re.compile(ingest.recent_store_files(datetime(2026, 12, 2, 23, 30, tzinfo=UTC)))  # 01:30 on Dec 3 in Israel
    assert rx.match("Stores7290058108879-000-20261203-051222.xml")
    assert rx.match("Stores7290058108879-000-20261126-040542.xml")  # 7 days back
    assert not rx.match("Stores7290058108879-000-20261125-040542.xml")
    assert not rx.match("PriceFull7290058108879-000-340-20261202-051222.xml")
