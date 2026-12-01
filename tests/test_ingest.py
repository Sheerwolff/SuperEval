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
    """The committed sample as yesterday's published snapshot."""
    prev = tmp_path / "previous"
    shutil.copytree(SAMPLE, prev)
    meta = json.loads((prev / "meta.json").read_text(encoding="utf-8"))
    meta["fetched_at"] = (datetime.now(UTC) - timedelta(days=1)).isoformat(timespec="seconds")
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


def test_failed_chains_are_carried_forward(previous, tmp_path, monkeypatch):
    def scraper_down(*a, **k):
        raise RuntimeError("no Stores file published")

    monkeypatch.setattr(ingest, "_scrape", scraper_down)
    # CI doesn't install the scraper (requirements-ingest.txt); run() only needs its file-type names
    file_types = SimpleNamespace(**{n: SimpleNamespace(name=n) for n in ("STORE_FILE", "PRICE_FULL_FILE", "PROMO_FULL_FILE")})
    monkeypatch.setitem(sys.modules, "il_supermarket_scarper", SimpleNamespace(FileTypesFilters=file_types))
    meta = ingest.run(tmp_path / "out", previous=previous)

    prev_meta = json.loads((previous / "meta.json").read_text(encoding="utf-8"))
    before = pd.read_parquet(previous / "prices.parquet")
    for chain, m in meta["chains"].items():
        assert m["ok"] is False and "store list" in m["error"], chain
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


def test_a_carry_keeps_the_original_date_and_expires(previous):
    meta = json.loads((previous / "meta.json").read_text(encoding="utf-8"))
    old = (datetime.now(UTC) - timedelta(days=ingest.MAX_CARRY_DAYS + 1)).isoformat(timespec="seconds")
    meta["chains"]["Victory"] = {"ok": False, "carried_from": old}
    (previous / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    prev = ingest.Previous(previous)
    now = datetime.now(UTC)
    assert prev.carried_from("Victory") == old and not prev.usable("Victory", now)
    assert prev.usable("Shufersal", now)
    assert not ingest.Previous(None).ok
