"""Snapshot refresh while running: Live reloads on a new snapshot, and fetch swaps folders safely."""
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest

from app.data import fetch_snapshot, live

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


def _set_fetched_at(snap: Path, value: str) -> None:
    meta = json.loads((snap / "meta.json").read_text(encoding="utf-8"))
    meta["fetched_at"] = value
    (snap / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.fixture
def snap(tmp_path, monkeypatch):
    d = tmp_path / "snapshot"
    shutil.copytree(SAMPLE, d)
    _set_fetched_at(d, "2026-12-01T05:00:00+00:00")
    monkeypatch.setenv("SNAPSHOT_DIR", str(d))
    return d


def test_live_reloads_only_when_the_snapshot_changes(snap):
    builds = []
    value = live.Live(lambda d: builds.append(json.loads((d / "meta.json").read_text())["fetched_at"]) or len(builds),
                      "test")
    assert value.get() == 1
    value.recheck()
    assert value.get() == 1 and len(builds) == 1  # same snapshot: no rebuild

    _set_fetched_at(snap, "2026-12-01T13:00:00+00:00")
    assert value.get() == 1  # within CHECK_EVERY_S: still the loaded data
    live.recheck_all()
    assert value.get() == 2 and builds[-1] == "2026-12-01T13:00:00+00:00"


def test_a_failed_reload_keeps_the_current_data(snap):
    calls = []

    def build(d):
        calls.append(d)
        if len(calls) > 1:
            raise ValueError("half-written parquet")
        return "v1"

    value = live.Live(build, "test")
    assert value.get() == "v1"
    _set_fetched_at(snap, "2026-12-01T13:00:00+00:00")
    value.recheck()
    assert value.get() == "v1" and len(calls) == 2


def _tarball(src: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in src.iterdir():
            tar.add(f, arcname=f.name)
    return buf.getvalue()


def test_fetch_swaps_in_a_newer_snapshot(tmp_path, monkeypatch):
    target = tmp_path / "data" / "snapshot"
    shutil.copytree(SAMPLE, target)
    _set_fetched_at(target, "2026-11-30T05:00:00+00:00")
    newer = tmp_path / "newer"
    shutil.copytree(SAMPLE, newer)
    _set_fetched_at(newer, "2026-12-01T05:00:00+00:00")
    remote = {"meta.json": (newer / "meta.json").read_bytes(), "snapshot.tar.gz": _tarball(newer)}
    monkeypatch.setattr(fetch_snapshot, "_get", lambda url, timeout=60: remote[url.rsplit("/", 1)[1]])

    assert fetch_snapshot.fetch("owner/repo", target).startswith("downloaded")
    assert json.loads((target / "meta.json").read_text())["fetched_at"] == "2026-12-01T05:00:00+00:00"
    assert sorted(p.name for p in target.parent.iterdir()) == ["snapshot"]  # no temp or old folders left
    assert fetch_snapshot.fetch("owner/repo", target).startswith("up to date")


def test_refresh_loop_reloads_after_a_download(monkeypatch):
    sleeps, new = [], []

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) > 2:
            raise SystemExit  # end the endless loop

    monkeypatch.setattr(live.time, "sleep", sleep)
    results = iter(["up to date (x)", "downloaded snapshot y"])
    with pytest.raises(SystemExit):
        live.refresh_loop(60, lambda: next(results), lambda: new.append(1))
    assert sleeps[0] == 3600 and new == [1]


def test_a_chain_past_45h_stops_being_served(snap):
    """A downloaded snapshot (not the sample) whose chain passes the age limit: the stamp changes and the
    catalog and semantic layer drop that chain."""
    from datetime import UTC, datetime, timedelta

    from app.analyst.semantic import Semantic
    from app.data.catalog import Catalog

    meta = json.loads((snap / "meta.json").read_text(encoding="utf-8"))
    meta.pop("sample")
    now = datetime.now(UTC)
    for m in meta["chains"].values():
        if m.get("price_rows"):
            m["published_at"] = (now - timedelta(hours=10)).strftime("%Y-%m-%dT%H:%M")
    (snap / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    before = live.snapshot_stamp()
    assert before[2] == () and "Shufersal" in Catalog(snap).chains

    meta["chains"]["Shufersal"]["published_at"] = (now - timedelta(hours=46)).strftime("%Y-%m-%dT%H:%M")
    (snap / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    after = live.snapshot_stamp()
    assert after[:2] == before[:2] and after[2] == ("Shufersal",)
    cat = Catalog(snap)
    assert "Shufersal" not in cat.chains and "Rami Levy" in cat.chains
    assert cat.expired == ("Shufersal",) and "Shufersal" not in set(cat.stores.chain)
    sem = Semantic(snap)
    assert sem.con.execute("SELECT count(*) FROM prices WHERE chain = 'Shufersal'").fetchone()[0] == 0
    assert sem.con.execute("SELECT count(*) FROM promos WHERE chain = 'Shufersal'").fetchone()[0] == 0


def test_refresh_loop_checks_right_away_when_asked(monkeypatch):
    calls = []

    def sleep(s):
        raise SystemExit

    monkeypatch.setattr(live.time, "sleep", sleep)
    with pytest.raises(SystemExit):
        live.refresh_loop(30, lambda: calls.append(1) or "downloaded snapshot z", lambda: calls.append(2), first=True)
    assert calls == [1, 2]
