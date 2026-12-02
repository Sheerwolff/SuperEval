"""Keep the in-memory price data in step with the snapshot on disk.

The API downloads newer snapshots while the app runs (app.data.fetch_snapshot, at startup and every
SNAPSHOT_REFRESH_MINUTES). Each process holds its loaded data in a `Live` value that notices the
new snapshot (by its meta.json `fetched_at`, checked at most once a minute) and rebuilds. It also rebuilds
when a chain's prices pass the 45h limit (app.data.freshness), so the expired chain stops being served. Callers
keep being served the old data until the new one has loaded, and a failed rebuild keeps the old.
Rebuilds take a lock shared by the processes in the container, so only one copy is being built at
a time (each build briefly needs a second copy of the data in memory).
"""
from __future__ import annotations

import contextlib
import json
import logging
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from app.config import current_snapshot_dir
from app.data.freshness import expired_chains

log = logging.getLogger(__name__)

CHECK_EVERY_S = 60.0
_LOCK_FILE = Path(tempfile.gettempdir()) / "pricewatch-snapshot-build.lock"
_registry: list[Live] = []


def snapshot_stamp() -> tuple[str, str, tuple[str, ...]]:
    """(snapshot dir, its fetched_at, chains past the age limit): changes when a new snapshot is in place
    or when another chain expires."""
    d = current_snapshot_dir()
    try:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    return str(d), meta.get("fetched_at", ""), expired_chains(meta)


@contextlib.contextmanager
def _build_lock():
    """One build at a time across the container's processes (no-op where flock doesn't exist)."""
    try:
        import fcntl
    except ImportError:  # Windows: local development only
        yield
        return
    with open(_LOCK_FILE, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


class Live[T]:
    def __init__(self, build: Callable[[Path], T], name: str):
        self._build, self.name = build, name
        self._value: T | None = None
        self._stamp: tuple[str, str] | None = None
        self._checked = float("-inf")
        self._lock = threading.Lock()
        _registry.append(self)

    def get(self) -> T:
        if self._value is not None and time.monotonic() - self._checked < CHECK_EVERY_S:
            return self._value
        # the first load waits; a refresh in progress elsewhere keeps serving the current data
        if not self._lock.acquire(blocking=self._value is None):
            return self._value
        try:
            if self._value is not None and time.monotonic() - self._checked < CHECK_EVERY_S:
                return self._value
            stamp = snapshot_stamp()
            self._checked = time.monotonic()
            if self._value is not None and stamp == self._stamp:
                return self._value
            try:
                with _build_lock():
                    value = self._build(Path(stamp[0]))
            except Exception:
                if self._value is None:
                    raise
                log.exception("%s: could not load snapshot %s; keeping %s", self.name, stamp, self._stamp)
                return self._value
            if self._value is not None:
                log.info("%s: now serving snapshot %s, expired %s (was %s, expired %s)",
                         self.name, stamp[1], stamp[2] or "none", self._stamp[1], self._stamp[2] or "none")
            self._value, self._stamp = value, stamp
            return value
        finally:
            self._lock.release()

    def recheck(self) -> None:
        """Look at the disk on the next get(), without waiting out CHECK_EVERY_S."""
        self._checked = float("-inf")

    def reset(self) -> None:
        self._value, self._stamp = None, None
        self.recheck()


def recheck_all() -> None:
    for live in _registry:
        live.recheck()


def refresh_once(fetch: Callable[[], str], on_new: Callable[[], None]) -> str:
    """Download a newer snapshot when there is one, then reload; a failure keeps the current data."""
    try:
        result = fetch()
        log.info("snapshot refresh: %s", result)
        recheck_all()  # also picks up chains that crossed the age limit since the last load
        if result.startswith("downloaded"):
            on_new()
        return result
    except Exception as exc:  # noqa: BLE001 - a failed refresh keeps the current data; try again next time
        log.exception("snapshot refresh failed")
        return f"failed: {exc}"


def refresh_loop(minutes: float, fetch: Callable[[], str], on_new: Callable[[], None], first: bool = False) -> None:
    """Run forever (in a daemon thread): refresh now if `first`, then every `minutes`."""
    if first:
        refresh_once(fetch, on_new)
    while True:
        time.sleep(minutes * 60)
        refresh_once(fetch, on_new)
