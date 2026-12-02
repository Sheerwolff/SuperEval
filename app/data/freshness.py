"""What a good snapshot is, in one place: every chain in CHAINS, MAX_PRODUCTS products, no chain older than 45h.

    python -m app.data.freshness check data/snapshot/meta.json    # report; needs_ingest=... to $GITHUB_OUTPUT
    python -m app.data.freshness check release:OWNER/REPO         # same, for the published snapshot
    python -m app.data.freshness compare data/snapshot data/previous   # publish=... (is the new one at least as good?)

A chain's age is the age of its newest price file (`published_at`, UTC from the file name), not when we fetched it:
a chain carried forward from an earlier snapshot keeps its old publish time. The rules:
- older than MAX_AGE_HOURS (45): not served (the catalog drops it) and not carried forward by the ingest
- older than REFRESH_AFTER_HOURS (20): the hourly ingest check starts fetching again
The committed sample (`meta["sample"]`) is test data and is never dropped.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

# scraper enum name -> display name used everywhere in the app. Victory (VICTORY_NEW_SOURCE) and Hazi Hinam
# (HAZI_HINAM) were replaced on 2026-12-02: neither ever returned a file to the ingest, also on scraper 1.1.3
# (probe run 46857093270). Super Yuda and King Store passed the same probe with stores in our cities.
CHAINS = {
    "SHUFERSAL": "Shufersal",
    "RAMI_LEVY": "Rami Levy",
    "SUPER_YUDA": "Super Yuda",
    "YOHANANOF": "Yohananof",
    "OSHER_AD": "Osher Ad",
    "TIV_TAAM": "Tiv Taam",
    "YELLOW": "Yellow",
    "KING_STORE": "King Store",
}
MAX_PRODUCTS = 6000
MAX_AGE_HOURS = float(os.getenv("DATA_MAX_AGE_HOURS", "45"))
REFRESH_AFTER_HOURS = float(os.getenv("DATA_REFRESH_AFTER_HOURS", "20"))
REFETCH_EVERY_HOURS = 12  # fetch at least this often, even when every chain looks fresh
RETRY_EVERY_HOURS = 3  # while a chain is missing or aging, retry at most this often


def parse_time(value: str | None) -> datetime | None:
    """ISO time as aware UTC; naive values (published_at) are already UTC."""
    if not value:
        return None
    try:
        t = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


def _hours(now: datetime, then: datetime | None) -> float | None:
    return None if then is None else (now - then).total_seconds() / 3600


@dataclass
class ChainStatus:
    chain: str
    status: str  # fresh | aging | expired | missing
    age_hours: float | None
    published_at: str | None
    price_rows: int
    carried_from: str | None = None
    error: str | None = None


@dataclass
class Report:
    fetched_at: str | None
    fetched_hours_ago: float | None
    n_products: int
    sample: bool
    chains: dict[str, ChainStatus] = field(default_factory=dict)

    @property
    def expired(self) -> list[str]:
        return sorted(c for c, s in self.chains.items() if s.status == "expired")

    @property
    def served(self) -> list[str]:
        """Chains with prices that may be served (fresh or aging)."""
        return sorted(c for c, s in self.chains.items() if s.status in ("fresh", "aging"))

    @property
    def problems(self) -> list[str]:
        out = [f"{c}: {s.status}" + (f" ({s.age_hours:.0f}h)" if s.age_hours is not None else "")
               for c, s in self.chains.items() if s.status in ("expired", "missing")]
        if self.n_products < MAX_PRODUCTS:
            out.append(f"{self.n_products} products (target {MAX_PRODUCTS})")
        return out

    @property
    def full(self) -> bool:
        return not self.problems

    def score(self) -> tuple[int, int]:
        """For comparing snapshots: chains that can be served, then products."""
        return len(self.served), self.n_products

    def as_dict(self) -> dict:
        return {"fetched_at": self.fetched_at, "fetched_hours_ago": _round(self.fetched_hours_ago),
                "n_products": self.n_products, "target_products": MAX_PRODUCTS, "sample": self.sample,
                "max_age_hours": MAX_AGE_HOURS, "full": self.full, "served": self.served, "expired": self.expired,
                "problems": self.problems,
                "chains": {c: {**asdict(s), "age_hours": _round(s.age_hours)} for c, s in self.chains.items()}}


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 1)


def chain_published(m: dict) -> datetime | None:
    return parse_time(m.get("published_at"))


def assess(meta: dict, now: datetime | None = None) -> Report:
    now = now or datetime.now(UTC)
    chains_meta = meta.get("chains", {})
    report = Report(fetched_at=meta.get("fetched_at"), fetched_hours_ago=_hours(now, parse_time(meta.get("fetched_at"))),
                    n_products=int(meta.get("n_products") or 0), sample=bool(meta.get("sample")))
    for chain in sorted(set(CHAINS.values()) | set(chains_meta)):
        m = chains_meta.get(chain, {})
        rows = int(m.get("price_rows") or 0)
        age = _hours(now, chain_published(m))
        if rows == 0:
            status = "missing"
        elif age is None or age > MAX_AGE_HOURS:
            status = "expired"
        elif age > REFRESH_AFTER_HOURS:
            status = "aging"
        else:
            status = "fresh"
        report.chains[chain] = ChainStatus(chain, status, age, m.get("published_at"), rows,
                                           m.get("carried_from"), m.get("error"))
    return report


def expired_chains(meta: dict, now: datetime | None = None) -> tuple[str, ...]:
    """Chains not to serve right now. Never any for the committed sample (test data)."""
    if meta.get("sample"):
        return ()
    return tuple(assess(meta, now).expired)


def needs_ingest(meta: dict | None, now: datetime | None = None) -> tuple[bool, str]:
    if not meta:
        return True, "no published snapshot"
    r = assess(meta, now)
    since = r.fetched_hours_ago
    if since is None or since >= REFETCH_EVERY_HOURS:
        return True, f"last fetch {since if since is None else round(since)}h ago"
    behind = [c for c, s in r.chains.items() if s.status != "fresh"] + (
        [f"{r.n_products} products"] if r.n_products < MAX_PRODUCTS else [])
    if not behind:
        return False, "every chain fresh"
    if since < RETRY_EVERY_HOURS:
        return False, f"behind ({', '.join(behind)}) but last fetch only {since:.1f}h ago"
    return True, f"behind: {', '.join(behind)}"


def should_publish(new: dict, old: dict | None, now: datetime | None = None) -> tuple[bool, str]:
    """Publish the new snapshot unless the current one would serve more chains or products right now."""
    if not old:
        return True, "nothing published yet"
    n, o = assess(new, now).score(), assess(old, now).score()
    if n >= o:
        return True, f"new {n} >= current {o} (chains served, products)"
    return False, f"new {n} < current {o} (chains served, products): keeping the current snapshot"


# ---- CLI (used by the ingest workflow) -----------------------------------
def _load(source: str) -> dict | None:
    if source.startswith("release:"):
        from app.data.fetch_snapshot import _get, _url

        try:
            return json.loads(_get(_url(source.split(":", 1)[1], "meta.json")))
        except Exception as exc:  # noqa: BLE001 - nothing published (or unreachable): treat as missing
            print(f"could not read published meta.json: {exc}", file=sys.stderr)
            return None
    p = Path(source)
    p = p / "meta.json" if p.is_dir() else p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _output(**kw) -> None:
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            for k, v in kw.items():
                fh.write(f"{k}={str(v).lower() if isinstance(v, bool) else v}\n")


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "check":
        meta = _load(argv[1])
        if meta:
            print(json.dumps(assess(meta).as_dict(), ensure_ascii=False, indent=2))
        needed, why = needs_ingest(meta)
        print(f"needs_ingest={needed}: {why}")
        _output(needs_ingest=needed)
        return 0
    if len(argv) >= 3 and argv[0] == "compare":
        new, old = _load(argv[1]), _load(argv[2])
        if not new:
            print("no new snapshot", file=sys.stderr)
            _output(publish=False)
            return 0
        ok, why = should_publish(new, old)
        print(f"publish={ok}: {why}")
        print(json.dumps(assess(new).as_dict(), ensure_ascii=False, indent=2))
        _output(publish=ok)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
