"""Operational store: traces, eval results, alerts, ingest runs.

SQLite locally, Postgres (Neon) in production; same SQLAlchemy models for both.
Price data itself lives in parquet + DuckDB (see app/data/catalog.py).
"""
from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from app.config import settings


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Trace(Base):
    __tablename__ = "traces"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    session_id: Mapped[str | None] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(16), default="user")  # user | synthetic | backfill | offline
    agent_version: Mapped[str] = mapped_column(String(32), index=True)
    model: Mapped[str] = mapped_column(String(64))
    prompt_hash: Mapped[str] = mapped_column(String(16))
    snapshot_date: Mapped[str | None] = mapped_column(String(32))
    question: Mapped[str] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String(4))
    topic: Mapped[str | None] = mapped_column(String(32))
    answer: Mapped[str] = mapped_column(Text)
    tool_calls: Mapped[list] = mapped_column(JSON, default=list)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str | None] = mapped_column(Text)
    analysis: Mapped[dict | None] = mapped_column(JSON)  # analyst's structured answer (app/analyst/answer.py)
    steps: Mapped[int] = mapped_column(Integer, default=0)
    canary: Mapped[bool] = mapped_column(Boolean, default=False)  # served by a canary deployment

    evals: Mapped[list[EvalResult]] = relationship(back_populates="trace", cascade="all, delete-orphan")


class EvalResult(Base):
    __tablename__ = "eval_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(ForeignKey("traces.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    evaluator: Mapped[str] = mapped_column(String(48), index=True)
    kind: Mapped[str] = mapped_column(String(16))  # deterministic | judge
    score: Mapped[float | None] = mapped_column(Float)  # 0..1, None = not applicable
    passed: Mapped[bool | None] = mapped_column(Boolean)
    details: Mapped[dict] = mapped_column(JSON, default=dict)

    trace: Mapped[Trace] = relationship(back_populates="evals")


class HumanLabel(Base):
    """Labels you add on the Calibrate page; used to measure judge-human agreement."""

    __tablename__ = "human_labels"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    trace_id: Mapped[str] = mapped_column(ForeignKey("traces.id", ondelete="CASCADE"), index=True)
    labeler: Mapped[str] = mapped_column(String(64), default="owner")
    helpful: Mapped[bool] = mapped_column(Boolean)
    grounded: Mapped[bool] = mapped_column(Boolean)
    note: Mapped[str | None] = mapped_column(Text)


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    rule: Mapped[str] = mapped_column(String(64), index=True)
    severity: Mapped[str] = mapped_column(String(8))  # info | warn | critical
    metric: Mapped[str] = mapped_column(String(48))
    agent_version: Mapped[str | None] = mapped_column(String(32))
    value: Mapped[float | None] = mapped_column(Float)
    threshold: Mapped[float | None] = mapped_column(Float)
    message: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(12), default="open")  # open | resolved
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime)
    layer: Mapped[str] = mapped_column(String(8), default="agent")  # agent (layer 1) | judge (layer 2)


class HumanJudgment(Base):
    """A person's verdict on a trace (Golden set page). Visitors and the owner are kept apart:
    owner judgments are the gold set the judge is validated against and can be promoted into the golden set."""

    __tablename__ = "human_judgments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    trace_id: Mapped[str] = mapped_column(ForeignKey("traces.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(8))  # visitor | owner
    reviewer: Mapped[str | None] = mapped_column(String(64))  # session id, for de-duplication
    correct: Mapped[str] = mapped_column(String(8))  # yes | no | unsure
    method_ok: Mapped[bool | None] = mapped_column(Boolean)
    tags: Mapped[list] = mapped_column(JSON, default=list)  # failure taxonomy
    corrected_answer: Mapped[str | None] = mapped_column(Text)
    corrected_sql: Mapped[str | None] = mapped_column(Text)
    note: Mapped[str | None] = mapped_column(Text)
    promoted_to: Mapped[str | None] = mapped_column(String(16))  # golden item id


class JudgeFeedback(Base):
    """A chat user agreeing or disagreeing with the eval verdicts shown on an answer (Chat page).
    Unlike HumanJudgment, this rates the evaluators, not the answer."""

    __tablename__ = "judge_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    trace_id: Mapped[str] = mapped_column(ForeignKey("traces.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(8))  # visitor | owner
    reviewer: Mapped[str | None] = mapped_column(String(64))  # session id, for de-duplication
    agree: Mapped[bool] = mapped_column(Boolean)
    disputed: Mapped[list] = mapped_column(JSON, default=list)  # evaluator names the user disagrees with
    note: Mapped[str | None] = mapped_column(Text)


class EvidenceAblation(Base):
    """One evidence ablation run on the Judge Validation page: the owner-annotated gold set re-judged without and with
    ground-truth evidence, and the approved golden questions the evidence came from. A measurement only.
    (The table keeps its old name from when this step was called 'Calibrate'.)"""

    __tablename__ = "judge_calibrations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    judge_model: Mapped[str] = mapped_column(String(64))
    evidence: Mapped[list] = mapped_column(JSON, default=list)  # [{id, question, reference_sql, answer_type}]
    summary: Mapped[dict] = mapped_column(JSON, default=dict)  # {"without", "with", "evidence_only": {...}}: metrics
    rows: Mapped[list] = mapped_column(JSON, default=list)  # per gold item: human label + both verdicts
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)


class UserSpend(Base):
    """Live LLM spend per user per day (chat + golden-set runs), for the $1/user/day cap."""

    __tablename__ = "user_spend"

    user_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    day: Mapped[str] = mapped_column(String(10), primary_key=True)  # UTC date, YYYY-MM-DD
    usd: Mapped[float] = mapped_column(Float, default=0.0)


class GoldenItem(Base):
    """One benchmark question. Drafts become CI-gating only once a human approves them
    (curated by owner judgments of its test answers on the Golden set page); items can also come from traces."""

    __tablename__ = "golden_items"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
    question: Mapped[str] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String(4))
    qtype: Mapped[str] = mapped_column(String(24))  # lookup | comparison | ranking | spread | promo | geo | trap_*
    difficulty: Mapped[str] = mapped_column(String(8))  # easy | medium | hard
    answer_type: Mapped[str] = mapped_column(String(12))  # scalar | ranking | set | decline | assumption
    reference_sql: Mapped[str | None] = mapped_column(Text)
    answer_key: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(10), default="draft")  # draft | approved | rejected
    source: Mapped[str] = mapped_column(String(10), default="drafted")  # drafted | promoted
    source_trace_id: Mapped[str | None] = mapped_column(String(36))
    notes: Mapped[str | None] = mapped_column(Text)
    reviewed_by: Mapped[str | None] = mapped_column(String(16))
    # evidence: the live judge may get its reference | holdout: never, so Judge Validation can test the judge on it.
    # Assigned once (app/evals/split.py) and never changed.
    split: Mapped[str | None] = mapped_column(String(8))


class JudgeCanaryResult(Base):
    """One canary item judged in one canary run (Layer 2: is the judge still right on known cases?)."""

    __tablename__ = "judge_canary_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    run_id: Mapped[str] = mapped_column(String(36), index=True)
    canary_id: Mapped[str] = mapped_column(String(16))
    kind: Mapped[str] = mapped_column(String(24))  # what the canary tests, e.g. wrong_price
    dimension: Mapped[str] = mapped_column(String(16))  # groundedness | relevance | scope
    expected: Mapped[bool] = mapped_column(Boolean)
    got: Mapped[bool | None] = mapped_column(Boolean)
    correct: Mapped[bool] = mapped_column(Boolean)
    judge_model: Mapped[str] = mapped_column(String(64))
    reasoning: Mapped[str | None] = mapped_column(Text)


class Deployment(Base):
    """Which agent version is live. The 'deploy buggy version' toggle writes here."""

    __tablename__ = "deployments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    agent_version: Mapped[str] = mapped_column(String(32))
    note: Mapped[str | None] = mapped_column(Text)


class IngestRun(Base):
    __tablename__ = "ingest_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    chain: Mapped[str] = mapped_column(String(32))
    ok: Mapped[bool] = mapped_column(Boolean)
    price_rows: Mapped[int] = mapped_column(Integer, default=0)
    latest_price_update: Mapped[str | None] = mapped_column(String(32))
    fetched_at: Mapped[str | None] = mapped_column(String(32))


class Event(Base):
    """One thing a visitor did: opened a page, asked a question, gave feedback, ran a test. Visitors are identified
    only by `user_key` (a hash of the IP, see ui/lib.py) and a per-browser-session `session_id`; no cookies, no
    raw IPs. `props` carries event-specific details (e.g. the trace id of a chat question)."""

    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    event: Mapped[str] = mapped_column(String(32), index=True)  # page_view | chat_question | chat_feedback | ...
    user_key: Mapped[str | None] = mapped_column(String(64), index=True)
    session_id: Mapped[str | None] = mapped_column(String(64), index=True)
    page: Mapped[str | None] = mapped_column(String(48))
    role: Mapped[str] = mapped_column(String(8), default="visitor")  # visitor | owner (owner = admin key entered)
    props: Mapped[dict] = mapped_column(JSON, default=dict)


def _engine():
    url = settings.database_url
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    kwargs = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:  # fail fast on an unreachable server instead of waiting for the OS network timeout
        kwargs["connect_args"] = {"connect_timeout": 10}
    return create_engine(url, **kwargs)


engine = _engine()
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def init_db() -> None:
    if engine.url.drivername.startswith("sqlite"):
        from pathlib import Path

        Path(engine.url.database).parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    _add_missing_columns()
    from app.evals.split import backfill

    with SessionLocal() as s:
        backfill(s)


# Columns added to existing tables after they were first created. create_all only creates missing tables, so these
# are added here (nullable, so no default is needed). Works on SQLite and Postgres.
ADDED_COLUMNS = {"golden_items": {"split": "VARCHAR(8)"}}


def _add_missing_columns() -> None:
    from sqlalchemy import inspect, text

    insp = inspect(engine)
    with engine.begin() as conn:
        for table, cols in ADDED_COLUMNS.items():
            have = {c["name"] for c in insp.get_columns(table)}
            for name, sqltype in cols.items():
                if name not in have:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {sqltype}"))


def current_version(session=None) -> str:
    """The production prompt version (one prompt; no deploy switching in the app)."""
    return settings.prompt_version
