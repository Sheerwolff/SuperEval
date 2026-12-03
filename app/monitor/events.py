"""Per-visitor event tracking: log what visitors do to the `events` table.

    log_event("chat_question", user_key=..., session_id=..., page="Chat", props={"trace_id": ...})

Logging never raises: analytics must not break the app (a failed insert is swallowed).
"""
from __future__ import annotations

import logging

from app.db import Event, SessionLocal

log = logging.getLogger(__name__)

# calibrate_run is the old name of ablation_run, kept so past events stay valid
EVENTS = ("page_view", "chat_question", "chat_feedback", "bench_run", "calibrate_run", "ablation_run")


def log_event(event: str, *, user_key: str | None, session_id: str | None, page: str | None = None,
              role: str = "visitor", props: dict | None = None) -> bool:
    """Record one event. Returns False (and logs a warning) if the insert failed."""
    try:
        with SessionLocal() as s:
            s.add(Event(event=event, user_key=user_key, session_id=session_id, page=page, role=role,
                        props=props or {}))
            s.commit()
        return True
    except Exception as exc:  # noqa: BLE001 - analytics must never take the app down
        log.warning("could not log event %s: %s", event, exc)
        return False

