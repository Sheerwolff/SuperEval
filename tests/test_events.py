"""Per-visitor event tracking: logging and the UI wiring."""
import sys
from pathlib import Path

import pytest
from sqlalchemy import select

from app.db import Event, SessionLocal, init_db
from app.monitor import events
from app.monitor.events import log_event

UI = Path(__file__).resolve().parent.parent / "ui"


@pytest.fixture(autouse=True)
def _clean_events():
    init_db()
    with SessionLocal() as s:
        s.query(Event).delete()
        s.commit()
    yield


def test_log_event_stores_a_row():
    assert log_event("chat_question", user_key="u1", session_id="s1", page="Chat", props={"trace_id": "t1"})
    with SessionLocal() as s:
        e = s.execute(select(Event)).scalar_one()
    assert (e.event, e.user_key, e.session_id, e.role, e.props) == ("chat_question", "u1", "s1", "visitor",
                                                                      {"trace_id": "t1"})


def test_log_event_never_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("database down")

    monkeypatch.setattr(events, "SessionLocal", boom)
    assert log_event("page_view", user_key="u1", session_id="s1") is False


def _app_test(script: str):
    from streamlit.testing.v1 import AppTest

    for p in (str(UI), str(UI.parent)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return AppTest.from_file(str(UI / script), default_timeout=30)


def test_opening_a_page_logs_one_page_view_per_session():
    at = _app_test("pages/8_Architecture.py").run()
    assert not at.exception
    at.run()  # a rerun in the same session must not log it again
    with SessionLocal() as s:
        rows = s.execute(select(Event)).scalars().all()
    assert [(r.event, r.page) for r in rows] == [("page_view", "Architecture")]
    assert rows[0].user_key and rows[0].session_id


def test_chat_page_still_starts_and_shares_one_session_id():
    at = _app_test("pages/1_Chat.py").run()
    assert not at.exception
    assert at.session_state["messages"] == [] and len(at.session_state["session_id"]) == 12
