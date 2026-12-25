"""Unit tests for the SQLite database layer."""

from pathlib import Path

from database import (
    EVENT_DROWSINESS_ALERT,
    EVENT_EYE_REOPENED,
    DatabaseManager,
)


def test_session_lifecycle_and_event_logging(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "test_drowsiness.db")
    sid = db.start_session("sess-001")

    db.log_event(
        session_id=sid,
        event_type=EVENT_DROWSINESS_ALERT,
        ear_value=0.165,
        closure_duration=2.3,
        message="Prolonged eye closure detected.",
    )
    db.log_event(
        session_id=sid,
        event_type=EVENT_EYE_REOPENED,
        ear_value=0.31,
        closure_duration=2.5,
        message="Eyes reopened.",
    )

    stats = db.get_session_stats(sid)
    assert stats["session_id"] == "sess-001"
    assert stats["total_alerts"] == 1
    assert stats["event_count"] == 3  # session_started + alert + reopened
    assert stats["avg_alert_ear"] == 0.165
    assert stats["max_closure_duration"] == 2.5

    alerts = db.get_recent_events(session_id=sid, alerts_only=True)
    assert len(alerts) == 1
    assert alerts[0]["event_type"] == EVENT_DROWSINESS_ALERT

    db.end_session(sid)
    ended_stats = db.get_session_stats(sid)
    assert ended_stats["status"] == "stopped"
    assert ended_stats["ended_at"] is not None


def test_clear_all_history(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "test_clear.db")
    sid = db.start_session("sess-002")
    db.log_event(sid, EVENT_DROWSINESS_ALERT, 0.18, 2.1, "Alert")
    assert db.get_overall_stats()["total_alerts"] == 1

    db.clear_all_history()
    overall = db.get_overall_stats()
    assert overall["total_sessions"] == 0
    assert overall["total_alerts"] == 0
    assert overall["total_events"] == 0
