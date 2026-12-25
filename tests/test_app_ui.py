"""UI tests for Streamlit dashboard buttons, settings, and state transitions."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import streamlit as st
from streamlit.testing.v1 import AppTest

from database import DatabaseManager


def test_dashboard_controls_work(tmp_path: Path, monkeypatch) -> None:
    st.cache_resource.clear()
    test_db_path = tmp_path / "ui_test.db"
    monkeypatch.setattr("config.DB_PATH", test_db_path)
    monkeypatch.setattr("detection.FaceEyeDetector", lambda **kwargs: MagicMock())
    monkeypatch.setattr(
        "streamlit_webrtc.webrtc_streamer",
        lambda **kwargs: SimpleNamespace(
            state=SimpleNamespace(playing=False, signalling=False)
        ),
    )

    app_file = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_file, default_timeout=20)
    at.run()
    assert not at.exception

    try:
        # Verify all required action buttons exist
        labels = [b.label for b in at.button]
        assert "▶ Start Monitoring" in labels
        assert "⏹ Stop Monitoring" in labels
        assert "🔄 Reset Session" in labels
        assert "🔊 Test Alarm Sound" in labels
        assert "Clear Stored History" in labels

        # Click Start Monitoring
        start_btn = next(b for b in at.button if b.label == "▶ Start Monitoring")
        start_btn.click().run()
        assert not at.exception
        assert at.session_state["runtime"].active is True
        assert at.session_state["desired_playing_state"] is True

        # Click Test Alarm Sound
        alarm_btn = next(b for b in at.button if b.label == "🔊 Test Alarm Sound")
        alarm_btn.click().run()
        assert not at.exception
        assert at.session_state["runtime"].alarm.trigger_count >= 1

        # Click Reset Session
        reset_btn = next(b for b in at.button if b.label == "🔄 Reset Session")
        reset_btn.click().run()
        assert not at.exception
        assert at.session_state["runtime"].alarm.trigger_count == 0

        # Click Stop Monitoring
        stop_btn = next(b for b in at.button if b.label == "⏹ Stop Monitoring")
        stop_btn.click().run()
        assert not at.exception
        assert at.session_state["runtime"].active is False
        assert at.session_state["desired_playing_state"] is False

        # Click Clear Stored History
        clear_btn = next(b for b in at.button if b.label == "Clear Stored History")
        clear_btn.click().run()
        assert not at.exception
        test_db = DatabaseManager(db_path=test_db_path)
        assert test_db.get_overall_stats()["total_events"] == 0
    finally:
        if "runtime" in at.session_state:
            at.session_state["runtime"].alarm.close()
        st.cache_resource.clear()
