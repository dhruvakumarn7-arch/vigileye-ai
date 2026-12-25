"""Integration tests for end-to-end drowsiness monitoring and runtime control."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import av
import numpy as np

from app import MonitoringRuntime, _build_video_callback
from config import DrowsinessConfig
from database import EVENT_DROWSINESS_ALERT, EVENT_EYE_REOPENED, DatabaseManager
from detection import FaceEyeDetector, ensure_face_landmarker_model
from drowsiness import STATUS_AWAKE, STATUS_DROWSY


def _make_landmarks(vertical_half_gap: float) -> list[SimpleNamespace]:
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    # Right eye: (33, 160, 158, 133, 153, 144)
    landmarks[33] = SimpleNamespace(x=0.30, y=0.40, z=0.0)
    landmarks[160] = SimpleNamespace(x=0.33, y=0.40 - vertical_half_gap, z=0.0)
    landmarks[158] = SimpleNamespace(x=0.37, y=0.40 - vertical_half_gap, z=0.0)
    landmarks[133] = SimpleNamespace(x=0.40, y=0.40, z=0.0)
    landmarks[153] = SimpleNamespace(x=0.37, y=0.40 + vertical_half_gap, z=0.0)
    landmarks[144] = SimpleNamespace(x=0.33, y=0.40 + vertical_half_gap, z=0.0)

    # Left eye: (362, 385, 387, 263, 373, 380)
    landmarks[362] = SimpleNamespace(x=0.60, y=0.40, z=0.0)
    landmarks[385] = SimpleNamespace(x=0.63, y=0.40 - vertical_half_gap, z=0.0)
    landmarks[387] = SimpleNamespace(x=0.67, y=0.40 - vertical_half_gap, z=0.0)
    landmarks[263] = SimpleNamespace(x=0.70, y=0.40, z=0.0)
    landmarks[373] = SimpleNamespace(x=0.67, y=0.40 + vertical_half_gap, z=0.0)
    landmarks[380] = SimpleNamespace(x=0.63, y=0.40 + vertical_half_gap, z=0.0)
    return landmarks


def test_runtime_end_to_end_pipeline(tmp_path: Path, monkeypatch) -> None:
    db = DatabaseManager(db_path=tmp_path / "integration.db")
    runtime = MonitoringRuntime(db=db)
    runtime.alarm.close()  # Ensure no hardware dependency during integration test
    runtime.pygame_audio_enabled = False
    runtime.update_settings(
        ear_threshold=0.22,
        drowsy_duration=0.5,
        alarm_cooldown=1.0,
        show_overlay=True,
        pygame_audio=False,
        browser_audio=True,
    )
    # Use deterministic alpha=1.0 for immediate step response in test
    runtime.monitor.update_config(
        DrowsinessConfig(
            ear_threshold=0.22,
            drowsy_duration_seconds=0.5,
            alarm_cooldown_seconds=1.0,
            ear_smoothing_alpha=1.0,
        )
    )

    model_path = ensure_face_landmarker_model()
    fake_landmarker = MagicMock()
    monkeypatch.setattr(
        "detection.mp_vision.FaceLandmarker.create_from_options",
        lambda opts: fake_landmarker,
    )
    detector = FaceEyeDetector(model_path=model_path)

    # Control monotonic clock cleanly across frames
    clock = [100.0]
    monkeypatch.setattr("app.time.monotonic", lambda: clock[0])

    sid = runtime.start_monitoring()
    assert runtime.active is True

    callback = _build_video_callback(runtime, detector, db)
    blank_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    video_frame = av.VideoFrame.from_ndarray(blank_bgr, format="bgr24")

    # 1. Open eyes frame at t=100.0
    fake_landmarker.detect.return_value = SimpleNamespace(
        face_landmarks=[_make_landmarks(0.035)]
    )
    out1 = callback(video_frame)
    assert out1.width == 640
    assert runtime.monitor.get_snapshot().status == STATUS_AWAKE

    # 2. Eyes close at t=100.2
    clock[0] = 100.2
    fake_landmarker.detect.return_value = SimpleNamespace(
        face_landmarks=[_make_landmarks(0.004)]
    )
    callback(video_frame)

    # 3. Eyes remain closed at t=100.9 (0.7s >= 0.5s) -> triggers alert & logs to DB
    clock[0] = 100.9
    callback(video_frame)
    snap = runtime.monitor.get_snapshot()
    assert snap.status == STATUS_DROWSY
    assert snap.alert_count == 1
    assert runtime.alarm.trigger_count == 1

    # 4. Eyes reopen at t=101.2 -> logs reopen & resets status
    clock[0] = 101.2
    fake_landmarker.detect.return_value = SimpleNamespace(
        face_landmarks=[_make_landmarks(0.035)]
    )
    callback(video_frame)
    assert runtime.monitor.get_snapshot().status == STATUS_AWAKE

    alerts = db.get_recent_events(session_id=sid, alerts_only=True)
    assert len(alerts) == 1
    assert alerts[0]["event_type"] == EVENT_DROWSINESS_ALERT

    all_events = db.get_recent_events(session_id=sid)
    assert any(ev["event_type"] == EVENT_EYE_REOPENED for ev in all_events)

    runtime.stop_monitoring()
    assert runtime.active is False
    assert db.get_session_stats(sid)["status"] == "stopped"

    new_sid = runtime.reset_session()
    assert new_sid != sid
    assert runtime.monitor.get_snapshot().alert_count == 0

    runtime.clear_history()
    assert db.get_overall_stats()["total_events"] == 0
    assert runtime.session_id is None

