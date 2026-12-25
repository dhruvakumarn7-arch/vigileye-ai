"""Unit tests for the time-based drowsiness state machine."""

from config import DrowsinessConfig
from drowsiness import (
    STATUS_AWAKE,
    STATUS_DROWSY,
    STATUS_EYES_CLOSED,
    STATUS_NO_FACE,
    DrowsinessMonitor,
)


def test_awake_and_single_shot_drowsiness_trigger() -> None:
    cfg = DrowsinessConfig(
        ear_threshold=0.22,
        drowsy_duration_seconds=2.0,
        ear_smoothing_alpha=1.0,
    )
    monitor = DrowsinessMonitor(cfg)

    # Eyes open
    r1 = monitor.update(ear=0.30, face_detected=True, timestamp=0.0)
    assert r1.status == STATUS_AWAKE
    assert not r1.is_drowsy
    assert not r1.should_trigger_alarm

    # Eyes close at t=1.0
    r2 = monitor.update(ear=0.16, face_detected=True, timestamp=1.0)
    assert r2.status == STATUS_EYES_CLOSED
    assert r2.closure_duration == 0.0
    assert not r2.should_trigger_alarm

    # Still closed below threshold at t=2.5 (1.5s elapsed)
    r3 = monitor.update(ear=0.15, face_detected=True, timestamp=2.5)
    assert r3.status == STATUS_EYES_CLOSED
    assert r3.closure_duration == 1.5
    assert not r3.should_trigger_alarm

    # Threshold exceeded at t=3.1 (2.1s elapsed) -> fires ONCE
    r4 = monitor.update(ear=0.15, face_detected=True, timestamp=3.1)
    assert r4.status == STATUS_DROWSY
    assert r4.is_drowsy
    assert r4.should_trigger_alarm is True
    assert r4.alert_count == 1

    # Continues closed at t=4.0 -> still DROWSY, does NOT re-trigger alarm
    r5 = monitor.update(ear=0.14, face_detected=True, timestamp=4.0)
    assert r5.status == STATUS_DROWSY
    assert r5.is_drowsy
    assert r5.should_trigger_alarm is False
    assert r5.alert_count == 1

    # Eyes reopen at t=4.5 -> resets monitoring state and notifies reopen
    r6 = monitor.update(ear=0.31, face_detected=True, timestamp=4.5)
    assert r6.status == STATUS_AWAKE
    assert not r6.is_drowsy
    assert r6.closure_duration == 0.0
    assert r6.event_reopened is True
    assert r6.previous_closure_duration == 3.0

    # Second prolonged closure triggers a new alert
    monitor.update(ear=0.15, face_detected=True, timestamp=5.0)
    r7 = monitor.update(ear=0.15, face_detected=True, timestamp=7.2)
    assert r7.status == STATUS_DROWSY
    assert r7.should_trigger_alarm is True
    assert r7.alert_count == 2


def test_no_face_resets_closure_after_timeout() -> None:
    cfg = DrowsinessConfig(
        ear_threshold=0.22,
        drowsy_duration_seconds=2.0,
        no_face_timeout_seconds=1.0,
        ear_smoothing_alpha=1.0,
    )
    monitor = DrowsinessMonitor(cfg)

    monitor.update(ear=0.15, face_detected=True, timestamp=0.0)
    r_mid = monitor.update(ear=0.15, face_detected=True, timestamp=1.2)
    assert r_mid.closure_duration == 1.2

    # Face disappears; closure does not falsely reach drowsy threshold
    r_missing = monitor.update(ear=None, face_detected=False, timestamp=2.5)
    assert r_missing.status == STATUS_NO_FACE
    assert not r_missing.is_drowsy
    assert r_missing.closure_duration == 0.0


def test_brief_face_occlusion_does_not_inflate_closure_time() -> None:
    cfg = DrowsinessConfig(
        ear_threshold=0.22,
        drowsy_duration_seconds=2.0,
        no_face_timeout_seconds=1.5,
        ear_smoothing_alpha=1.0,
    )
    monitor = DrowsinessMonitor(cfg)

    monitor.update(ear=0.15, face_detected=True, timestamp=0.0)
    monitor.update(ear=0.15, face_detected=True, timestamp=0.5)
    # 0.8s occlusion (< 1.5s timeout)
    monitor.update(ear=None, face_detected=False, timestamp=0.9)
    r_back = monitor.update(ear=0.15, face_detected=True, timestamp=1.3)
    # Closure duration should still be ~0.5s, NOT 1.3s
    assert r_back.closure_duration < 1.0
    assert not r_back.is_drowsy

