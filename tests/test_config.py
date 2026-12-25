"""Unit tests for configuration validation and WebRTC ICE helpers."""

import pytest

from config import DrowsinessConfig, get_rtc_configuration


def test_default_drowsiness_config_valid() -> None:
    cfg = DrowsinessConfig()
    assert 0.1 <= cfg.ear_threshold <= 0.4
    assert cfg.drowsy_duration_seconds > 0
    assert cfg.alarm_cooldown_seconds >= 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ear_threshold": 0.01},
        {"ear_threshold": 0.8},
        {"drowsy_duration_seconds": 0.05},
        {"drowsy_duration_seconds": 60.0},
        {"alarm_cooldown_seconds": -1.0},
        {"no_face_timeout_seconds": 0.0},
        {"ear_smoothing_alpha": 0.0},
        {"ear_smoothing_alpha": 1.5},
    ],
)
def test_invalid_drowsiness_config_raises(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        DrowsinessConfig(**kwargs)


def test_rtc_configuration_includes_stun_and_optional_turn(monkeypatch) -> None:
    monkeypatch.delenv("WEBRTC_TURN_URL", raising=False)
    rtc = get_rtc_configuration()
    assert "iceServers" in rtc
    assert len(rtc["iceServers"]) == 1

    monkeypatch.setenv("WEBRTC_TURN_URL", "turn:example.com:3478")
    monkeypatch.setenv("WEBRTC_TURN_USERNAME", "user1")
    monkeypatch.setenv("WEBRTC_TURN_CREDENTIAL", "secret1")
    rtc_with_turn = get_rtc_configuration()
    assert len(rtc_with_turn["iceServers"]) == 2
    assert rtc_with_turn["iceServers"][1]["username"] == "user1"
