"""Unit tests for the audio alarm system."""

import wave
import io
from pathlib import Path

from alarm import AlarmManager, generate_alarm_wav_bytes


def test_generate_valid_wav_bytes() -> None:
    wav_bytes = generate_alarm_wav_bytes(duration_seconds=0.4)
    assert len(wav_bytes) > 100
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getnframes() > 0


def test_alarm_cooldown_and_reset(tmp_path: Path) -> None:
    wav_path = tmp_path / "test_alarm.wav"
    manager = AlarmManager(
        sound_path=wav_path,
        cooldown_seconds=3.0,
        enable_pygame=False,
    )
    assert wav_path.exists()
    assert len(manager.get_wav_base64()) > 20

    assert manager.trigger_alarm(now=10.0, play_local_audio=False) is True
    assert manager.trigger_count == 1

    # Within cooldown window -> blocked
    assert manager.trigger_alarm(now=11.5, play_local_audio=False) is False
    assert manager.trigger_count == 1

    # After cooldown -> fires again
    assert manager.trigger_alarm(now=13.5, play_local_audio=False) is True
    assert manager.trigger_count == 2

    manager.reset_state()
    assert manager.trigger_count == 0
    assert manager.trigger_alarm(now=13.6, play_local_audio=False) is True

    # Forced test alarm does not lock out a real alarm shortly afterward
    assert manager.trigger_alarm(now=14.0, play_local_audio=False, force=True) is True
    assert manager.trigger_alarm(now=17.0, play_local_audio=False) is True


def test_pygame_alarm_initialization_and_safe_playback(tmp_path: Path) -> None:
    wav_path = tmp_path / "pygame_alarm.wav"
    manager = AlarmManager(
        sound_path=wav_path,
        cooldown_seconds=1.0,
        enable_pygame=True,
    )
    try:
        # Either hardware/dummy mixer initialized or init_error captured safely without crash
        assert isinstance(manager.pygame_available, bool)
        if manager.pygame_available:
            assert manager.trigger_alarm(now=1.0, play_local_audio=True) is True
            manager.stop_alarm()
        else:
            assert manager.init_error is not None
    finally:
        manager.close()

