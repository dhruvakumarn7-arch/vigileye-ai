"""Audio warning system powered by Pygame with headless/browser fallback."""

from __future__ import annotations

import base64
import io
import math
import threading
import time
import wave
from pathlib import Path
from typing import Any

from config import (
    ALARM_DURATION_SECONDS,
    ALARM_PRIMARY_FREQ_HZ,
    ALARM_SAMPLE_RATE,
    ALARM_SECONDARY_FREQ_HZ,
    ALARM_SOUND_PATH,
    ALARM_VOLUME,
    DEFAULT_ALARM_COOLDOWN_SECONDS,
)


def generate_alarm_wav_bytes(
    duration_seconds: float = ALARM_DURATION_SECONDS,
    sample_rate: int = ALARM_SAMPLE_RATE,
    primary_freq: float = ALARM_PRIMARY_FREQ_HZ,
    secondary_freq: float = ALARM_SECONDARY_FREQ_HZ,
) -> bytes:
    """Synthesize a dual-pulse warning tone as 16-bit mono PCM WAV bytes."""
    import numpy as np

    total_samples = max(1, int(sample_rate * duration_seconds))
    t = np.linspace(0.0, duration_seconds, total_samples, endpoint=False)

    # Create two crisp alert pulses within the clip so the alarm is unmistakable.
    pulse_envelope = np.zeros_like(t)
    half = total_samples // 2
    gap = int(0.06 * sample_rate)

    first_end = max(1, half - gap)
    second_start = min(total_samples - 1, half + gap // 2)

    for start, end in ((0, first_end), (second_start, total_samples)):
        length = end - start
        if length <= 0:
            continue
        seg = np.ones(length, dtype=np.float64)
        fade = min(int(0.015 * sample_rate), length // 4)
        if fade > 0:
            seg[:fade] = np.linspace(0.0, 1.0, fade)
            seg[-fade:] = np.linspace(1.0, 0.0, fade)
        pulse_envelope[start:end] = seg

    carrier = 0.65 * np.sin(2.0 * math.pi * primary_freq * t) + 0.35 * np.sin(
        2.0 * math.pi * secondary_freq * t
    )
    waveform = np.clip(carrier * pulse_envelope * 0.85, -1.0, 1.0)
    pcm = (waveform * 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def ensure_alarm_sound_file(path: Path = ALARM_SOUND_PATH) -> Path:
    """Ensure the WAV alarm file exists on disk and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        path.write_bytes(generate_alarm_wav_bytes())
    return path


class AlarmManager:
    """Thread-safe audio alarm manager supporting Pygame mixer and browser WAV output."""

    def __init__(
        self,
        sound_path: Path = ALARM_SOUND_PATH,
        cooldown_seconds: float = DEFAULT_ALARM_COOLDOWN_SECONDS,
        volume: float = ALARM_VOLUME,
        enable_pygame: bool = True,
    ) -> None:
        self.sound_path = ensure_alarm_sound_file(sound_path)
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.volume = max(0.0, min(1.0, float(volume)))

        self._lock = threading.Lock()
        self._wav_bytes: bytes = self.sound_path.read_bytes()
        self._wav_base64: str = base64.b64encode(self._wav_bytes).decode("ascii")

        self.pygame_available: bool = False
        self.init_error: str | None = None
        self._sound: Any = None
        self._pygame_module: Any = None

        self._last_triggered_at: float | None = None
        self._trigger_count: int = 0
        self._last_event_id: int = 0

        if enable_pygame:
            self._init_pygame()

    def _init_pygame(self) -> None:
        """Attempt to initialize pygame.mixer gracefully; tolerate headless systems."""
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=ALARM_SAMPLE_RATE, size=-16, channels=1)
            sound = pygame.mixer.Sound(io.BytesIO(self._wav_bytes))
            sound.set_volume(self.volume)
            self._pygame_module = pygame
            self._sound = sound
            self.pygame_available = True
            self.init_error = None
        except Exception as exc:
            self.pygame_available = False
            self._sound = None
            self.init_error = str(exc)

    def trigger_alarm(
        self,
        now: float | None = None,
        play_local_audio: bool = True,
        force: bool = False,
    ) -> bool:
        """Trigger the alarm if cooldown elapsed (or forced); returns True when fired."""
        ts = float(now if now is not None else time.monotonic())
        with self._lock:
            if (
                not force
                and self._last_triggered_at is not None
                and (ts - self._last_triggered_at) < self.cooldown_seconds
            ):
                return False

            if not force:
                self._last_triggered_at = ts
            self._trigger_count += 1
            self._last_event_id += 1

            if play_local_audio and self.pygame_available and self._sound is not None:
                try:
                    if not self._pygame_module.mixer.get_busy():
                        self._sound.play()
                except Exception as exc:
                    self.init_error = str(exc)

            return True

    def stop_alarm(self) -> None:
        """Stop any currently playing Pygame alarm audio."""
        with self._lock:
            if self.pygame_available and self._pygame_module is not None:
                try:
                    self._pygame_module.mixer.stop()
                except Exception:
                    pass

    def reset_state(self) -> None:
        """Reset cooldown and trigger counter for a fresh session."""
        with self._lock:
            self._last_triggered_at = None
            self._trigger_count = 0
            self._last_event_id = 0
        self.stop_alarm()

    @property
    def trigger_count(self) -> int:
        with self._lock:
            return self._trigger_count

    @property
    def last_event_id(self) -> int:
        with self._lock:
            return self._last_event_id

    def get_wav_bytes(self) -> bytes:
        """Return WAV bytes for browser audio playback."""
        return self._wav_bytes

    def get_wav_base64(self) -> str:
        """Return base64-encoded WAV string for HTML/JS audio playback."""
        return self._wav_base64

    def close(self) -> None:
        """Release Pygame mixer resources cleanly."""
        self.stop_alarm()
        with self._lock:
            if self.pygame_available and self._pygame_module is not None:
                try:
                    if self._pygame_module.mixer.get_init():
                        self._pygame_module.mixer.quit()
                except Exception:
                    pass
                self.pygame_available = False
                self._sound = None
