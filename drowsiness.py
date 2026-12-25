"""Time-based drowsiness detection state machine using Eye Aspect Ratio (EAR)."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

from config import DrowsinessConfig

STATUS_IDLE = "IDLE"
STATUS_AWAKE = "AWAKE"
STATUS_EYES_CLOSED = "EYES_CLOSED"
STATUS_DROWSY = "DROWSY"
STATUS_NO_FACE = "NO_FACE"


@dataclass(frozen=True)
class DrowsinessStatus:
    """Snapshot of the current drowsiness monitor state."""

    status: str
    raw_ear: float | None
    smoothed_ear: float | None
    closure_duration: float
    is_drowsy: bool
    should_trigger_alarm: bool
    event_reopened: bool
    previous_closure_duration: float
    alert_count: int
    face_detected: bool
    timestamp: float


class DrowsinessMonitor:
    """Tracks EAR over time and triggers single-shot alerts per continuous closure event."""

    def __init__(self, config: DrowsinessConfig | None = None) -> None:
        self._config = config or DrowsinessConfig()
        self._lock = threading.Lock()
        self._reset_locked(reset_alerts=True)

    @property
    def config(self) -> DrowsinessConfig:
        """Return active drowsiness thresholds."""
        with self._lock:
            return self._config

    def update_config(self, config: DrowsinessConfig) -> None:
        """Update thresholds safely without losing session alert count."""
        with self._lock:
            self._config = config

    def reset(self, reset_alerts: bool = True) -> None:
        """Reset closure timers and optionally reset the alert counter."""
        with self._lock:
            self._reset_locked(reset_alerts=reset_alerts)

    def _reset_locked(self, reset_alerts: bool) -> None:
        self._status: str = STATUS_IDLE
        self._raw_ear: float | None = None
        self._smoothed_ear: float | None = None
        self._closure_start_time: float | None = None
        self._closure_duration: float = 0.0
        self._alert_triggered_for_event: bool = False
        self._no_face_start_time: float | None = None
        self._last_face_time: float | None = None
        self._last_timestamp: float | None = None
        if reset_alerts:
            self._alert_count: int = 0

    def get_snapshot(self) -> DrowsinessStatus:
        """Return a thread-safe read-only snapshot of current monitoring metrics."""
        with self._lock:
            return DrowsinessStatus(
                status=self._status,
                raw_ear=self._raw_ear,
                smoothed_ear=self._smoothed_ear,
                closure_duration=round(self._closure_duration, 3),
                is_drowsy=(self._status == STATUS_DROWSY),
                should_trigger_alarm=False,
                event_reopened=False,
                previous_closure_duration=0.0,
                alert_count=self._alert_count,
                face_detected=(self._status not in {STATUS_IDLE, STATUS_NO_FACE}),
                timestamp=self._last_timestamp or 0.0,
            )

    def update(
        self,
        ear: float | None,
        face_detected: bool = True,
        timestamp: float | None = None,
    ) -> DrowsinessStatus:
        """Process one EAR observation and return updated drowsiness state."""
        now = float(timestamp if timestamp is not None else time.monotonic())

        with self._lock:
            if self._last_timestamp is not None and now < self._last_timestamp:
                now = self._last_timestamp
            self._last_timestamp = now

            valid_ear = (
                face_detected
                and ear is not None
                and math.isfinite(ear)
                and ear >= 0.0
            )

            if not valid_ear:
                return self._handle_no_face_locked(now)

            if self._no_face_start_time is not None and self._closure_start_time is not None:
                # Exclude missing-face occlusion duration from eye-closure timing.
                gap_anchor = (
                    self._last_face_time
                    if self._last_face_time is not None
                    else self._no_face_start_time
                )
                self._closure_start_time += max(0.0, now - gap_anchor)

            self._no_face_start_time = None
            self._last_face_time = now
            raw_ear = float(ear)
            self._raw_ear = raw_ear

            alpha = self._config.ear_smoothing_alpha
            if self._smoothed_ear is None:
                self._smoothed_ear = raw_ear
            else:
                self._smoothed_ear = alpha * raw_ear + (1.0 - alpha) * self._smoothed_ear

            effective_ear = self._smoothed_ear
            should_trigger_alarm = False
            event_reopened = False
            previous_closure_duration = 0.0

            if effective_ear < self._config.ear_threshold:
                if self._closure_start_time is None:
                    self._closure_start_time = now
                self._closure_duration = max(0.0, now - self._closure_start_time)

                if self._closure_duration >= self._config.drowsy_duration_seconds:
                    self._status = STATUS_DROWSY
                    if not self._alert_triggered_for_event:
                        self._alert_triggered_for_event = True
                        self._alert_count += 1
                        should_trigger_alarm = True
                else:
                    self._status = STATUS_EYES_CLOSED
            else:
                if self._alert_triggered_for_event:
                    event_reopened = True
                    previous_closure_duration = self._closure_duration
                self._closure_start_time = None
                self._closure_duration = 0.0
                self._alert_triggered_for_event = False
                self._status = STATUS_AWAKE

            return DrowsinessStatus(
                status=self._status,
                raw_ear=round(self._raw_ear, 4),
                smoothed_ear=round(self._smoothed_ear, 4),
                closure_duration=round(self._closure_duration, 3),
                is_drowsy=(self._status == STATUS_DROWSY),
                should_trigger_alarm=should_trigger_alarm,
                event_reopened=event_reopened,
                previous_closure_duration=round(previous_closure_duration, 3),
                alert_count=self._alert_count,
                face_detected=True,
                timestamp=now,
            )

    def _handle_no_face_locked(self, now: float) -> DrowsinessStatus:
        """Handle missing face safely without falsely accruing eye-closure time."""
        if self._no_face_start_time is None:
            self._no_face_start_time = now

        since_first_miss = now - self._no_face_start_time
        since_last_face = (
            now - self._last_face_time
            if self._last_face_time is not None
            else since_first_miss
        )
        missing_for = max(since_first_miss, since_last_face)

        if missing_for >= self._config.no_face_timeout_seconds:
            self._closure_start_time = None
            self._closure_duration = 0.0
            self._alert_triggered_for_event = False
            self._smoothed_ear = None

        self._raw_ear = None
        self._status = STATUS_NO_FACE

        return DrowsinessStatus(
            status=self._status,
            raw_ear=None,
            smoothed_ear=(
                round(self._smoothed_ear, 4) if self._smoothed_ear is not None else None
            ),
            closure_duration=round(self._closure_duration, 3),
            is_drowsy=False,
            should_trigger_alarm=False,
            event_reopened=False,
            previous_closure_duration=0.0,
            alert_count=self._alert_count,
            face_detected=False,
            timestamp=now,
        )
