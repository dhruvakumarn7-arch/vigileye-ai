"""Centralized configuration for the AI Driver Drowsiness Detection System."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Base paths
BASE_DIR: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = BASE_DIR / "assets"
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"

# Application metadata
APP_TITLE: str = "VigilEye AI — Driver Drowsiness Detection"
APP_SHORT_NAME: str = "VigilEye AI"
APP_SUBTITLE: str = "Real-Time Eye Aspect Ratio (EAR) Monitoring Prototype"
APP_VERSION: str = "1.0.0"

EDUCATIONAL_DISCLAIMER: str = (
    "Educational Prototype Notice: This software is an educational computer-vision "
    "prototype and is NOT a certified driver-safety or medical device. Eye closure "
    "metrics alone cannot reliably determine driver fitness, fatigue, or attentiveness. "
    "Never rely on this application as a substitute for safe driving practices or rest."
)

# Storage & assets
DB_PATH: Path = Path(
    os.getenv("DROWSINESS_DB_PATH", str(DATA_DIR / "drowsiness_history.db"))
)
ALARM_SOUND_PATH: Path = ASSETS_DIR / "alarm.wav"
LOGO_PATH: Path = ASSETS_DIR / "logo.svg"

# MediaPipe FaceLandmarker model settings
FACE_LANDMARKER_MODEL_PATH: Path = Path(
    os.getenv(
        "FACE_LANDMARKER_MODEL_PATH",
        str(MODELS_DIR / "face_landmarker.task"),
    )
)
FACE_LANDMARKER_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# MediaPipe 6-point Eye Aspect Ratio landmark indices:
# Ordered as [p1 (outer/inner corner), p2 (upper-1), p3 (upper-2),
#             p4 (opposite corner), p5 (lower-2), p6 (lower-1)]
# Used in Soukupova & Cech EAR formula:
#   EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
RIGHT_EYE_LANDMARKS: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
LEFT_EYE_LANDMARKS: tuple[int, ...] = (362, 385, 387, 263, 373, 380)

# MediaPipe inference confidence thresholds
MIN_FACE_DETECTION_CONFIDENCE: float = 0.5
MIN_FACE_PRESENCE_CONFIDENCE: float = 0.5
MIN_TRACKING_CONFIDENCE: float = 0.5
MAX_NUM_FACES: int = 1

# Drowsiness detection defaults
DEFAULT_EAR_THRESHOLD: float = 0.22
MIN_EAR_THRESHOLD: float = 0.12
MAX_EAR_THRESHOLD: float = 0.35

DEFAULT_DROWSY_DURATION_SECONDS: float = 2.0
MIN_DROWSY_DURATION_SECONDS: float = 0.5
MAX_DROWSY_DURATION_SECONDS: float = 6.0

DEFAULT_ALARM_COOLDOWN_SECONDS: float = 3.0
DEFAULT_NO_FACE_TIMEOUT_SECONDS: float = 1.5
DEFAULT_EAR_SMOOTHING_ALPHA: float = 0.45

# Audio alarm parameters
ALARM_SAMPLE_RATE: int = 44100
ALARM_DURATION_SECONDS: float = 0.9
ALARM_PRIMARY_FREQ_HZ: float = 880.0
ALARM_SECONDARY_FREQ_HZ: float = 1174.66
ALARM_VOLUME: float = 0.75

# Dashboard / UI settings
MAX_HISTORY_ROWS: int = 50
UI_REFRESH_INTERVAL_SECONDS: float = 0.4


@dataclass(frozen=True)
class DrowsinessConfig:
    """Validated runtime configuration for drowsiness monitoring."""

    ear_threshold: float = DEFAULT_EAR_THRESHOLD
    drowsy_duration_seconds: float = DEFAULT_DROWSY_DURATION_SECONDS
    alarm_cooldown_seconds: float = DEFAULT_ALARM_COOLDOWN_SECONDS
    no_face_timeout_seconds: float = DEFAULT_NO_FACE_TIMEOUT_SECONDS
    ear_smoothing_alpha: float = DEFAULT_EAR_SMOOTHING_ALPHA

    def __post_init__(self) -> None:
        if not 0.05 <= self.ear_threshold <= 0.5:
            raise ValueError(
                f"ear_threshold must be between 0.05 and 0.50, got {self.ear_threshold}"
            )
        if not 0.2 <= self.drowsy_duration_seconds <= 30.0:
            raise ValueError(
                "drowsy_duration_seconds must be between 0.2 and 30.0, "
                f"got {self.drowsy_duration_seconds}"
            )
        if self.alarm_cooldown_seconds < 0.0:
            raise ValueError("alarm_cooldown_seconds cannot be negative")
        if self.no_face_timeout_seconds <= 0.0:
            raise ValueError("no_face_timeout_seconds must be positive")
        if not 0.0 < self.ear_smoothing_alpha <= 1.0:
            raise ValueError("ear_smoothing_alpha must be in (0.0, 1.0]")


def get_rtc_configuration() -> dict[str, Any]:
    """Return WebRTC ICE/STUN/TURN configuration for browser camera streaming."""
    ice_servers: list[dict[str, Any]] = [
        {
            "urls": [
                "stun:stun.l.google.com:19302",
                "stun:stun1.l.google.com:19302",
            ]
        }
    ]

    turn_url = os.getenv("WEBRTC_TURN_URL", "").strip()
    if turn_url:
        turn_entry: dict[str, Any] = {"urls": [turn_url]}
        turn_user = os.getenv("WEBRTC_TURN_USERNAME", "").strip()
        turn_pass = os.getenv("WEBRTC_TURN_CREDENTIAL", "").strip()
        if turn_user:
            turn_entry["username"] = turn_user
        if turn_pass:
            turn_entry["credential"] = turn_pass
        ice_servers.append(turn_entry)

    return {"iceServers": ice_servers}


def ensure_directories() -> None:
    """Ensure local data, assets, and models directories exist."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
