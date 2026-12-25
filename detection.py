"""Face and eye landmark detection with Eye Aspect Ratio (EAR) calculation."""

from __future__ import annotations

import os
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib")
)

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import (
    FACE_LANDMARKER_MODEL_PATH,
    FACE_LANDMARKER_MODEL_URL,
    LEFT_EYE_LANDMARKS,
    MAX_NUM_FACES,
    MIN_FACE_DETECTION_CONFIDENCE,
    MIN_FACE_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    RIGHT_EYE_LANDMARKS,
)


def ensure_face_landmarker_model(
    model_path: Path = FACE_LANDMARKER_MODEL_PATH,
    model_url: str = FACE_LANDMARKER_MODEL_URL,
    timeout_seconds: float = 30.0,
) -> Path:
    """Ensure the MediaPipe FaceLandmarker .task bundle exists locally."""
    target = Path(model_path)
    if target.exists() and target.stat().st_size > 100_000:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".task.tmp")
    try:
        with urllib.request.urlopen(model_url, timeout=timeout_seconds) as resp:
            data = resp.read()
        if len(data) < 100_000:
            raise RuntimeError(
                f"Downloaded model file appears incomplete ({len(data)} bytes)."
            )
        tmp_path.write_bytes(data)
        tmp_path.replace(target)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Unable to load or download FaceLandmarker model at '{target}': {exc}"
        ) from exc
    return target


def compute_eye_aspect_ratio(eye_points: np.ndarray) -> float:
    """Compute Soukupova & Cech (2016) Eye Aspect Ratio from 6 (x, y) landmarks.

    Expects points ordered as [p1, p2, p3, p4, p5, p6], where (p1, p4) are the
    horizontal eye corners and (p2, p6), (p3, p5) are vertical eyelid pairs.
    """
    pts = np.asarray(eye_points, dtype=np.float64)
    if pts.shape != (6, 2):
        raise ValueError(f"Expected eye_points shape (6, 2), got {pts.shape}")

    vertical_1 = float(np.linalg.norm(pts[1] - pts[5]))
    vertical_2 = float(np.linalg.norm(pts[2] - pts[4]))
    horizontal = float(np.linalg.norm(pts[0] - pts[3]))

    if horizontal <= 1e-6:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


@dataclass(frozen=True)
class DetectionResult:
    """Structured face and eye landmark output for one video frame."""

    face_detected: bool
    left_ear: float | None
    right_ear: float | None
    avg_ear: float | None
    left_eye_points: np.ndarray | None
    right_eye_points: np.ndarray | None
    face_bbox: tuple[int, int, int, int] | None
    all_landmarks_px: np.ndarray | None


class FaceEyeDetector:
    """MediaPipe FaceLandmarker wrapper for eye landmark extraction and EAR."""

    def __init__(
        self,
        model_path: Path = FACE_LANDMARKER_MODEL_PATH,
        min_detection_confidence: float = MIN_FACE_DETECTION_CONFIDENCE,
        min_presence_confidence: float = MIN_FACE_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
        num_faces: int = MAX_NUM_FACES,
        use_video_mode: bool = False,
    ) -> None:
        resolved_model = ensure_face_landmarker_model(model_path=model_path)
        self._use_video_mode = use_video_mode
        self._lock = threading.Lock()
        self._last_timestamp_ms = 0

        running_mode = (
            mp_vision.RunningMode.VIDEO
            if use_video_mode
            else mp_vision.RunningMode.IMAGE
        )
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(resolved_model)
            ),
            running_mode=running_mode,
            num_faces=num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def _extract_eye_points(
        self,
        landmarks: Sequence,
        indices: tuple[int, ...],
        width: int,
        height: int,
    ) -> np.ndarray:
        """Convert normalized eye landmarks into pixel-space (6, 2) coordinates."""
        return np.array(
            [
                [landmarks[idx].x * width, landmarks[idx].y * height]
                for idx in indices
            ],
            dtype=np.float64,
        )

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> DetectionResult:
        """Detect primary face landmarks and compute left/right/average EAR."""
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            raise ValueError("Input frame must be a non-empty HxWx3 BGR image.")

        height, width = frame_bgr.shape[:2]
        frame_rgb = np.ascontiguousarray(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        )
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        with self._lock:
            if self._use_video_mode:
                candidate = (
                    int(timestamp_ms)
                    if timestamp_ms is not None
                    else self._last_timestamp_ms + 33
                )
                ts_ms = max(candidate, self._last_timestamp_ms + 1)
                self._last_timestamp_ms = ts_ms
                result = self._landmarker.detect_for_video(mp_image, ts_ms)
            else:
                result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return DetectionResult(
                face_detected=False,
                left_ear=None,
                right_ear=None,
                avg_ear=None,
                left_eye_points=None,
                right_eye_points=None,
                face_bbox=None,
                all_landmarks_px=None,
            )

        landmarks = result.face_landmarks[0]
        right_pts = self._extract_eye_points(
            landmarks, RIGHT_EYE_LANDMARKS, width, height
        )
        left_pts = self._extract_eye_points(
            landmarks, LEFT_EYE_LANDMARKS, width, height
        )

        right_ear = compute_eye_aspect_ratio(right_pts)
        left_ear = compute_eye_aspect_ratio(left_pts)
        avg_ear = (right_ear + left_ear) / 2.0

        xs = [lm.x * width for lm in landmarks]
        ys = [lm.y * height for lm in landmarks]
        x1 = max(0, int(min(xs)))
        y1 = max(0, int(min(ys)))
        x2 = min(width - 1, int(max(xs)))
        y2 = min(height - 1, int(max(ys)))

        all_px = np.array(
            [[lm.x * width, lm.y * height] for lm in landmarks],
            dtype=np.float32,
        )

        return DetectionResult(
            face_detected=True,
            left_ear=left_ear,
            right_ear=right_ear,
            avg_ear=avg_ear,
            left_eye_points=left_pts,
            right_eye_points=right_pts,
            face_bbox=(x1, y1, x2, y2),
            all_landmarks_px=all_px,
        )

    def close(self) -> None:
        """Close the MediaPipe FaceLandmarker instance."""
        with self._lock:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None

    def __enter__(self) -> FaceEyeDetector:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def annotate_frame(
    frame_bgr: np.ndarray,
    detection: DetectionResult,
    status_label: str = "MONITORING",
    smoothed_ear: float | None = None,
    closure_duration: float = 0.0,
    is_drowsy: bool = False,
) -> np.ndarray:
    """Overlay eye landmarks, face bounding box, and live EAR HUD onto a frame."""
    annotated = frame_bgr.copy()
    height, width = annotated.shape[:2]

    if is_drowsy:
        accent_bgr = (68, 68, 239)  # Red alert
    elif status_label == "EYES_CLOSED":
        accent_bgr = (11, 158, 245)  # Amber
    elif detection.face_detected:
        accent_bgr = (248, 189, 56)  # Sky cyan
    else:
        accent_bgr = (148, 163, 184)  # Slate

    if detection.face_detected and detection.face_bbox is not None:
        x1, y1, x2, y2 = detection.face_bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), accent_bgr, 1, cv2.LINE_AA)

        # Draw full MediaPipe eye contours if landmarks are available.
        if detection.all_landmarks_px is not None:
            for conn_group in (
                mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE,
                mp_vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE,
            ):
                for conn in conn_group:
                    p_a = detection.all_landmarks_px[conn.start]
                    p_b = detection.all_landmarks_px[conn.end]
                    cv2.line(
                        annotated,
                        (int(round(p_a[0])), int(round(p_a[1]))),
                        (int(round(p_b[0])), int(round(p_b[1]))),
                        accent_bgr,
                        1,
                        cv2.LINE_AA,
                    )

        # Highlight the 6 EAR anchor points on each eye.
        for eye_pts in (detection.left_eye_points, detection.right_eye_points):
            if eye_pts is None:
                continue
            for px, py in eye_pts:
                cv2.circle(
                    annotated,
                    (int(round(px)), int(round(py))),
                    2,
                    (255, 255, 255),
                    -1,
                    cv2.LINE_AA,
                )

    # Top translucent HUD bar
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (width, 44), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)

    ear_text = (
        f"EAR: {smoothed_ear:.3f}"
        if smoothed_ear is not None
        else (
            f"EAR: {detection.avg_ear:.3f}"
            if detection.avg_ear is not None
            else "EAR: --"
        )
    )
    hud_text = f"{status_label}  |  {ear_text}  |  Closed: {closure_duration:.1f}s"
    cv2.putText(
        annotated,
        hud_text,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        accent_bgr if is_drowsy else (248, 250, 252),
        2 if is_drowsy else 1,
        cv2.LINE_AA,
    )

    if is_drowsy:
        cv2.rectangle(
            annotated, (0, 0), (width - 1, height - 1), (68, 68, 239), 4
        )
        banner_w = min(width - 24, 420)
        bx1 = max(12, (width - banner_w) // 2)
        by1 = max(56, height - 64)
        cv2.rectangle(
            annotated,
            (bx1, by1),
            (bx1 + banner_w, by1 + 44),
            (38, 38, 220),
            -1,
        )
        cv2.putText(
            annotated,
            "DROWSINESS WARNING: EYES CLOSED",
            (bx1 + 16, by1 + 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def probe_local_webcam(camera_index: int = 0) -> tuple[bool, str]:
    """Safely check local OpenCV webcam availability for local diagnostics."""
    cap = cv2.VideoCapture(camera_index)
    try:
        if not cap.isOpened():
            return False, f"No local camera available at index {camera_index}."
        ok, frame = cap.read()
        if not ok or frame is None:
            return False, f"Camera {camera_index} opened but returned no frame."
        h, w = frame.shape[:2]
        return True, f"Camera {camera_index} ready ({w}x{h})."
    finally:
        cap.release()
