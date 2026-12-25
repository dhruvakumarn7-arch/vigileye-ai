"""Unit and integration tests for face/eye detection and EAR computation."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from detection import (
    DetectionResult,
    FaceEyeDetector,
    annotate_frame,
    compute_eye_aspect_ratio,
    ensure_face_landmarker_model,
)


def test_compute_ear_open_vs_closed_and_degenerate() -> None:
    open_eye = np.array(
        [
            [0.0, 0.0],
            [10.0, 6.0],
            [20.0, 6.0],
            [30.0, 0.0],
            [20.0, -6.0],
            [10.0, -6.0],
        ]
    )
    closed_eye = np.array(
        [
            [0.0, 0.0],
            [10.0, 1.0],
            [20.0, 1.0],
            [30.0, 0.0],
            [20.0, -1.0],
            [10.0, -1.0],
        ]
    )
    degenerate_eye = np.zeros((6, 2))

    ear_open = compute_eye_aspect_ratio(open_eye)
    ear_closed = compute_eye_aspect_ratio(closed_eye)

    assert ear_open > 0.35
    assert ear_closed < 0.10
    assert compute_eye_aspect_ratio(degenerate_eye) == 0.0

    with pytest.raises(ValueError):
        compute_eye_aspect_ratio(np.zeros((4, 2)))


@pytest.fixture(scope="module")
def real_detector():
    model_path = ensure_face_landmarker_model()
    assert model_path.exists()
    assert model_path.stat().st_size > 100_000
    with FaceEyeDetector(model_path=model_path) as detector:
        yield detector


def test_face_eye_detector_runs_real_model_on_blank_frame(real_detector) -> None:
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = real_detector.detect(blank)
    assert result.face_detected is False
    assert result.avg_ear is None

    annotated = annotate_frame(
        blank,
        result,
        status_label="NO_FACE",
        smoothed_ear=None,
        closure_duration=0.0,
        is_drowsy=False,
    )
    assert annotated.shape == blank.shape


def test_face_eye_detector_landmark_extraction_and_annotation(monkeypatch) -> None:
    model_path = ensure_face_landmarker_model()
    fake_landmarker = MagicMock()
    monkeypatch.setattr(
        "detection.mp_vision.FaceLandmarker.create_from_options",
        lambda opts: fake_landmarker,
    )
    with FaceEyeDetector(model_path=model_path) as detector:
        # Build 478 synthetic landmarks with explicit open-eye coordinates
        landmarks = [
            SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)
        ]
        # Right eye indices: (33, 160, 158, 133, 153, 144)
        landmarks[33] = SimpleNamespace(x=0.30, y=0.40, z=0.0)
        landmarks[160] = SimpleNamespace(x=0.33, y=0.37, z=0.0)
        landmarks[158] = SimpleNamespace(x=0.37, y=0.37, z=0.0)
        landmarks[133] = SimpleNamespace(x=0.40, y=0.40, z=0.0)
        landmarks[153] = SimpleNamespace(x=0.37, y=0.43, z=0.0)
        landmarks[144] = SimpleNamespace(x=0.33, y=0.43, z=0.0)

        # Left eye indices: (362, 385, 387, 263, 373, 380)
        landmarks[362] = SimpleNamespace(x=0.60, y=0.40, z=0.0)
        landmarks[385] = SimpleNamespace(x=0.63, y=0.37, z=0.0)
        landmarks[387] = SimpleNamespace(x=0.67, y=0.37, z=0.0)
        landmarks[263] = SimpleNamespace(x=0.70, y=0.40, z=0.0)
        landmarks[373] = SimpleNamespace(x=0.67, y=0.43, z=0.0)
        landmarks[380] = SimpleNamespace(x=0.63, y=0.43, z=0.0)

        fake_landmarker.detect.return_value = SimpleNamespace(
            face_landmarks=[landmarks]
        )

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = detector.detect(frame)
        assert res.face_detected is True
        assert res.avg_ear is not None and res.avg_ear > 0.35
        assert res.face_bbox is not None

        annotated = annotate_frame(
            frame,
            res,
            status_label="DROWSY",
            smoothed_ear=0.15,
            closure_duration=2.4,
            is_drowsy=True,
        )
        assert annotated.shape == frame.shape


def test_detector_rejects_empty_frame(real_detector) -> None:
    with pytest.raises(ValueError):
        real_detector.detect(np.array([]))


def test_probe_local_webcam_handles_unavailable_and_ready(monkeypatch) -> None:
    from detection import probe_local_webcam

    class FakeCapFail:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    monkeypatch.setattr("detection.cv2.VideoCapture", lambda idx: FakeCapFail())
    ok, msg = probe_local_webcam(0)
    assert ok is False
    assert "No local camera" in msg

    class FakeCapOk:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setattr("detection.cv2.VideoCapture", lambda idx: FakeCapOk())
    ok2, msg2 = probe_local_webcam(0)
    assert ok2 is True
    assert "640x480" in msg2

