"""Main Streamlit dashboard for the AI Driver Drowsiness Detection System."""

from __future__ import annotations

import base64
import html
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import av
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from alarm import AlarmManager
from config import (
    APP_SHORT_NAME,
    APP_SUBTITLE,
    APP_TITLE,
    APP_VERSION,
    DEFAULT_ALARM_COOLDOWN_SECONDS,
    DEFAULT_DROWSY_DURATION_SECONDS,
    DEFAULT_EAR_THRESHOLD,
    EDUCATIONAL_DISCLAIMER,
    LOGO_PATH,
    MAX_DROWSY_DURATION_SECONDS,
    MAX_EAR_THRESHOLD,
    MAX_HISTORY_ROWS,
    MIN_DROWSY_DURATION_SECONDS,
    MIN_EAR_THRESHOLD,
    UI_REFRESH_INTERVAL_SECONDS,
    DrowsinessConfig,
    ensure_directories,
    get_rtc_configuration,
)
from database import (
    EVENT_DROWSINESS_ALERT,
    EVENT_EYE_REOPENED,
    DatabaseManager,
)
from detection import FaceEyeDetector, annotate_frame
from drowsiness import (
    STATUS_AWAKE,
    STATUS_DROWSY,
    STATUS_EYES_CLOSED,
    STATUS_IDLE,
    STATUS_NO_FACE,
    DrowsinessMonitor,
    DrowsinessStatus,
)

LOGGER = logging.getLogger(__name__)


class MonitoringRuntime:
    """Thread-safe per-user runtime container shared between UI and WebRTC threads."""

    def __init__(self, db: DatabaseManager) -> None:
        self._lock = threading.Lock()
        self.db = db
        self.monitor = DrowsinessMonitor(DrowsinessConfig())
        self.alarm = AlarmManager(
            cooldown_seconds=DEFAULT_ALARM_COOLDOWN_SECONDS,
            enable_pygame=True,
        )
        self._active: bool = False
        self._session_id: str | None = None
        self._session_start_monotonic: float | None = None
        self._accumulated_seconds: float = 0.0
        self.show_overlay: bool = True
        self.pygame_audio_enabled: bool = True
        self.browser_audio_enabled: bool = True
        self.last_error: str | None = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def session_id(self) -> str | None:
        with self._lock:
            return self._session_id

    def start_monitoring(self) -> str:
        """Start or resume monitoring and ensure an active SQLite session."""
        with self._lock:
            sid = self._session_id
            if not self._active:
                self._active = True
                self._session_start_monotonic = time.monotonic()
            self.last_error = None
        if sid:
            self.db.ensure_session(sid)
        else:
            sid = self.db.start_session()
            with self._lock:
                self._session_id = sid
        return sid

    def stop_monitoring(self) -> None:
        """Pause/stop monitoring and close the active session cleanly."""
        with self._lock:
            if self._active and self._session_start_monotonic is not None:
                self._accumulated_seconds += (
                    time.monotonic() - self._session_start_monotonic
                )
            self._active = False
            self._session_start_monotonic = None
            sid = self._session_id
        self.alarm.stop_alarm()
        self.monitor.reset(reset_alerts=False)
        if sid:
            self.db.end_session(sid, status="stopped")

    def reset_session(self) -> str:
        """Reset counters, timer, detector state, and begin a new session."""
        with self._lock:
            old_sid = self._session_id
            was_active = self._active
            self._accumulated_seconds = 0.0
            self._session_start_monotonic = (
                time.monotonic() if was_active else None
            )
            self.last_error = None
        if old_sid:
            self.db.end_session(old_sid, status="reset")
        self.monitor.reset(reset_alerts=True)
        self.alarm.reset_state()
        new_sid = self.db.start_session()
        with self._lock:
            self._session_id = new_sid
        return new_sid

    def clear_history(self) -> None:
        """Clear all stored history and keep active session consistent."""
        self.db.clear_all_history()
        self.monitor.reset(reset_alerts=True)
        self.alarm.reset_state()
        with self._lock:
            was_active = self._active
            self._accumulated_seconds = 0.0
            self._session_start_monotonic = (
                time.monotonic() if was_active else None
            )
            self._session_id = None
        if was_active:
            new_sid = self.db.start_session()
            with self._lock:
                self._session_id = new_sid

    def get_elapsed_seconds(self) -> float:
        """Return total active monitoring duration for the current session."""
        with self._lock:
            total = self._accumulated_seconds
            if self._active and self._session_start_monotonic is not None:
                total += time.monotonic() - self._session_start_monotonic
            return max(0.0, total)

    def update_settings(
        self,
        ear_threshold: float,
        drowsy_duration: float,
        alarm_cooldown: float,
        show_overlay: bool,
        pygame_audio: bool,
        browser_audio: bool,
    ) -> None:
        """Apply live threshold and audio settings safely."""
        self.monitor.update_config(
            DrowsinessConfig(
                ear_threshold=ear_threshold,
                drowsy_duration_seconds=drowsy_duration,
                alarm_cooldown_seconds=alarm_cooldown,
            )
        )
        with self._lock:
            self.show_overlay = show_overlay
            self.pygame_audio_enabled = pygame_audio
            self.browser_audio_enabled = browser_audio
        self.alarm.cooldown_seconds = max(0.0, float(alarm_cooldown))


@st.cache_resource(on_release=lambda detector: detector.close())
def get_shared_detector() -> FaceEyeDetector:
    """Cache one MediaPipe FaceLandmarker across reruns to conserve memory."""
    return FaceEyeDetector(use_video_mode=False)


@st.cache_resource
def get_shared_database() -> DatabaseManager:
    """Return the thread-safe SQLite database manager."""
    ensure_directories()
    return DatabaseManager()


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def _format_timestamp(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return iso_str


def _load_logo_data_uri(path: Path = LOGO_PATH) -> str:
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1380px;
        }
        .header-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 1rem 1.35rem;
            border-radius: 16px;
            background: linear-gradient(135deg, #0F172A 0%, #111C33 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            margin-bottom: 1rem;
        }
        .brand-left {
            display: flex;
            align-items: center;
            gap: 1rem;
        }
        .brand-logo {
            width: 52px;
            height: 52px;
            border-radius: 12px;
        }
        .brand-title {
            margin: 0;
            font-size: 1.5rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.02em;
        }
        .brand-subtitle {
            margin: 0.15rem 0 0 0;
            font-size: 0.9rem;
            color: #94A3B8;
        }
        .version-pill {
            font-size: 0.78rem;
            font-weight: 600;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            white-space: nowrap;
        }
        .status-card {
            padding: 1rem 1.15rem;
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.2);
            background: #111827;
            margin-bottom: 0.85rem;
        }
        .status-awake {
            border-color: rgba(16, 185, 129, 0.45);
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), #111827);
        }
        .status-closing {
            border-color: rgba(245, 158, 11, 0.55);
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.16), #111827);
        }
        .status-drowsy {
            border-color: rgba(239, 68, 68, 0.85);
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.26), #1F1218);
            box-shadow: 0 0 22px rgba(239, 68, 68, 0.25);
        }
        .status-idle {
            border-color: rgba(148, 163, 184, 0.28);
            background: #111827;
        }
        .status-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            margin-bottom: 0.25rem;
        }
        .status-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .status-desc {
            font-size: 0.86rem;
            color: #CBD5E1;
            margin-top: 0.25rem;
        }
        .metric-card {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        .metric-title {
            font-size: 0.78rem;
            color: #94A3B8;
            margin-bottom: 0.2rem;
        }
        .metric-num {
            font-size: 1.45rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .disclaimer-box {
            margin-top: 1.2rem;
            padding: 0.85rem 1.1rem;
            border-radius: 12px;
            background: rgba(245, 158, 11, 0.08);
            border: 1px solid rgba(245, 158, 11, 0.35);
            color: #FDE68A;
            font-size: 0.84rem;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _play_browser_audio_hidden(wav_b64: str, event_id: int) -> None:
    """Inject a zero-height HTML5 audio element to play alert audio in the browser."""
    safe_b64 = html.escape(wav_b64, quote=True)
    components.html(
        f"""
        <audio autoplay data-event-id="{event_id}" style="display:none;">
            <source src="data:audio/wav;base64,{safe_b64}" type="audio/wav" />
        </audio>
        """,
        height=0,
    )


def _build_video_callback(
    runtime: MonitoringRuntime,
    detector: FaceEyeDetector,
    db: DatabaseManager,
):
    """Create the WebRTC video frame callback without referencing Streamlit globals."""

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        try:
            img_bgr = frame.to_ndarray(format="bgr24")
            if not runtime.active:
                return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")

            detection = detector.detect(img_bgr)
            status = runtime.monitor.update(
                ear=detection.avg_ear,
                face_detected=detection.face_detected,
                timestamp=time.monotonic(),
            )
            sid = runtime.session_id

            if status.should_trigger_alarm:
                runtime.alarm.trigger_alarm(
                    play_local_audio=runtime.pygame_audio_enabled
                )
                if sid:
                    db.log_event(
                        session_id=sid,
                        event_type=EVENT_DROWSINESS_ALERT,
                        ear_value=status.smoothed_ear,
                        closure_duration=status.closure_duration,
                        message=(
                            f"Prolonged eye closure ({status.closure_duration:.2f}s) "
                            f"below EAR threshold."
                        ),
                    )
            elif status.event_reopened and sid:
                db.log_event(
                    session_id=sid,
                    event_type=EVENT_EYE_REOPENED,
                    ear_value=status.smoothed_ear,
                    closure_duration=status.previous_closure_duration,
                    message=(
                        f"Eyes reopened after {status.previous_closure_duration:.2f}s."
                    ),
                )

            if runtime.show_overlay:
                annotated = annotate_frame(
                    img_bgr,
                    detection,
                    status_label=status.status,
                    smoothed_ear=status.smoothed_ear,
                    closure_duration=status.closure_duration,
                    is_drowsy=status.is_drowsy,
                )
                return av.VideoFrame.from_ndarray(annotated, format="bgr24")

            return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")
        except Exception as exc:
            LOGGER.exception("Video frame processing error: %s", exc)
            runtime.last_error = str(exc)
            return frame

    return video_frame_callback


def _render_status_panel(runtime: MonitoringRuntime, db: DatabaseManager) -> None:
    """Render live monitoring telemetry, drowsiness indicator, and metrics."""
    snap: DrowsinessStatus = runtime.monitor.get_snapshot()
    is_active = runtime.active
    elapsed = runtime.get_elapsed_seconds()
    cfg = runtime.monitor.config

    if not is_active:
        css_class = "status-idle"
        mon_label = "Monitoring Stopped"
        drowsy_label = "Standby — Press Start Monitoring"
        drowsy_desc = "Browser camera feed is paused until monitoring starts."
    elif snap.status == STATUS_DROWSY:
        css_class = "status-drowsy"
        mon_label = "Monitoring Active — ALERT"
        drowsy_label = "DROWSINESS WARNING DETECTED"
        drowsy_desc = (
            f"Eyes closed for {snap.closure_duration:.1f}s "
            f"(threshold: {cfg.drowsy_duration_seconds:.1f}s). Audio warning active."
        )
    elif snap.status == STATUS_EYES_CLOSED:
        css_class = "status-closing"
        mon_label = "Monitoring Active"
        drowsy_label = "Eyes Closed — Monitoring Duration"
        drowsy_desc = (
            f"Closure timer: {snap.closure_duration:.1f}s / "
            f"{cfg.drowsy_duration_seconds:.1f}s"
        )
    elif snap.status == STATUS_NO_FACE:
        css_class = "status-idle"
        mon_label = "Monitoring Active"
        drowsy_label = "No Face Detected"
        drowsy_desc = "Center your face in front of the webcam with adequate lighting."
    elif snap.status == STATUS_AWAKE:
        css_class = "status-awake"
        mon_label = "Monitoring Active"
        drowsy_label = "Alert / Eyes Open"
        drowsy_desc = "Eye Aspect Ratio is above the drowsiness threshold."
    else:
        css_class = "status-idle"
        mon_label = "Monitoring Active"
        drowsy_label = "Initializing Camera Stream..."
        drowsy_desc = "Waiting for incoming browser webcam video frames."

    st.markdown(
        f"""
        <div class="status-card {css_class}">
            <div class="status-label">Current Monitoring Status</div>
            <div class="status-value">{html.escape(mon_label)}</div>
            <div class="status-desc"><strong>Indicator:</strong> {html.escape(drowsy_label)}<br>{html.escape(drowsy_desc)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ear_display = (
        f"{snap.smoothed_ear:.3f}" if snap.smoothed_ear is not None else "--"
    )
    closure_ratio = min(
        1.0,
        snap.closure_duration / max(0.1, cfg.drowsy_duration_seconds),
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Eye Aspect Ratio (EAR)</div>
                <div class="metric-num">{ear_display}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Total Alert Counter</div>
                <div class="metric-num">{snap.alert_count}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c3, c4 = st.columns(2)
    with c3:
        st.markdown(
            f"""
            <div class="metric-card" style="margin-top:0.65rem;">
                <div class="metric-title">Session Duration</div>
                <div class="metric-num">{_format_duration(elapsed)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card" style="margin-top:0.65rem;">
                <div class="metric-title">Eye Closure Timer</div>
                <div class="metric-num">{snap.closure_duration:.1f}s</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.progress(
        closure_ratio,
        text=(
            f"Closure Progress: {snap.closure_duration:.1f}s / "
            f"{cfg.drowsy_duration_seconds:.1f}s (EAR threshold: {cfg.ear_threshold:.2f})"
        ),
    )

    if runtime.last_error:
        st.warning(f"Frame processing warning: {runtime.last_error}")

    # Trigger browser-side audio alert whenever a new alarm event ID occurs.
    current_alarm_id = runtime.alarm.last_event_id
    last_played_id = st.session_state.get("last_played_browser_alarm_id", 0)
    if current_alarm_id > last_played_id:
        st.session_state["last_played_browser_alarm_id"] = current_alarm_id
        if runtime.browser_audio_enabled:
            _play_browser_audio_hidden(
                runtime.alarm.get_wav_base64(), current_alarm_id
            )

    sid = runtime.session_id
    if sid:
        stats = db.get_session_stats(sid)
        avg_ear = (
            f"{stats['avg_alert_ear']:.3f}"
            if stats["avg_alert_ear"] is not None
            else "--"
        )
        st.caption(
            f"Session `{sid}` • Stored Alerts: {stats['total_alerts']} • "
            f"Max Closure: {stats['max_closure_duration']:.2f}s • "
            f"Avg Alert EAR: {avg_ear}"
        )


def _render_history_section(runtime: MonitoringRuntime, db: DatabaseManager) -> None:
    """Render SQLite detection event history and overall statistics."""
    st.subheader("Detection Event History & Session Statistics")

    overall = db.get_overall_stats()
    m1, m2, m3 = st.columns(3)
    m1.metric("Recorded Sessions", overall["total_sessions"])
    m2.metric("Cumulative Alerts", overall["total_alerts"])
    m3.metric("Total Logged Events", overall["total_events"])

    f1, f2, f3 = st.columns([2, 2, 1])
    with f1:
        scope = st.radio(
            "History Scope",
            options=["Current Session", "All Sessions"],
            horizontal=True,
            key="history_scope",
        )
    with f2:
        alerts_only = st.checkbox(
            "Show Drowsiness Alerts Only",
            value=False,
            key="history_alerts_only",
        )
    with f3:
        if st.button(
            "Clear Stored History",
            use_container_width=True,
            key="clear_history_btn",
        ):
            runtime.clear_history()
            st.toast("Stored detection history cleared.")
            st.rerun()

    target_sid = runtime.session_id if scope == "Current Session" else None
    events = db.get_recent_events(
        limit=MAX_HISTORY_ROWS,
        session_id=target_sid,
        alerts_only=alerts_only,
    )

    if not events:
        st.info("No detection events recorded yet for this filter.")
        return

    df = pd.DataFrame(events)
    df["timestamp"] = df["timestamp"].apply(_format_timestamp)
    df = df.rename(
        columns={
            "id": "ID",
            "session_id": "Session",
            "timestamp": "Timestamp",
            "event_type": "Event Type",
            "ear_value": "EAR",
            "closure_duration": "Closure (s)",
            "message": "Details",
        }
    )
    st.dataframe(
        df[["Timestamp", "Session", "Event Type", "EAR", "Closure (s)", "Details"]],
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    """Entry point for the Streamlit dashboard application."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="👁️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    db = get_shared_database()
    try:
        detector = get_shared_detector()
    except Exception as exc:
        st.error(
            f"Failed to load MediaPipe FaceLandmarker model: {exc}. "
            "Check network access or model path configuration."
        )
        st.stop()

    if "runtime" not in st.session_state:
        st.session_state["runtime"] = MonitoringRuntime(db=db)
    if "desired_playing_state" not in st.session_state:
        st.session_state["desired_playing_state"] = False
    if "last_played_browser_alarm_id" not in st.session_state:
        st.session_state["last_played_browser_alarm_id"] = 0
    if "webrtc_prev_playing" not in st.session_state:
        st.session_state["webrtc_prev_playing"] = False

    runtime: MonitoringRuntime = st.session_state["runtime"]

    # Sidebar: Thresholds & Audio Configuration
    with st.sidebar:
        st.header("Detection Settings")
        ear_threshold = st.slider(
            "EAR Threshold",
            min_value=MIN_EAR_THRESHOLD,
            max_value=MAX_EAR_THRESHOLD,
            value=DEFAULT_EAR_THRESHOLD,
            step=0.01,
            help="Eye Aspect Ratio below this value counts as closed eyes.",
        )
        drowsy_duration = st.slider(
            "Eye Closure Threshold (seconds)",
            min_value=MIN_DROWSY_DURATION_SECONDS,
            max_value=MAX_DROWSY_DURATION_SECONDS,
            value=DEFAULT_DROWSY_DURATION_SECONDS,
            step=0.1,
            help="Continuous closed-eye duration required to trigger an alert.",
        )
        alarm_cooldown = st.slider(
            "Alarm Cooldown (seconds)",
            min_value=1.0,
            max_value=10.0,
            value=DEFAULT_ALARM_COOLDOWN_SECONDS,
            step=0.5,
            help="Minimum spacing between distinct alarm triggers.",
        )

        st.divider()
        st.header("Audio & Overlay")
        browser_audio = st.toggle(
            "Browser Audio Warning",
            value=True,
            help="Play alert tones directly in your browser (works locally & on Cloud Run).",
        )
        pygame_audio = st.toggle(
            "Local Pygame Mixer Audio",
            value=runtime.alarm.pygame_available,
            disabled=not runtime.alarm.pygame_available,
            help="Play alarm via Pygame audio mixer when local audio hardware is present.",
        )
        if not runtime.alarm.pygame_available:
            st.caption(
                "Pygame mixer running in headless/fallback mode "
                "(expected on cloud containers without sound hardware)."
            )
        show_overlay = st.toggle(
            "Show Eye Landmark Overlay",
            value=True,
        )

        runtime.update_settings(
            ear_threshold=ear_threshold,
            drowsy_duration=drowsy_duration,
            alarm_cooldown=alarm_cooldown,
            show_overlay=show_overlay,
            pygame_audio=pygame_audio,
            browser_audio=browser_audio,
        )

        st.divider()
        st.caption(EDUCATIONAL_DISCLAIMER)

    # Top Header Bar with Logo and Title
    logo_uri = _load_logo_data_uri()
    logo_img = (
        f'<img src="{logo_uri}" class="brand-logo" alt="VigilEye AI Logo" />'
        if logo_uri
        else ""
    )
    st.markdown(
        f"""
        <div class="header-bar">
            <div class="brand-left">
                {logo_img}
                <div>
                    <h1 class="brand-title">{html.escape(APP_SHORT_NAME)} — Driver Drowsiness Detection</h1>
                    <p class="brand-subtitle">{html.escape(APP_SUBTITLE)}</p>
                </div>
            </div>
            <div class="version-pill">v{html.escape(APP_VERSION)} • Browser WebRTC</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Primary Functional Action Buttons
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button(
            "▶ Start Monitoring",
            type="primary",
            use_container_width=True,
            disabled=runtime.active,
        ):
            runtime.start_monitoring()
            st.session_state["desired_playing_state"] = True
            st.rerun()
    with b2:
        if st.button(
            "⏹ Stop Monitoring",
            use_container_width=True,
            disabled=not runtime.active,
        ):
            runtime.stop_monitoring()
            st.session_state["desired_playing_state"] = False
            st.rerun()
    with b3:
        if st.button(
            "🔄 Reset Session",
            use_container_width=True,
        ):
            runtime.reset_session()
            st.session_state["last_played_browser_alarm_id"] = 0
            st.toast("Session reset.")
            st.rerun()
    with b4:
        if st.button(
            "🔊 Test Alarm Sound",
            use_container_width=True,
        ):
            fired = runtime.alarm.trigger_alarm(
                play_local_audio=runtime.pygame_audio_enabled,
                force=True,
            )
            if fired and runtime.browser_audio_enabled:
                st.session_state["last_played_browser_alarm_id"] = (
                    runtime.alarm.last_event_id
                )
                _play_browser_audio_hidden(
                    runtime.alarm.get_wav_base64(),
                    runtime.alarm.last_event_id,
                )
            st.toast("Alarm test signal triggered.")

    # Main Two-Column Dashboard
    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    def on_webrtc_change() -> None:
        ctx = st.session_state.get("drowsiness_webrtc")
        if ctx is None:
            return
        prev_playing = st.session_state.get("webrtc_prev_playing", False)
        now_playing = bool(ctx.state.playing)
        st.session_state["webrtc_prev_playing"] = now_playing

        if now_playing and not runtime.active:
            runtime.start_monitoring()
            st.session_state["desired_playing_state"] = True
        elif prev_playing and not now_playing and not ctx.state.signalling:
            runtime.stop_monitoring()
            st.session_state["desired_playing_state"] = False

    with left_col:
        st.subheader("Live Browser Webcam Feed")
        webrtc_ctx = webrtc_streamer(
            key="drowsiness_webrtc",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=get_rtc_configuration(),
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 640},
                    "height": {"ideal": 480},
                    "frameRate": {"ideal": 24},
                },
                "audio": False,
            },
            video_frame_callback=_build_video_callback(runtime, detector, db),
            desired_playing_state=st.session_state["desired_playing_state"],
            async_processing=True,
            on_change=on_webrtc_change,
        )
        if not webrtc_ctx.state.playing:
            st.caption(
                "Click **Start Monitoring** above (or **START** in the camera widget) "
                "and allow browser camera permissions. Cloud deployments require HTTPS "
                "(automatically provided by Google Cloud Run)."
            )

    with right_col:
        st.subheader("Live Telemetry & Alerts")

        @st.fragment(run_every=UI_REFRESH_INTERVAL_SECONDS)
        def live_telemetry_fragment() -> None:
            _render_status_panel(runtime, db)

        live_telemetry_fragment()

    st.divider()

    @st.fragment(run_every=1.5)
    def live_history_fragment() -> None:
        _render_history_section(runtime, db)

    live_history_fragment()

    st.markdown(
        f'<div class="disclaimer-box"><strong>Important Limitation Notice:</strong> '
        f"{html.escape(EDUCATIONAL_DISCLAIMER)}</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
