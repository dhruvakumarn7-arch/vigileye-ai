# VigilEye AI — Driver Drowsiness Detection System

An educational, software-only **AI-Based Driver Drowsiness Detection System** built with Python, MediaPipe, OpenCV, NumPy, Pygame, SQLite, and Streamlit (`streamlit-webrtc`). The dashboard captures live webcam video directly through the user's browser, tracks facial and eye landmarks in real time, computes the **Eye Aspect Ratio (EAR)**, monitors time-based eye closure duration, triggers an audio warning when prolonged eye closure is detected, and records detection history in SQLite.

> **Important Educational Prototype Disclaimer**
> This software is an **educational computer-vision prototype**, NOT a certified driver-safety, automotive, or medical device. Eye closure metrics alone cannot reliably determine driver fitness, cognitive fatigue, microsleep onset, or road readiness (factors such as lighting, eyeglasses, head pose, camera angle, sunglasses, and frame rate also affect detection). Never rely on this application as a substitute for safe driving practices or adequate rest.

---

## Key Features

- **Browser-Based Live Webcam Streaming:** Captures video directly via browser camera permissions using WebRTC (`streamlit-webrtc`) — does not rely on server-side `cv2.VideoCapture(0)`, enabling cloud deployment.
- **Real-Time Face & Eye Landmark Detection:** Uses MediaPipe `FaceLandmarker` (Tasks API) to extract 478 3D facial landmarks and isolate 6 EAR landmarks per eye plus full eye contours.
- **Eye Aspect Ratio (EAR) Computation:** Computes pixel-space EAR using the Soukupová & Čech (2016) formula with configurable exponential smoothing.
- **Time-Based Eye Closure Monitoring:** Uses monotonic wall-clock time (`time.monotonic()`) rather than frame counts so thresholds remain accurate regardless of camera FPS.
- **Single-Shot Alert Triggering & Clean Reset:** Fires one alert per continuous prolonged eye-closure event (avoiding repeated alarm spam while eyes stay closed) and resets monitoring state as soon as eyes reopen or when no face is present beyond timeout.
- **Dual-Mode Audio Warning System:** Generates a synthesized dual-tone WAV alarm (`assets/alarm.wav`); plays via `pygame.mixer` on local hardware and via browser `<audio>` playback in web/cloud environments.
- **Persistent SQLite History & Session Analytics:** Tracks monitoring sessions, alert counts, average alert EAR, maximum closure duration, and timestamped events in SQLite (`data/drowsiness_history.db`).
- **Modern Dark-Theme Dashboard:** Includes functional **Start Monitoring**, **Stop Monitoring**, **Reset Session**, **Test Alarm Sound**, **Clear Stored History**, and live threshold controls.

---

## Project Architecture

```text
d:\python project\
├── .streamlit/
│   └── config.toml           # Dark UI theme & Streamlit server settings
├── assets/
│   ├── logo.svg              # Custom vector dashboard logo
│   └── alarm.wav             # Synthesized dual-tone alert audio (auto-generated if missing)
├── data/
│   └── drowsiness_history.db # SQLite database created at runtime
├── models/
│   └── face_landmarker.task  # MediaPipe FaceLandmarker model bundle
├── tests/                    # Automated unit & integration tests (pytest)
│   ├── test_alarm.py
│   ├── test_config.py
│   ├── test_database.py
│   ├── test_detection.py
│   ├── test_drowsiness.py
│   └── test_integration.py
├── app.py                    # Main Streamlit dashboard & WebRTC processing pipeline
├── detection.py              # MediaPipe FaceLandmarker wrapper, EAR math & frame HUD overlay
├── drowsiness.py             # Time-based drowsiness detection state machine
├── alarm.py                  # Pygame mixer & browser WAV audio warning system
├── database.py               # Thread-safe SQLite session & event storage
├── config.py                 # Thresholds, model paths, WebRTC ICE/STUN/TURN config
├── requirements.txt          # Python package dependencies
├── Dockerfile                # Production container for Google Cloud Run
└── README.md                 # Documentation, diagrams & deployment guides
```

### Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `config.py` | Centralized constants, validated `DrowsinessConfig` dataclass, landmark indices, and WebRTC STUN/TURN configuration. |
| `detection.py` | Downloads/loads `face_landmarker.task`, extracts pixel-space eye landmarks, computes EAR, and renders visual overlays (`annotate_frame`). |
| `drowsiness.py` | Thread-safe `DrowsinessMonitor` tracking smoothed EAR, continuous closure duration, single-shot alert edges, and missing-face timeouts. |
| `alarm.py` | Synthesizes WAV alert tones, manages local `pygame.mixer` playback with graceful headless fallback, and exposes base64 WAV audio for browser playback. |
| `database.py` | Thread-safe `DatabaseManager` using SQLite WAL mode for `sessions` and `detection_events`. |
| `app.py` | Dark-theme Streamlit UI, functional control buttons, `@st.fragment` live telemetry updates, WebRTC frame callback, and SQLite history viewer. |

---

## Block Diagram

```mermaid
flowchart LR
    Browser["Browser Webcam & Speaker\n(WebRTC + HTML5 Audio)"] <-->|"Video Frames / Annotated Stream"| WebRTC["app.py\nstreamlit-webrtc + Dashboard"]
    WebRTC -->|"BGR Video Frame"| Det["detection.py\nMediaPipe FaceLandmarker + EAR"]
    Det -->|"avg_ear, face_detected"| Mon["drowsiness.py\nDrowsinessMonitor State Machine"]
    Mon -->|"should_trigger_alarm"| Alm["alarm.py\nPygame Mixer + Browser WAV"]
    Mon -->|"Alert / Reopen Events"| DB["database.py\nSQLite History Store"]
    Cfg["config.py\nThresholds & ICE Config"] -.-> Det
    Cfg -.-> Mon
    Cfg -.-> Alm
    Cfg -.-> WebRTC
```

---

## Detection Logic Flowchart

```mermaid
flowchart TD
    A["Start Frame Processing"] --> B["Detect Face Landmarks (MediaPipe)"]
    B -->|"No Face Detected"| C{"Missing >= No-Face Timeout?"}
    C -->|"Yes"| D["Reset Closure Timer & Set Status: NO_FACE"]
    C -->|"No"| E["Pause Closure Timer & Set Status: NO_FACE"]
    B -->|"Face Found"| F["Extract 6 Landmarks per Eye & Compute Avg EAR"]
    F --> G["Apply EMA Smoothing"]
    G --> H{"Smoothed EAR < EAR Threshold?"}
    H -->|"No (Eyes Open)"| I{"Was Alert Active?"}
    I -->|"Yes"| J["Log EYE_REOPENED & Reset Closure State"]
    I -->|"No"| K["Reset Closure Timer & Set Status: AWAKE"]
    H -->|"Yes (Eyes Closed)"| L["Update Elapsed Closure Duration"]
    L --> M{"Duration >= Drowsy Threshold?"}
    M -->|"No"| N["Status: EYES_CLOSED"]
    M -->|"Yes"| O["Status: DROWSY"]
    O --> P{"Alert Already Fired for This Event?"}
    P -->|"No"| Q["Fire Audio Alarm + Increment Counter + Log DROWSINESS_ALERT"]
    P -->|"Yes"| R["Keep DROWSY Indicator Active (Suppress Repeat Trigger)"]
```

### Eye Aspect Ratio (EAR) Formula

For 6 landmarks ordered around each eye as $[p_1, p_2, p_3, p_4, p_5, p_6]$ (corners $p_1, p_4$ and vertical eyelid pairs $(p_2, p_6)$ and $(p_3, p_5)$):

$$\text{EAR} = \frac{\lVert p_2 - p_6 \rVert + \lVert p_3 - p_5 \rVert}{2 \cdot \lVert p_1 - p_4 \rVert}$$

- **Right Eye Indices:** `(33, 160, 158, 133, 153, 144)`
- **Left Eye Indices:** `(362, 385, 387, 263, 373, 380)`

---

## Local Installation & Execution

### 1. Prerequisites
- Python 3.11 – 3.13
- A working webcam and modern browser (Chrome, Edge, or Firefox recommended)

### 2. Setup Virtual Environment & Dependencies

```powershell
# Clone or open the project directory
cd "d:\python project"

# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install required packages
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run Automated Tests

```powershell
pytest -v
```

### 4. Run the Application Locally

```powershell
streamlit run app.py
```

Open the URL printed in your terminal (typically `http://localhost:8501`), click **Start Monitoring**, and allow browser camera permissions when prompted.

> **Note on Browser Audio & Camera Permissions:**
> Web browsers allow `getUserMedia()` camera access on `http://localhost` and any `https://` origin. If deploying remotely, you must access the app over `https://` (provided automatically by Google Cloud Run).

---

## GitHub Deployment Preparation

1. Initialize Git and push to your repository:

```bash
git init
git add .
git commit -m "Initial commit: VigilEye AI Driver Drowsiness Detection System"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

---

## Google Cloud Run Deployment

The included `Dockerfile` packages the Streamlit app, headless system libraries (`libgl1`, `libglib2.0-0`), dummy SDL audio configuration (`SDL_AUDIODRIVER=dummy`), and pre-downloads `models/face_landmarker.task` so cold starts do not wait on external model downloads.

### Option A: Deploy Directly from Source (Recommended)

```bash
# 1. Authenticate and set your GCP project
gcloud auth login
gcloud config set project YOUR_GCP_PROJECT_ID

# 2. Enable Cloud Run and Cloud Build APIs
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# 3. Deploy to Cloud Run (allocates 2 vCPU / 2 GiB RAM for smooth real-time CV + WebRTC)
gcloud run deploy driver-drowsiness-app \
  --source . \
  --region us-central1 \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --session-affinity \
  --concurrency 10 \
  --timeout 3600
```

### Option B: Build & Deploy via Container Registry

```bash
docker build -t gcr.io/YOUR_GCP_PROJECT_ID/driver-drowsiness-app:latest .
docker push gcr.io/YOUR_GCP_PROJECT_ID/driver-drowsiness-app:latest

gcloud run deploy driver-drowsiness-app \
  --image gcr.io/YOUR_GCP_PROJECT_ID/driver-drowsiness-app:latest \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --session-affinity \
  --concurrency 10 \
  --timeout 3600
```

### Cloud WebRTC Notes (STUN / TURN)
- By default, `config.py` configures Google's public STUN servers (`stun:stun.l.google.com:19302`).
- If users connect from strict corporate or university firewalls that block direct UDP NAT traversal, supply a TURN server via Cloud Run environment variables:
  - `WEBRTC_TURN_URL` (e.g. `turn:your-turn-host:3478`)
  - `WEBRTC_TURN_USERNAME`
  - `WEBRTC_TURN_CREDENTIAL`
- Enable `--session-affinity` on Cloud Run so WebRTC signaling and media stay pinned to the same container instance during a live monitoring session.

---

## Known Limitations

- **Not a Certified Safety System:** This prototype evaluates only 2D/projected Eye Aspect Ratio heuristics and cannot detect microsleep with open eyes, cognitive distraction, alcohol/medication impairment, or medical emergencies.
- **Environmental Sensitivity:** Poor lighting, strong backlighting, heavy eyewear glare, extreme head rotation, or occlusions can degrade landmark accuracy.
- **Network Latency on Cloud Run:** Real-time WebRTC video processing requires stable internet bandwidth; high packet loss or strict NAT without a TURN server may stall video frames.
