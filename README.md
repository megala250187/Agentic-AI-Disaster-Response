# DisasterResponseAI — Chennai Urban Flood Assessment & Response MVP

An integrated, modular, security-first **Agentic AI-Powered Disaster Assessment and Emergency Response System** focused on **urban flooding in Chennai, Tamil Nadu, India** (`13.0827° N, 80.2707° E`, `EPSG:32644`).

> **Transparency & Simulation Notice:**
> - **NavIC Telemetry:** Uses a signed JSON telemetry simulator (`signed_json_sim`) with HMAC-SHA256 + replay protection, alongside a modular NMEA 0183 (`$GI`/`$GN`) parser ready for future physical receiver integration. Simulated telemetry is clearly labeled and does **not** claim live NavIC hardware validation.
> - **Object Detection & Visual Cues:** Uses lightweight Ultralytics `yolov8n.pt` (for people and vehicles/watercraft when weights are available) plus OpenCV HSV/edge flood-surface heuristics. When model weights/network are unavailable or demo mode is toggled, results are clearly labeled **SIMULATED**. Object detection alone does not diagnose certified structural integrity.
> - **Sample Scenario Data:** Flood polygons and initial Chennai emergency staging units represent sample demonstration data.

---

## Architecture Overview

- **Backend API (`backend/app/main.py`):** FastAPI + SQLite (WAL mode) + `PyJWT` RBAC + `scrypt` password hashing.
- **Vision & Video (`backend/app/vision/`):** Secure JPG/JPEG/PNG and OpenCV MP4/AVI/MOV ingestion, YOLOv8n inference with demo fallback, OpenCV visual flood heuristics.
- **NavIC & Georeferencing (`backend/app/navic/`, `backend/app/georef/`, `backend/app/security/`):** HMAC-SHA256 signed telemetry envelopes, nonce/timestamp replay window, kinematic spoof checks, `PyProj` UTM Zone 44N (`EPSG:32644`) ray-ground projection with uncertainty radius.
- **Open-Source GIS (`backend/app/gis/`):** Shapely flood-zone containment, `NetworkX` + `OSMnx` flood-aware routing (cached GraphML or real-coordinate Chennai arterial fallback), GeoJSON & CSV exports. Zero Google Maps APIs.
- **5 Coordinated Agents (`backend/app/agents/`):**
  1. Image Assessment Agent
  2. Damage Analysis Agent (Gemini API with deterministic rule-based fallback)
  3. GIS Context Agent
  4. Emergency Prioritisation Agent (Gemini API with deterministic rule-based fallback)
  5. Resource Allocation Agent (locked in `PENDING_APPROVAL` until Human-in-the-Loop operator sign-off)
- **Dashboards (`frontend/web/` & `frontend/streamlit_app.py`):**
  - Primary integrated **Leaflet + OpenStreetMap Web Dashboard** served at `http://127.0.0.1:8000/`.
  - Preserved Phase 1 **Streamlit Vision MVP Dashboard**.

---

## Setup & Installation

```powershell
# 1. Create and activate virtual environment (Python 3.11+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install project and dev dependencies
pip install -e ".[dev]"

# 3. Configure environment variables (optional; keep .env out of Git)
Copy-Item .env.example .env
# Edit .env to set GEMINI_API_KEY (leave blank to run deterministic rule-based fallback)
```

---

## Running the Integrated Web Application

```powershell
# Validate and build frontend static bundle (frontend/dist)
.\.venv\Scripts\python.exe backend\scripts\build_frontend.py

# Start the integrated FastAPI + Leaflet Web Dashboard
.\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000/`** in your browser (API docs at `http://127.0.0.1:8000/docs`).

### Development Demo Login Credentials (Non-Production Only)
In `APP_ENV=development`, two demo accounts are seeded automatically when `users` is empty:
- **Operator:** `operator` / `ChennaiOp!2026`
- **Coordinator:** `coordinator` / `ChennaiCoord!2026`

Sign in from the top bar of the dashboard to approve/reject HITL dispatch proposals.

### Optional: Run Preserved Phase 1 Streamlit Vision UI
```powershell
.\.venv\Scripts\streamlit.exe run frontend\streamlit_app.py
```

---

## Running Tests & Linter

```powershell
# Lint check
.\.venv\Scripts\ruff.exe check backend frontend\streamlit_app.py backend\scripts\build_frontend.py

# Full backend & integration test suite
.\.venv\Scripts\pytest.exe -v
```
