# VIGILANT AI — Intrusion Detection System

Modular, demo-ready intrusion detection built with Python, FastAPI, YOLOv8, and a real-time WebSocket dashboard.

## Architecture

```
vigilant/
  ai/                 # Person detection and frame annotation
  backend/            # FastAPI app, REST routes, WebSocket endpoint
  config/             # Central configuration
  frontend/           # Dashboard HTML, CSS, and JavaScript
  models/             # Shared Pydantic schemas
  services/           # Alerts, snapshots, notifications, detection orchestration
  utilities/          # Logging, camera, image helpers
data/
  logs/               # Structured JSON alerts and system logs
  snapshots/          # Evidence images
run_vigilant.py       # Application entry point
```

Each folder has a single responsibility, which keeps the system easy to explain in a viva and straightforward for new developers.

## Features

- Real-time person detection with YOLOv8
- WebSocket live feed and alert updates
- REST APIs for health, detection control, alerts, and snapshots
- Evidence snapshot capture on intrusion
- Structured JSON alert logs
- Dark-themed responsive dashboard with green accents

## Quick Start

```bash
pip install -r vigilant/requirements.txt
python run_vigilant.py
```

Open `http://localhost:8000` and click **Start Monitoring**.

## REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Service health |
| GET | `/api/detection/status` | Current detection state |
| POST | `/api/detection/start` | Start monitoring |
| POST | `/api/detection/stop` | Stop monitoring |
| GET | `/api/alerts` | List alerts |
| GET | `/api/alerts/stats` | Alert statistics |
| GET | `/api/alerts/{id}` | Single alert |
| GET | `/api/snapshots/{filename}` | Evidence image |

## WebSocket

Connect to `/ws` to receive:

- `frame` — base64 JPEG live feed
- `status` — detection state updates
- `alert` — new intrusion events

## Configuration

Edit `vigilant/config/settings.py` for model path, thresholds, camera settings, host/port, and storage locations.

## Viva Talking Points

1. **AI module** runs inference only; it does not handle HTTP or storage.
2. **Services** coordinate alerts, snapshots, notifications, and the detection loop.
3. **Backend** exposes REST and WebSocket interfaces without business logic duplication.
4. **Frontend** is decoupled static assets served by FastAPI.
5. **Utilities** provide reusable low-level helpers.

## Legacy Demo

The previous monolithic prototype remains in `vigilant_ai/intrusion_detection_demo/` for reference.
