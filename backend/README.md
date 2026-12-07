# Sidewalk AI – Backend, GPS, Database & Accessibility Map

Flask + SQLAlchemy + SQLite REST API and OpenStreetMap/Leaflet.js accessibility map for **Real-Time Sidewalk Hazard & Accessibility Mapper for Visually Impaired Pedestrians**.

---

## Folder Structure

```text
backend/
├── app.py                   # Flask app factory, CORS, error handlers & map route
├── config.py                # Database URI, LAN host/port, duplicate thresholds & admin key
├── database.py              # SQLAlchemy engine, scoped_session & automatic DB init
├── models.py                # Hazard ORM model (`hazards` table in `hazards.db`)
├── routes/
│   ├── __init__.py
│   └── hazards.py           # REST API endpoints (/api/hazards, /nearby, /<id>)
├── services/
│   ├── __init__.py
│   └── location_service.py  # GPS validation & Haversine distance sorting
├── templates/
│   └── map.html             # Leaflet.js + OpenStreetMap UI
├── static/
│   ├── style.css            # High-contrast dark blue & white map styles
│   └── map.js               # Live API fetch, GPS locator, color-coded markers
├── tests/
│   └── test_hazards.py      # Flask test_client API & validation suite
├── requirements.txt
└── README.md
```

---

## Windows Installation & Startup

```powershell
cd backend
python -m pip install -r requirements.txt
```

Optional environment variables (PowerShell):

```powershell
$env:SIDEWALK_ADMIN_KEY = "choose-a-strong-admin-token"
$env:BACKEND_PORT = "5000"
python app.py
```

The server binds to `0.0.0.0:5000`, automatically creates `backend/hazards.db`, and serves:
- **Accessibility Map**: `http://localhost:5000/` or `http://localhost:5000/map`
- **API Health**: `http://localhost:5000/api/health`

---

## Configuring Local Network IP for Android Device Testing

Do **not** use `localhost` or `127.0.0.1` on a physical Android phone—on Android, `localhost` points to the phone itself, not your Windows PC.

1. Make sure your PC and Android phone are on the same Wi-Fi network.
2. Find your PC's IPv4 address on Windows:
   ```powershell
   ipconfig
   ```
   Look for **IPv4 Address** under your Wi-Fi adapter (for example `192.168.1.42`).
3. Allow TCP port `5000` through Windows Defender Firewall if prompted.
4. Configure the React Native app (`sidewalk_ai_mobile`) to use `http://192.168.1.42:5000` (via `EXPO_PUBLIC_BACKEND_URL` or the Backend URL setting in `sidewalk_ai_mobile/src/config/apiConfig.ts` / `AccessibilityMapScreen`).

---

## REST API Endpoints & Sample Requests

### 1. `POST /api/hazards` — Report Hazard
Accepted `hazard_type` values:
`open_manhole`, `broken_sidewalk`, `construction_barrier`, `parked_two_wheeler`, `parked_motorcycle_scooter`, `roadside_obstacle`, `pedestrian_path_obstacle`, `other_obstacle` (plus YOLO aliases like `motorcycle`, `bicycle`, `person`, `bench`, `fire hydrant`).

```powershell
Invoke-RestMethod -Uri "http://localhost:5000/api/hazards" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{
    "hazard_type": "open_manhole",
    "latitude": 12.9716,
    "longitude": 77.5946,
    "confidence": 0.91,
    "description": "Uncovered manhole near bus stop",
    "timestamp": "2026-12-06T09:15:00Z"
  }'
```

### 2. `GET /api/hazards` — Retrieve All Hazards
```bash
curl "http://localhost:5000/api/hazards"
```

### 3. `GET /api/hazards/nearby` — Nearby Search Sorted by Distance
```bash
curl "http://localhost:5000/api/hazards/nearby?latitude=12.9716&longitude=77.5946&radius=500"
```

### 4. `GET /api/hazards/{id}` — Retrieve Single Hazard
```bash
curl "http://localhost:5000/api/hazards/1"
```

### 5. `DELETE /api/hazards/{id}` — Authorized Deletion
Requires `X-Admin-Key: <SIDEWALK_ADMIN_KEY>` or `Authorization: Bearer <token>`:
```bash
curl -X DELETE "http://localhost:5000/api/hazards/1" -H "X-Admin-Key: dev-admin-key-change-me"
```

---

## Integration Guide (Bot 1 Mobile UI + Bot 2 AI/ML + Bot 3 Backend)

1. **Bot 2 (`sidewalk_ai/`)** runs YOLO (`yolov8n.pt` or exported `sidewalk_yolo.onnx`) and emits `{ class_name, confidence, bbox, direction }`.
2. **Bot 1 (`sidewalk_ai_mobile/`)** combines the detection with the phone's GPS `(latitude, longitude)` and sends a `POST /api/hazards` request via `src/services/backendApiService.ts`.
3. **Bot 3 (`backend/`)** validates coordinates and confidence, deduplicates nearby repeated reports within 15 m / 10 minutes, stores the record in `hazards.db`, and serves nearby sorted hazards to both the mobile `AccessibilityMapScreen` and the Leaflet.js web map.

---

## Running Backend Tests

```powershell
cd backend
python -m pytest tests/ -v
```

