# FallGuard — Project Overview

## One-line summary

FallGuard is a local, end-to-end research demonstration for software-only fall detection. It combines an evaluated **sensor-based classifier** (UMAFall smartphone accelerometer → full-INT8 TensorFlow Lite 1D CNN) with an experimental **camera pose-feature pipeline** (MediaPipe Pose → body-geometry heuristic for ADL/FALL indication). It is **not medically validated** and must not replace emergency or clinical services.

---

## Workspace layout

```
FallGuard/
├── app.py                              # Streamlit reference application
├── requirements.txt                    # Python dependencies
├── README.md                           # Original project README
├── PROJECT_OVERVIEW.md                 # This file
├── FallGuard.code-workspace            # VS Code workspace
├── dataset/
│   ├── raw/
│   │   ├── UMAFall_Dataset_corrected_version/   # semicolon-separated accelerometer CSVs
│   │   ├── UMAFall_Dataset/                     # original UMAFall CSVs
│   │   ├── videos_ADL/                          # 8 ADL MP4 clips
│   │   ├── videos_FALL/                         # 3 FALL MP4 clips
│   │   └── Sisfall-processed-dataset/           # SISFall image frames
│   └── processed/
│       ├── sensor_umafall/                      # train/validation/test NPZ, normalization
│       └── camera/
│           ├── recordings/                      # per-recording NPZ + frame CSV features
│           ├── visualizations/                  # PNG summary figures
│           ├── camera_feature_manifest.json
│           ├── camera_feature_sequences.npz
│           └── camera_feature_summary.csv
├── models/
│   ├── sensor/
│   │   ├── fallguard_sensor_int8.tflite         # full-INT8 model (deployed)
│   │   ├── fallguard_sensor_int8_metadata.json
│   │   ├── fall_detection_1dcnn.keras           # Keras checkpoint
│   │   └── checkpoints/best.keras
│   └── camera/
│       └── pose_landmarker_lite.task            # MediaPipe Pose model asset
├── reports/                                       # evaluation markdown + figures
│   ├── sensor_model_evaluation.md / .json
│   ├── sensor_quantisation.md / config / metrics
│   ├── camera_feature_extraction.md
│   ├── camera_dataset_audit.md / .json
│   └── figures/ (confusion matrix, training curves, etc.)
├── src/
│   ├── umafall_loader.py                        # Stage 3: UMAFall CSV loader
│   ├── preprocess_umafall.py                    # Stage 4: sensor preprocessing
│   ├── sensor_cnn.py                            # Stage 5: 1D CNN architecture
│   ├── train_sensor_cnn.py                      # Stage 5: training script
│   ├── quantize_sensor_tflite.py                # Stage 6: INT8 TFLite conversion
│   ├── camera/
│   │   ├── video_inspection.py                  # Stage 7: video metadata audit
│   │   └── feature_extraction.py                # Stage 8: MediaPipe Pose features
│   ├── app/
│   │   ├── __init__.py
│   │   ├── camera_service.py                    # Streamlit + API camera service
│   │   ├── sensor_service.py                    # sensor preprocessing + INT8 inference
│   │   └── history.py                           # session-only prediction history
│   └── api/
│       ├── __main__.py
│       ├── main.py                              # FastAPI app factory
│       ├── config.py                            # settings (CORS, upload limits, history)
│       ├── schemas.py                           # Pydantic request/response models
│       ├── services.py                          # route-facing facade
│       ├── artifact_service.py                  # artifact availability + model metadata
│       ├── camera_service.py                    # camera analysis adapter
│       ├── sensor_service.py                    # sensor inference adapter
│       ├── uploads.py                           # upload validation + temp cleanup
│       ├── history.py                           # bounded thread-safe in-memory history
│       └── routes/
│           ├── health.py
│           ├── status.py
│           ├── sensor.py                        # /predict, /replay
│           ├── camera.py                        # /samples, /samples/{id}/video, /analyze, /live-analyze
│           ├── models.py
│           └── history.py
├── tests/                                       # unit tests (57 tests, all pass)
│   ├── test_umafall_loader.py
│   ├── test_umafall_preprocessing.py
│   ├── test_sensor_tflite.py
│   ├── test_sensor_cnn.py
│   ├── test_streamlit_app.py
│   ├── test_fastapi_backend.py
│   ├── test_camera_video_inspection.py
│   └── test_camera_feature_extraction.py
└── frontend/                                    # React + TypeScript + Vite
    ├── package.json
    ├── vite.config.ts / vitest.config.ts
    ├── tsconfig*.json
    ├── index.html
    ├── .env.example
    ├── src/
    │   ├── main.tsx
    │   ├── App.tsx / App.css
    │   ├── index.css
    │   ├── api.ts                               # axios client
    │   ├── types.ts                             # TS interfaces
    │   ├── utils/download.ts                    # CSV/JSON download helpers
    │   ├── pages/
    │   │   ├── Overview.tsx
    │   │   ├── SensorMonitoring.tsx
    │   │   ├── CameraMonitoring.tsx             # live detection + ROI + exports
    │   │   ├── CombinedMonitoring.tsx
    │   │   ├── DetectionHistory.tsx
    │   │   ├── ModelInformation.tsx
    │   │   └── Settings.tsx
    │   ├── components/Layout.tsx
    │   └── test/ (vitest + testing-library)
```

---

## Tech stack

| Layer | Technology | Purpose |
|---|---|---|
| Backend API | FastAPI + Uvicorn + Pydantic | REST API for sensor inference, camera analysis, status, history |
| Reference UI | Streamlit | Single-file dashboard app (`python -m streamlit run app.py`) |
| Frontend UI | React 19 + TypeScript + Vite | SPA at `http://localhost:5173`, proxies to API on 8000 |
| Frontend UI libs | Tailwind CSS, Framer Motion, Lucide React, Recharts, Axios | styling, motion, icons, charts, HTTP |
| ML (sensor) | TensorFlow 2.15 + scikit-learn | 1D CNN trained on UMAFall, converted to full-INT8 TFLite |
| ML (camera) | MediaPipe Pose Landmarker Lite | body landmark extraction from video/webcam |
| Data handling | NumPy, pandas, OpenCV | CSV loading, resampling, normalization, video decode |
| Testing | Python `unittest` (57 tests), Vitest + Testing Library (frontend) | backend + frontend coverage |
| Lint / build | oxlint, tsc, vite build | frontend quality gates |

---

## Data flow

### Sensor (validated classifier)
1. User uploads a semicolon-separated UMAFall CSV (smartphone accelerometer, sensor_type=0, sensor_id=0).
2. Backend loads the CSV, filters accelerometer rows, resamples to `(3000, 3)`, applies training-fitted normalization.
3. Runs full-INT8 TensorFlow Lite inference → `ADL` / `FALL` label + probabilities + 0.5 threshold.
4. Result recorded in in-memory prediction history.

**Replay mode:** progressively longer prefixes of a genuine UMAFall recording are fed through the model; intermediate prefix scores are exploratory (only the full recording matches training granularity).

### Camera (experimental feature extraction only)
1. User uploads an MP4/AVI/MOV/etc. video, or picks a bundled ADL/FALL sample clip.
2. Backend decodes the video, runs MediaPipe Pose at ~10 FPS, extracts per-frame normalized landmarks + body geometry (tilt, vertical/horizontal position, hip trajectory, joint velocity, stability, sudden change).
3. Returns `analysis_type: pose_features_only`, `classification_available: false`, `label: UNLABELED` — no camera fall prediction.

### Live camera (experimental heuristic)
1. User clicks **Start camera** → browser requests webcam permission via `navigator.mediaDevices.getUserMedia`.
2. Webcam feed renders in a centered video canvas (~420px tall).
3. Every ~500 ms, the current frame is sent to `POST /api/v1/camera/live-analyze`.
4. Backend runs MediaPipe Pose (IMAGE mode) on the frame, computes a bounding box around visible landmarks, and applies an experimental body-geometry heuristic:
   - body tilt > 45° → +0.5 fall score
   - low body vertical position > 0.25 → +0.3 fall score
   - sudden body position change > 0.12 → +0.25 fall score
   - score ≥ 0.45 → `FALL`; otherwise `ADL`; no pose → `UNCERTAIN`
5. Frontend draws an ROI box around the person with `LABEL · ADL% / FALL%` above it. Both probabilities are shown.

**Important:** this live camera output is an experimental heuristic, not a trained model, and is not medically validated.

---

## API endpoints (FastAPI, port 8000)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | API liveness |
| GET | `/api/v1/status` | Sensor/camera artifact readiness |
| POST | `/api/v1/sensor/predict` | Predict ADL/FALL from UMAFall CSV upload |
| POST | `/api/v1/sensor/replay?windows=N` | Replay recording prefixes (1–20 windows) |
| GET | `/api/v1/models/sensor` | Sensor model metadata + held-out metrics |
| POST | `/api/v1/camera/analyze` | Uploaded-video pose feature extraction |
| GET | `/api/v1/camera/samples` | List bundled ADL/FALL demo videos |
| GET | `/api/v1/camera/samples/{id}/video` | Stream a bundled demo video |
| POST | `/api/v1/camera/live-analyze` | Single-frame live camera heuristic + bbox |
| GET | `/api/v1/history?limit=N` | Recent sensor predictions |
| DELETE | `/api/v1/history` | Clear API process history |

Interactive docs: `http://127.0.0.1:8000/docs`

---

## Sample data (verified working)

**Sensor CSVs** (`dataset/raw/UMAFall_Dataset_corrected_version/`):
- ADL example: `UMAFall_Subject_01_ADL_Aplausing_1_2017-04-14_23-38-23.csv` → predicts ADL (~98% ADL)
- FALL example: `UMAFall_Subject_02_Fall_backwardFall_1_2016-06-13_20-51-32.csv` → predicts FALL (~98.8% FALL)

**Camera videos** (`dataset/raw/videos_ADL/` and `videos_FALL/`):
- 8 ADL clips: bending, climbing stairs (down/up), hopping, jogging, lying down/bed, sitting/chair, walking
- 3 FALL clips: backwards, forwards, lateral
- All 11 stream successfully via `/api/v1/camera/samples/{id}/video`

---

## How to run (for demo tomorrow)

### Backend (FastAPI)
```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```
Already running on port 8000 from this session.

### Frontend (React)
```powershell
cd frontend
npm install        # node_modules already present
npm run dev        # http://localhost:5173
```

### Streamlit reference app
```powershell
python -m streamlit run app.py   # http://localhost:8501
```

### Verify everything
```powershell
# Backend tests
python -m unittest discover -s tests -p "test_*.py" -v   # 57 tests, all pass

# Frontend
cd frontend
npm run lint
npm run test
npm run build
```

---

## Key implementation notes

- **Nothing existing was modified** during this session; only new functionality was added.
- Camera classification is explicitly **experimental / not medically validated**. The only validated ADL/FALL classifier is the sensor model.
- Prediction history is **in-memory** (session-only for Streamlit, process-only for FastAPI) and resets on restart.
- No authentication; bind to loopback only for local demos.
- Webcam preview/capture is **browser-only**; frames are sent to the backend only when live detection is active.
