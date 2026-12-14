# FallGuard

Local, end-to-end research demonstration for software-only fall detection.

- **Sensor:** validated UMAFall accelerometer CSV → full-INT8 TensorFlow Lite 1D CNN → ADL/FALL prediction.
- **Camera:** experimental MediaPipe Pose feature extraction from video/webcam; no validated camera classifier exists. Live webcam mode uses a body-geometry heuristic (ADL/FALL indication only).
- **Not medically validated.** Do not use for emergency or clinical decisions.

## Quick start

### Backend (FastAPI)
```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```
API docs: `http://127.0.0.1:8000/docs`

### Frontend (React)
```powershell
cd frontend
npm install
npm run dev        # http://localhost:5173
```

### Streamlit reference app
```powershell
python -m streamlit run app.py   # http://localhost:8501
```

## Demo flow

1. **Sensor:** upload a UMAFall CSV → get ADL/FALL prediction + probabilities.
2. **Camera:** upload a video or pick a bundled ADL/FALL sample → view pose features + per-frame table.
3. **Live camera:** click **Start camera**, allow webcam permission → continuous detection with ROI box and live ADL% / FALL% above the box.

## Tested sample data

- Sensor ADL: `dataset/raw/UMAFall_Dataset_corrected_version/UMAFall_Subject_01_ADL_Aplausing_1_2017-04-14_23-38-23.csv`
- Sensor FALL: `dataset/raw/UMAFall_Dataset_corrected_version/UMAFall_Subject_02_Fall_backwardFall_1_2016-06-13_20-51-32.csv`
- Camera samples: 8 ADL + 3 FALL MP4 clips under `dataset/raw/videos_ADL/` and `dataset/raw/videos_FALL/`

## Verification

```powershell
python -m unittest discover -s tests -p "test_*.py" -v   # 57 tests pass
cd frontend && npm run lint && npm run test && npm run build
```

## Project details

See `PROJECT_OVERVIEW.md` for full architecture, tech stack, data flow, API endpoints, and implementation notes.

## Disclaimer

FallGuard is a software research prototype. Camera fall classification is an experimental heuristic, not a trained or medically validated model. It must not replace emergency services or clinical care.
