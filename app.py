"""FallGuard Streamlit application entry point."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.app.camera_service import camera_artifact_status, analyze_live_frame, analyze_uploaded_video
from src.app.history import add_history_entry
from src.app.sensor_service import (
    PROJECT_ROOT,
    SensorInferenceError,
    infer_sensor_csv,
    list_raw_sensor_recordings,
    load_sensor_model,
    read_sensor_model_info,
    sensor_artifact_status,
    simulate_recording_windows,
)


PAGE_NAMES = (
    "Home",
    "Sensor-Based Detection",
    "Live Sensor Simulation",
    "Camera Analysis",
    "Live Camera Classification",
    "Model Information",
    "Prediction History",
)

CAMERA_VISUALIZATION_PATHS = (
    PROJECT_ROOT / "dataset" / "processed" / "camera" / "visualizations" / "camera_pose_detection_summary.png",
    PROJECT_ROOT / "dataset" / "processed" / "camera" / "visualizations" / "representative_camera_features.png",
    PROJECT_ROOT / "dataset" / "processed" / "camera" / "visualizations" / "representative_pose_overlays.png",
)


def initialize_session() -> None:
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []


@st.cache_data(show_spinner=False)
def cached_sensor_model_info() -> Dict[str, object]:
    return read_sensor_model_info()


def apply_theme() -> None:
    st.markdown(
        """
<style>
:root {
  --fg-ink: #17243b;
  --fg-muted: #607087;
  --fg-accent: #167d86;
  --fg-border: #e3eaf1;
}
.stApp { background: #f5f8fb; color: var(--fg-ink); }
.block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #eef3f7; border-right: 1px solid var(--fg-border); }
[data-testid="stMetric"] {
  background: #ffffff;
  border: 1px solid var(--fg-border);
  border-radius: 12px;
  padding: 1rem 1.1rem;
}
[data-testid="stAlert"] { border-radius: 10px; }
h1, h2, h3 { color: var(--fg-ink); letter-spacing: -0.02em; }
p, li, label { color: var(--fg-muted); }
</style>
        """,
        unsafe_allow_html=True,
    )


def status_badge(label: str, available: bool) -> str:
    return f"{'Available' if available else 'Unavailable'}"


def render_home() -> None:
    st.title("FallGuard")
    st.caption("Research prototype · software-only fall detection")
    st.write(
        "FallGuard combines an evaluated sensor classifier with an experimental "
        "camera feature-extraction pipeline. The camera module does not produce "
        "fall predictions because no validated camera model exists."
    )

    sensor_status = sensor_artifact_status()
    camera_status = camera_artifact_status()
    sensor_operational = (
        sensor_status["tflite_model"]
        and sensor_status["normalization"]
        and sensor_status["preprocessing_config"]
    )
    camera_operational = (
        camera_status["pose_model"]
        and camera_status["feature_report"]
        and camera_status["feature_dataset"]
    )

    columns = st.columns(3)
    with columns[0]:
        st.metric(
            "Sensor TFLite",
            status_badge("sensor", sensor_operational),
        )
        st.caption("Operational")
    with columns[1]:
        st.metric(
            "Camera pipeline",
            status_badge("camera", camera_operational),
        )
        st.caption("Experimental: feature extraction only")
    with columns[2]:
        st.metric("Combined app", "Ready" if sensor_operational else "Limited")
        st.caption("Sensor inference + camera inspection")

    st.subheader("Supported workflows")
    st.markdown(
        """
- Upload a raw UMAFall-format smartphone accelerometer CSV.
- Run the existing full-INT8 TensorFlow Lite sensor model.
- Replay selected genuine UMAFall recordings as sequential sensor simulation.
- Upload a camera video for pose and temporal feature extraction only.
- Review model artifacts and session-based sensor prediction history.
"""
    )
    st.info(
        "This dashboard is a software research prototype. "
        "It is not medically validated and must not replace emergency or clinical services."
    )


def render_sensor_detection() -> None:
    st.header("Sensor-Based Fall Detection")
    st.write(
        "Upload a semicolon-separated UMAFall CSV containing smartphone "
        "accelerometer sensor type `0` and sensor ID `0`."
    )
    uploaded_file = st.file_uploader(
        "Upload sensor CSV",
        type=["csv"],
        key="sensor_upload",
    )
    if uploaded_file is None:
        st.info("No sensor file selected.")
        return

    if st.button("Run Sensor Prediction", type="primary"):
        temporary_path = None
        try:
            suffix = Path(uploaded_file.name).suffix or ".csv"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
                temporary.write(uploaded_file.getvalue())
                temporary_path = Path(temporary.name)
            with st.spinner("Preprocessing the recording and running INT8 inference..."):
                result = infer_sensor_csv(temporary_path)
        except FileNotFoundError as error:
            st.error(str(error))
            return
        except SensorInferenceError as error:
            st.error(str(error))
            return
        except Exception as error:
            st.error(f"Unable to process the uploaded sensor file: {error}")
            return
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        if result["predicted_label"] == "FALL":
            st.error("Model prediction: FALL")
        else:
            st.success("Model prediction: ADL")
        st.caption(
            "Recording-level model output only; this is not a real-time event alert "
            "or a medically validated result."
        )
        label_column, probability_column = st.columns(2)
        with label_column:
            st.metric(
                "ADL probability",
                f"{result['probability_adl']:.4f}",
            )
        with probability_column:
            st.metric(
                "FALL probability",
                f"{result['probability_fall']:.4f}",
            )
        st.caption(f"Classification threshold: {result['threshold']:.2f}")
        st.session_state.prediction_history = add_history_entry(
            st.session_state.prediction_history,
            uploaded_file.name,
            result["predicted_label"],
            result["probability_fall"],
            result["probability_adl"],
            source_type="sensor_upload",
        )


def render_sensor_simulation() -> None:
    st.header("Live Sensor Simulation")
    st.warning(
        "This is a replay of a real UMAFall file, not live hardware input. "
        "Intermediate prefix scores are exploratory; only the final full-recording "
        "input matches the model's training granularity."
    )
    recordings = list_raw_sensor_recordings()
    if not recordings:
        st.error("No raw corrected UMAFall sensor recordings are available.")
        return

    options = {recording.name: recording for recording in recordings}
    selected_name = st.selectbox(
        "Select genuine UMAFall recording",
        list(options),
    )
    window_count = st.slider(
        "Maximum simulation windows",
        min_value=1,
        max_value=20,
        value=10,
    )
    if st.button("Run Replay", type="primary"):
        try:
            with st.spinner("Replaying genuine samples and running model inference..."):
                history, probabilities = simulate_recording_windows(
                    options[selected_name],
                    window_count=window_count,
                )
        except (FileNotFoundError, SensorInferenceError, ValueError) as error:
            st.error(str(error))
            return
        except Exception as error:
            st.error(f"Unable to replay the sensor recording: {error}")
            return

        history_frame = pd.DataFrame(history)
        st.subheader("Sequential predictions")
        st.line_chart(
            history_frame.set_index("recording_progress")[["probability_fall"]],
        )
        st.dataframe(
            history_frame[
                [
                    "window",
                    "recording_progress",
                    "source_rows",
                    "predicted_label",
                    "probability_adl",
                    "probability_fall",
                ]
            ],
            width="stretch",
        )
        if history:
            latest = history[-1]
            st.metric("Latest predicted class", latest["predicted_label"])
            st.metric("Latest FALL probability", f"{latest['probability_fall']:.4f}")
            st.session_state.prediction_history = add_history_entry(
                st.session_state.prediction_history,
                selected_name,
                latest["predicted_label"],
                latest["probability_fall"],
                latest["probability_adl"],
                source_type="sensor_replay",
            )


def render_camera_analysis() -> None:
    st.header("Camera Analysis")
    st.warning(
        "Experimental: no validated camera model exists. "
        "Uploaded videos receive feature extraction only, not ADL/FALL predictions."
    )
    uploaded_video = st.file_uploader(
        "Upload MP4 or other supported video",
        type=["mp4", "avi", "mov", "mkv", "mpeg", "mpg", "wmv", "webm"],
        key="camera_upload",
    )
    if uploaded_video is None:
        st.info("No camera video selected.")
        st.subheader("Existing camera evidence")
        for image_path in CAMERA_VISUALIZATION_PATHS:
            if image_path.is_file():
                st.image(str(image_path), width="stretch")
        return

    if st.button("Extract Camera Features", type="primary"):
        temporary_path = None
        try:
            suffix = Path(uploaded_video.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
                temporary.write(uploaded_video.getvalue())
                temporary_path = Path(temporary.name)
            with st.spinner(
                "Sampling video frames and extracting experimental pose features..."
            ):
                result = analyze_uploaded_video(temporary_path)
        except FileNotFoundError as error:
            st.error(str(error))
            return
        except Exception as error:
            st.error(f"Unable to analyze the uploaded camera video: {error}")
            return
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        st.success("Feature extraction completed. No camera prediction was generated.")
        st.caption(
            "The following saved visualizations summarize the existing camera "
            "dataset and are not visualizations of the uploaded clip."
        )
        for image_path in CAMERA_VISUALIZATION_PATHS:
            if image_path.is_file():
                st.image(str(image_path), caption=image_path.stem, width="stretch")
        metric_columns = st.columns(4)
        metric_columns[0].metric(
            "Sampled frames",
            result["sampled_frame_count"],
        )
        metric_columns[1].metric(
            "Pose-detected frames",
            result["pose_detected_frames"],
        )
        metric_columns[2].metric(
            "Pose detection rate",
            f"{result['pose_detection_rate']:.1%}",
        )
        metric_columns[3].metric(
            "Mean visible landmarks",
            f"{result['mean_visible_landmarks']:.2f}",
        )

        st.subheader("Temporal feature preview")
        features = result["frame_features"]
        feature_names = result["feature_names"]
        frame_count = features.shape[0]
        preview_count = min(frame_count, 300)
        feature_frame = pd.DataFrame(
            features[:preview_count],
            columns=feature_names,
        )
        feature_frame.insert(0, "frame", np.arange(preview_count))
        st.dataframe(feature_frame.head(100), width="stretch")

        selected_features = st.multiselect(
            "Plot features",
            [
                "body_vertical_position",
                "body_tilt_degrees",
                "hip_trajectory_y",
                "joint_velocity_mean",
                "mean_landmark_visibility",
            ],
            default=[
                "body_vertical_position",
                "hip_trajectory_y",
            ],
        )
        if selected_features:
            plot_frame = feature_frame[["frame"] + selected_features]
            st.line_chart(plot_frame.set_index("frame"))


def render_camera_live() -> None:
    st.header("Live Camera Classification")
    st.warning(
        "Experimental: MediaPipe Pose + heuristic body-geometry scoring only. "
        "Not medically validated; use for demonstration only."
    )
    img_file = st.camera_input("Capture a frame", key="camera_live")
    if img_file is None:
        st.info("Enable your webcam and capture a frame to run live analysis.")
        return
    if st.button("Analyze live frame", type="primary"):
        temporary_path = None
        try:
            suffix = Path(img_file.name).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
                temporary.write(img_file.getvalue())
                temporary_path = Path(temporary.name)
            with st.spinner("Running MediaPipe Pose + experimental heuristic..."):
                result = analyze_live_frame(cv2.imread(str(temporary_path)))
        except FileNotFoundError as error:
            st.error(str(error))
            return
        except ImportError as error:
            st.error(str(error))
            return
        except Exception as error:
            st.error(f"Live camera analysis failed: {error}")
            return
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        label = result["experimental_label"]
        prob = result["experimental_probability_fall"]
        if label == "FALL":
            st.error(f"Experimental camera label: FALL (probability {prob:.1%})")
        elif label == "UNCERTAIN":
            st.warning(f"Experimental camera label: UNCERTAIN (probability {prob:.1%})")
        else:
            st.success(f"Experimental camera label: ADL (FALL probability {prob:.1%})")
        st.caption("Pose features only; this is not a validated fall detector.")
        cols = st.columns(4)
        cols[0].metric("Pose present", result["pose_present"])
        cols[1].metric("Visible landmarks", f"{result['mean_visible_landmarks']:.1f}")
        cols[2].metric("Mean visibility", f"{result['mean_landmark_visibility']:.0%}")
        cols[3].metric("Frames returned", result["frames_returned"])
        if result["experimental_reasons"]:
            st.subheader("Heuristic reasons")
            for reason in result["experimental_reasons"]:
                st.write(f"• {reason}")
        st.subheader("Live pose features")
        st.dataframe(
            pd.DataFrame(result["frame_features"]),
            width="stretch",
        )


def render_model_information() -> None:
    st.header("Model Information")
    with st.spinner("Loading model metadata and verified artifacts..."):
        model_info = cached_sensor_model_info()
    status = sensor_artifact_status()
    st.subheader("Sensor model")
    if model_info["input_shape"] is None:
        st.warning("The saved Keras architecture is unavailable.")
    else:
        st.code(model_info["architecture"], language="text")
    summary_columns = st.columns(4)
    summary_columns[0].metric(
        "Input shape",
        str(tuple(model_info["input_shape"]))
        if model_info["input_shape"] is not None
        else "Unavailable",
    )
    summary_columns[1].metric(
        "Trainable parameters",
        f"{model_info['trainable_parameters']:,}"
        if model_info["trainable_parameters"] is not None
        else "Unavailable",
    )
    model_size = model_info["model_size_bytes"]
    summary_columns[2].metric(
        "INT8 model size",
        f"{model_size / 1024:.1f} KB" if model_size is not None else "Unavailable",
    )
    summary_columns[3].metric(
        "Held-out accuracy",
        f"{model_info['metrics']['accuracy']:.1%}"
        if model_info["metrics"]["accuracy"] is not None
        else "Unavailable",
    )
    st.caption(
        f"Full-INT8 TensorFlow Lite inference · Keras artifact size: "
        f"{model_info['keras_model_size_bytes']:,} bytes"
        if model_info["keras_model_size_bytes"] is not None
        else "Full-INT8 TensorFlow Lite inference · Keras model artifact unavailable."
    )
    metrics = model_info["metrics"]
    metric_frame = pd.DataFrame(
        [
            {
                "Metric": name.replace("_", " ").title(),
                "Value": f"{value:.4f}" if value is not None else "Unavailable",
            }
            for name, value in metrics.items()
        ]
    )
    st.dataframe(metric_frame, width="stretch")
    if model_info["confusion_matrix"]:
        st.subheader("Held-out test confusion matrix")
        confusion_matrix = model_info["confusion_matrix"]
        rows = confusion_matrix.get("rows_true_columns_predicted")
        labels = confusion_matrix.get("labels")
        if rows and labels and len(rows) == len(labels):
            st.dataframe(
                pd.DataFrame(
                    rows,
                    index=[f"Actual {label}" for label in labels],
                    columns=[f"Predicted {label}" for label in labels],
                ),
                width="stretch",
            )
        confusion_figure = PROJECT_ROOT / "reports" / "figures" / "confusion_matrix.png"
        if confusion_figure.is_file():
            st.image(
                str(confusion_figure),
                caption="Sensor classifier held-out test confusion matrix",
                width="stretch",
            )

    st.subheader("Artifacts")
    st.write(status)
    for report_path in (
        PROJECT_ROOT / "reports" / "sensor_model_evaluation.md",
        PROJECT_ROOT / "reports" / "sensor_quantisation.md",
        PROJECT_ROOT / "reports" / "camera_feature_extraction.md",
        PROJECT_ROOT / "reports" / "camera_dataset_audit.md",
    ):
        if report_path.is_file():
            with report_path.open("r", encoding="utf-8") as report:
                text = report.read()
            with st.expander(report_path.name):
                st.markdown(text[:12000])
    with st.expander("Sensor training curves"):
        for figure_path in (
            PROJECT_ROOT / "reports" / "figures" / "training_accuracy.png",
            PROJECT_ROOT / "reports" / "figures" / "training_loss.png",
        ):
            if figure_path.is_file():
                st.image(str(figure_path), caption=figure_path.stem, width="stretch")


def render_prediction_history() -> None:
    st.header("Prediction History")
    st.caption("Session-only history; entries disappear when the Streamlit session resets.")
    history = st.session_state.prediction_history
    if not history:
        st.info("No predictions in this session.")
        return
    history_frame = pd.DataFrame(history)
    st.dataframe(history_frame, width="stretch")
    if st.button("Clear History"):
        st.session_state.prediction_history = []
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="FallGuard",
        page_icon=":material/security:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    apply_theme()
    initialize_session()
    st.sidebar.title("FallGuard")
    selected_page = st.sidebar.radio("Navigation", PAGE_NAMES)

    if selected_page == "Home":
        render_home()
    elif selected_page == "Sensor-Based Detection":
        render_sensor_detection()
    elif selected_page == "Live Sensor Simulation":
        render_sensor_simulation()
    elif selected_page == "Camera Analysis":
        render_camera_analysis()
    elif selected_page == "Live Camera Classification":
        render_camera_live()
    elif selected_page == "Model Information":
        render_model_information()
    elif selected_page == "Prediction History":
        render_prediction_history()


if __name__ == "__main__":
    main()
