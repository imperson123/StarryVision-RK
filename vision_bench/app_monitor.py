from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psutil
import streamlit as st


APP_TITLE = "AIOS Vision Benchmark Monitor"
DATA_DIR = Path("data/mendeley_raw")
BENCHMARK_DIR = Path("outputs_mendeley_test")
FIGURE_DIR = Path("figures_report_v2")
MONITOR_DIR = Path("monitor_outputs")
LIVE_LOG_PATH = MONITOR_DIR / "live_inference_log.csv"
DEFAULT_MODEL = "yolov8n.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PLOT_TEMPLATE = "plotly_dark"

LIVE_LOG_COLUMNS = [
    "timestamp",
    "image",
    "model",
    "imgsz",
    "conf_thres",
    "pred_count",
    "avg_conf",
    "read_ms",
    "preprocess_ms",
    "inference_ms",
    "postprocess_ms",
    "wall_total_ms",
    "fps",
]

FIELD_ALIASES = {
    "image": ["image", "image_name", "filename", "file", "path"],
    "model": ["model", "model_name", "weights"],
    "imgsz": ["imgsz", "image_size", "input_size", "size"],
    "read_ms": ["read_ms", "image_read_ms", "avg_read_ms", "mean_read_ms"],
    "preprocess_ms": ["preprocess_ms", "pre_ms", "avg_preprocess_ms", "mean_preprocess_ms"],
    "inference_ms": ["inference_ms", "infer_ms", "avg_infer_ms", "avg_inference_ms", "mean_inference_ms", "mean_infer_ms"],
    "postprocess_ms": ["postprocess_ms", "post_ms", "avg_postprocess_ms", "mean_postprocess_ms"],
    "wall_total_ms": ["wall_total_ms", "total_ms", "total_latency_ms", "latency_ms", "avg_total_ms", "avg_wall_total_ms", "mean_total_ms"],
    "fps": ["fps", "estimated_fps", "avg_fps", "mean_fps"],
    "pred_count": ["pred_count", "detections", "num_detections", "box_count", "num_boxes"],
    "avg_conf": ["avg_conf", "mean_conf", "confidence", "avg_confidence"],
    "hit_rate": ["hit_rate", "detection_hit_rate", "det_hit_rate", "recall50", "recall_50", "f1_50"],
    "hit": ["hit", "detected", "has_detection", "is_detected", "success"],
    "image_count": ["image_count", "num_images", "n_images", "images", "total_images"],
}

st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon="AIOS")

CUSTOM_CSS = """
<style>
:root {
    --aios-bg: #070b14;
    --aios-panel: rgba(16, 24, 39, 0.92);
    --aios-panel-border: rgba(63, 220, 255, 0.24);
    --aios-cyan: #38d9ff;
    --aios-blue: #4d7cff;
    --aios-green: #23d18b;
    --aios-text: #e5f2ff;
    --aios-muted: #98a7bd;
}
.stApp {
    background:
        radial-gradient(circle at 15% 5%, rgba(56, 217, 255, 0.12), transparent 26%),
        radial-gradient(circle at 85% 12%, rgba(77, 124, 255, 0.16), transparent 28%),
        linear-gradient(135deg, #05070d 0%, #0a1020 50%, #05070d 100%);
    color: var(--aios-text);
}
.block-container { padding-top: 1.2rem; }
[data-testid="stHeader"] { background: rgba(0, 0, 0, 0); }
.aios-title {
    padding: 1.1rem 1.3rem;
    border: 1px solid var(--aios-panel-border);
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(11, 18, 32, 0.96), rgba(9, 17, 33, 0.72));
    box-shadow: 0 0 34px rgba(56, 217, 255, 0.14);
    margin-bottom: 1rem;
}
.aios-title h1 {
    margin: 0;
    font-size: 2rem;
    letter-spacing: 0.04em;
    color: var(--aios-text);
}
.aios-title p { margin: 0.35rem 0 0 0; color: var(--aios-muted); }
.metric-card {
    border: 1px solid var(--aios-panel-border);
    border-radius: 16px;
    background: var(--aios-panel);
    padding: 1rem;
    min-height: 105px;
    box-shadow: inset 0 0 22px rgba(56, 217, 255, 0.04), 0 10px 34px rgba(0,0,0,0.24);
}
.metric-card .label { color: var(--aios-muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.08em; }
.metric-card .value { color: var(--aios-cyan); font-size: 1.7rem; font-weight: 700; margin-top: 0.35rem; }
.metric-card .hint { color: var(--aios-muted); font-size: 0.78rem; margin-top: 0.25rem; }
.status-pill {
    border: 1px solid rgba(56, 217, 255, 0.35);
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
    color: var(--aios-cyan);
    background: rgba(56, 217, 255, 0.08);
    font-size: 0.8rem;
}
.small-muted { color: var(--aios-muted); font-size: 0.9rem; }
[data-testid="stMetric"] {
    border: 1px solid var(--aios-panel-border);
    border-radius: 14px;
    padding: 0.8rem;
    background: var(--aios-panel);
}
.stTabs [data-baseweb="tab-list"] { gap: 0.5rem; }
.stTabs [data-baseweb="tab"] {
    border-radius: 999px;
    border: 1px solid rgba(56, 217, 255, 0.2);
    background: rgba(16, 24, 39, 0.75);
    color: var(--aios-text);
}
.stTabs [aria-selected="true"] {
    color: #ffffff !important;
    background: linear-gradient(90deg, rgba(56, 217, 255, 0.22), rgba(77, 124, 255, 0.28)) !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.markdown(
    f"""
    <div class="aios-title">
        <h1>{APP_TITLE}</h1>
        <p>WSL CPU YOLOv8n vision inference benchmark monitor for host-side pre-experiments and reporting templates.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def metric_card(label: str, value: object, hint: str | None = None) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="hint">{hint or ''}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_ms(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.2f} ms"


def format_float(value: float | int | None, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.2f}{suffix}"


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def find_existing_column(df: pd.DataFrame, canonical: str) -> str | None:
    if df.empty:
        return None
    lower_to_original = {str(col).strip().lower(): col for col in df.columns}
    for alias in FIELD_ALIASES.get(canonical, [canonical]):
        col = lower_to_original.get(alias.lower())
        if col is not None:
            return col
    return None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    normalized = df.copy()
    for canonical in FIELD_ALIASES:
        existing = find_existing_column(normalized, canonical)
        if existing is not None and canonical not in normalized.columns:
            normalized[canonical] = normalized[existing]
    for col in ["imgsz", "read_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "wall_total_ms", "fps", "pred_count", "avg_conf", "hit_rate", "image_count"]:
        if col in normalized.columns:
            normalized[col] = normalize_numeric(normalized[col])
    if "hit" in normalized.columns:
        normalized["hit"] = normalized["hit"].astype(str).str.lower().isin(["1", "true", "yes", "y", "hit", "detected"])
    return normalized


@st.cache_resource(show_spinner=False)
def load_yolo_model(model_path: str):
    from ultralytics import YOLO

    return YOLO(model_path)


@st.cache_data(show_spinner=False)
def list_images(directory: str) -> list[str]:
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        return []
    return sorted(str(path) for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file())


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(csv_path)
    except Exception as exc:
        st.warning(f"Failed to read {csv_path}: {exc}")
        return pd.DataFrame()


def append_live_log(row: dict[str, object]) -> None:
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    file_exists = LIVE_LOG_PATH.exists()
    with LIVE_LOG_PATH.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LIVE_LOG_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in LIVE_LOG_COLUMNS})
    load_live_log.clear()


@st.cache_data(show_spinner=False)
def load_live_log(path: str) -> pd.DataFrame:
    log_path = Path(path)
    if not log_path.exists():
        return pd.DataFrame(columns=LIVE_LOG_COLUMNS)
    try:
        df = pd.read_csv(log_path)
    except Exception:
        return pd.DataFrame(columns=LIVE_LOG_COLUMNS)
    for col in ["read_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "wall_total_ms", "fps", "pred_count", "avg_conf"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def run_yolo_inference(image_path: Path, model_path: str, imgsz: int, conf_thres: float) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, float | int | str]]:
    metrics: dict[str, float | int | str] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "image": image_path.name,
        "model": model_path,
        "imgsz": imgsz,
        "conf_thres": conf_thres,
        "pred_count": 0,
        "avg_conf": 0.0,
        "read_ms": 0.0,
        "preprocess_ms": 0.0,
        "inference_ms": 0.0,
        "postprocess_ms": 0.0,
        "wall_total_ms": 0.0,
        "fps": 0.0,
    }
    wall_start = time.perf_counter()

    read_start = time.perf_counter()
    bgr = cv2.imread(str(image_path))
    metrics["read_ms"] = (time.perf_counter() - read_start) * 1000.0
    if bgr is None:
        raise RuntimeError(f"OpenCV failed to read image: {image_path}")

    model = load_yolo_model(model_path)
    predict_start = time.perf_counter()
    results = model.predict(source=bgr, imgsz=imgsz, conf=conf_thres, verbose=False)
    predict_ms = (time.perf_counter() - predict_start) * 1000.0

    result = results[0] if results else None
    if result is not None and getattr(result, "speed", None):
        metrics["preprocess_ms"] = safe_float(result.speed.get("preprocess"))
        metrics["inference_ms"] = safe_float(result.speed.get("inference"))
        metrics["postprocess_ms"] = safe_float(result.speed.get("postprocess"))
    else:
        metrics["inference_ms"] = predict_ms

    annotated_bgr = bgr.copy()
    if result is not None:
        boxes = getattr(result, "boxes", None)
        if boxes is not None and boxes.conf is not None:
            confs = boxes.conf.detach().cpu().numpy()
            metrics["pred_count"] = int(len(confs))
            metrics["avg_conf"] = float(np.mean(confs)) if len(confs) else 0.0
        annotated_bgr = result.plot()

    wall_total_ms = (time.perf_counter() - wall_start) * 1000.0
    metrics["wall_total_ms"] = wall_total_ms
    metrics["fps"] = 1000.0 / wall_total_ms if wall_total_ms > 0 else 0.0

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return rgb, annotated_rgb, metrics


def plot_recent_live_metrics(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("No live inference log yet. Run an image to populate monitor_outputs/live_inference_log.csv.")
        return
    recent = df.tail(50).copy()
    recent["step"] = range(max(0, len(df) - len(recent)) + 1, len(df) + 1)

    fig_latency = go.Figure()
    for col, label in [("wall_total_ms", "Wall total"), ("inference_ms", "Inference")]:
        if col in recent.columns:
            fig_latency.add_trace(go.Scatter(x=recent["step"], y=recent[col], mode="lines+markers", name=label))
    fig_latency.update_layout(template=PLOT_TEMPLATE, title="Recent 50 Latency", xaxis_title="Image step", yaxis_title="ms", height=260)
    st.plotly_chart(fig_latency, use_container_width=True)

    if "fps" in recent.columns:
        fig_fps = px.line(recent, x="step", y="fps", markers=True, title="Recent 50 FPS", template=PLOT_TEMPLATE)
        fig_fps.update_layout(height=260, yaxis_title="FPS")
        st.plotly_chart(fig_fps, use_container_width=True)

    if "inference_ms" in recent.columns:
        fig_infer = px.line(recent, x="step", y="inference_ms", markers=True, title="Recent 50 Inference ms", template=PLOT_TEMPLATE)
        fig_infer.update_layout(height=260, yaxis_title="ms")
        st.plotly_chart(fig_infer, use_container_width=True)


def tab_live_inference() -> None:
    control_col, image_col, chart_col = st.columns([0.9, 1.7, 1.2], gap="large")

    with control_col:
        st.subheader("Controls")
        image_dir = st.text_input("Image directory", value=str(DATA_DIR))
        model_path = st.text_input("Model", value=DEFAULT_MODEL)
        imgsz = st.selectbox("Input size", options=[320, 416, 640], index=0)
        conf_thres = st.slider("Confidence threshold", min_value=0.01, max_value=0.95, value=0.25, step=0.01)
        auto_play = st.checkbox("Auto play images", value=False)
        play_delay = st.slider("Auto play delay (seconds)", 0.2, 3.0, 0.8, 0.1)

        cpu_now = psutil.cpu_percent(interval=0.05)
        mem_now = psutil.virtual_memory().percent
        st.caption(f"Host CPU: {cpu_now:.1f}% | Memory: {mem_now:.1f}%")

    images = list_images(image_dir)
    if not Path(image_dir).exists():
        st.warning(f"Image directory does not exist: {image_dir}")
        return
    if not images:
        st.warning(f"No supported images found in: {image_dir}")
        return

    if "live_index" not in st.session_state:
        st.session_state.live_index = 0
    st.session_state.live_index = int(np.clip(st.session_state.live_index, 0, len(images) - 1))

    with control_col:
        selected_index = st.slider("Image index", 0, len(images) - 1, st.session_state.live_index)
        if selected_index != st.session_state.live_index:
            st.session_state.live_index = selected_index
        prev_col, next_col = st.columns(2)
        if prev_col.button("Previous", use_container_width=True):
            st.session_state.live_index = (st.session_state.live_index - 1) % len(images)
            st.rerun()
        if next_col.button("Next", use_container_width=True):
            st.session_state.live_index = (st.session_state.live_index + 1) % len(images)
            st.rerun()

    image_path = Path(images[st.session_state.live_index])

    with image_col:
        st.subheader("Current Inference")
        st.markdown(f"<span class='status-pill'>{st.session_state.live_index + 1} / {len(images)}</span>", unsafe_allow_html=True)
        st.caption(str(image_path))
        try:
            original_rgb, annotated_rgb, metrics = run_yolo_inference(image_path, model_path, int(imgsz), float(conf_thres))
            append_live_log(metrics)
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
            original_rgb = annotated_rgb = None
            metrics = {}

        if original_rgb is not None and annotated_rgb is not None:
            raw_col, det_col = st.columns(2)
            raw_col.image(original_rgb, caption="Original", use_container_width=True)
            det_col.image(annotated_rgb, caption="YOLO Detection", use_container_width=True)

        card_cols = st.columns(4)
        card_cols[0].metric("Image", image_path.name)
        card_cols[1].metric("Boxes", int(metrics.get("pred_count", 0)) if metrics else "N/A")
        card_cols[2].metric("Avg Conf", format_float(metrics.get("avg_conf") if metrics else None))
        card_cols[3].metric("FPS", format_float(metrics.get("fps") if metrics else None))

        timing_cols = st.columns(3)
        timing_cols[0].metric("Read", format_ms(metrics.get("read_ms") if metrics else None))
        timing_cols[1].metric("Preprocess", format_ms(metrics.get("preprocess_ms") if metrics else None))
        timing_cols[2].metric("Inference", format_ms(metrics.get("inference_ms") if metrics else None))
        timing_cols_2 = st.columns(3)
        timing_cols_2[0].metric("Postprocess", format_ms(metrics.get("postprocess_ms") if metrics else None))
        timing_cols_2[1].metric("Wall Total", format_ms(metrics.get("wall_total_ms") if metrics else None))
        timing_cols_2[2].metric("Log", str(LIVE_LOG_PATH))

    with chart_col:
        st.subheader("Recent Curves")
        live_log_df = load_live_log(str(LIVE_LOG_PATH))
        plot_recent_live_metrics(live_log_df)

    if auto_play and images:
        time.sleep(float(play_delay))
        st.session_state.live_index = (st.session_state.live_index + 1) % len(images)
        st.rerun()


def get_group_label(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=str)
    parts = []
    if "model" in df.columns:
        parts.append(df["model"].astype(str))
    if "imgsz" in df.columns:
        parts.append("imgsz=" + df["imgsz"].astype(str))
    if not parts:
        return pd.Series(["benchmark"] * len(df), index=df.index)
    label = parts[0]
    for part in parts[1:]:
        label = label + " | " + part
    return label


def first_metric_value(summary_df: pd.DataFrame, raw_df: pd.DataFrame, canonical: str) -> float | None:
    if canonical in raw_df.columns and raw_df[canonical].notna().any():
        return float(raw_df[canonical].mean())
    if canonical in summary_df.columns and summary_df[canonical].notna().any():
        return float(summary_df[canonical].mean())
    return None


def image_count_value(summary_df: pd.DataFrame, raw_df: pd.DataFrame) -> int | None:
    if not raw_df.empty:
        return int(len(raw_df))
    if "image_count" in summary_df.columns and summary_df["image_count"].notna().any():
        return int(summary_df["image_count"].sum())
    return None


def hit_rate_value(summary_df: pd.DataFrame, raw_df: pd.DataFrame) -> float | None:
    for df in [raw_df, summary_df]:
        if "hit_rate" in df.columns and df["hit_rate"].notna().any():
            value = float(df["hit_rate"].mean())
            return value * 100.0 if value <= 1.0 else value
        if "hit" in df.columns and df["hit"].notna().any():
            return float(df["hit"].mean()) * 100.0
    return None


def make_breakdown_df(summary_df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    source = summary_df if not summary_df.empty else raw_df
    if source.empty:
        return pd.DataFrame()
    required = ["read_ms", "preprocess_ms", "inference_ms", "postprocess_ms"]
    present = [col for col in required if col in source.columns and source[col].notna().any()]
    if not present:
        return pd.DataFrame()
    grouped = source.copy()
    grouped["benchmark"] = get_group_label(grouped)
    grouped = grouped.groupby("benchmark", dropna=False)[present].mean(numeric_only=True).reset_index()
    return grouped.melt(id_vars="benchmark", value_vars=present, var_name="stage", value_name="latency_ms")


def make_comparison_df(summary_df: pd.DataFrame, raw_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    source = summary_df if metric in summary_df.columns and summary_df[metric].notna().any() else raw_df
    if source.empty or metric not in source.columns:
        return pd.DataFrame()
    temp = source.copy()
    temp["benchmark"] = get_group_label(temp)
    return temp.groupby("benchmark", dropna=False)[metric].mean(numeric_only=True).reset_index()


def render_benchmark_charts(summary_df: pd.DataFrame, raw_df: pd.DataFrame) -> None:
    st.subheader("Benchmark Charts")
    breakdown_df = make_breakdown_df(summary_df, raw_df)
    if breakdown_df.empty:
        st.warning("Latency breakdown fields are missing: read/preprocess/inference/postprocess ms.")
    else:
        fig = px.bar(breakdown_df, x="benchmark", y="latency_ms", color="stage", title="Latency Breakdown", template=PLOT_TEMPLATE)
        fig.update_layout(barmode="stack", xaxis_title="Benchmark", yaxis_title="ms")
        st.plotly_chart(fig, use_container_width=True)

    hist_col_1, hist_col_2 = st.columns(2)
    with hist_col_1:
        if "wall_total_ms" in raw_df.columns and raw_df["wall_total_ms"].notna().any():
            fig = px.histogram(raw_df, x="wall_total_ms", nbins=30, title="Total Latency Distribution", template=PLOT_TEMPLATE)
            fig.update_layout(xaxis_title="wall_total_ms", yaxis_title="count")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No wall_total_ms field found; total latency distribution is not shown.")
    with hist_col_2:
        if "inference_ms" in raw_df.columns and raw_df["inference_ms"].notna().any():
            fig = px.histogram(raw_df, x="inference_ms", nbins=30, title="Inference Latency Distribution", template=PLOT_TEMPLATE)
            fig.update_layout(xaxis_title="inference_ms", yaxis_title="count")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No inference_ms field found; inference latency distribution is not shown.")

    compare_col_1, compare_col_2 = st.columns(2)
    with compare_col_1:
        fps_df = make_comparison_df(summary_df, raw_df, "fps")
        if fps_df.empty:
            st.warning("No fps or estimated_fps field found; FPS comparison is not shown.")
        else:
            fig = px.bar(fps_df, x="benchmark", y="fps", title="FPS Comparison", template=PLOT_TEMPLATE, text_auto=".2f")
            fig.update_layout(xaxis_title="Benchmark", yaxis_title="FPS")
            st.plotly_chart(fig, use_container_width=True)
    with compare_col_2:
        hit_df = make_comparison_df(summary_df, raw_df, "hit_rate")
        if hit_df.empty and "hit" in raw_df.columns:
            hit_df = make_comparison_df(summary_df, raw_df, "hit")
            if not hit_df.empty:
                hit_df["hit"] = hit_df["hit"] * 100.0
        if hit_df.empty:
            st.warning("No detection hit-rate field found; hit-rate comparison is not shown.")
        else:
            metric_col = "hit_rate" if "hit_rate" in hit_df.columns else "hit"
            if metric_col == "hit_rate" and hit_df[metric_col].max() <= 1.0:
                hit_df[metric_col] = hit_df[metric_col] * 100.0
            fig = px.bar(hit_df, x="benchmark", y=metric_col, title="Detection Hit Rate", template=PLOT_TEMPLATE, text_auto=".2f")
            fig.update_layout(xaxis_title="Benchmark", yaxis_title="%")
            st.plotly_chart(fig, use_container_width=True)

    if "wall_total_ms" in raw_df.columns and raw_df["wall_total_ms"].notna().any():
        sorted_latency = np.sort(raw_df["wall_total_ms"].dropna().to_numpy(dtype=float))
        cdf = np.arange(1, len(sorted_latency) + 1) / len(sorted_latency)
        cdf_df = pd.DataFrame({"wall_total_ms": sorted_latency, "cdf": cdf})
        fig = px.line(cdf_df, x="wall_total_ms", y="cdf", title="Latency CDF", template=PLOT_TEMPLATE)
        fig.update_layout(xaxis_title="wall_total_ms", yaxis_title="CDF")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No wall_total_ms field found; latency CDF is not shown.")


def tab_benchmark_dashboard() -> None:
    summary_path = BENCHMARK_DIR / "summary_mendeley_benchmark.csv"
    raw_path = BENCHMARK_DIR / "raw_mendeley_benchmark.csv"
    per_image_path = BENCHMARK_DIR / "per_image_mendeley_benchmark.csv"
    st.subheader("Benchmark Dashboard")
    st.caption(f"Reading benchmark outputs from {BENCHMARK_DIR}")

    if not summary_path.exists():
        st.warning(f"Missing summary CSV: {summary_path}")
    summary_df = normalize_columns(load_csv(str(summary_path)))

    raw_source_path = raw_path if raw_path.exists() else per_image_path
    if not raw_path.exists():
        st.warning(f"Missing raw CSV: {raw_path}. Trying {per_image_path} instead.")
    if not raw_source_path.exists():
        st.warning(f"Missing per-image CSV: {per_image_path}")
    raw_df = normalize_columns(load_csv(str(raw_source_path)))

    if summary_df.empty and raw_df.empty:
        st.info("No benchmark CSV data is available yet.")
        return

    metric_cols = st.columns(5)
    metric_cols[0].metric("Images", image_count_value(summary_df, raw_df) or "N/A")
    avg_total = first_metric_value(summary_df, raw_df, "wall_total_ms")
    if avg_total is None:
        metric_cols[1].metric("Avg Total Latency", "N/A")
        st.warning("No wall_total_ms-compatible field found; total latency metrics and plots are limited.")
    else:
        metric_cols[1].metric("Avg Total Latency", format_ms(avg_total))
    metric_cols[2].metric("Avg Inference", format_ms(first_metric_value(summary_df, raw_df, "inference_ms")))
    metric_cols[3].metric("Avg FPS", format_float(first_metric_value(summary_df, raw_df, "fps")))
    metric_cols[4].metric("Detection Hit Rate", format_float(hit_rate_value(summary_df, raw_df), "%"))

    with st.expander("Detected CSV fields", expanded=False):
        st.write("Summary columns:", list(summary_df.columns) if not summary_df.empty else [])
        st.write("Per-image/raw columns:", list(raw_df.columns) if not raw_df.empty else [])
    render_benchmark_charts(summary_df, raw_df)


def tab_migration_status() -> None:
    st.subheader("AIOS / RKNN Migration Status")
    statuses = pd.DataFrame([
        {"Item": "QEMU StarryOS boot", "Status": "Done", "Score": 1.0},
        {"Item": "Orange Pi Linux boot", "Status": "Done", "Score": 1.0},
        {"Item": "image.fit generation", "Status": "Done", "Score": 1.0},
        {"Item": "serial debug link", "Status": "Done", "Score": 1.0},
        {"Item": "RK3588 StarryOS kernel entry", "Status": "Partial", "Score": 0.5},
        {"Item": "RKNN conversion", "Status": "Planned", "Score": 0.0},
        {"Item": "RK3588 NPU benchmark", "Status": "Planned", "Score": 0.0},
        {"Item": "StarryOS NPU integration", "Status": "Planned", "Score": 0.0},
    ])
    progress = float(statuses["Score"].mean())
    status_col, flow_col = st.columns([1.2, 1.0], gap="large")
    with status_col:
        st.dataframe(statuses.drop(columns=["Score"]), use_container_width=True, hide_index=True)
        st.progress(progress, text=f"Current completion: {progress * 100:.1f}%")
    with flow_col:
        metric_card("Migration Chain", "PyTorch / YOLO -> ONNX -> RKNN -> RK3588 NPU -> StarryOS", "Backend replacement path")
        st.markdown("### Next RKNN Path")
        st.markdown(
            """
            <div class="metric-card">
                <div class="small-muted">
                    Current platform is used for host-side CPU pre-experiments and metric template construction.
                    Later, the inference backend can be replaced with RKNN Runtime / RK3588 NPU, migrating this monitor
                    into an RK3588 NPU inference pipeline monitoring tool.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    fig = px.bar(statuses, x="Score", y="Item", color="Status", orientation="h", title="Migration Progress by Work Item", template=PLOT_TEMPLATE, range_x=[0, 1], color_discrete_map={"Done": "#23d18b", "Partial": "#f5c542", "Planned": "#4d7cff"})
    fig.update_layout(xaxis_title="Completion", yaxis_title="", height=430)
    st.plotly_chart(fig, use_container_width=True)


live_tab, dashboard_tab, status_tab = st.tabs(["Live Inference Monitor", "Benchmark Dashboard", "AIOS / RKNN Migration Status"])
with live_tab:
    tab_live_inference()
with dashboard_tab:
    tab_benchmark_dashboard()
with status_tab:
    tab_migration_status()
