#!/usr/bin/env python3
"""Generate report figures for Mendeley Tennis Ball CPU inference benchmarks.

The script reads benchmark CSV files produced by several worker versions,
normalizes common column variants, parses Pascal VOC XML or YOLO TXT labels when
available, and skips figures whose source data is absent.
"""
from __future__ import annotations

import random
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np
import pandas as pd

try:
    import cv2
except Exception:
    cv2 = None

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mendeley_raw"
FIG_DIR = ROOT / "figures_mendeley"
OUTPUT_DIRS = [
    "outputs_mendeley_test",
    "outputs_mendeley_yolov8n_multisize",
    "outputs_mendeley_model_compare",
    "outputs_mendeley_model_compare_light",
    "outputs_mendeley",
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FIGURE_INDEX: List[Dict[str, str]] = []
WARNINGS: List[str] = []


def warn(message: str) -> None:
    WARNINGS.append(message)
    print(f"WARNING: {message}")


def ensure_output_dir() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def clean_numeric(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def normalize_benchmark_frame(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower_map = {c.lower(): c for c in df.columns}
    aliases = {
        "avg_infer_ms": "inference_ms",
        "infer_ms": "inference_ms",
        "inference_time_ms": "inference_ms",
        "latency_ms": "inference_ms",
        "mean_infer_ms": "inference_ms",
        "fps": "estimated_fps",
        "throughput_fps": "estimated_fps",
        "image": "image_name",
        "filename": "image_name",
        "img": "image_name",
        "pred_boxes_tennis": "pred_boxes",
        "predicted_boxes": "pred_boxes",
        "gt_box_count": "gt_boxes",
        "prediction_count": "pred_boxes",
    }
    for old_lower, new in aliases.items():
        old = lower_map.get(old_lower)
        if old and old != new and new not in df.columns:
            df = df.rename(columns={old: new})

    if "model" in df.columns:
        df["model_name"] = df["model"].astype(str).map(lambda x: Path(x).name)
    elif "model_name" not in df.columns:
        df["model_name"] = "unknown_model"

    if "imgsz" in df.columns:
        df["imgsz"] = pd.to_numeric(df["imgsz"], errors="coerce")
    elif "image_size" in df.columns:
        df["imgsz"] = pd.to_numeric(df["image_size"], errors="coerce")

    numeric_candidates = [
        "repeat", "images", "gt_boxes", "pred_boxes", "tp50", "fp50", "fn50",
        "precision50", "recall50", "f1_50", "mean_iou_tp", "inference_ms",
        "estimated_fps", "imgsz", "model_size_mb",
    ]
    df = clean_numeric(df, numeric_candidates)

    if "estimated_fps" not in df.columns and "inference_ms" in df.columns:
        df["estimated_fps"] = np.where(df["inference_ms"] > 0, 1000.0 / df["inference_ms"], np.nan)

    if kind == "summary":
        if "precision50" not in df.columns and {"tp50", "fp50"}.issubset(df.columns):
            denom = df["tp50"] + df["fp50"]
            df["precision50"] = np.where(denom > 0, df["tp50"] / denom, np.nan)
        if "recall50" not in df.columns and {"tp50", "fn50"}.issubset(df.columns):
            denom = df["tp50"] + df["fn50"]
            df["recall50"] = np.where(denom > 0, df["tp50"] / denom, np.nan)
        if "f1_50" not in df.columns and {"precision50", "recall50"}.issubset(df.columns):
            denom = df["precision50"] + df["recall50"]
            df["f1_50"] = np.where(denom > 0, 2 * df["precision50"] * df["recall50"] / denom, np.nan)
    return df


def add_model_sizes(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return summary_df
    df = summary_df.copy()
    if "model_size_mb" not in df.columns:
        df["model_size_mb"] = np.nan
    for idx, row in df.iterrows():
        if pd.notna(row.get("model_size_mb")):
            continue
        model = str(row.get("model", row.get("model_name", "")))
        for candidate in [ROOT / model, ROOT / Path(model).name]:
            if candidate.exists() and candidate.is_file():
                df.loc[idx, "model_size_mb"] = candidate.stat().st_size / (1024 * 1024)
                break
    return df


def load_benchmark_data() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Load raw/per-image and summary benchmark CSVs with fallback directories."""
    raw_frames: List[pd.DataFrame] = []
    summary_frames: List[pd.DataFrame] = []
    sources: Dict[str, str] = {}
    for dirname in OUTPUT_DIRS:
        out_dir = ROOT / dirname
        if not out_dir.exists():
            continue
        raw_path = None
        for candidate in ["raw_mendeley_benchmark.csv", "per_image_mendeley_benchmark.csv"]:
            p = out_dir / candidate
            if p.exists():
                raw_path = p
                break
        if raw_path is not None:
            try:
                raw_df = pd.read_csv(raw_path)
                raw_df = normalize_benchmark_frame(raw_df, "raw")
                raw_df["data_source"] = dirname
                raw_df["source_file"] = raw_path.name
                raw_frames.append(raw_df)
                sources.setdefault("raw", str(raw_path.relative_to(ROOT)))
            except Exception as exc:
                warn(f"Could not read {raw_path}: {exc}")
        summary_path = out_dir / "summary_mendeley_benchmark.csv"
        if summary_path.exists():
            try:
                summary_df = pd.read_csv(summary_path)
                summary_df = normalize_benchmark_frame(summary_df, "summary")
                summary_df["data_source"] = dirname
                summary_df["source_file"] = summary_path.name
                summary_frames.append(summary_df)
                sources.setdefault("summary", str(summary_path.relative_to(ROOT)))
            except Exception as exc:
                warn(f"Could not read {summary_path}: {exc}")
    raw_all = pd.concat(raw_frames, ignore_index=True, sort=False) if raw_frames else pd.DataFrame()
    summary_all = pd.concat(summary_frames, ignore_index=True, sort=False) if summary_frames else pd.DataFrame()
    if raw_all.empty:
        warn("No raw/per-image benchmark CSV was found in configured output directories.")
    if summary_all.empty:
        warn("No summary benchmark CSV was found in configured output directories.")
    else:
        summary_all = add_model_sizes(summary_all)
    return raw_all, summary_all, sources


def read_image_size(path: Path) -> Optional[Tuple[int, int]]:
    if cv2 is None:
        return None
    image = cv2.imread(str(path))
    if image is None:
        return None
    h, w = image.shape[:2]
    return int(w), int(h)


def make_box_record(label: str, xmin: float, ymin: float, xmax: float, ymax: float,
                    img_w: int, img_h: int, source: str, ann_path: Path) -> Dict[str, object]:
    xmin = max(0.0, min(float(img_w), xmin))
    xmax = max(0.0, min(float(img_w), xmax))
    ymin = max(0.0, min(float(img_h), ymin))
    ymax = max(0.0, min(float(img_h), ymax))
    width = max(0.0, xmax - xmin)
    height = max(0.0, ymax - ymin)
    area = width * height
    image_area = max(1.0, float(img_w * img_h))
    return {
        "class_id": label,
        "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
        "bbox_width_px": width,
        "bbox_height_px": height,
        "bbox_area_px": area,
        "bbox_area_ratio": area / image_area,
        "bbox_aspect_ratio": width / height if height > 0 else np.nan,
        "center_x_norm": ((xmin + xmax) / 2) / img_w if img_w else np.nan,
        "center_y_norm": ((ymin + ymax) / 2) / img_h if img_h else np.nan,
        "annotation_type": source,
        "annotation_file": str(ann_path.relative_to(DATA_DIR)) if ann_path.is_relative_to(DATA_DIR) else ann_path.name,
    }


def parse_voc_xml(xml_path: Path, img_w: int, img_h: int) -> List[Dict[str, object]]:
    boxes = []
    try:
        root = ET.parse(xml_path).getroot()
    except Exception as exc:
        warn(f"Could not parse XML {xml_path.name}: {exc}")
        return boxes
    for obj in root.findall(".//object"):
        label = obj.findtext("name", default="object")
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            xmin = float(bnd.findtext("xmin", "nan"))
            ymin = float(bnd.findtext("ymin", "nan"))
            xmax = float(bnd.findtext("xmax", "nan"))
            ymax = float(bnd.findtext("ymax", "nan"))
        except ValueError:
            continue
        boxes.append(make_box_record(label, xmin, ymin, xmax, ymax, img_w, img_h, "voc_xml", xml_path))
    return boxes


def parse_yolo_txt(txt_path: Path, img_w: int, img_h: int) -> List[Dict[str, object]]:
    boxes = []
    try:
        lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception as exc:
        warn(f"Could not read TXT {txt_path.name}: {exc}")
        return boxes
    for line_no, line in enumerate(lines, start=1):
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls, xc, yc, bw, bh = parts[:5]
            xc, yc, bw, bh = map(float, [xc, yc, bw, bh])
        except ValueError:
            warn(f"Invalid YOLO row in {txt_path.name}:{line_no}")
            continue
        xmin = (xc - bw / 2) * img_w
        xmax = (xc + bw / 2) * img_w
        ymin = (yc - bh / 2) * img_h
        ymax = (yc + bh / 2) * img_h
        boxes.append(make_box_record(str(cls), xmin, ymin, xmax, ymax, img_w, img_h, "yolo_txt", txt_path))
    return boxes


def parse_dataset_annotations() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse image metadata and Pascal VOC / YOLO annotation boxes."""
    if not DATA_DIR.exists():
        warn(f"Dataset directory does not exist: {DATA_DIR}")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    files = [p for p in DATA_DIR.rglob("*") if p.is_file()]
    file_stats = pd.DataFrame([{"suffix": p.suffix.lower() or "[no suffix]", "count": 1} for p in files])
    if not file_stats.empty:
        file_stats = file_stats.groupby("suffix", as_index=False)["count"].sum().sort_values("count", ascending=False)
    images = sorted([p for p in files if p.suffix.lower() in IMAGE_EXTS])
    xml_count = sum(1 for p in files if p.suffix.lower() == ".xml")
    txt_count = sum(1 for p in files if p.suffix.lower() == ".txt")
    if xml_count == 0 and txt_count == 0:
        warn("No XML or YOLO TXT annotation files found; annotation figures will be skipped.")
    image_rows: List[Dict[str, object]] = []
    box_rows: List[Dict[str, object]] = []
    for image_path in images:
        size = read_image_size(image_path)
        if size is None:
            warn(f"Could not read image size for {image_path.name}; skipping annotation conversion.")
            continue
        img_w, img_h = size
        boxes: List[Dict[str, object]] = []
        xml_path = image_path.with_suffix(".xml")
        txt_path = image_path.with_suffix(".txt")
        if xml_path.exists():
            boxes = parse_voc_xml(xml_path, img_w, img_h)
        elif txt_path.exists():
            boxes = parse_yolo_txt(txt_path, img_w, img_h)
        for box in boxes:
            box["image_name"] = image_path.name
            box["image_relpath"] = str(image_path.relative_to(DATA_DIR))
            box["image_width"] = img_w
            box["image_height"] = img_h
            box_rows.append(box)
        image_rows.append({
            "image_name": image_path.name,
            "image_relpath": str(image_path.relative_to(DATA_DIR)),
            "image_width": img_w,
            "image_height": img_h,
            "image_area_px": img_w * img_h,
            "image_aspect_ratio": img_w / img_h if img_h else np.nan,
            "object_count": len(boxes),
            "annotation_type": boxes[0]["annotation_type"] if boxes else "none",
            "image_path": str(image_path),
        })
    return pd.DataFrame(image_rows), pd.DataFrame(box_rows), file_stats


def save_figure(fig: plt.Figure, filename: str, title: str, data_source: str,
                suggested_chapter: str, caption_cn: str, note: str = "") -> None:
    ensure_output_dir()
    path = FIG_DIR / filename
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    figure_id = f"F{len(FIGURE_INDEX) + 1:02d}"
    FIGURE_INDEX.append({
        "figure_id": figure_id,
        "filename": filename,
        "title": title,
        "data_source": data_source,
        "suggested_chapter": suggested_chapter,
        "caption_cn": caption_cn,
        "note": note,
    })


def setup_ax(title: str, xlabel: str = "", ylabel: str = ""):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    return fig, ax


def nonempty(df: pd.DataFrame, cols: List[str]) -> bool:
    return not df.empty and all(c in df.columns for c in cols) and df[cols].dropna(how="all").shape[0] > 0


def plot_dataset_figures(images_df: pd.DataFrame, boxes_df: pd.DataFrame, file_stats: pd.DataFrame) -> None:
    if not file_stats.empty:
        fig, ax = setup_ax("Dataset File Type Distribution", "File suffix", "Count")
        ax.bar(file_stats["suffix"], file_stats["count"], color="#4C78A8")
        ax.tick_params(axis="x", rotation=45)
        save_figure(fig, "fig_01_file_type_distribution.png", "Dataset File Type Distribution", "data/mendeley_raw", "Dataset", "?????????????????????????????????")
    if images_df.empty:
        warn("No readable images found; dataset image figures skipped.")
        return
    fig, ax = setup_ax("Image Resolution Scatter", "Width (px)", "Height (px)")
    ax.scatter(images_df["image_width"], images_df["image_height"], alpha=0.75, color="#F58518")
    save_figure(fig, "fig_02_image_resolution_scatter.png", "Image Resolution Scatter", "data/mendeley_raw", "Dataset", "?????????????????????????????????")
    for col, title, xlabel, fname, color in [
        ("image_width", "Image Width Distribution", "Width (px)", "fig_03_image_width_histogram.png", "#54A24B"),
        ("image_height", "Image Height Distribution", "Height (px)", "fig_04_image_height_histogram.png", "#B279A2"),
        ("image_aspect_ratio", "Image Aspect Ratio Distribution", "Width / Height", "fig_05_image_aspect_ratio_histogram.png", "#E45756"),
        ("object_count", "Objects Per Image", "Object count", "fig_06_objects_per_image_histogram.png", "#72B7B2"),
    ]:
        values = images_df[col].dropna()
        fig, ax = setup_ax(title, xlabel, "Images")
        ax.hist(values, bins=min(20, max(5, values.nunique())), color=color, edgecolor="white")
        save_figure(fig, fname, title, "data/mendeley_raw", "Dataset", f"??{title}????? Mendeley ??????????????")
    counts = images_df["annotation_type"].value_counts()
    fig, ax = setup_ax("Annotation Source Per Image", "Annotation type", "Images")
    ax.bar(counts.index.astype(str), counts.values, color="#9D755D")
    save_figure(fig, "fig_07_annotation_source_counts.png", "Annotation Source Per Image", "data/mendeley_raw", "Dataset", "????????????????????? YOLO TXT fallback ???")
    if boxes_df.empty:
        warn("No parsed annotation boxes; bbox figures skipped.")
    else:
        for col, title, xlabel, fname, color in [
            ("bbox_width_px", "Bounding Box Width Distribution", "Box width (px)", "fig_08_bbox_width_histogram.png", "#4C78A8"),
            ("bbox_height_px", "Bounding Box Height Distribution", "Box height (px)", "fig_09_bbox_height_histogram.png", "#F58518"),
            ("bbox_area_ratio", "Bounding Box Area Ratio", "Box area / image area", "fig_10_bbox_area_ratio_histogram.png", "#54A24B"),
            ("bbox_aspect_ratio", "Bounding Box Aspect Ratio", "Box width / height", "fig_11_bbox_aspect_ratio_histogram.png", "#E45756"),
        ]:
            values = boxes_df[col].replace([np.inf, -np.inf], np.nan).dropna()
            if values.empty:
                continue
            fig, ax = setup_ax(title, xlabel, "Boxes")
            ax.hist(values, bins=20, color=color, edgecolor="white")
            save_figure(fig, fname, title, "data/mendeley_raw", "Dataset", f"?????? {xlabel} ???????????????????")
        fig, ax = setup_ax("Bounding Box Center Distribution", "Normalized center x", "Normalized center y")
        ax.scatter(boxes_df["center_x_norm"], boxes_df["center_y_norm"], alpha=0.7, color="#B279A2")
        ax.set_xlim(0, 1); ax.set_ylim(1, 0)
        save_figure(fig, "fig_12_bbox_center_scatter.png", "Bounding Box Center Distribution", "data/mendeley_raw", "Dataset", "????????????????????????")
        fig, ax = setup_ax("Bounding Box Center Heatmap", "Normalized center x", "Normalized center y")
        h = ax.hist2d(boxes_df["center_x_norm"], boxes_df["center_y_norm"], bins=10, range=[[0, 1], [0, 1]], cmap="Blues")
        fig.colorbar(h[3], ax=ax, label="Boxes")
        ax.set_ylim(1, 0)
        save_figure(fig, "fig_13_bbox_center_heatmap.png", "Bounding Box Center Heatmap", "data/mendeley_raw", "Dataset", "??????????????????????????")
        class_counts = boxes_df["class_id"].astype(str).value_counts().reset_index()
        class_counts.columns = ["class_id", "count"]
        fig, ax = setup_ax("Annotation Class Counts", "Class id/name", "Boxes")
        ax.bar(class_counts["class_id"], class_counts["count"], color="#FF9DA6")
        save_figure(fig, "fig_14_annotation_class_counts.png", "Annotation Class Counts", "data/mendeley_raw", "Dataset", "?????????YOLO TXT ???? class id ???")
    plot_sample_grid(images_df, boxes_df)


def plot_sample_grid(images_df: pd.DataFrame, boxes_df: pd.DataFrame) -> None:
    if cv2 is None or images_df.empty:
        warn("OpenCV unavailable or no images; sample grid skipped.")
        return
    sample_df = images_df.sample(n=min(12, len(images_df)), random_state=7).reset_index(drop=True)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    box_groups = {k: v for k, v in boxes_df.groupby("image_name")} if not boxes_df.empty else {}
    for ax, (_, row) in zip(axes.ravel(), sample_df.iterrows()):
        img = cv2.imread(row["image_path"])
        if img is None:
            ax.axis("off")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        group = box_groups.get(row["image_name"])
        if group is not None:
            for _, box in group.iterrows():
                ax.add_patch(Rectangle((box["xmin"], box["ymin"]), box["bbox_width_px"], box["bbox_height_px"], fill=False, edgecolor="#00FF66", linewidth=1.5))
        ax.set_title(row["image_name"], fontsize=8)
        ax.axis("off")
    for ax in axes.ravel()[len(sample_df):]:
        ax.axis("off")
    fig.suptitle("Sample Images With Ground Truth Boxes", fontsize=13)
    save_figure(fig, "fig_15_sample_gt_grid.png", "Sample Images With Ground Truth Boxes", "data/mendeley_raw", "Dataset", "???? 12 ?????? GT ??????????????????")


def aggregate_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return summary_df
    group_cols = [c for c in ["data_source", "model_name", "imgsz"] if c in summary_df.columns]
    numeric_cols = [c for c in summary_df.select_dtypes(include=[np.number]).columns.tolist() if c not in group_cols]
    return summary_df.groupby(group_cols, dropna=False)[numeric_cols].mean().reset_index()


def label_series(df: pd.DataFrame) -> pd.Series:
    labels = []
    for _, row in df.iterrows():
        label = str(row.get("model_name", "model"))
        if pd.notna(row.get("imgsz", np.nan)):
            label += f"@{int(row['imgsz'])}"
        if "data_source" in df.columns:
            label += f"\n{row.get('data_source')}"
        labels.append(label)
    return pd.Series(labels, index=df.index)


def plot_latency_figures(raw_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    if summary_df.empty and raw_df.empty:
        warn("No benchmark data; latency figures skipped.")
        return
    agg = aggregate_summary(summary_df)
    if nonempty(agg, ["inference_ms"]):
        ordered = agg.sort_values("inference_ms")
        fig, ax = setup_ax("Mean Inference Latency", "Configuration", "Inference latency (ms)")
        ax.bar(label_series(ordered), ordered["inference_ms"], color="#4C78A8")
        ax.tick_params(axis="x", rotation=70, labelsize=7)
        save_figure(fig, "fig_16_mean_inference_latency.png", "Mean Inference Latency", "benchmark summary CSV", "Benchmark", "?????????????? CPU ???????????")
    if nonempty(agg, ["estimated_fps"]):
        ordered = agg.sort_values("estimated_fps", ascending=False)
        fig, ax = setup_ax("Estimated Inference FPS", "Configuration", "FPS from inference time")
        ax.bar(label_series(ordered), ordered["estimated_fps"], color="#F58518")
        ax.tick_params(axis="x", rotation=70, labelsize=7)
        save_figure(fig, "fig_17_estimated_fps.png", "Estimated Inference FPS", "benchmark summary CSV", "Benchmark", "???????????? FPS??????? CPU inference throughput?")
    if nonempty(agg, ["imgsz", "inference_ms"]):
        fig, ax = setup_ax("Latency vs Input Size", "Input size (px)", "Inference latency (ms)")
        for name, group in agg.groupby("model_name"):
            g = group.sort_values("imgsz")
            ax.plot(g["imgsz"], g["inference_ms"], marker="o", label=name)
        ax.legend(fontsize=8)
        save_figure(fig, "fig_18_latency_vs_input_size.png", "Latency vs Input Size", "benchmark summary CSV", "Benchmark", "????????? CPU ??????????")
    if nonempty(agg, ["imgsz", "estimated_fps"]):
        fig, ax = setup_ax("FPS vs Input Size", "Input size (px)", "Estimated FPS")
        for name, group in agg.groupby("model_name"):
            g = group.sort_values("imgsz")
            ax.plot(g["imgsz"], g["estimated_fps"], marker="o", label=name)
        ax.legend(fontsize=8)
        save_figure(fig, "fig_19_fps_vs_input_size.png", "FPS vs Input Size", "benchmark summary CSV", "Benchmark", "?????????? CPU ????????")
    if nonempty(agg, ["inference_ms", "estimated_fps"]):
        fig, ax = setup_ax("Latency Throughput Tradeoff", "Inference latency (ms)", "Estimated FPS")
        ax.scatter(agg["inference_ms"], agg["estimated_fps"], s=70, color="#54A24B")
        for _, row in agg.iterrows():
            ax.annotate(str(row.get("model_name", "")), (row["inference_ms"], row["estimated_fps"]), fontsize=7)
        save_figure(fig, "fig_20_latency_throughput_tradeoff.png", "Latency Throughput Tradeoff", "benchmark summary CSV", "Benchmark", "???????????????????")
    if nonempty(agg, ["model_size_mb", "inference_ms"]):
        valid = agg.dropna(subset=["model_size_mb", "inference_ms"])
        if not valid.empty:
            fig, ax = setup_ax("Model Size vs Latency", "Model size (MB)", "Inference latency (ms)")
            ax.scatter(valid["model_size_mb"], valid["inference_ms"], s=80, color="#E45756")
            for _, row in valid.iterrows():
                ax.annotate(str(row.get("model_name", "")), (row["model_size_mb"], row["inference_ms"]), fontsize=7)
            save_figure(fig, "fig_21_model_size_vs_latency.png", "Model Size vs Latency", "benchmark summary CSV + local .pt files", "Benchmark", "??????????? CPU ?????????????????")
    if nonempty(raw_df, ["inference_ms"]):
        raw_valid = raw_df.dropna(subset=["inference_ms"])
        fig, ax = setup_ax("Per Image Inference Latency Distribution", "Inference latency (ms)", "Images")
        ax.hist(raw_valid["inference_ms"], bins=25, color="#72B7B2", edgecolor="white")
        save_figure(fig, "fig_22_per_image_latency_histogram.png", "Per Image Inference Latency Distribution", "benchmark raw/per-image CSV", "Benchmark", "?????????????? CPU benchmark ???????")
        fig, ax = setup_ax("Per Image Latency Sequence", "Image index", "Inference latency (ms)")
        ax.plot(np.arange(len(raw_valid)), raw_valid["inference_ms"].to_numpy(), linewidth=1.0, color="#B279A2")
        save_figure(fig, "fig_23_per_image_latency_sequence.png", "Per Image Latency Sequence", "benchmark raw/per-image CSV", "Benchmark", "????????????????????????")
        if "model_name" in raw_valid.columns:
            fig, ax = setup_ax("Per Image Latency by Model", "Model", "Inference latency (ms)")
            groups = [g["inference_ms"].dropna().values for _, g in raw_valid.groupby("model_name")]
            labels = [str(k) for k, _ in raw_valid.groupby("model_name")]
            ax.boxplot(groups, tick_labels=labels, showfliers=False)
            ax.tick_params(axis="x", rotation=45)
            save_figure(fig, "fig_24_latency_boxplot_by_model.png", "Per Image Latency by Model", "benchmark raw/per-image CSV", "Benchmark", "????????????????????")


def plot_detection_figures(summary_df: pd.DataFrame, raw_df: pd.DataFrame) -> None:
    if summary_df.empty:
        warn("No summary data; detection figures skipped.")
        return
    agg = aggregate_summary(summary_df)
    metrics = [m for m in ["precision50", "recall50", "f1_50"] if m in agg.columns]
    if metrics:
        ordered = agg.sort_values(metrics[-1], ascending=False)
        x = np.arange(len(ordered)); width = 0.24
        fig, ax = setup_ax("Detection Metrics at IoU 0.50", "Configuration", "Score")
        for i, metric in enumerate(metrics):
            ax.bar(x + (i - 1) * width, ordered[metric], width=width, label=metric)
        ax.set_xticks(x); ax.set_xticklabels(label_series(ordered), rotation=70, fontsize=7)
        ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
        save_figure(fig, "fig_25_detection_metrics_iou50.png", "Detection Metrics at IoU 0.50", "benchmark summary CSV", "Detection", "?? precision?recall ? F1?????? YOLO ??????????????")
    count_cols = [c for c in ["tp50", "fp50", "fn50"] if c in agg.columns]
    if count_cols:
        ordered = agg.sort_values("model_name"); x = np.arange(len(ordered)); bottom = np.zeros(len(ordered))
        colors = {"tp50": "#54A24B", "fp50": "#E45756", "fn50": "#F58518"}
        fig, ax = setup_ax("TP FP FN Counts at IoU 0.50", "Configuration", "Boxes")
        for col in count_cols:
            vals = ordered[col].fillna(0).to_numpy()
            ax.bar(x, vals, bottom=bottom, label=col, color=colors.get(col)); bottom += vals
        ax.set_xticks(x); ax.set_xticklabels(label_series(ordered), rotation=70, fontsize=7); ax.legend(fontsize=8)
        save_figure(fig, "fig_26_tp_fp_fn_stacked.png", "TP FP FN Counts at IoU 0.50", "benchmark summary CSV", "Detection", "???? TP?FP?FN ???????????????")
    if nonempty(agg, ["mean_iou_tp"]):
        ordered = agg.sort_values("mean_iou_tp", ascending=False)
        fig, ax = setup_ax("Mean IoU of True Positives", "Configuration", "Mean IoU")
        ax.bar(label_series(ordered), ordered["mean_iou_tp"], color="#4C78A8")
        ax.tick_params(axis="x", rotation=70, labelsize=7); ax.set_ylim(0, 1.05)
        save_figure(fig, "fig_27_mean_iou_true_positives.png", "Mean IoU of True Positives", "benchmark summary CSV", "Detection", "?????????? IoU??????????")
    if nonempty(agg, ["recall50", "inference_ms"]):
        fig, ax = setup_ax("Recall Latency Tradeoff", "Inference latency (ms)", "Recall@0.50")
        ax.scatter(agg["inference_ms"], agg["recall50"], s=75, color="#9D755D")
        for _, row in agg.iterrows(): ax.annotate(str(row.get("model_name", "")), (row["inference_ms"], row["recall50"]), fontsize=7)
        save_figure(fig, "fig_28_recall_latency_tradeoff.png", "Recall Latency Tradeoff", "benchmark summary CSV", "Detection", "???????? CPU ????????????????????")
    if nonempty(agg, ["f1_50", "estimated_fps"]):
        fig, ax = setup_ax("F1 FPS Tradeoff", "Estimated FPS", "F1@0.50")
        ax.scatter(agg["estimated_fps"], agg["f1_50"], s=75, color="#FF9DA6")
        for _, row in agg.iterrows(): ax.annotate(str(row.get("model_name", "")), (row["estimated_fps"], row["f1_50"]), fontsize=7)
        save_figure(fig, "fig_29_f1_fps_tradeoff.png", "F1 FPS Tradeoff", "benchmark summary CSV", "Detection", "? F1 ? FPS ???????????? CPU benchmark ???????")
    if nonempty(agg, ["gt_boxes", "pred_boxes"]):
        ordered = agg.sort_values("model_name"); x = np.arange(len(ordered))
        fig, ax = setup_ax("Ground Truth vs Predicted Boxes", "Configuration", "Boxes")
        ax.bar(x - 0.18, ordered["gt_boxes"], width=0.36, label="GT boxes", color="#4C78A8")
        ax.bar(x + 0.18, ordered["pred_boxes"], width=0.36, label="Predicted boxes", color="#F58518")
        ax.set_xticks(x); ax.set_xticklabels(label_series(ordered), rotation=70, fontsize=7); ax.legend(fontsize=8)
        save_figure(fig, "fig_30_gt_vs_predicted_boxes.png", "Ground Truth vs Predicted Boxes", "benchmark summary CSV", "Detection", "?? GT ???????????????????????")
    if nonempty(raw_df, ["tp50", "fp50", "fn50"]):
        raw_valid = raw_df[["tp50", "fp50", "fn50"]].fillna(0)
        fig, ax = setup_ax("Per Image Detection Outcome", "Image index", "Count")
        ax.plot(raw_valid["tp50"].to_numpy(), label="tp50", color="#54A24B", linewidth=1)
        ax.plot(raw_valid["fp50"].to_numpy(), label="fp50", color="#E45756", linewidth=1)
        ax.plot(raw_valid["fn50"].to_numpy(), label="fn50", color="#F58518", linewidth=1)
        ax.legend(fontsize=8)
        save_figure(fig, "fig_31_per_image_detection_outcome.png", "Per Image Detection Outcome", "benchmark raw/per-image CSV", "Detection", "??????? TP?FP?FN???????????????")


def draw_flow(ax, boxes: List[Tuple[float, float, str]], arrows: bool = True) -> None:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for x, y, text in boxes:
        rect = Rectangle((x - 0.11, y - 0.05), 0.22, 0.10, facecolor="#E8F1FB", edgecolor="#4C78A8", linewidth=1.4)
        ax.add_patch(rect); ax.text(x, y, text, ha="center", va="center", fontsize=9)
    if arrows:
        for (x1, y1, _), (x2, y2, _) in zip(boxes[:-1], boxes[1:]):
            ax.add_patch(FancyArrowPatch((x1 + 0.12, y1), (x2 - 0.12, y2), arrowstyle="->", mutation_scale=12, linewidth=1.2, color="#333333"))


def save_diagram(filename: str, title: str, boxes: List[Tuple[float, float, str]], caption: str, note: str = "") -> None:
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    draw_flow(ax, boxes)
    ax.set_title(title, fontsize=12)
    save_figure(fig, filename, title, "matplotlib diagram", "Method", caption, note)


def plot_report_diagrams() -> None:
    save_diagram("fig_32_cpu_benchmark_pipeline.png", "CPU Benchmark Pipeline", [(0.12, 0.5, "Mendeley\nImages"), (0.35, 0.5, "YOLOv8\nPretrained"), (0.58, 0.5, "WSL CPU\nInference"), (0.82, 0.5, "CSV Metrics\nFigures")], "????????????????WSL CPU ???????????")
    save_diagram("fig_33_experiment_scope.png", "Experiment Scope Positioning", [(0.14, 0.5, "No Training"), (0.38, 0.5, "No Fine-tuning"), (0.62, 0.5, "No RK3588\nNPU Test"), (0.86, 0.5, "Host CPU\nBenchmark")], "???????????? CPU benchmark??????????? RK3588 NPU ???")
    save_diagram("fig_34_rknn_deployment_link.png", "RKNN Deployment Linkage", [(0.12, 0.5, "PyTorch\nYOLOv8"), (0.34, 0.5, "ONNX\nExport"), (0.56, 0.5, "RKNN\nConvert"), (0.78, 0.5, "RK3588\nNPU")], "??????? RKNN ?????????????? NPU ?????", "Conceptual diagram only; not measured NPU performance.")
    save_diagram("fig_35_data_annotation_flow.png", "Dataset Annotation Parsing Flow", [(0.12, 0.5, "Scan\nImages"), (0.35, 0.5, "Try VOC\nXML"), (0.58, 0.5, "Fallback\nYOLO TXT"), (0.82, 0.5, "BBox\nStatistics")], "???????? Pascal VOC XML???? XML ??? YOLO TXT ?? fallback?")
    save_diagram("fig_36_metric_normalization_flow.png", "Benchmark Metric Normalization", [(0.12, 0.5, "Raw CSV"), (0.35, 0.5, "Column\nAliases"), (0.58, 0.5, "Unified\nMetrics"), (0.82, 0.5, "Plots and\nTables")], "??????? worker ????? CSV ?????????????????")
    save_diagram("fig_37_report_usage_map.png", "Report Usage Map", [(0.12, 0.5, "Dataset\nChapter"), (0.35, 0.5, "Method\nChapter"), (0.58, 0.5, "Benchmark\nChapter"), (0.82, 0.5, "Discussion\nChapter")], "???????????????????????????")


def build_dataset_statistics(images_df: pd.DataFrame, boxes_df: pd.DataFrame, file_stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    def add(metric: str, value, note: str = ""):
        rows.append({"metric": metric, "value": value, "note": note})
    add("image_count", len(images_df), "Readable image files")
    add("annotation_box_count", len(boxes_df), "Parsed XML or YOLO TXT boxes")
    if not images_df.empty:
        add("mean_image_width", images_df["image_width"].mean())
        add("mean_image_height", images_df["image_height"].mean())
        add("mean_objects_per_image", images_df["object_count"].mean())
        add("max_objects_per_image", images_df["object_count"].max())
    if not boxes_df.empty:
        add("mean_bbox_width_px", boxes_df["bbox_width_px"].mean())
        add("mean_bbox_height_px", boxes_df["bbox_height_px"].mean())
        add("mean_bbox_area_ratio", boxes_df["bbox_area_ratio"].mean())
        add("annotation_types", ";".join(sorted(boxes_df["annotation_type"].dropna().astype(str).unique())))
    for _, row in file_stats.iterrows():
        add(f"file_count_{row['suffix']}", row["count"])
    return pd.DataFrame(rows)


def build_benchmark_statistics(raw_df: pd.DataFrame, summary_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    def add(metric: str, value, note: str = ""):
        rows.append({"metric": metric, "value": value, "note": note})
    add("raw_rows", len(raw_df), "Rows in loaded raw/per-image CSV files")
    add("summary_rows", len(summary_df), "Rows in loaded summary CSV files")
    if not summary_df.empty:
        add("data_sources", ";".join(sorted(summary_df["data_source"].dropna().astype(str).unique())))
        for col in ["inference_ms", "estimated_fps", "precision50", "recall50", "f1_50", "mean_iou_tp"]:
            if col in summary_df.columns:
                add(f"mean_{col}", summary_df[col].mean())
                add(f"best_{col}", summary_df[col].max() if col != "inference_ms" else summary_df[col].min())
    if not raw_df.empty and "inference_ms" in raw_df.columns:
        add("raw_latency_p50_ms", raw_df["inference_ms"].median())
        add("raw_latency_p95_ms", raw_df["inference_ms"].quantile(0.95))
    return pd.DataFrame(rows)


def write_indexes() -> None:
    ensure_output_dir()
    index_df = pd.DataFrame(FIGURE_INDEX, columns=["figure_id", "filename", "title", "data_source", "suggested_chapter", "caption_cn", "note"])
    index_df.to_csv(FIG_DIR / "figure_index.csv", index=False, encoding="utf-8-sig")
    lines = ["# Mendeley Tennis Ball Figure Index", "", "???? `make_mendeley_figures.py` ???????????????????? caption ?????????", ""]
    for item in FIGURE_INDEX:
        lines += [f"## {item['figure_id']} - {item['title']}", f"- File: `{item['filename']}`", f"- Data source: {item['data_source']}", f"- Suggested chapter: {item['suggested_chapter']}", f"- Caption: {item['caption_cn']}"]
        if item.get("note"):
            lines.append(f"- Note: {item['note']}")
        lines.append("")
    if WARNINGS:
        lines.append("## Warnings")
        for msg in WARNINGS:
            lines.append(f"- {msg}")
        lines.append("")
    (FIG_DIR / "figure_index.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_output_dir()
    random.seed(7)
    np.random.seed(7)
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
    raw_df, summary_df, sources = load_benchmark_data()
    images_df, boxes_df, file_stats = parse_dataset_annotations()
    build_dataset_statistics(images_df, boxes_df, file_stats).to_csv(FIG_DIR / "dataset_statistics.csv", index=False, encoding="utf-8-sig")
    build_benchmark_statistics(raw_df, summary_df).to_csv(FIG_DIR / "benchmark_statistics.csv", index=False, encoding="utf-8-sig")
    plot_dataset_figures(images_df, boxes_df, file_stats)
    plot_latency_figures(raw_df, summary_df)
    plot_detection_figures(summary_df, raw_df)
    plot_report_diagrams()
    write_indexes()
    print(f"Generated {len(FIGURE_INDEX)} figures in {FIG_DIR}")
    print(f"Dataset statistics: {FIG_DIR / 'dataset_statistics.csv'}")
    print(f"Benchmark statistics: {FIG_DIR / 'benchmark_statistics.csv'}")
    print(f"Figure index: {FIG_DIR / 'figure_index.csv'} and figure_index.md")
    if sources:
        print("Primary sources:", sources)
    if WARNINGS:
        print(f"Completed with {len(WARNINGS)} warning(s). See figure_index.md.")


if __name__ == "__main__":
    main()
