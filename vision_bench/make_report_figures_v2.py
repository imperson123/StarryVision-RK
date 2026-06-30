#!/usr/bin/env python3
"""Report-grade figure generator for the Mendeley Tennis Ball CPU benchmark.

The script reads available benchmark CSVs, parses YOLO/Pascal annotations, and
creates publication-ready PNG figures plus index/report markdown files. It is
conservative about missing metrics: inference latency is never presented as
wall-clock total latency.
"""
from __future__ import annotations

import csv
import math
import textwrap
import time
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mendeley_raw"
FIG_DIR = ROOT / "figures_report_v2"
OUTPUT_DIRS = [
    "outputs_mendeley_yolov8n_multisize",
    "outputs_mendeley_model_compare",
    "outputs_mendeley_model_compare_light",
    "outputs_mendeley",
    "outputs_mendeley_test",
]
CSV_NAMES = ["raw_mendeley_benchmark.csv", "per_image_mendeley_benchmark.csv", "summary_mendeley_benchmark.csv"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FIELDS = ["image", "model", "imgsz", "repeat", "read_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "wall_total_ms", "estimated_fps", "image_hit", "matched_gt", "gt_count", "pred_count", "model_size_mb", "gt_recall_like", "target_conf", "confidence"]
MAIN_SET = {"00_data_completeness_matrix.png", "01_experiment_pipeline.png", "02_future_rknn_pipeline.png", "03_current_work_position.png", "05_image_resolution_scatter.png", "10_bbox_center_heatmap.png", "14_dataset_sample_grid_gt.png", "18_inference_latency_bar.png", "20_fps_bar.png", "22_inference_latency_histogram.png", "24_inference_latency_boxplot.png", "25_latency_cdf_curve.png", "27_fps_vs_input_size_line.png", "28_latency_vs_input_size_line.png", "29_detection_hit_rate_bar.png", "32_latency_detection_tradeoff.png", "33_fps_detection_tradeoff.png", "36_lightweight_radar.png", "37_overall_score_bar.png", "38_success_failure_samples.png", "42_report_summary_dashboard.png", "43_prediction_sample_grid.png"}
COLORS = ["#2563EB", "#16A34A", "#F97316", "#9333EA", "#DC2626", "#0891B2", "#4F46E5", "#65A30D"]

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 10,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#CBD5E1",
    "grid.alpha": 0.45,
    "legend.framealpha": 0.92,
    "legend.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

@dataclass
class Entry:
    filename: str
    title: str
    caption_zh: str
    data_source: str
    category: str
    path: str

@dataclass
class Registry:
    entries: List[Entry] = field(default_factory=list)
    skipped: List[Tuple[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        print(f"WARNING: {msg}")

    def skip(self, filename: str, reason: str) -> None:
        self.skipped.append((filename, reason))
        print(f"SKIP: {filename}: {reason}")

    def save(self, fig, filename: str, title: str, caption_zh: str, source: str, category: str) -> None:
        out = FIG_DIR / filename
        try:
            fig.tight_layout()
        except Exception:
            pass
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        rel = str(out.relative_to(ROOT))
        self.entries.append(Entry(filename, title, caption_zh, source, category, rel))
        print(f"FIGURE: {rel}")

REG = Registry()

def clean_num(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def label(row: pd.Series) -> str:
    model = Path(str(row.get("model", "model"))).name
    imgsz = row.get("imgsz", np.nan)
    exp = str(row.get("experiment_name", row.get("experiment_dir", "exp"))).replace("outputs_mendeley_", "")
    return f"{model}\n{int(imgsz)}\n{exp}" if pd.notna(imgsz) else f"{model}\n{exp}"

def wrap(xs: Sequence[str], width: int = 15) -> List[str]:
    return ["\n".join(textwrap.wrap(str(x), width=width)) for x in xs]

def annotate(ax, fmt: str = "{:.1f}") -> None:
    for p in ax.patches:
        h = p.get_height()
        if np.isfinite(h):
            ax.annotate(fmt.format(h), (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")

def need(df: pd.DataFrame, cols: Sequence[str], filename: str) -> bool:
    missing = [c for c in cols if c not in df.columns or df[c].dropna().empty]
    if missing:
        REG.skip(filename, "missing required field(s): " + ", ".join(missing))
        return False
    return True

def norm(df: pd.DataFrame, kind: str, exp_dir: str, source: str) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    aliases = {
        "avg_infer_ms": "inference_ms", "infer_ms": "inference_ms", "inference_time_ms": "inference_ms", "latency_ms": "inference_ms",
        "fps": "estimated_fps", "throughput_fps": "estimated_fps",
        "image_name": "image", "filename": "image", "img": "image",
        "gt_boxes": "gt_count", "gt_box_count": "gt_count",
        "tp50": "matched_gt", "matched_gt_boxes": "matched_gt",
        "pred_boxes": "pred_count", "pred_boxes_tennis": "pred_count", "prediction_count": "pred_count",
        "recall50": "gt_recall_like", "conf": "confidence", "target_confidence": "target_conf",
    }
    low = {c.lower(): c for c in df.columns}
    for old, new in aliases.items():
        c = low.get(old)
        if c and new not in df.columns:
            df = df.rename(columns={c: new})
    df["experiment_dir"] = exp_dir
    df["experiment_name"] = exp_dir.replace("outputs_mendeley_", "")
    df["source_file"] = source
    df["data_kind"] = kind
    if "model" not in df.columns:
        df["model"] = "unknown_model"
    df["model"] = df["model"].astype(str).map(lambda x: Path(x).name)
    if "imgsz" not in df.columns:
        df["imgsz"] = np.nan
    nums = ["imgsz", "repeat", "read_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "wall_total_ms", "estimated_fps", "image_hit", "matched_gt", "gt_count", "pred_count", "model_size_mb", "gt_recall_like", "target_conf", "confidence", "precision50", "f1_50", "mean_iou_tp", "images", "fp50", "fn50"]
    df = clean_num(df, nums)
    if "estimated_fps" not in df.columns and "inference_ms" in df.columns:
        df["estimated_fps"] = np.where(df["inference_ms"] > 0, 1000.0 / df["inference_ms"], np.nan)
    if "image_hit" not in df.columns and "matched_gt" in df.columns:
        df["image_hit"] = np.where(df["matched_gt"] > 0, 1.0, 0.0)
    if "gt_recall_like" not in df.columns and {"matched_gt", "fn50"}.issubset(df.columns):
        den = df["matched_gt"] + df["fn50"]
        df["gt_recall_like"] = np.where(den > 0, df["matched_gt"] / den, np.nan)
    if "f1_50" not in df.columns and {"precision50", "gt_recall_like"}.issubset(df.columns):
        den = df["precision50"] + df["gt_recall_like"]
        df["f1_50"] = np.where(den > 0, 2 * df["precision50"] * df["gt_recall_like"] / den, np.nan)
    return df

def model_sizes(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if "model_size_mb" not in out.columns:
        out["model_size_mb"] = np.nan
    for i, r in out.iterrows():
        if pd.notna(r.get("model_size_mb")):
            continue
        name = Path(str(r.get("model", ""))).name
        for p in [ROOT / name, ROOT / str(r.get("model", ""))]:
            if p.exists() and p.is_file():
                out.loc[i, "model_size_mb"] = p.stat().st_size / (1024 * 1024)
                break
    return out

def load_benchmark() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_frames, sum_frames = [], []
    for dname in OUTPUT_DIRS:
        d = ROOT / dname
        if not d.exists():
            REG.warn(f"Benchmark directory not found: {dname}")
            continue
        for cname in CSV_NAMES:
            p = d / cname
            if not p.exists():
                continue
            try:
                df = pd.read_csv(p)
            except Exception as exc:
                REG.warn(f"Cannot read {p}: {exc}")
                continue
            kind = "summary" if cname.startswith("summary") else "per_image"
            df = norm(df, kind, dname, cname)
            (sum_frames if kind == "summary" else raw_frames).append(df)
    raw = pd.concat(raw_frames, ignore_index=True, sort=False) if raw_frames else pd.DataFrame()
    summary = pd.concat(sum_frames, ignore_index=True, sort=False) if sum_frames else pd.DataFrame()
    raw, summary = model_sizes(raw), model_sizes(summary)
    all_df = pd.concat([raw, summary], ignore_index=True, sort=False) if not raw.empty or not summary.empty else pd.DataFrame()
    return raw, summary, all_df

def box_record(cls: str, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Dict[str, float]:
    x1, x2 = max(0.0, min(w, x1)), max(0.0, min(w, x2))
    y1, y2 = max(0.0, min(h, y1)), max(0.0, min(h, y2))
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    return {"class": cls, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "xc": (x1 + x2) / 2, "yc": (y1 + y2) / 2, "bbox_width": bw, "bbox_height": bh, "bbox_area": bw * bh, "bbox_area_ratio": bw * bh / max(1, w * h), "bbox_aspect_ratio": bw / bh if bh > 0 else np.nan}

def parse_yolo(txt: Path, w: int, h: int) -> List[Dict[str, float]]:
    boxes = []
    if not txt.exists():
        return boxes
    for line in txt.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls, xc, yc, bw, bh = map(float, parts[:5])
        except ValueError:
            continue
        boxes.append(box_record(str(int(cls)), (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h, w, h))
    return boxes

def parse_xml(xml: Path, w: int, h: int) -> List[Dict[str, float]]:
    boxes = []
    if not xml.exists():
        return boxes
    try:
        root = ET.parse(xml).getroot()
    except Exception as exc:
        REG.warn(f"Failed to parse XML {xml.name}: {exc}")
        return boxes
    for obj in root.findall(".//object"):
        name = obj.findtext("name") or "object"
        b = obj.find("bndbox")
        if b is None:
            continue
        try:
            boxes.append(box_record(name, float(b.findtext("xmin")), float(b.findtext("ymin")), float(b.findtext("xmax")), float(b.findtext("ymax")), w, h))
        except Exception:
            pass
    return boxes

def parse_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    imgs = sorted([p for p in DATA_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS])
    im_rows, box_rows = [], []
    for p in imgs:
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception as exc:
            REG.warn(f"Unreadable image {p.name}: {exc}")
            continue
        boxes = parse_yolo(p.with_suffix(".txt"), w, h) or parse_xml(p.with_suffix(".xml"), w, h)
        im_rows.append({"image": p.name, "path": str(p), "width": w, "height": h, "aspect_ratio": w / h if h else np.nan, "gt_count": len(boxes), "file_ext": p.suffix.lower(), "has_txt": p.with_suffix(".txt").exists(), "has_xml": p.with_suffix(".xml").exists()})
        for b in boxes:
            b.update({"image": p.name, "path": str(p), "width": w, "height": h})
            box_rows.append(b)
    counts = {"images": len(imgs), "png": len(list(DATA_DIR.rglob("*.png"))), "jpg": len(list(DATA_DIR.rglob("*.jpg"))) + len(list(DATA_DIR.rglob("*.jpeg"))), "txt": len(list(DATA_DIR.rglob("*.txt"))), "xml": len(list(DATA_DIR.rglob("*.xml"))), "json": len(list(DATA_DIR.rglob("*.json")))}
    return pd.DataFrame(im_rows), pd.DataFrame(box_rows), counts

def grouped(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    keys = [c for c in ["experiment_dir", "model", "imgsz"] if c in summary.columns]
    vals = [c for c in ["inference_ms", "estimated_fps", "gt_recall_like", "precision50", "f1_50", "model_size_mb", "mean_iou_tp"] if c in summary.columns]
    return summary.groupby(keys, dropna=False)[vals].mean(numeric_only=True).reset_index() if keys and vals else summary.copy()

def draw_pipeline(ax, steps: List[str], title: str, colors: Sequence[str] = COLORS) -> None:
    ax.set_axis_off(); xs = np.linspace(0.08, 0.92, len(steps))
    for i, (x, s) in enumerate(zip(xs, steps)):
        ax.add_patch(Rectangle((x - 0.075, 0.42), 0.15, 0.22, transform=ax.transAxes, facecolor=colors[i % len(colors)], edgecolor="#0F172A", alpha=0.94))
        ax.text(x, 0.53, s, transform=ax.transAxes, ha="center", va="center", color="white", fontsize=9, weight="bold")
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + 0.08, 0.53), (xs[i + 1] - 0.08, 0.53), transform=ax.transAxes, arrowstyle="-|>", mutation_scale=14, linewidth=1.2, color="#334155"))
    ax.set_title(title, pad=12)

def draw_position(ax) -> None:
    ax.set_axis_off(); stages = ["Dataset\nvalidation", "CPU\nbenchmark", "ONNX\nexport", "RKNN\nconvert", "RK3588 NPU\nprofiling"]
    xs = np.linspace(0.08, 0.92, len(stages))
    for i, (x, s) in enumerate(zip(xs, stages)):
        done = i <= 1
        ax.add_patch(Circle((x, 0.55), 0.075, transform=ax.transAxes, facecolor="#2563EB" if done else "#E2E8F0", edgecolor="#0F172A"))
        ax.text(x, 0.55, str(i + 1), transform=ax.transAxes, ha="center", va="center", color="white" if done else "#334155", weight="bold")
        ax.text(x, 0.35, s, transform=ax.transAxes, ha="center", va="center", fontsize=9, color="#334155")
        if i < len(stages) - 1:
            ax.plot([x + 0.075, xs[i + 1] - 0.075], [0.55, 0.55], transform=ax.transAxes, color="#64748B", lw=1.5)
    ax.text(0.29, 0.78, "Current WSL CPU pre-experiment", transform=ax.transAxes, ha="center", fontsize=11, color="#2563EB", weight="bold")
    ax.text(0.76, 0.78, "Planned hardware migration", transform=ax.transAxes, ha="center", fontsize=11, color="#64748B")
    ax.set_title("Current Work Position in Deployment Roadmap")

def completeness(all_df: pd.DataFrame, image_df: pd.DataFrame) -> None:
    rows, names = [], []
    if not all_df.empty:
        for s, g in all_df.groupby("source_file", dropna=False):
            rows.append([1 if c in g.columns and g[c].notna().any() else 0 for c in FIELDS]); names.append(str(s))
    if not image_df.empty:
        rows.append([1 if c in image_df.columns and image_df[c].notna().any() else 0 for c in FIELDS]); names.append("parsed_dataset")
    if not rows:
        REG.skip("00_data_completeness_matrix.png", "no data rows available"); return
    arr = np.asarray(rows)
    fig, ax = plt.subplots(figsize=(13.5, 0.55 * len(rows) + 3.0))
    ax.imshow(arr, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#FEE2E2", "#DCFCE7"]), vmin=0, vmax=1)
    ax.set_xticks(range(len(FIELDS)), FIELDS, rotation=45, ha="right"); ax.set_yticks(range(len(names)), names)
    for y in range(arr.shape[0]):
        for x in range(arr.shape[1]):
            ax.text(x, y, "Y" if arr[y, x] else "-", ha="center", va="center", fontsize=8)
    ax.set_title("Data Completeness Matrix")
    REG.save(fig, "00_data_completeness_matrix.png", "Data Completeness Matrix", "????????????????? CSV ??????????????????????", "benchmark CSV + parsed dataset", "data completeness")

def bar(df: pd.DataFrame, value: str, fn: str, title: str, ylabel: str, caption: str, fmt: str = "{:.1f}") -> None:
    if not need(df, [value], fn): return
    d = df.dropna(subset=[value]).copy()
    if d.empty: REG.skip(fn, f"no non-null {value}"); return
    fig, ax = plt.subplots(figsize=(max(9, len(d) * 0.65), 5.2))
    ax.bar(range(len(d)), d[value], color=[COLORS[i % len(COLORS)] for i in range(len(d))], edgecolor="#1E293B", linewidth=0.4)
    ax.set_xticks(range(len(d)), wrap([label(r) for _, r in d.iterrows()], 14), rotation=45, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(axis="y"); annotate(ax, fmt)
    REG.save(fig, fn, title, caption, "summary benchmark CSV", "latency/detection")

def line(df: pd.DataFrame, y: str, fn: str, title: str, ylabel: str, caption: str) -> None:
    if not need(df, ["imgsz", y], fn): return
    d = df.dropna(subset=["imgsz", y]).copy()
    if d.empty: REG.skip(fn, f"no non-null imgsz/{y}"); return
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for i, (m, g) in enumerate(d.groupby("model")):
        gg = g.groupby("imgsz")[y].mean().reset_index().sort_values("imgsz")
        ax.plot(gg.imgsz, gg[y], marker="o", lw=2.2, label=m, color=COLORS[i % len(COLORS)])
        for x, yy in zip(gg.imgsz, gg[y]): ax.annotate(f"{yy:.1f}", (x, yy), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("Input Size (pixels)"); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(True); ax.legend(loc="best")
    REG.save(fig, fn, title, caption, "summary benchmark CSV", "latency/detection")

def gt_draw(ax, img_path: Path, boxes: pd.DataFrame, title: str) -> None:
    ax.imshow(Image.open(img_path).convert("RGB"))
    for _, b in boxes.iterrows():
        ax.add_patch(Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False, edgecolor="#22C55E", linewidth=2))
    ax.set_title(title, fontsize=8); ax.set_axis_off()

def run_preds(paths: List[Path], imgsz: int = 320) -> pd.DataFrame:
    cache = FIG_DIR / "prediction_samples_cache.csv"
    if cache.exists():
        try:
            c = pd.read_csv(cache)
            if {"image", "x1", "y1", "x2", "y2", "confidence", "latency_ms"}.issubset(c.columns): return c
        except Exception: pass
    try:
        from ultralytics import YOLO
    except Exception as exc:
        REG.warn(f"Ultralytics unavailable for prediction samples: {exc}"); return pd.DataFrame()
    model_path = ROOT / "yolov8n.pt"
    if not model_path.exists(): REG.warn("yolov8n.pt not found for prediction sample grid"); return pd.DataFrame()
    model = YOLO(str(model_path)); names = getattr(model, "names", {}) or {}
    keep_ids = {int(k) for k, v in names.items() if "ball" in str(v).lower()}
    rows = []
    for p in paths:
        t0 = time.perf_counter(); res = model.predict(str(p), imgsz=imgsz, device="cpu", verbose=False)[0]; lat = (time.perf_counter() - t0) * 1000
        if res.boxes is None or len(res.boxes) == 0:
            rows.append({"image": p.name, "path": str(p), "x1": np.nan, "y1": np.nan, "x2": np.nan, "y2": np.nan, "confidence": np.nan, "latency_ms": lat, "class": "none", "imgsz": imgsz}); continue
        xyxy = res.boxes.xyxy.cpu().numpy(); conf = res.boxes.conf.cpu().numpy(); cls = res.boxes.cls.cpu().numpy().astype(int)
        inds = [i for i, c in enumerate(cls) if not keep_ids or int(c) in keep_ids] or [int(np.argmax(conf))]
        for i in inds[:4]:
            rows.append({"image": p.name, "path": str(p), "x1": xyxy[i, 0], "y1": xyxy[i, 1], "x2": xyxy[i, 2], "y2": xyxy[i, 3], "confidence": conf[i], "latency_ms": lat, "class": str(names.get(int(cls[i]), cls[i])), "imgsz": imgsz})
    out = pd.DataFrame(rows)
    if not out.empty: out.to_csv(cache, index=False)
    return out

def pred_draw(ax, img_path: Path, preds: pd.DataFrame, gt: pd.DataFrame | None, title: str) -> None:
    ax.imshow(Image.open(img_path).convert("RGB"))
    if gt is not None and not gt.empty:
        for _, b in gt.iterrows(): ax.add_patch(Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False, edgecolor="#22C55E", linewidth=1.6, linestyle="--"))
    if preds is not None and not preds.empty:
        for _, p in preds.dropna(subset=["x1", "y1", "x2", "y2"]).iterrows():
            ax.add_patch(Rectangle((p.x1, p.y1), p.x2 - p.x1, p.y2 - p.y1, fill=False, edgecolor="#EF4444", linewidth=2.0))
            ax.text(p.x1, max(0, p.y1 - 4), f"{p.confidence:.2f}", color="white", fontsize=7, bbox=dict(facecolor="#EF4444", alpha=0.85, edgecolor="none", pad=1))
    ax.set_title(title, fontsize=8); ax.set_axis_off()

def sample_grid(paths: List[Path], preds: pd.DataFrame, box_df: pd.DataFrame, fn: str, title: str, caption: str, raw: pd.DataFrame | None = None) -> None:
    if not paths or preds.empty:
        REG.skip(fn, "sample prediction inference unavailable"); return
    fig, axes = plt.subplots(3, 4, figsize=(13.2, 8.6))
    hit = raw.groupby("image")["image_hit"].max().to_dict() if raw is not None and "image_hit" in raw.columns else {}
    for ax, p in zip(axes.ravel(), paths[:12]):
        pr = preds[preds.image == p.name]; gt = box_df[box_df.image == p.name] if not box_df.empty else None
        conf = pr.confidence.max() if "confidence" in pr.columns and pr.confidence.notna().any() else np.nan
        lat = pr.latency_ms.iloc[0] if "latency_ms" in pr.columns and len(pr) else np.nan
        status = "hit" if hit.get(p.name, np.nan) == 1 else ("miss" if hit.get(p.name, np.nan) == 0 else "pred")
        pred_draw(ax, p, pr, gt, f"{p.name} | {status}\nYOLOv8n 320 conf={conf:.2f} lat={lat:.1f}ms")
    for ax in axes.ravel()[min(12, len(paths)):]: ax.set_axis_off()
    fig.suptitle(title, fontsize=14, weight="bold")
    REG.save(fig, fn, title, caption, "YOLOv8n sample inference + annotations", "samples")

def build(raw: pd.DataFrame, summary: pd.DataFrame, all_df: pd.DataFrame, image_df: pd.DataFrame, box_df: pd.DataFrame, counts: Dict[str, int]) -> None:
    completeness(all_df, image_df)
    fig, ax = plt.subplots(figsize=(11, 3.8)); draw_pipeline(ax, ["Mendeley\nimages", "YOLO TXT\nlabels", "YOLOv8n\nCPU", "Metrics\nCSV", "Report\nfigures"], "Current CPU Benchmark Pipeline"); REG.save(fig, "01_experiment_pipeline.png", "Current CPU Benchmark Pipeline", "?? WSL CPU ???????? Mendeley Tennis Ball ?????YOLO TXT ?????? YOLOv8n CPU benchmark ????????", "project structure", "overview")
    fig, ax = plt.subplots(figsize=(11, 3.8)); draw_pipeline(ax, ["PyTorch\nYOLOv8n", "ONNX\nexport", "RKNN\nconvert", "RK3588\nNPU", "Latency\nprofiling"], "Planned ONNX-RKNN-RK3588 Pipeline", ["#0EA5E9", "#2563EB", "#4F46E5", "#7C3AED", "#DB2777"]); REG.save(fig, "02_future_rknn_pipeline.png", "Planned ONNX-RKNN-RK3588 Pipeline", "?? RKNN/NPU ???????????????????????????????? RK3588 NPU ???", "planned deployment", "overview")
    fig, ax = plt.subplots(figsize=(11, 4)); draw_position(ax); REG.save(fig, "03_current_work_position.png", "Current Work Position", "???????????????? CPU benchmark ???ONNX/RKNN ??? RK3588 NPU ?? profiling ???????", "project context", "overview")

    fig, ax = plt.subplots(figsize=(7, 4.8)); keys = ["png", "jpg", "txt", "xml", "json"]; vals = [counts.get(k, 0) for k in keys]; ax.bar(keys, vals, color=COLORS[:len(keys)], edgecolor="#1E293B"); ax.set_title("Dataset File Type Statistics"); ax.set_ylabel("File Count"); ax.grid(axis="y"); annotate(ax, "{:.0f}"); REG.save(fig, "04_file_type_statistics.png", "Dataset File Type Statistics", "???????????????????????????????", "data/mendeley_raw", "dataset")
    if need(image_df, ["width", "height"], "05_image_resolution_scatter.png"):
        fig, ax = plt.subplots(figsize=(7, 5.2)); ax.scatter(image_df.width, image_df.height, s=46, alpha=0.75, color="#2563EB", edgecolor="white"); ax.set_xlabel("Image Width (px)"); ax.set_ylabel("Image Height (px)"); ax.set_title("Image Resolution Scatter"); ax.grid(True); REG.save(fig, "05_image_resolution_scatter.png", "Image Resolution Scatter", "???????????????????????????? resize ?????????", "parsed dataset", "dataset")
    for col, fn, title, xlabel in [("width", "06_image_width_distribution.png", "Image Width Distribution", "Width (px)"), ("height", "07_image_height_distribution.png", "Image Height Distribution", "Height (px)"), ("aspect_ratio", "08_image_aspect_ratio_distribution.png", "Image Aspect Ratio Distribution", "Aspect Ratio")]:
        if need(image_df, [col], fn):
            fig, ax = plt.subplots(figsize=(7, 4.8)); ax.hist(image_df[col].dropna(), bins=20, color="#2563EB", alpha=0.82, edgecolor="white"); ax.set_xlabel(xlabel); ax.set_ylabel("Image Count"); ax.set_title(title); ax.grid(axis="y"); REG.save(fig, fn, title, f"{title}????? Mendeley Tennis Ball ???????", "parsed dataset", "dataset")
    if need(image_df, ["gt_count"], "09_objects_per_image_distribution.png"):
        vc = image_df.gt_count.value_counts().sort_index(); fig, ax = plt.subplots(figsize=(7, 4.8)); ax.bar(vc.index.astype(str), vc.values, color="#16A34A", edgecolor="#1E293B"); ax.set_xlabel("GT Objects per Image"); ax.set_ylabel("Image Count"); ax.set_title("Objects per Image Distribution"); ax.grid(axis="y"); annotate(ax, "{:.0f}"); REG.save(fig, "09_objects_per_image_distribution.png", "Objects per Image Distribution", "????????????????????? tennis ball ?????", "parsed annotations", "dataset")
    if need(box_df, ["xc", "yc", "width", "height"], "10_bbox_center_heatmap.png"):
        fig, ax = plt.subplots(figsize=(7, 5.6)); h = ax.hist2d(box_df.xc / box_df.width, box_df.yc / box_df.height, bins=24, cmap="Blues"); fig.colorbar(h[3], ax=ax, label="Box Count"); ax.invert_yaxis(); ax.set_xlabel("Normalized X Center"); ax.set_ylabel("Normalized Y Center"); ax.set_title("Bounding Box Center Heatmap"); REG.save(fig, "10_bbox_center_heatmap.png", "Bounding Box Center Heatmap", "?????????? tennis ball ?????????????????????????", "parsed annotations", "dataset")
    if need(box_df, ["bbox_width", "bbox_height"], "11_bbox_size_scatter.png"):
        fig, ax = plt.subplots(figsize=(7, 5.2)); sc = ax.scatter(box_df.bbox_width, box_df.bbox_height, c=box_df.bbox_area_ratio, cmap="viridis", s=50, edgecolor="white"); fig.colorbar(sc, ax=ax, label="Area Ratio"); ax.set_xlabel("BBox Width (px)"); ax.set_ylabel("BBox Height (px)"); ax.set_title("Bounding Box Size Scatter"); ax.grid(True); REG.save(fig, "11_bbox_size_scatter.png", "Bounding Box Size Scatter", "GT ???????????????????????????????????", "parsed annotations", "dataset")
    for col, fn, title, xlabel in [("bbox_area_ratio", "12_bbox_area_ratio_distribution.png", "BBox Area Ratio Distribution", "BBox Area / Image Area"), ("bbox_aspect_ratio", "13_bbox_aspect_ratio_distribution.png", "BBox Aspect Ratio Distribution", "BBox Width / Height")]:
        if need(box_df, [col], fn):
            fig, ax = plt.subplots(figsize=(7, 4.8)); ax.hist(box_df[col].dropna(), bins=22, color="#F97316", alpha=0.85, edgecolor="white"); ax.set_xlabel(xlabel); ax.set_ylabel("Box Count"); ax.set_title(title); ax.grid(axis="y"); REG.save(fig, fn, title, f"{title}??? GT ???????????????", "parsed annotations", "dataset")
    if not image_df.empty and not box_df.empty:
        sample = image_df[image_df.gt_count > 0].head(12); fig, axes = plt.subplots(3, 4, figsize=(13.2, 8.6))
        for ax, (_, r) in zip(axes.ravel(), sample.iterrows()): gt_draw(ax, Path(r.path), box_df[box_df.image == r.image], r.image)
        for ax in axes.ravel()[len(sample):]: ax.set_axis_off()
        fig.suptitle("Ground Truth Sample Grid", fontsize=14, weight="bold"); REG.save(fig, "14_dataset_sample_grid_gt.png", "Ground Truth Sample Grid", "GT ??????????? 12 ????? tennis ball ???????? YOLO TXT ??????????", "parsed annotations + images", "dataset samples")
    else: REG.skip("14_dataset_sample_grid_gt.png", "missing images or parsed GT boxes")

    g = grouped(summary)
    comp = ["read_ms", "preprocess_ms", "inference_ms", "postprocess_ms"]
    for fn, cap in [("15_latency_breakdown_stacked_bar.png", "???????????? read/preprocess/inference/postprocess ??????????"), ("16_latency_breakdown_percent.png", "????????????????????? inference ??????")]:
        if not all(c in g.columns and g[c].notna().any() for c in comp): REG.skip(fn, "missing true read/preprocess/postprocess breakdown fields")
        else:
            d = g.dropna(subset=comp); labs = [label(r) for _, r in d.iterrows()]; fig, ax = plt.subplots(figsize=(max(9, len(d) * 0.7), 5.2)); bottom = np.zeros(len(d)); total = d[comp].sum(axis=1)
            for i, c in enumerate(comp):
                vals = d[c] if fn.startswith("15") else np.where(total > 0, d[c] / total * 100, np.nan); ax.bar(range(len(d)), vals, bottom=bottom, label=c, color=COLORS[i]); bottom += vals
            ax.set_xticks(range(len(d)), wrap(labs), rotation=45, ha="right"); ax.set_ylabel("Latency (ms)" if fn.startswith("15") else "Latency Share (%)"); ax.set_title("Latency Breakdown" + (" Stacked Bar" if fn.startswith("15") else " Percent")); ax.legend(); ax.grid(axis="y"); REG.save(fig, fn, ax.get_title(), cap, "benchmark CSV", "latency")
    bar(g, "wall_total_ms", "17_total_latency_bar.png", "Wall Total Latency Bar", "Wall Total Latency (ms)", "??????????? wall_total_ms ????????????")
    bar(g, "inference_ms", "18_inference_latency_bar.png", "Inference Latency Bar", "Inference Latency (ms)", "?????????? CSV ??? infer_ms/avg_infer_ms ????? inference_ms?")
    if not all(c in g.columns and g[c].notna().any() for c in ["preprocess_ms", "postprocess_ms"]): REG.skip("19_pre_post_latency_bar.png", "missing preprocess_ms/postprocess_ms")
    bar(g, "estimated_fps", "20_fps_bar.png", "Estimated FPS Bar", "Estimated FPS", "?? FPS ?????? CSV fps ?????? inference_ms ????? CPU ????????")
    if need(raw, ["wall_total_ms"], "21_wall_latency_histogram.png"):
        fig, ax = plt.subplots(figsize=(7, 4.8)); ax.hist(raw.wall_total_ms.dropna(), bins=24, color="#2563EB", edgecolor="white"); ax.set_xlabel("Wall Total Latency (ms)"); ax.set_ylabel("Image Count"); ax.set_title("Wall Latency Histogram"); ax.grid(axis="y"); REG.save(fig, "21_wall_latency_histogram.png", "Wall Latency Histogram", "??????????? wall_total_ms ??????", "per-image benchmark CSV", "latency")
    if need(raw, ["inference_ms"], "22_inference_latency_histogram.png"):
        fig, ax = plt.subplots(figsize=(7, 4.8)); ax.hist(raw.inference_ms.dropna(), bins=28, color="#16A34A", edgecolor="white"); ax.set_xlabel("Inference Latency (ms)"); ax.set_ylabel("Image Count"); ax.set_title("Inference Latency Histogram"); ax.grid(axis="y"); REG.save(fig, "22_inference_latency_histogram.png", "Inference Latency Histogram", "???????????? YOLOv8n CPU per-image inference_ms ???", "per-image benchmark CSV", "latency")
    if need(raw, ["wall_total_ms"], "23_wall_latency_boxplot.png"):
        fig, ax = plt.subplots(figsize=(7, 4.8)); ax.boxplot([raw.wall_total_ms.dropna()], labels=["wall_total_ms"], patch_artist=True); ax.set_ylabel("Latency (ms)"); ax.set_title("Wall Latency Boxplot"); ax.grid(axis="y"); REG.save(fig, "23_wall_latency_boxplot.png", "Wall Latency Boxplot", "????????? wall_total_ms ??????", "per-image benchmark CSV", "latency")
    if need(raw, ["inference_ms"], "24_inference_latency_boxplot.png"):
        groups, labs = [], []
        for n, gg in raw.dropna(subset=["inference_ms"]).groupby("experiment_dir"):
            groups.append(gg.inference_ms.values); labs.append(n.replace("outputs_mendeley_", ""))
        fig, ax = plt.subplots(figsize=(max(7, len(groups) * 1.4), 4.8)); bp = ax.boxplot(groups, labels=wrap(labs, 12), patch_artist=True); [p.set_facecolor(COLORS[i % len(COLORS)]) for i, p in enumerate(bp["boxes"])] ; ax.set_ylabel("Inference Latency (ms)"); ax.set_title("Inference Latency Boxplot"); ax.grid(axis="y"); REG.save(fig, "24_inference_latency_boxplot.png", "Inference Latency Boxplot", "????????? experiment_dir ???? per-image ?????????????", "per-image benchmark CSV", "latency")
    if need(raw, ["inference_ms"], "25_latency_cdf_curve.png"):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for i, (n, gg) in enumerate(raw.dropna(subset=["inference_ms"]).groupby("experiment_dir")):
            vals = np.sort(gg.inference_ms.values); yy = np.arange(1, len(vals) + 1) / len(vals); ax.plot(vals, yy, label=n.replace("outputs_mendeley_", ""), color=COLORS[i % len(COLORS)], lw=2)
        ax.set_xlabel("Inference Latency (ms)"); ax.set_ylabel("CDF"); ax.set_title("Inference Latency CDF"); ax.grid(True); ax.legend(); REG.save(fig, "25_latency_cdf_curve.png", "Inference Latency CDF", "???? CDF ????? per-image latency ??????????????", "per-image benchmark CSV", "latency")
    if need(raw, ["inference_ms"], "26_latency_percentile_bar.png"):
        vals = raw.inference_ms.dropna(); pct = pd.Series({"p50": np.percentile(vals, 50), "p75": np.percentile(vals, 75), "p90": np.percentile(vals, 90), "p95": np.percentile(vals, 95), "p99": np.percentile(vals, 99)})
        fig, ax = plt.subplots(figsize=(7, 4.8)); ax.bar(pct.index, pct.values, color=COLORS[:len(pct)], edgecolor="#1E293B"); ax.set_ylabel("Inference Latency (ms)"); ax.set_title("Inference Latency Percentiles"); ax.grid(axis="y"); annotate(ax, "{:.1f}"); REG.save(fig, "26_latency_percentile_bar.png", "Inference Latency Percentiles", "??????????????? CPU ?????????????", "per-image benchmark CSV", "latency")
    line(g, "estimated_fps", "27_fps_vs_input_size_line.png", "FPS vs Input Size", "Estimated FPS", "FPS-????????????? ONNX/RKNN ?????????")
    line(g, "inference_ms", "28_latency_vs_input_size_line.png", "Latency vs Input Size", "Inference Latency (ms)", "????-????????? CPU ????????? YOLOv8n ????????")
    bar(g, "gt_recall_like", "29_detection_hit_rate_bar.png", "Detection Recall-like Rate", "Recall-like Rate", "?????/???????????? recall50 ? TP/GT ????????????? Tennis Ball ?????????", "{:.2f}")
    if need(raw, ["pred_count"], "30_pred_count_distribution.png"):
        vals = raw.pred_count.dropna(); bins = np.arange(vals.min(), vals.max() + 2) - 0.5 if len(vals) else 10; fig, ax = plt.subplots(figsize=(7, 4.8)); ax.hist(vals, bins=bins, color="#9333EA", edgecolor="white"); ax.set_xlabel("Predicted Box Count"); ax.set_ylabel("Image Count"); ax.set_title("Prediction Count Distribution"); ax.grid(axis="y"); REG.save(fig, "30_pred_count_distribution.png", "Prediction Count Distribution", "????????????? YOLOv8n ????????????????", "per-image benchmark CSV", "detection")
    if need(raw, ["gt_count", "pred_count"], "31_gt_vs_pred_count.png"):
        fig, ax = plt.subplots(figsize=(7, 5.2)); ax.scatter(raw.gt_count, raw.pred_count, alpha=0.7, s=42, color="#2563EB", edgecolor="white"); ax.set_xlabel("GT Count"); ax.set_ylabel("Prediction Count"); ax.set_title("GT vs Prediction Count"); ax.grid(True); REG.save(fig, "31_gt_vs_pred_count.png", "GT vs Prediction Count", "GT ???????????????????????", "per-image benchmark CSV", "detection")
    trade(g, "inference_ms", "gt_recall_like", "32_latency_detection_tradeoff.png", "Latency-Detection Tradeoff", "Inference Latency (ms)", "Recall-like Rate", "??-???????????????? RKNN ???????")
    trade(g, "estimated_fps", "gt_recall_like", "33_fps_detection_tradeoff.png", "FPS-Detection Tradeoff", "Estimated FPS", "Recall-like Rate", "FPS-???????????????????????")
    bar(g.drop_duplicates(subset=["model"]), "model_size_mb", "34_model_size_comparison.png", "Model Size Comparison", "Model Size (MB)", "???????????????????????????????????")
    trade(g, "model_size_mb", "inference_ms", "35_latency_model_size_scatter.png", "Latency vs Model Size", "Model Size (MB)", "Inference Latency (ms)", "????-?????????????????????")
    radar_and_score(g)
    samples(raw, image_df, box_df)
    dashboard(g, image_df, box_df, counts)

def trade(df: pd.DataFrame, x: str, y: str, fn: str, title: str, xlabel: str, ylabel: str, caption: str) -> None:
    if not need(df, [x, y], fn): return
    d = df.dropna(subset=[x, y])
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for i, (_, r) in enumerate(d.iterrows()):
        ax.scatter(r[x], r[y], s=90, color=COLORS[i % len(COLORS)], edgecolor="white"); ax.text(r[x], r[y], label(r).replace("\n", "/"), fontsize=7)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(True)
    REG.save(fig, fn, title, caption, "summary benchmark CSV", "detection/lightweight")

def radar_and_score(g: pd.DataFrame) -> None:
    cols = ["inference_ms", "estimated_fps", "gt_recall_like", "model_size_mb"]
    if not need(g, cols, "36_lightweight_radar.png"):
        REG.skip("37_overall_score_bar.png", "missing fields required by composite lightweight score"); return
    d = g.dropna(subset=cols).copy()
    if d.empty: REG.skip("36_lightweight_radar.png", "no complete lightweight rows"); REG.skip("37_overall_score_bar.png", "no complete lightweight rows"); return
    lat = 1 - d.inference_ms / d.inference_ms.max(); fps = d.estimated_fps / d.estimated_fps.max(); rec = d.gt_recall_like / max(1e-9, d.gt_recall_like.max()); size = 1 - d.model_size_mb / d.model_size_mb.max()
    metrics = ["Latency\n(lower)", "FPS", "Recall-like", "Size\n(smaller)"]; angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist(); angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 6), subplot_kw={"polar": True})
    for i, (_, r) in enumerate(d.head(6).iterrows()):
        vals = [lat.iloc[i], fps.iloc[i], rec.iloc[i], size.iloc[i]]; vals += vals[:1]
        ax.plot(angles, vals, label=label(r).replace("\n", "/"), color=COLORS[i % len(COLORS)]); ax.fill(angles, vals, alpha=0.08, color=COLORS[i % len(COLORS)])
    ax.set_xticks(angles[:-1], metrics); ax.set_ylim(0, 1); ax.set_title("Lightweight Radar Score"); ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=7)
    REG.save(fig, "36_lightweight_radar.png", "Lightweight Radar Score", "??????????????FPS???????????????????", "summary benchmark CSV", "lightweight")
    d["overall_score"] = 0.30 * lat + 0.25 * fps + 0.30 * rec + 0.15 * size; d = d.sort_values("overall_score", ascending=False)
    fig, ax = plt.subplots(figsize=(max(9, len(d) * 0.65), 5.2)); ax.bar(range(len(d)), d.overall_score, color="#2563EB", edgecolor="#1E293B"); ax.set_xticks(range(len(d)), wrap([label(r) for _, r in d.iterrows()], 14), rotation=45, ha="right"); ax.set_ylabel("Composite Score (0-1)"); ax.set_title("Overall Lightweight Candidate Score"); ax.grid(axis="y"); annotate(ax, "{:.2f}")
    REG.save(fig, "37_overall_score_bar.png", "Overall Lightweight Candidate Score", "??????????????????? RKNN/NPU ????????????????", "summary benchmark CSV", "lightweight")

def samples(raw: pd.DataFrame, image_df: pd.DataFrame, box_df: pd.DataFrame) -> None:
    paths = [Path(p) for p in image_df.path.head(24)] if not image_df.empty else []
    preds = run_preds(paths[:16], 320) if paths else pd.DataFrame()
    sample_grid(paths, preds, box_df, "38_success_failure_samples.png", "Success/Failure Prediction Samples", "??/??????????????? YOLOv8n.pt CPU ???????????? GT?caption ??????????????????", raw)
    if not preds.empty:
        sample_grid(paths, preds, pd.DataFrame(), "43_prediction_sample_grid.png", "Prediction Sample Grid", "?????????? 12 ?????????? YOLOv8n.pt CPU ????????? GT ????????", None)
    else: REG.skip("43_prediction_sample_grid.png", "sample prediction inference unavailable")
    if not need(raw, ["inference_ms"], "39_top_slow_samples.png"): pass
    else:
        rows = raw.dropna(subset=["inference_ms"]).sort_values("inference_ms", ascending=False).head(12); fig, axes = plt.subplots(3, 4, figsize=(13.2, 8.6))
        for ax, (_, r) in zip(axes.ravel(), rows.iterrows()):
            p = DATA_DIR / str(r.image)
            if p.exists(): pred_draw(ax, p, preds[preds.image == p.name] if not preds.empty else pd.DataFrame(), box_df[box_df.image == p.name] if not box_df.empty else None, f"{p.name}\ninfer={r.inference_ms:.1f}ms")
            else: ax.set_axis_off()
        for ax in axes.ravel()[len(rows):]: ax.set_axis_off()
        fig.suptitle("Top Slow Inference Samples", fontsize=14, weight="bold"); REG.save(fig, "39_top_slow_samples.png", "Top Slow Inference Samples", "???????? per-image inference_ms ?????????? CPU ???????", "per-image benchmark CSV + images", "samples")
    if preds.empty or preds.confidence.dropna().empty: REG.skip("40_top_confident_samples.png", "no confident prediction samples")
    else:
        rows = preds.dropna(subset=["confidence"]).sort_values("confidence", ascending=False).drop_duplicates("image").head(12); fig, axes = plt.subplots(3, 4, figsize=(13.2, 8.6))
        for ax, (_, r) in zip(axes.ravel(), rows.iterrows()):
            p = Path(r.path); pred_draw(ax, p, preds[preds.image == r.image], box_df[box_df.image == r.image] if not box_df.empty else None, f"{r.image}\nconf={r.confidence:.2f} lat={r.latency_ms:.1f}ms")
        for ax in axes.ravel()[len(rows):]: ax.set_axis_off()
        fig.suptitle("Top Confident Prediction Samples", fontsize=14, weight="bold"); REG.save(fig, "40_top_confident_samples.png", "Top Confident Prediction Samples", "???????????????????????????", "YOLOv8n sample inference", "samples")
    if "image_hit" not in raw.columns or raw[raw.image_hit == 0].empty: REG.skip("41_error_case_grid.png", "no image_hit=0 rows available")
    else:
        rows = raw[raw.image_hit == 0].head(12); fig, axes = plt.subplots(3, 4, figsize=(13.2, 8.6))
        for ax, (_, r) in zip(axes.ravel(), rows.iterrows()):
            p = DATA_DIR / str(r.image)
            if p.exists(): pred_draw(ax, p, preds[preds.image == p.name] if not preds.empty else pd.DataFrame(), box_df[box_df.image == p.name] if not box_df.empty else None, f"{p.name}\nmiss gt={r.get('gt_count', np.nan)} pred={r.get('pred_count', np.nan)}")
            else: ax.set_axis_off()
        for ax in axes.ravel()[len(rows):]: ax.set_axis_off()
        fig.suptitle("Error Case Grid", fontsize=14, weight="bold"); REG.save(fig, "41_error_case_grid.png", "Error Case Grid", "??????????? image_hit=0 ?????????????????? GT?", "per-image benchmark CSV + sample inference", "samples")

def dashboard(g: pd.DataFrame, image_df: pd.DataFrame, box_df: pd.DataFrame, counts: Dict[str, int]) -> None:
    fig = plt.figure(figsize=(13.5, 8)); gs = fig.add_gridspec(2, 3)
    ax1 = fig.add_subplot(gs[0, 0]); ax1.bar(["images", "txt", "xml"], [counts.get("images", 0), counts.get("txt", 0), counts.get("xml", 0)], color=COLORS[:3]); ax1.set_title("Dataset Files"); ax1.grid(axis="y"); annotate(ax1, "{:.0f}")
    ax2 = fig.add_subplot(gs[0, 1]);
    if not g.empty and "inference_ms" in g: ax2.bar(range(len(g)), g.inference_ms, color="#16A34A"); ax2.set_xticks([]); ax2.set_ylabel("ms")
    ax2.set_title("Inference Latency Summary"); ax2.grid(axis="y")
    ax3 = fig.add_subplot(gs[0, 2]);
    if not g.empty and "estimated_fps" in g: ax3.bar(range(len(g)), g.estimated_fps, color="#F97316"); ax3.set_xticks([]); ax3.set_ylabel("FPS")
    ax3.set_title("Estimated FPS Summary"); ax3.grid(axis="y")
    ax4 = fig.add_subplot(gs[1, 0]);
    if not image_df.empty: ax4.hist(image_df.gt_count, bins=np.arange(image_df.gt_count.min(), image_df.gt_count.max() + 2) - 0.5, color="#9333EA", edgecolor="white")
    ax4.set_title("GT Objects per Image"); ax4.grid(axis="y")
    ax5 = fig.add_subplot(gs[1, 1]);
    if not box_df.empty: ax5.scatter(box_df.bbox_width, box_df.bbox_height, s=35, alpha=0.75, color="#2563EB", edgecolor="white")
    ax5.set_title("GT Box Size"); ax5.set_xlabel("w px"); ax5.set_ylabel("h px"); ax5.grid(True)
    ax6 = fig.add_subplot(gs[1, 2]); ax6.axis("off")
    txt = f"WSL CPU pre-experiment\nModel: YOLOv8n pretrained\nDataset: Mendeley Tennis Ball\nGenerated figures: {len(REG.entries) + 1}\nSkipped so far: {len(REG.skipped)}\nNot RK3588 NPU measured"
    ax6.text(0.02, 0.75, txt, fontsize=13, va="top", bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", boxstyle="round,pad=0.6"))
    fig.suptitle("Report Summary Dashboard", fontsize=16, weight="bold"); REG.save(fig, "42_report_summary_dashboard.png", "Report Summary Dashboard", "??????????????CPU ?????????????????? WSL CPU ????", "all available data", "dashboard")

def write_reports(raw: pd.DataFrame, summary: pd.DataFrame, all_df: pd.DataFrame, image_df: pd.DataFrame, box_df: pd.DataFrame, counts: Dict[str, int]) -> None:
    with (FIG_DIR / "figure_index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "title", "caption_zh", "data_source", "category", "path", "recommended_section"]); w.writeheader()
        for e in sorted(REG.entries, key=lambda x: x.filename): w.writerow({**e.__dict__, "recommended_section": "main_text" if e.filename in MAIN_SET else "appendix"})
    lines = ["# Figure Index", "", "??????????? caption?????????????", ""]
    for e in sorted(REG.entries, key=lambda x: x.filename):
        rec = "?????" if e.filename in MAIN_SET else "?????"
        lines += [f"## {e.filename}", "", f"- Title: {e.title}", f"- Path: `{e.path}`", f"- Category: {e.category}", f"- Data source: {e.data_source}", f"- Recommended: {rec}", f"- Caption: {e.caption_zh}", ""]
    if REG.skipped:
        lines += ["# Skipped Figures", ""] + [f"- `{fn}`: {reason}" for fn, reason in REG.skipped]
    (FIG_DIR / "figure_index.md").write_text("\n".join(lines), encoding="utf-8")
    present, missing = [], []
    for c in FIELDS:
        ok = (not all_df.empty and c in all_df.columns and all_df[c].notna().any()) or (not image_df.empty and c in image_df.columns and image_df[c].notna().any())
        (present if ok else missing).append(c)
    dcr = ["# Data Completeness Report", "", "???????? `outputs_mendeley*` ???? raw/per-image/summary CSV?????????????? inference latency ??? wall total latency?", "", "## Present Fields", ""]
    dcr += [f"- `{c}`" for c in present] + ["", "## Missing or Incomplete Fields", ""]
    dcr += [f"- `{c}`: ??????????????????? benchmark?????????????????" for c in missing] if missing else ["- ??"]
    dcr += ["", "## Skipped Figures", ""] + ([f"- `{fn}`: {reason}" for fn, reason in REG.skipped] if REG.skipped else ["- ??"])
    (FIG_DIR / "data_completeness_report.md").write_text("\n".join(dcr), encoding="utf-8")
    n_images, n_boxes = counts.get("images", 0), len(box_df) if not box_df.empty else 0
    report = f"""# Report Text Draft

## ????

????? WSL Ubuntu CPU ??????????? / benchmark?????? `yolov8n.pt` ? Mendeley Object Detection - Tennis Ball ?????????????????????RKNN / NPU ????????????????????????????????????????????????????????????????? RK3588 NPU ???

## ?????

???? `data/mendeley_raw`????????? {n_images} ??YOLO TXT ?? {counts.get('txt', 0)} ??XML ?? {counts.get('xml', 0)} ?????? GT ? {n_boxes} ??YOLO TXT ? normalized `class xc yc w h` ??????????????????????????????

## Benchmark ????

CSV ?? `infer_ms`/`avg_infer_ms` ????? `inference_ms`?`fps` ????? `estimated_fps`?`recall50` ????? `gt_recall_like`?? `read_ms`?`preprocess_ms`?`postprocess_ms` ? `wall_total_ms` ???????????????????????? inference latency ?? wall total latency?

## ????

????? {len(REG.entries)} ? PNG ?????????????????????????????RKNN ??????GT ????????/FPS/???????????????????????????????????????????CDF?????????????????

## ????

?? benchmark ???????????FPS ??????????????????????????? wall total latency???????????????? benchmark worker ????? read/preprocess/inference/postprocess/wall_total??????????????

## ?? RKNN/NPU ????

??????? CPU ???????????????????????? ONNX ???RKNN ????????RK3588 NPU ???? profiling???? NPU ??????????????????????????????????
"""
    (FIG_DIR / "report_text.md").write_text(report, encoding="utf-8")


def apply_chinese_captions() -> None:
    zh = {
        '00_data_completeness_matrix.png': '数据完整性矩阵：绿色表示当前 CSV 或数据集解析中存在该字段，红色表示尚未获得该指标。',
        '01_experiment_pipeline.png': '当前 WSL CPU 预实验流程图：从 Mendeley Tennis Ball 数据读取、YOLO TXT 标注解析，到 YOLOv8n CPU benchmark 与报告图表输出。',
        '02_future_rknn_pipeline.png': '后续 RKNN/NPU 迁移计划图：当前结果用于识别输入尺寸、延迟和检测效果权衡，尚不是 RK3588 NPU 实测。',
        '03_current_work_position.png': '实验定位图：当前处在数据集验证与 CPU benchmark 阶段，ONNX/RKNN 转换和 RK3588 NPU 实机 profiling 属于后续工作。',
        '14_dataset_sample_grid_gt.png': 'GT 标注样例网格：绿色框为 YOLO TXT 解析得到的真实标注，用于说明数据集样例和小目标尺度。',
        '18_inference_latency_bar.png': '推理耗时柱状图：使用 CSV 中真实 infer_ms 或 avg_infer_ms 规范化后的 inference_ms。',
        '20_fps_bar.png': '估算 FPS 柱状图：来自 CSV fps 字段或由真实 inference_ms 推导，用于 CPU 预实验吞吐对比。',
        '38_success_failure_samples.png': '成功/失败检测样例图：红框为重新运行 YOLOv8n.pt CPU 推理得到的预测，绿虚线为 GT。',
        '42_report_summary_dashboard.png': '报告摘要仪表盘：汇总数据集、CPU 推理、检测标注和实验定位，强调当前为 WSL CPU 预实验。',
        '43_prediction_sample_grid.png': '预测框样例网格：至少 12 张图，红框为重新运行 YOLOv8n.pt CPU 推理得到的预测。',
    }
    for e in REG.entries:
        if e.filename in zh:
            e.caption_zh = zh[e.filename]
        elif e.filename.startswith(('04_', '05_', '06_', '07_', '08_', '09_', '10_', '11_', '12_', '13_')):
            e.caption_zh = '数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。'
        elif e.filename.startswith(('22_', '24_', '25_', '26_', '27_', '28_')):
            e.caption_zh = '延迟统计图：基于真实 per-image 或 summary inference_ms/FPS 字段生成，不使用缺失的 wall_total_ms 替代。'
        elif e.filename.startswith(('29_', '30_', '31_', '32_', '33_')):
            e.caption_zh = '检测效果图：基于真实 TP/GT、预测数量、recall50 或命中统计生成，用于分析预训练 YOLOv8n 的检测表现。'
        elif e.filename.startswith(('34_', '35_', '36_', '37_')):
            e.caption_zh = '轻量化分析图：结合模型体积、推理延迟、FPS 与检测命中指标，为后续 RKNN/NPU 迁移筛选候选配置。'
        elif e.filename.startswith(('39_', '40_', '41_')):
            e.caption_zh = '样例分析图：展示慢样例、高置信度样例或错误样例，辅助分析 CPU benchmark 的尾延迟和漏检情况。'
        else:
            e.caption_zh = '图表 ' + e.filename + '：基于当前可用真实数据生成，缺失字段不会被伪造。'

def rewrite_chinese_reports(raw: pd.DataFrame, summary: pd.DataFrame, all_df: pd.DataFrame, image_df: pd.DataFrame, box_df: pd.DataFrame, counts: Dict[str, int]) -> None:
    lines = ['# Figure Index', '', '本索引记录 figures_report_v2 中每张图的中文 caption、数据来源和建议使用位置。', '']
    for e in sorted(REG.entries, key=lambda x: x.filename):
        rec = '正文建议图' if e.filename in MAIN_SET else '附录建议图'
        lines += [f'## {e.filename}', '', f'- Title: {e.title}', f'- Path: {e.path}', f'- Category: {e.category}', f'- Data source: {e.data_source}', f'- Recommended: {rec}', f'- Caption: {e.caption_zh}', '']
    if REG.skipped:
        lines += ['# Skipped Figures', ''] + [f'- {fn}: {reason}' for fn, reason in REG.skipped]
    (FIG_DIR / 'figure_index.md').write_text(chr(10).join(lines), encoding='utf-8')
    present, missing = [], []
    for c in FIELDS:
        ok = (not all_df.empty and c in all_df.columns and all_df[c].notna().any()) or (not image_df.empty and c in image_df.columns and image_df[c].notna().any())
        (present if ok else missing).append(c)
    dcr = ['# Data Completeness Report', '', '当前脚本扫描多个 outputs_mendeley 相关目录中的 raw、per-image 和 summary CSV。字段别名已规范化，但不会把 inference latency 伪装成 wall total latency。', '', '## Present Fields', '']
    dcr += [f'- {c}' for c in present] + ['', '## Missing or Incomplete Fields', '']
    dcr += [f'- {c}: 当前尚未获得该指标；后续可通过重新运行 benchmark、记录阶段耗时或解析检测结果补充。' for c in missing] if missing else ['- 无。']
    dcr += ['', '## Skipped Figures', ''] + ([f'- {fn}: {reason}' for fn, reason in REG.skipped] if REG.skipped else ['- 无。'])
    (FIG_DIR / 'data_completeness_report.md').write_text(chr(10).join(dcr), encoding='utf-8')
    n_images = counts.get('images', 0)
    n_boxes = len(box_df) if not box_df.empty else 0
    txt_count = counts.get('txt', 0)
    xml_count = counts.get('xml', 0)
    report_lines = [
        '# Report Text Draft', '',
        '## 实验定位', '',
        '本轮实验是 WSL Ubuntu CPU 环境下的视觉推理预实验 / benchmark，使用预训练 yolov8n.pt 在 Mendeley Object Detection - Tennis Ball 数据集上进行推理评估。当前结果服务于后续 RKNN / NPU 推理链路优化和视觉模型轻量化章节，用于确定输入尺寸、延迟分布、检测命中和模型体积等迁移前基线。当前不是训练、不是微调，也不是 RK3588 NPU 实测。', '',
        '## 数据集说明', '',
        f'脚本解析 data/mendeley_raw，当前识别到图像约 {n_images} 张、YOLO TXT 标注 {txt_count} 个、XML 标注 {xml_count} 个，解析得到 GT 框 {n_boxes} 个。YOLO TXT 按 normalized class xc yc w h 转换为像素框，用于生成目标中心、尺寸、面积比例和样例标注图。', '',
        '## Benchmark 指标说明', '',
        'CSV 中的 infer_ms/avg_infer_ms 被规范化为 inference_ms，fps 被规范化为 estimated_fps，recall50 被规范化为 gt_recall_like。若 read_ms、preprocess_ms、postprocess_ms 或 wall_total_ms 缺失，则相关阶段耗时或总耗时图会跳过；脚本不会用 inference latency 替代 wall total latency。', '',
        '## 图表结论', '',
        f'本次共生成 {len(REG.entries)} 张 PNG 图和完整索引。正文建议优先使用数据完整性矩阵、实验流程图、RKNN 迁移路线图、GT 样例图、推理延迟/FPS/输入尺寸曲线、检测命中权衡图、轻量化雷达图和报告摘要仪表盘。附录可放置分布图、箱线图、CDF、分位数、错误样例和高置信度样例。', '',
        '## 数据不足', '',
        '当前 benchmark 主要覆盖模型推理耗时、FPS 和检测匹配结果，尚未完整记录图像读取、预处理、后处理和 wall total latency。若需要端到端部署分析，应在后续 benchmark worker 中显式记录 read/preprocess/inference/postprocess/wall_total，并保存预测框坐标和置信度。', '',
        '## 后续 RKNN/NPU 实机计划', '',
        '后续建议以当前 CPU 预实验筛选出的输入尺寸和模型配置为候选，依次完成 ONNX 导出、RKNN 转换、量化校准、RK3588 NPU 实机推理 profiling，并补齐 NPU 端的端到端延迟、吞吐、内存占用、量化前后检测效果变化和失败样例分析。'
    ]
    (FIG_DIR / 'report_text.md').write_text(chr(10).join(report_lines) + chr(10), encoding='utf-8')

def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw, summary, all_df = load_benchmark()
    image_df, box_df, counts = parse_dataset()
    if raw.empty and summary.empty: REG.warn("No benchmark CSV rows found; only dataset figures can be generated.")
    if image_df.empty: REG.warn("No images parsed from data/mendeley_raw.")
    build(raw, summary, all_df, image_df, box_df, counts)
    apply_chinese_captions()
    write_reports(raw, summary, all_df, image_df, box_df, counts)
    rewrite_chinese_reports(raw, summary, all_df, image_df, box_df, counts)
    print("\n=== FIGURE GENERATION SUMMARY ===")
    print(f"Generated figures: {len(REG.entries)}")
    for e in sorted(REG.entries, key=lambda x: x.filename): print(f" - {e.path}")
    print(f"Skipped figures: {len(REG.skipped)}")
    for fn, reason in REG.skipped: print(f" - {fn}: {reason}")
    print("Recommended main-text figures:")
    for e in sorted(REG.entries, key=lambda x: x.filename):
        if e.filename in MAIN_SET: print(f" - {e.path}")
    print("Recommended appendix figures:")
    for e in sorted(REG.entries, key=lambda x: x.filename):
        if e.filename not in MAIN_SET: print(f" - {e.path}")
    print("Required outputs:")
    for p in [FIG_DIR / "figure_index.csv", FIG_DIR / "figure_index.md", FIG_DIR / "report_text.md", FIG_DIR / "data_completeness_report.md"]: print(f" - {p.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
