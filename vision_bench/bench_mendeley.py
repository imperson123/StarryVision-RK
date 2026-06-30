
import argparse
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def list_images(data_dir: Path):
    return sorted([p for p in data_dir.rglob('*') if p.suffix.lower() in IMAGE_EXTS])


def read_yolo_labels(label_path: Path, width: int, height: int):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(errors='replace').splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls, xc, yc, bw, bh = map(float, parts[:5])
        except ValueError:
            continue
        x1 = max(0.0, (xc - bw / 2.0) * width)
        y1 = max(0.0, (yc - bh / 2.0) * height)
        x2 = min(float(width), (xc + bw / 2.0) * width)
        y2 = min(float(height), (yc + bh / 2.0) * height)
        boxes.append({'cls': int(cls), 'xyxy': np.array([x1, y1, x2, y2], dtype=float)})
    return boxes


def iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_boxes(pred_boxes, gt_boxes, iou_thr=0.5):
    matched_gt = set()
    tp = 0
    ious = []
    for pred in pred_boxes:
        best_iou = 0.0
        best_idx = None
        for idx, gt in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            val = iou(pred['xyxy'], gt['xyxy'])
            if val > best_iou:
                best_iou = val
                best_idx = idx
        if best_idx is not None and best_iou >= iou_thr:
            matched_gt.add(best_idx)
            tp += 1
            ious.append(best_iou)
    fp = max(0, len(pred_boxes) - tp)
    fn = max(0, len(gt_boxes) - tp)
    return tp, fp, fn, ious


def tennis_class_ids(model):
    ids = []
    names = getattr(model, 'names', {}) or {}
    for k, v in names.items():
        name = str(v).lower()
        if ('tennis' in name and 'ball' in name) or name in {'sports ball', 'ball'} or name.endswith(' ball'):
            ids.append(int(k))
    return set(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--imgsz', type=int, default=320)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()

    data_dir = Path(args.data).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    images = list_images(data_dir)
    if not images:
        raise SystemExit(f'No images found under {data_dir}')

    counts = {
        'images': len(images),
        'xml': sum(1 for p in data_dir.rglob('*.xml')),
        'txt': sum(1 for p in data_dir.rglob('*.txt')),
        'json': sum(1 for p in data_dir.rglob('*.json')),
    }
    print('DATASET_COUNTS', counts)

    summary_rows = []
    per_image_rows = []

    for model_name in args.models:
        print(f'LOADING_MODEL {model_name}')
        model = YOLO(model_name)
        keep_classes = tennis_class_ids(model)
        print('TENNIS_CLASS_IDS', sorted(keep_classes) if keep_classes else 'none')

        for rep in range(1, args.repeat + 1):
            total_tp = total_fp = total_fn = 0
            total_gt = total_pred = 0
            infer_ms = []
            matched_ious = []

            for img_path in tqdm(images, desc=f'{model_name} repeat {rep}'):
                img = cv2.imread(str(img_path))
                if img is None:
                    print(f'WARN unreadable image: {img_path}')
                    continue
                height, width = img.shape[:2]
                gt = read_yolo_labels(img_path.with_suffix('.txt'), width, height)

                t0 = time.perf_counter()
                result = model.predict(str(img_path), imgsz=args.imgsz, device=args.device, verbose=False)[0]
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                infer_ms.append(elapsed_ms)

                pred = []
                if result.boxes is not None and len(result.boxes) > 0:
                    xyxy = result.boxes.xyxy.cpu().numpy()
                    cls = result.boxes.cls.cpu().numpy().astype(int)
                    conf = result.boxes.conf.cpu().numpy()
                    for box, c, score in zip(xyxy, cls, conf):
                        if keep_classes and c not in keep_classes:
                            continue
                        pred.append({'cls': int(c), 'conf': float(score), 'xyxy': box.astype(float)})

                tp, fp, fn, ious = match_boxes(pred, gt, iou_thr=0.5)
                total_tp += tp; total_fp += fp; total_fn += fn
                total_gt += len(gt); total_pred += len(pred); matched_ious.extend(ious)
                per_image_rows.append({
                    'model': model_name,
                    'repeat': rep,
                    'image': str(img_path.relative_to(data_dir)),
                    'gt_boxes': len(gt),
                    'pred_boxes': len(pred),
                    'tp50': tp,
                    'fp50': fp,
                    'fn50': fn,
                    'infer_ms': elapsed_ms,
                })

            precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
            recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            avg_ms = float(np.mean(infer_ms)) if infer_ms else 0.0
            summary_rows.append({
                'model': model_name,
                'imgsz': args.imgsz,
                'device': args.device,
                'repeat': rep,
                'images': len(images),
                'gt_boxes': total_gt,
                'pred_boxes_tennis': total_pred,
                'tp50': total_tp,
                'fp50': total_fp,
                'fn50': total_fn,
                'precision50': precision,
                'recall50': recall,
                'f1_50': f1,
                'mean_iou_tp': float(np.mean(matched_ious)) if matched_ious else 0.0,
                'avg_infer_ms': avg_ms,
                'fps': 1000.0 / avg_ms if avg_ms > 0 else 0.0,
            })

    summary = pd.DataFrame(summary_rows)
    per_image = pd.DataFrame(per_image_rows)
    summary_csv = out_dir / 'summary_mendeley_benchmark.csv'
    per_image_csv = out_dir / 'per_image_mendeley_benchmark.csv'
    summary.to_csv(summary_csv, index=False)
    per_image.to_csv(per_image_csv, index=False)

    plt.figure(figsize=(7, 4))
    plt.bar(summary['model'].astype(str), summary['avg_infer_ms'])
    plt.ylabel('Average inference time (ms/image)')
    plt.title('Mendeley YOLO benchmark latency')
    plt.tight_layout()
    plt.savefig(out_dir / 'latency_mendeley_benchmark.png', dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.bar(summary['model'].astype(str), summary['f1_50'])
    plt.ylim(0, 1)
    plt.ylabel('F1@IoU0.50')
    plt.title('Mendeley YOLO benchmark F1')
    plt.tight_layout()
    plt.savefig(out_dir / 'f1_mendeley_benchmark.png', dpi=150)
    plt.close()

    print('SUMMARY_CSV', summary_csv)
    print(summary.to_csv(index=False))
    print('PER_IMAGE_CSV', per_image_csv)


if __name__ == '__main__':
    main()
