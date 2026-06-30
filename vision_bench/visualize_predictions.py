
from pathlib import Path

import cv2
from ultralytics import YOLO

DATA_DIR = Path("data/mendeley_raw")
OUTPUT_DIR = Path("prediction_examples_mendeley")
MODEL_PATH = "yolov8n.pt"
IMAGE_SIZE = 416
NUM_EXAMPLES = 6

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
GT_COLOR = (0, 180, 0)
PRED_COLOR = (0, 0, 255)
TEXT_COLOR = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_yolo_gt(txt_path: Path, width: int, height: int):
    boxes = []
    if not txt_path.exists():
        return boxes

    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        x1 = int((cx - bw / 2.0) * width)
        y1 = int((cy - bh / 2.0) * height)
        x2 = int((cx + bw / 2.0) * width)
        y2 = int((cy + bh / 2.0) * height)
        boxes.append((cls_id, max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2)))
    return boxes


def draw_label(image, text, x, y, color):
    y = max(18, y)
    (tw, th), baseline = cv2.getTextSize(text, FONT, 0.5, 1)
    cv2.rectangle(image, (x, y - th - baseline - 4), (x + tw + 4, y), color, -1)
    cv2.putText(image, text, (x + 2, y - baseline - 2), FONT, 0.5, TEXT_COLOR, 1, cv2.LINE_AA)


def draw_legend(image):
    cv2.rectangle(image, (10, 10), (235, 70), (30, 30, 30), -1)
    cv2.rectangle(image, (20, 25), (45, 45), GT_COLOR, 2)
    cv2.putText(image, "GT tennis ball", (55, 42), FONT, 0.55, TEXT_COLOR, 1, cv2.LINE_AA)
    cv2.rectangle(image, (20, 50), (45, 65), PRED_COLOR, 2)
    cv2.putText(image, "YOLOv8n prediction", (55, 65), FONT, 0.55, TEXT_COLOR, 1, cv2.LINE_AA)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if len(images) < NUM_EXAMPLES:
        raise RuntimeError(f"Need at least {NUM_EXAMPLES} images, found {len(images)}")

    selected = images[:NUM_EXAMPLES]
    model = YOLO(MODEL_PATH)

    saved = []
    for image_path in selected:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"SKIP unreadable {image_path}")
            continue
        height, width = image.shape[:2]

        for cls_id, x1, y1, x2, y2 in load_yolo_gt(image_path.with_suffix(".txt"), width, height):
            cv2.rectangle(image, (x1, y1), (x2, y2), GT_COLOR, 2)
            draw_label(image, f"GT class {cls_id}", x1, y1, GT_COLOR)

        result = model.predict(source=str(image_path), imgsz=IMAGE_SIZE, device="cpu", verbose=False)[0]
        names = result.names or model.names
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0]) if box.conf is not None else 0.0
                cls_id = int(box.cls[0]) if box.cls is not None else -1
                label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                cv2.rectangle(image, (x1, y1), (x2, y2), PRED_COLOR, 2)
                draw_label(image, f"{label} {conf:.2f}", x1, y2 + 18, PRED_COLOR)

        draw_legend(image)
        out_path = OUTPUT_DIR / f"{image_path.stem}_prediction.png"
        cv2.imwrite(str(out_path), image)
        saved.append(out_path)
        print(f"SAVED {out_path}")

    print(f"SAVED_COUNT {len(saved)}")


if __name__ == "__main__":
    main()
