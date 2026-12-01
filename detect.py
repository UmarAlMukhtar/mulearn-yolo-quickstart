import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "yolov8n.pt"
SOURCE = "https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.223/ultralytics/assets/bus.jpg"
OUTPUT = ROOT / "results.jpg"


def main():
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    (result,) = model.predict(
        source=SOURCE, device="cpu", conf=0.25, imgsz=640, verbose=False
    )
    height, width = result.orig_shape
    if min(height, width) <= 0 or result.boxes is None or len(result.boxes) == 0:
        raise RuntimeError("Expected a nonempty test image with at least one detection.")

    result.save(filename=str(OUTPUT))
    if not OUTPUT.is_file() or OUTPUT.stat().st_size == 0:
        raise RuntimeError(f"Ultralytics did not save an annotated image at {OUTPUT}.")

    detections = [
        {"class": result.names[int(class_id)], "confidence": confidence, "xyxy": coordinates}
        for class_id, confidence, coordinates in zip(
            result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()
        )
    ]
    print(json.dumps({
        "source": SOURCE,
        "output": OUTPUT.name,
        "width": width,
        "height": height,
        "class_counts": Counter(detection["class"] for detection in detections),
        "detections": detections,
    }, indent=2))


if __name__ == "__main__":
    main()
