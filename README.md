# First Detection Model with YOLOv8

This µLearn quickstart runs Ultralytics' pretrained YOLOv8n detector on a sample bus photo. The script runs one prediction on the CPU and saves the photo with labelled bounding boxes to `results.jpg`. The model weights were trained by Ultralytics. This project covers inference using those weights.

## Run locally

Use Python 3.12 and an internet connection to install dependencies and fetch the model weights and photo.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python detect.py
```

Run these commands from the repository root. The script uses a confidence threshold of 0.25 and an inference image size setting of 640 pixels.

## Result

On Python 3.12.15 with the pinned CPU dependencies, `python detect.py` produced an 810 × 1080 JPEG and `python -m pip check` passed. The model predicted six objects in this image (one bus, four people and one stop sign). The stop-sign label had 0.255 confidence and may be incorrect. This single-image check confirms the inference script runs and saves its output. Measuring accuracy requires verified ground truth.

![Object detections on the Ultralytics bus photo](results.jpg)

- `detect.py` loads the model, runs inference and saves the annotated image.
- `requirements.txt` pins the Ultralytics dependency.
- `results.jpg` is the saved prediction image.

## Credits and license

- Ultralytics provides the [YOLOv8n model](https://docs.ultralytics.com/models/yolov8/), pretrained on [COCO](https://docs.ultralytics.com/datasets/detect/coco/), and the [sample bus photo](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.223/ultralytics/assets/bus.jpg).
- The quickstart code is released under the [GNU Affero General Public License v3.0](LICENSE). See the [Ultralytics license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) for the upstream project.
- AI assistance was used to write the script and documentation.
