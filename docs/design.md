# Design

`detect.py` calls the Ultralytics Python API with pretrained `yolov8n.pt` weights and the official bus image URL. One CPU prediction at confidence 0.25 and image size 640 produces an annotated JPEG at `results.jpg` in the repository root.

Verification consists of running the script with the pinned dependencies and opening the saved JPEG to inspect its labelled boxes.
