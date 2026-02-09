# vision-assist-ai
AI-based Assistive Vision System for Visually Impaired People

## Overview
This project combines:
- **YOLOv8** for object detection
- **SegFormer** for semantic segmentation (structural areas)

Scripts included:
- `segformer_yolo_image.py` / `segformer_yolo_video.py`
- `yolo_segformer_img.py`
- `cityscapes_to_yolo.py` / `cityscapes_to_yolo_val.py`

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt

##Run Examples
python segformer_yolo_image.py
python segformer_yolo_video.py
python yolo_segformer_img.py
