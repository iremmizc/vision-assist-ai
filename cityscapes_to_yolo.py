import json
import os
from PIL import Image

CITYSCAPES = "data/cityscapes_data"
YOLO_BASE = "yolo_dataset"

IMG_DIR = os.path.join(CITYSCAPES, "leftImg8bit", "train")
ANN_DIR = os.path.join(CITYSCAPES, "gtFine", "train")

OUT_IMG = os.path.join(YOLO_BASE, "images", "train")
OUT_LBL = os.path.join(YOLO_BASE, "labels", "train")

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_LBL, exist_ok=True)

CLASSES = {
    "person": 0,
    "car": 1,
    "truck": 1,
    "bus": 1,
    "motorcycle": 2,
    "bicycle": 2,
    "traffic light": 3,
    "sidewalk": 3
}

def polygon_to_bbox(polygon):
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)

for city in os.listdir(ANN_DIR):
    ann_city = os.path.join(ANN_DIR, city)
    img_city = os.path.join(IMG_DIR, city)

    for file in os.listdir(ann_city):
        if not file.endswith("_gtFine_polygons.json"):
            continue

        ann_path = os.path.join(ann_city, file)
        img_name = file.replace("_gtFine_polygons.json", "_leftImg8bit.png")
        img_path = os.path.join(img_city, img_name)

        if not os.path.exists(img_path):
            continue

        with open(ann_path, encoding="utf-8") as f:
            data = json.load(f)

        img = Image.open(img_path)
        w, h = img.size

        yolo_labels = []

        for obj in data["objects"]:
            label = obj["label"]
            if label not in CLASSES:
                continue

            xmin, ymin, xmax, ymax = polygon_to_bbox(obj["polygon"])

            box_area = (xmax - xmin) * (ymax - ymin)
            img_area = w * h

            if label == "sidewalk":
                ratio = box_area / img_area
                if ratio < 0.02 or ratio > 0.8:
                    continue

            x_center = ((xmin + xmax) / 2) / w
            y_center = ((ymin + ymax) / 2) / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h

            yolo_labels.append(
                f"{CLASSES[label]} {x_center} {y_center} {bw} {bh}"
            )

        if yolo_labels:
            img.save(os.path.join(OUT_IMG, img_name))
            with open(
                os.path.join(OUT_LBL, img_name.replace(".png", ".txt")), "w"
            ) as f:
                f.write("\n".join(yolo_labels))
