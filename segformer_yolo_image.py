import cv2
import torch
import numpy as np
from ultralytics import YOLO
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

# =========================
# 1️⃣ MODELLER
# =========================

# 👉 KENDİ EĞİTTİĞİN YOLO
yolo = YOLO("runs/detect/train12/weights/best.pt")

# 👉 SegFormer (ADE20K)
processor = SegformerImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)
segformer = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)
segformer.eval()

# =========================
# 2️⃣ GÖRÜNTÜYÜ OKU
# =========================

image_path = "test_image_2.png"
image_bgr = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# =========================
# 3️⃣ YOLO → SADECE ORİJİNAL GÖRÜNTÜ
# =========================

yolo_results = yolo(image_bgr, conf=0.4)
yolo_img = yolo_results[0].plot()

# =========================
# 4️⃣ SEGFORMER → SADECE MASKE ÜRET
# =========================

inputs = processor(images=image_rgb, return_tensors="pt")
with torch.no_grad():
    outputs = segformer(**inputs)

seg_map = torch.argmax(outputs.logits, dim=1)[0].cpu().numpy()

# ADE20K sınıfları
BUILDING = 1
ROAD = 6
SIDEWALK = 11

h, w = image_bgr.shape[:2]

building_mask = cv2.resize(
    (seg_map == BUILDING).astype(np.uint8) * 255,
    (w, h)
)
road_mask = cv2.resize(
    (seg_map == ROAD).astype(np.uint8) * 255,
    (w, h)
)
sidewalk_mask = cv2.resize(
    (seg_map == SIDEWALK).astype(np.uint8) * 255,
    (w, h)
)

# =========================
# 5️⃣ SADECE GÖRSEL OVERLAY
# =========================

overlay_mask = np.zeros_like(image_bgr)

# Mavi → bina
overlay_mask[:, :, 0] = building_mask
# Kırmızı → yol
overlay_mask[:, :, 2] = road_mask
# Yeşil → kaldırım
overlay_mask[:, :, 1] = sidewalk_mask

final_img = cv2.addWeighted(
    yolo_img, 1.0,
    overlay_mask, 0.45,
    0
)

# =========================
# 6️⃣ GÖSTER / KAYDET
# =========================

cv2.imshow("YOLO + SegFormer (Correct Pipeline)", final_img)
cv2.imwrite("final_output_correct.png", final_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
