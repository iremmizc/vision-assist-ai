import cv2
import torch
import numpy as np
from ultralytics import YOLO
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

# ==============================
# MODELLER
# ==============================

yolo = YOLO("yolov8n.pt")

processor = SegformerImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)
segformer = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)
segformer.eval()

# ==============================
# GÖRÜNTÜ OKU
# ==============================

image_path = "test_image_2.png"   # 🔴 kendi resmin
frame = cv2.imread(image_path)

if frame is None:
    raise ValueError("Görüntü yüklenemedi, yolu kontrol et")

rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# ==============================
# SEGFORMER
# ==============================

inputs = processor(images=rgb, return_tensors="pt")

with torch.no_grad():
    outputs = segformer(**inputs)

seg = torch.argmax(outputs.logits, dim=1)[0].cpu().numpy()

# ⚠️ ADE20K'te building class id = 1
building_mask = (seg == 1).astype(np.uint8) * 255

# Maskeyi orijinal boyuta getir
building_mask = cv2.resize(
    building_mask,
    (frame.shape[1], frame.shape[0]),
    interpolation=cv2.INTER_NEAREST
)

# Maskeyi renklendir (kırmızı)
mask_colored = np.zeros_like(frame)
mask_colored[:, :, 0] = building_mask

# Overlay
overlay = cv2.addWeighted(frame, 1.0, mask_colored, 0.5, 0)

# ==============================
# YOLO
# ==============================

results = yolo(overlay, verbose=False)
final_image = results[0].plot()

# ==============================
# GÖSTER
# ==============================

cv2.imshow("SegFormer + YOLO (Image)", final_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
