import cv2
import torch
import numpy as np
from ultralytics import YOLO
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

# Modeller
yolo = YOLO("yolov8n.pt")

processor = SegformerImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)
segformer = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)
segformer.eval()

cap = cv2.VideoCapture(0)  # webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # SegFormer
    inputs = processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        outputs = segformer(**inputs)

    seg = torch.argmax(outputs.logits, dim=1)[0].cpu().numpy()
    building_mask = (seg == 1).astype(np.uint8) * 255
    building_mask = cv2.resize(building_mask, (frame.shape[1], frame.shape[0]))

    mask_colored = np.zeros_like(frame)
    mask_colored[:, :, 0] = building_mask

    overlay = cv2.addWeighted(frame, 1.0, mask_colored, 0.5, 0)

    # YOLO
    results = yolo(overlay, verbose=False)
    final_frame = results[0].plot()

    cv2.imshow("SegFormer + YOLO (Video)", final_frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
