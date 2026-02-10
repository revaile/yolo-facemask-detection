from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import cv2
import numpy as np

app = FastAPI()

# load model sekali saat start
model = YOLO("models/best.pt")

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    # baca file jadi numpy array
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # inference
    results = model(img, conf=0.5)

    detections = []

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].tolist()

        detections.append({
            "class": model.names[cls_id],
            "confidence": round(conf, 3),
            "bbox": [round(x,2) for x in xyxy]
        })

    return {
        "total": len(detections),
        "detections": detections
    }
