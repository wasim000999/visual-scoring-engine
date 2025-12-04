from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import math
import torch
import tempfile
import os
from PIL import Image
from ultralytics import YOLO
from transformers import CLIPProcessor, CLIPModel

app = FastAPI(title="Visual Scoring Engine", version="1.0")

# -------------------- Load Models -------------------- #
print("Loading models... please wait.")

yolo_model = YOLO("yolov8n.pt")   # Lightweight object detector

device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

print("Models loaded successfully!")


# -------------------- Utility Functions -------------------- #

def read_image(data: bytes):
    """Decode uploaded bytes into OpenCV + RGB images."""
    np_arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid or corrupted image file")
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_video_frames(data: bytes, frames_to_extract=[0.25, 0.5, 0.75]):
    """Extract 3 frames from a video at 25%, 50%, and 75% duration."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(data)
        tmp.flush()
        path = tmp.name

    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    selected_frames = []

    for r in frames_to_extract:
        idx = int(total * r)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            selected_frames.append((frame, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

    cap.release()
    os.remove(path)
    return selected_frames


# -------------------- Scoring Functions -------------------- #

def clarity_score(img):
    """Sharpness score using Laplacian variance."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(g, cv2.CV_64F).var()
    score = min(100, (sharpness / 1500) * 100)
    return score


def detect_subject(img):
    """Return the largest detected object bounding box."""
    res = yolo_model(img)[0]
    if len(res.boxes) == 0:
        return None
    box = max(res.boxes, key=lambda b: (b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1]))
    return box.xyxy[0].tolist()


def prominence_score(img, box):
    """Subject size ratio relative to image size."""
    h, w = img.shape[:2]
    if box is None:
        return 0
    x1, y1, x2, y2 = box
    area = (x2 - x1) * (y2 - y1)
    ratio = area / (w * h)
    return min(100, ratio * 300)


def framing_score(img, box):
    """Rule of thirds framing score."""
    if box is None:
        return 0

    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

    thirds_points = [(w/3, h/3), (2*w/3, h/3), (w/3, 2*h/3), (2*w/3, 2*h/3)]
    d = min([math.dist((cx, cy), p) for p in thirds_points])
    maxd = math.dist((0, 0), (w, h))

    return (1 - d / maxd) * 100


def color_balance_score(img_rgb):
    """Measures deviation between RGB channel means."""
    img = img_rgb.astype(np.float32) / 255.0
    means = img.reshape(-1, 3).mean(axis=0)
    deviation = np.mean(abs(means - means.mean()))
    return max(0, (1 - deviation * 4) * 100)


def aesthetic_score(img_rgb):
    """CLIP-based aesthetic quality score."""
    pil = Image.fromarray(img_rgb)
    inputs = clip_processor(text=["high quality photo"], images=pil, return_tensors="pt").to(device)

    with torch.no_grad():
        out = clip_model(**inputs)
        prob = out.logits_per_image.softmax(dim=1)
    return float(prob[0][0] * 100)


# -------------------- Weighted Score -------------------- #

WEIGHTS = {
    "clarity": 0.20,
    "prominence": 0.30,
    "color": 0.15,
    "framing": 0.15,
    "aesthetic": 0.20
}

def aggregate(scores):
    """Compute final weighted score."""
    return sum(scores[k] * WEIGHTS[k] for k in scores)


# -------------------- API Endpoint -------------------- #

@app.post("/score")
async def score(file: UploadFile = File(...)):
    """
    Score an uploaded image or video based on clarity, subject prominence,
    color balance, framing, and aesthetic quality.
    """
    data = await file.read()

    # Determine input type
    is_video = file.content_type.startswith("video")
    frames = read_video_frames(data) if is_video else [read_image(data)]

    results = {k: [] for k in WEIGHTS.keys()}

    for img_bgr, img_rgb in frames:
        box = detect_subject(img_bgr)

        results["clarity"].append(clarity_score(img_bgr))
        results["prominence"].append(prominence_score(img_bgr, box))
        results["color"].append(color_balance_score(img_rgb))
        results["framing"].append(framing_score(img_bgr, box))
        results["aesthetic"].append(aesthetic_score(img_rgb))

    averaged = {k: float(np.mean(v)) for k, v in results.items()}
    final_score = round(aggregate(averaged), 2)

    return JSONResponse({
        "scores": averaged,
        "final_score": final_score
    })


# -------------------- Run Server -------------------- #
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
