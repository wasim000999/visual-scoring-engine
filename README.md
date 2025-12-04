# Visual Scoring Engine

A lightweight and efficient visual scoring engine that analyzes **images** and **short videos (≤60 seconds)** to compute quality metrics using modern computer vision models.  
The engine extracts visual features using **YOLOv8** and **CLIP ViT-B/32**, computes clarity, subject prominence, color balance, framing quality, and aesthetic rating, then aggregates them into a final weighted score.

This project is packaged as a clean **FastAPI microservice** that supports near real-time inference on CPU or GPU.

---

## 🚀 Features

- ✔️ Supports **images** and **videos (up to 60 sec)**
- ✔️ Real-time or near real-time scoring on CPU
- ✔️ Uses **YOLOv8** for subject detection and framing evaluation
- ✔️ Uses **CLIP ViT-B/32** for aesthetic and semantic scoring
- ✔️ Computes 5 scoring metrics:
  - **Clarity (sharpness)**
  - **Subject Prominence**
  - **Color Balance**
  - **Framing (rule-of-thirds alignment)**
  - **Aesthetic Quality**
- ✔️ Final score calculated using a weighted formula
- ✔️ Clean FastAPI endpoint: `/score`
- ✔️ Works with JPEG, PNG, and MP4 file uploads
- ✔️ Automatic frame extraction for videos

---

## 🧠 Models Used

| Model | Purpose |
|-------|---------|
| **YOLOv8n** | Detects main subject, bounding box area, and position |
| **CLIP ViT-B/32** | Computes aesthetic score and high-quality image probability |
| **OpenCV** | Sharpness detection, color statistics |
| **PyTorch** | Deep learning inference backend |

---

## 📊 Scoring Metrics

### **1. Clarity Score**
Uses Laplacian variance to measure sharpness.

### **2. Subject Prominence**
Computed from YOLO bounding box area relative to full image area.

### **3. Color Balance Score**
Measures deviation in RGB channel means.

### **4. Framing Score**
Uses rule-of-thirds alignment based on subject center.

### **5. Aesthetic Score**
Computed using CLIP similarity to the text prompt:  
> “high quality photo”

### **Final Weighted Score Formula**

