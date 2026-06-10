# 🏭 Factory PPE AI Tracker

A robust, real-time Computer Vision system designed to monitor factory safety zones. This project uses a custom-trained YOLO model to detect Personal Protective Equipment (PPE) like hardhats and safety vests across multiple camera feeds simultaneously.

## ✨ Key Features
* **Multi-Camera Support:** Seamlessly process video from both external USB webcams and network CCTV cameras (RTSP streams) at the same time.
* **Interactive Restricted Zones:** Click and drag with your mouse directly on the video feed to draw or adjust monitoring zones in real-time. The AI will only alert on people inside these boundaries.
* **Smart Spatial Logic:** Prevents false positives (e.g., holding a helmet in your hand) by ensuring the helmet is in the upper portion of the body bounding box and the vest is on the torso.
* **Anti-Flicker Tracking:** Utilizes temporal frame-smoothing and distance-tracking memory so the bounding boxes don't flicker or flash red/green if a camera drops a single frame.

## 🚀 How to Run

**1. Clone the repository:**
```bash
git clone [https://github.com/arpit9124/Factory-PPE-AI-Tracker.git](https://github.com/arpit9124/Factory-PPE-AI-Tracker.git)
cd Factory-PPE-AI-Tracker