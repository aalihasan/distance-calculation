# 🚶‍♂️ Distance Detection with YOLOv8

This project uses [YOLOv8](https://github.com/ultralytics/ultralytics) and OpenCV to detect people in a video and calculate the distance between them. It's ideal for crowd monitoring, safety analysis, or smart surveillance systems.

---

## 📦 Features

- Real-time object detection using YOLOv8
- Calculates pairwise distances between detected people
- Highlights close contacts with red lines
- Saves processed video with annotations

---

2. Install Dependencies
Make sure Python 3.8+ is installed. Then run:
# pip install ultralytics opencv-python scipy

## 📊 Output
- Detected people are marked with bounding boxes
- Lines between people show distances
- 🔴 Red line = too close
- 🟢 Green line = safe distance
- Output saved as output.mp4

# Requirements 
- Python 3.8+
- Ultralytics YOLOv8
- openCV
- Scipy




