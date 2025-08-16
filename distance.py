import cv2
import numpy as np
from ultralytics import YOLO
from scipy.spatial import distance

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Load recorded video
cap = cv2.VideoCapture("video.mp4")

# Output video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output_one_to_one_distance.mp4", fourcc, 30.0,
                      (int(cap.get(3)), int(cap.get(4))))

# Minimum safe distance in meters
MIN_SAFE_DISTANCE_M = 1.5

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]
    persons = []
    box_heights = []

    # Detect people and store center points
    for box in results.boxes:
        cls_id = int(box.cls[0])
        if results.names[cls_id] == "person":
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            centerX = int((x1 + x2) / 2)
            centerY = int((y1 + y2) / 2)
            persons.append((centerX, centerY))
            box_heights.append(y2 - y1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Estimate pixel-to-meter scale
    if box_heights and len(persons) >= 4:
        avg_height_px = np.mean(box_heights)
        pixels_per_meter = avg_height_px / 1.7

        # Sort persons by horizontal position
        persons_sorted = sorted(persons, key=lambda p: p[0])

        # One-to-one distance: each person with next one
        for i in range(len(persons_sorted) - 1):
            p1 = persons_sorted[i]
            p2 = persons_sorted[i + 1]

            pixel_dist = distance.euclidean(p1, p2)
            meter_dist = pixel_dist / pixels_per_meter

            color = (0, 0, 255) if meter_dist < MIN_SAFE_DISTANCE_M else (0, 255, 0)
            cv2.line(frame, p1, p2, color, 2)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.putText(frame, f"{int(pixel_dist)} px / {meter_dist:.2f} m", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    out.write(frame)
    cv2.imshow("One-to-One Distance Monitor", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
