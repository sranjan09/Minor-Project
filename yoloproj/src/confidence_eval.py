from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)  # or video file

conf_scores = []
frames = 0

while frames < 100:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:  # person
                conf_scores.append(float(box.conf[0]))

    frames += 1

cap.release()

plt.plot(conf_scores)
plt.xlabel("Detection Index")
plt.ylabel("Confidence Score")
plt.title("YOLOv8 Person Detection Confidence")
plt.show()
