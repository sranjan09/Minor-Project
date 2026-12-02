from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

detections = []
frames = 0

while frames < 100:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    count = 0

    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:
                count += 1

    detections.append(count)
    frames += 1

cap.release()

plt.plot(detections)
plt.xlabel("Frame Number")
plt.ylabel("Persons Detected")
plt.title("YOLOv8 Detections per Frame")
plt.show()
