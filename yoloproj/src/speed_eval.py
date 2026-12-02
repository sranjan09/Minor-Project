from ultralytics import YOLO
import cv2
import time
import matplotlib.pyplot as plt

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)  
fps_values = []
frame_count = 0

while frame_count < 100:
    start = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    model(frame)

    end = time.time()
    fps = 1 / (end - start)
    fps_values.append(fps)

    frame_count += 1

cap.release()

plt.plot(fps_values)
plt.xlabel("Frame Number")
plt.ylabel("FPS")
plt.title("YOLOv8 Detection Speed (FPS)")
plt.show()
