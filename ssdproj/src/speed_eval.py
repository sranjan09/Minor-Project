import cv2
import time
import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "raw_videos",
    "normal",
    "walking",
    "person01_walking_d1.avi"
)

print("Trying to open video at:", VIDEO_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Video not found. Switching to webcam...")
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open video or webcam.")
    exit()

MODEL = os.path.join(BASE_DIR, "models", "ssd", "frozen_inference_graph.pb")
CONFIG = os.path.join(BASE_DIR, "models", "ssd", "ssd_mobilenet_v2_coco_2018_03_29.pbtxt")

net = cv2.dnn_DetectionModel(MODEL, CONFIG)
net.setInputSize(320, 320)
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

fps_values = []
frames = 0

while frames < 50:
    ret, frame = cap.read()
    if not ret:
        print("No more frames.")
        break

    start = time.time()

    net.detect(frame, confThreshold=0.15)

    end = time.time()

    fps = 1 / (end - start)
    fps_values.append(fps)

    print(f"Frame {frames} FPS: {fps:.2f}")

    frames += 1

cap.release()

if len(fps_values) == 0:
    print("No frames processed. Graph will not show.")
else:
    plt.plot(fps_values)
    plt.xlabel("Frame Number")
    plt.ylabel("FPS")
    plt.title("SSD Detection Speed (FPS)")
    plt.show()