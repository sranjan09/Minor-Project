import cv2
import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "raw_videos",
    "normal",
    "person01_walking_d1.avi"  
)

print("VIDEO PATH:", VIDEO_PATH)
print("Does file exist?", os.path.exists(VIDEO_PATH))

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Video not found. Switching to webcam...")
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open video or webcam.")
    exit()

MODEL = os.path.join(BASE_DIR, "models", "ssd", "frozen_inference_graph.pb")
CONFIG = os.path.join(BASE_DIR, "models", "ssd", "ssd_mobilenet_v2_coco_2018_03_29.pbtxt")
LABELS = os.path.join(BASE_DIR, "models", "ssd", "coco.names")

net = cv2.dnn_DetectionModel(MODEL, CONFIG)
net.setInputSize(320, 320)
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

with open(LABELS) as f:
    classes = f.read().splitlines()

detections = []
frames = 0

while frames < 100:
    ret, frame = cap.read()
    if not ret:
        print("No more frames.")
        break

    ids, scores, boxes = net.detect(frame, confThreshold=0.05)

    count = 0

    if ids is not None:
        for i in range(len(ids)):
            class_id = int(ids[i])
            label = classes[class_id - 1]

            if label == "person":
                count += 1

    detections.append(count)
    print(f"Frame {frames}: Persons detected = {count}")

    frames += 1

cap.release()

if len(detections) == 0:
    print("No frames processed. Graph will be empty.")
else:
    plt.plot(detections)
    plt.xlabel("Frame Number")
    plt.ylabel("Persons Detected")
    plt.title("SSD Detections per Frame")
    plt.show()