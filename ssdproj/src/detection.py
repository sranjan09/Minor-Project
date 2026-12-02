import cv2
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw_videos")
OUT_DIR = os.path.join(BASE_DIR, "dataset", "processed")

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

os.makedirs(OUT_DIR, exist_ok=True)

for label in ["normal", "abnormal"]:
    label_dir = os.path.join(RAW_DIR, label)
    out_label_dir = os.path.join(OUT_DIR, label)
    os.makedirs(out_label_dir, exist_ok=True)

    for action in os.listdir(label_dir):
        action_dir = os.path.join(label_dir, action)

        for video in os.listdir(action_dir):
            if not video.endswith(".avi"):
                continue

            cap = cv2.VideoCapture(os.path.join(action_dir, video))
            save_dir = os.path.join(out_label_dir, video.split(".")[0])
            os.makedirs(save_dir, exist_ok=True)

            frame_id = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                ids, scores, boxes = net.detect(frame, confThreshold=0.15)

                if ids is not None:
                    for i in range(len(ids)):
                        cid = int(ids[i])
                        if classes[cid - 1] == "person":
                            x, y, w, h = boxes[i]
                            crop = frame[y:y+h, x:x+w]

                            if crop.size > 0:
                                cv2.imwrite(
                                    os.path.join(save_dir, f"{frame_id}.jpg"),
                                    crop
                                )

                frame_id += 1

            cap.release()

print(" SSD KTH DATASET CREATED")
