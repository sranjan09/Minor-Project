from ultralytics import YOLO
import cv2
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RAW_DIR = os.path.join(DATASET_DIR, "raw_videos")
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed")

NORMAL_DIR = os.path.join(RAW_DIR, "normal")
ABNORMAL_DIR = os.path.join(RAW_DIR, "abnormal")

os.makedirs(NORMAL_DIR, exist_ok=True)
os.makedirs(ABNORMAL_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
print("RAW NORMAL DIR :", NORMAL_DIR)
print("RAW ABNORMAL DIR :", ABNORMAL_DIR)

model = YOLO("yolov8n.pt")


for label_name, in_dir in [("normal", NORMAL_DIR), ("abnormal", ABNORMAL_DIR)]:
    out_dir = os.path.join(PROCESSED_DIR, label_name)
    os.makedirs(out_dir, exist_ok=True)

    if not os.listdir(in_dir):
        print(f"No videos found in {in_dir}")
        continue

    for video in os.listdir(in_dir):
        video_path = os.path.join(in_dir, video)
        cap = cv2.VideoCapture(video_path)

        vid_name = os.path.splitext(video)[0]
        save_path = os.path.join(out_dir, vid_name)
        os.makedirs(save_path, exist_ok=True)

        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % 5 != 0:
                frame_id += 1
                continue

            results = model(frame, conf=0.5)

            for r in results:
                for box in r.boxes:
                    if int(box.cls[0]) == 0: 
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        crop = frame[y1:y2, x1:x2]
                        if crop.size > 0:
                            cv2.imwrite(
                                os.path.join(save_path, f"{frame_id}.jpg"),
                                crop
                            )
            frame_id += 1

        cap.release()

print("DATASET CREATION COMPLETE")

