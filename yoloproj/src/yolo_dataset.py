from ultralytics import YOLO
import cv2
import os

model = YOLO("yolov8n.pt")

VIDEO_DIR = "../dataset/videos"
OUTPUT_DIR = "../dataset/yolo_frames"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for cls in os.listdir(VIDEO_DIR):
    cls_path = os.path.join(VIDEO_DIR, cls)
    out_cls = os.path.join(OUTPUT_DIR, cls)
    os.makedirs(out_cls, exist_ok=True)

    for video in os.listdir(cls_path):
        video_path = os.path.join(cls_path, video)
        cap = cv2.VideoCapture(video_path)

        vid_name = video.split(".")[0]
        save_dir = os.path.join(out_cls, vid_name)
        os.makedirs(save_dir, exist_ok=True)

        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)

            for r in results:
                for box in r.boxes:
                    if int(box.cls[0]) == 0:  # PERSON
                        x1,y1,x2,y2 = map(int, box.xyxy[0])
                        crop = frame[y1:y2, x1:x2]
                        if crop.size > 0:
                            cv2.imwrite(
                                f"{save_dir}/{frame_id}.jpg",
                                crop
                            )
                        frame_id += 1

        cap.release()

print("YOLO human extraction complete")
