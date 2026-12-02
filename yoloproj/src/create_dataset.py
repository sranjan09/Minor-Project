import cv2
import os
from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")

# Dataset paths
normal_input = "dataset/raw_videos/normal"
abnormal_input = "dataset/raw_videos/abnormal"

normal_output = "dataset/processed/normal"
abnormal_output = "dataset/processed/abnormal"

# Create output folders
os.makedirs(normal_output, exist_ok=True)
os.makedirs(abnormal_output, exist_ok=True)

# Process function
def process_videos(input_folder, output_folder, label):

    for video_file in os.listdir(input_folder):

        video_path = os.path.join(input_folder, video_file)

        cap = cv2.VideoCapture(video_path)

        frame_num = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # YOLO detection
            results = model(frame)

            for result in results:

                boxes = result.boxes.xyxy.cpu().numpy()

                for box in boxes:

                    x1, y1, x2, y2 = map(int, box)

                    color = (0, 255, 0)

                    if label == "abnormal":
                        color = (0, 0, 255)

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

            # Save frame
            save_path = os.path.join(
                output_folder,
                f"{label}_{frame_num}.jpg"
            )

            cv2.imwrite(save_path, frame)

            frame_num += 1

        cap.release()

# Run processing
process_videos(normal_input, normal_output, "normal")
process_videos(abnormal_input, abnormal_output, "abnormal")

print("Dataset Created Successfully.")