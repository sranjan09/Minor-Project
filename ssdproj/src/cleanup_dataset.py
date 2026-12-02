import os

ROOT = "dataset/processed"

for label in ["normal", "abnormal"]:
    label_dir = os.path.join(ROOT, label)
    for vid in os.listdir(label_dir):
        vid_path = os.path.join(label_dir, vid)
        if len(os.listdir(vid_path)) == 0:
            print("Removing empty folder:", vid_path)
            os.rmdir(vid_path)

print("Cleanup complete")
