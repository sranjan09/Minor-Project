import os
import cv2
import torch
from torch.utils.data import Dataset

class AbnormalDataset(Dataset):
    def __init__(self, root, seq_len=16):
        root = os.path.abspath(root)  
        self.seq_len = seq_len
        self.samples = []
        self.labels = {"normal": 0, "abnormal": 1}

        for label in self.labels:
            label_dir = os.path.join(root, label)

            if not os.path.exists(label_dir):
                raise FileNotFoundError(f"Missing folder: {label_dir}")

            for vid in os.listdir(label_dir):
                self.samples.append(
                    (os.path.join(label_dir, vid), self.labels[label])
                )

        if len(self.samples) == 0:
            raise RuntimeError("Dataset is empty. Run detection.py first.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        frame_files = sorted(os.listdir(path))[:self.seq_len]

        images = []
        for img in frame_files:
            frame = cv2.imread(os.path.join(path, img))
            if frame is None:
                continue
            frame = cv2.resize(frame, (112, 112))
            images.append(frame)

        
        if len(images) == 0:
           
            dummy = torch.zeros((self.seq_len, 3, 112, 112))
            return dummy, label

        while len(images) < self.seq_len:
            images.append(images[-1])

        images = torch.tensor(images).permute(0, 3, 1, 2).float() / 255.0
        return images, label

