import os
import torch
from torch.utils.data import DataLoader
from create_dataset import AbnormalDataset
from model import CNN_LSTM
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)   
dataset = AbnormalDataset("dataset/processed")
loader = DataLoader(dataset, batch_size=2, shuffle=True)
model = CNN_LSTM()
loss_fn = torch.nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    total_loss = 0.0
    for x, y in loader:
        out = model(x)
        loss = loss_fn(out, y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss: {total_loss:.4f}")


model_path = os.path.join(MODEL_DIR, "abnormal_model.pth")
torch.save(model.state_dict(), model_path)

print(" Training complete")
print(f" Model saved at: {model_path}")
