import torch
from torch.utils.data import DataLoader
from create_dataset import AbnormalDataset
from model import CNN_LSTM

dataset = AbnormalDataset("../dataset/processed")
loader = DataLoader(dataset, batch_size=2, shuffle=True)

model = CNN_LSTM()
loss_fn = torch.nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    total_loss = 0
    for x, y in loader:
        out = model(x)
        loss = loss_fn(out, y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "../models/abnormal_model.pth")
print("Training complete")
