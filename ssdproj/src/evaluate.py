import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, accuracy_score
from create_dataset import AbnormalDataset
from model import CNN_LSTM

dataset = AbnormalDataset("dataset/processed")
loader = DataLoader(dataset, batch_size=2, shuffle=False)

model = CNN_LSTM()
model.load_state_dict(torch.load("models/abnormal_model.pth"))
model.eval()

y_true, y_pred = [], []

with torch.no_grad():
    for x, y in loader:
        out = model(x)
        pred = torch.argmax(out, 1)
        y_true.extend(y.numpy())
        y_pred.extend(pred.numpy())

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
