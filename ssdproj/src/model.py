import torch.nn as nn

class CNN_LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.lstm = nn.LSTM(16*56*56, 128, batch_first=True)
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        b,t,c,h,w = x.size()
        x = x.view(b*t,c,h,w)
        x = self.cnn(x)
        x = x.view(b,t,-1)
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])

