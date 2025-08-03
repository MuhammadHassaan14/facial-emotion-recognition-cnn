import torch.nn as nn
import torch.nn.functional as F

class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(EmotionCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  # input: 1x48x48 → 32x48x48
        self.pool1 = nn.MaxPool2d(2, 2)                          # → 32x24x24

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) # → 64x24x24
        self.pool2 = nn.MaxPool2d(2, 2)                          # → 64x12x12

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1) # → 128x12x12
        self.pool3 = nn.MaxPool2d(2, 2)                           # → 128x6x6

        self.fc1 = nn.Linear(128 * 6 * 6, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        
        x = x.view(-1, 128 * 6 * 6)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
