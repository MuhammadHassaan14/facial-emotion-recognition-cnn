import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Paths
train_path = r"C:\facial-recognition\train"
test_path = r"C:\facial-recognition\test"

# Image transforms
transform = transforms.Compose([
    transforms.Grayscale(),  # Optional, images might already be grayscale
    transforms.Resize((48, 48)),  # Ensures image size
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # Normalize grayscale pixel values
])

# Load datasets using ImageFolder
train_dataset = datasets.ImageFolder(root=train_path, transform=transform)
test_dataset = datasets.ImageFolder(root=test_path, transform=transform)

# Dataloaders
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
print(train_dataset.classes)