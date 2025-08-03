from PIL import Image
import torch
from torchvision import transforms
from model import EmotionCNN  # make sure model.py is in the same folder
import os 

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = EmotionCNN(num_classes=7)  # FER2013 has 7 emotion classes
model.load_state_dict(torch.load("emotion_cnn.pth", map_location=device))
model.to(device)
model.eval()

# Image path (choose any image from test folders)
base_dir = "C:/facial-recognition/test"
file_name = "disgust/PrivateTest_4407805.jpg"
image_path = os.path.join(base_dir, file_name)

# Transform image
transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.Grayscale(),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

image = Image.open(image_path).convert('L')
image = transform(image).unsqueeze(0).to(device)  # Add batch dimension

# Predict
with torch.no_grad():
    output = model(image)
    _, predicted = torch.max(output, 1)
    emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    predicted_emotion = emotions[predicted.item()]

print(f"Predicted Emotion: {predicted_emotion}")
