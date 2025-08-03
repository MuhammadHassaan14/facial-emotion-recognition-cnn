# Facial Emotion Recognition

This project performs **real-time facial emotion recognition** using a Convolutional Neural Network (CNN) model trained on the FER-2013 dataset. It can detect and classify emotions such as Angry, Happy, Sad, Surprise, and more, either from an image or a webcam video stream. But still needs some improvement as mentioned in description

## Features

- Detects faces using OpenCV Haar Cascade.
- Classifies facial emotions into 7 categories:
  - Angry
  - Disgust
  - Fear
  - Happy
  - Sad
  - Surprise
  - Neutral
- Real-time emotion recognition via webcam.
- Offline image-based emotion prediction.
- CNN implemented and trained using PyTorch.

## Note on Unused Files and Folders
After training the CNN model for facial emotion recognition, a file named emotion_cnn.pth was generated. This is the saved, trained model.

The folders like train/, test/, and files like main.py, model.py, predict.py, and train.py were only used during the training process.

They are not required anymore for running the actual emotion prediction, but I kept them for anyone to see and improve the model itself.

You only need:

app.py – the main file for prediction via webcam or static images.

emotion_cnn.pth – the trained model file (make sure it’s in the same directory).

If you are cloning or downloading this repo just to use the model:

Feel free to delete the training-related files/folders if you don’t plan to retrain the model.

## Model Architecture

Input: Grayscale image (1 channel, 48x48)
Conv2d (1 → 32) → ReLU → MaxPool
Conv2d (32 → 64) → ReLU → MaxPool
Conv2d (64 → 128) → ReLU → MaxPool
Flatten → FC (128*6*6 → 256) → ReLU → FC (256 → 7)
The model was trained on the FER-2013 dataset and saved as emotion_cnn.pth.

## Limitations

Note: This is an early-stage learning project. The model is not highly accurate, especially for subtle emotions like disgust, fear, or surprise. However, it performs reasonably well for clear expressions such as happy, sad, and angry in well-lit and front-facing images.

The current implementation can benefit from:

More robust data augmentation

Advanced CNN architectures (e.g., ResNet)

Better preprocessing (e.g., facial alignment, contrast normalization)

Use of face landmarks or facial action units (AUs)

## Requirements
Install the following dependencies before running the project:
pip install torch torchvision opencv-python pillow

## Folder Structure

emotion_recognition/
│
├── emotion_cnn.pth          # Trained model weights
├── main.py                  # Main Python script (this file)
├── README.md                # Project documentation

## How to Run
Clone the repository or download the project files.

Place the trained model file emotion_cnn.pth in the root folder.

Run the script:
python app.py
Choose from the menu:
=== Emotion Recognition Menu ===
1. Predict Emotion from Image
2. Real-time Emotion Detection (Webcam)
3. Exit
Option 1: Predict Emotion from Image
Enter the image file path when prompted.

Faces will be detected and labeled with predicted emotions.

Option 2: Real-time Emotion Detection (Webcam)
Ensure your webcam is working.

Emotions will be detected and displayed live.

Press q to quit the webcam window.

## Sample Output
Emotion-labeled faces on both static images and real-time video.

Example:

Detected face → "Happy"

Detected face → "Sad"

## Future Improvements
This project was created as a learning experience and stepping stone into deep learning and computer vision. Future improvements may include:

Training on a balanced or larger dataset.

Switching to better face detection models (e.g., Dlib, MTCNN).

Using pretrained models or transfer learning (e.g., from MobileNet or EfficientNet).

## License
This project is open-source and available under the MIT License.