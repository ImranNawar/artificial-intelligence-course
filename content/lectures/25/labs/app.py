import streamlit as st
import torch
import torch.nn as nn
from torchvision import models
import cv2
import numpy as np
from PIL import Image
import tempfile
import os

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define the GRU model architecture
class CNN_GRU(nn.Module):
    def __init__(self, num_classes=5):
        super(CNN_GRU, self).__init__()
        self.cnn = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.cnn.fc = nn.Identity()
        self.gru = nn.GRU(512, 128, batch_first=True)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        batch_size, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(batch_size * T, C, H, W)
        x = self.cnn(x)
        x = x.view(batch_size, T, -1)
        x, _ = self.gru(x)
        x = self.fc(x[:, -1, :])
        return x

# Load the saved model
def load_model(model_path):
    model = CNN_GRU(num_classes=5).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

# Preprocess the frame for the model
def preprocess_frame(frame):
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (112, 112))
    frame = frame.astype(np.float32) / 255.0
    return frame

# Load and preprocess the video
def load_video(video_path, sequence_length=16):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Unable to open the video file.")

    # Buffer to store frames
    frame_buffer = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Select evenly spaced frames
    for i in range(sequence_length):
        frame_id = int(i * total_frames / sequence_length)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = cap.read()
        if not ret:
            break
        frame = preprocess_frame(frame)
        frame_buffer.append(frame)

    cap.release()

    # Ensure the buffer has enough frames
    if len(frame_buffer) < sequence_length:
        raise ValueError(f"Video is too short. It has {len(frame_buffer)} frames, but {sequence_length} frames are required.")

    # Convert to tensor
    frames = np.array(frame_buffer).transpose(3, 0, 1, 2)  # (C, T, H, W)
    frames = torch.tensor(frames, dtype=torch.float).unsqueeze(0).to(device)  # Add batch dimension
    return frames

# Predict the activity from a video
def predict_activity(model, video_path, sequence_length=16):
    # Load and preprocess the video
    frames = load_video(video_path, sequence_length)

    # Predict the activity
    with torch.no_grad():
        outputs = model(frames)
        _, predicted = torch.max(outputs.data, 1)
    return predicted.item()

# Streamlit app
def main():
    st.title("Video Activity Recognition")
    st.write("Upload a short video to recognize the activity using a pre-trained GRU model.")

    # Load the model
    model_path = "best_model.pth"
    model = load_model(model_path)

    # Define the activity classes
    SELECTED_CLASSES = ['Basketball', 'SoccerJuggling', 'TennisSwing', 'WalkingWithDog', 'JumpRope']

    # Upload video file
    uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        # Save the uploaded video to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(uploaded_file.read())
            video_path = tmp_file.name

        # Display a thumbnail of the video
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        if ret:
            st.image(frame, channels="BGR", caption="Video Thumbnail", use_column_width=True)
        cap.release()

        # Predict the activity
        try:
            activity_index = predict_activity(model, video_path)
            activity_label = SELECTED_CLASSES[activity_index]
            st.success(f"Predicted Activity: **{activity_label}**")
        except Exception as e:
            st.error(f"Error: {e}")

        # Delete the temporary file
        os.unlink(video_path)

if __name__ == "__main__":
    main()