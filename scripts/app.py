import streamlit as st
import cv2
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pathlib import Path
from scripts.model_class import FaceMaskCNN

# Model Path
model_name = "model_1_state_dict.pth"
model_save_path = "C:/Users/sanju/OneDrive/Desktop/Face_Mask_Detection/models"
PATH = Path(model_save_path , model_name)

model = FaceMaskCNN(3,64,3)

# Model_path 
model_path = "C:/Users/sanju/OneDrive/Desktop/Face_Mask_Detection/models/model_1_state_dict.pth"

model = FaceMaskCNN(3, 64 , 2)

# Load model
model.load_state_dict(torch.load(model_path , weights_only=True))

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

class_names = ["mask", "no_mask"]

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

st.title("😷 Real-Time Mask Detector")

run = st.checkbox("Start Webcam")

FRAME_WINDOW = st.image([])

cap = cv2.VideoCapture(0)

while run:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face_pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        face_tensor = transform(face_pil).unsqueeze(0)

        with torch.no_grad():
            outputs = model(face_tensor)
            _, pred = torch.max(outputs, 1)
            label = class_names[pred.item()]

        color = (0, 255, 0) if label == "mask" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # Display frame in Streamlit
    FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

cap.release()
