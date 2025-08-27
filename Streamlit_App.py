import streamlit as st
import cv2
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from scripts.model_class import FaceMaskCNN 

# ------------------- Model Setup -------------------
# Model_path 
model_path = "C:/Users/sanju/OneDrive/Desktop/Face_Mask_Detection/models/model_1_state_dict.pth"

model = FaceMaskCNN(3, 64 , 2)

# Load model
model.load_state_dict(torch.load(model_path , weights_only=True))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

class_names = ["mask", "no_mask"]
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ------------------- Streamlit UI -------------------
st.title("😷 Mask Detector: Webcam or Image Upload")

option = st.radio("Choose Input Method:", ("Webcam", "Upload Image"))

# ------------------- Webcam Mode -------------------
if option == "Webcam":
    run = st.checkbox("Start Webcam")
    FRAME_WINDOW = st.image([])

    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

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
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()

# ------------------- Upload Image Mode -------------------
else:
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        # Detect faces
        frame = np.array(image)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            face_pil = Image.fromarray(face)
            face_tensor = transform(face_pil).unsqueeze(0)

            with torch.no_grad():
                outputs = model(face_tensor)
                _, pred = torch.max(outputs, 1)
                label = class_names[pred.item()]

            color = (0, 255, 0) if label == "mask" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
