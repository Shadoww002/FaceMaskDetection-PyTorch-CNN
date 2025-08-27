# Face Mask Detection 😷

A simple PyTorch project to detect face masks in real-time or from uploaded images using **CNN**.

---

## Features

- Detects **mask** or **no_mask** in images.  
- Supports:
  - **Webcam live detection** using OpenCV  
  - **Image upload** via Streamlit web app  

---

## Dataset

- Dataset stored in `data/` folder.  
- Images are classified as:
  - `mask/`
  - `no_mask/`

---

## Model

- Built with **PyTorch CNN**  
- Input: 128x128 RGB images  
- Output: 2 classes (`mask` / `no_mask`)  
- Supports TorchScript for inference.

---

## Installation

1. Clone the repo:

```bash
git clone https://github.com/Shadoww002/FaceMaskDetection-PyTorch-CNN.git
cd FaceMaskDetection-PyTorch-CNN

![alt text](image.png) 