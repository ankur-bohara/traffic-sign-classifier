import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

NUM_CLASSES = 43
device = torch.device("cpu")

# Rebuild the same architecture used in training
model = models.resnet18(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.fc.in_features, NUM_CLASSES)
)
model.load_state_dict(torch.load("traffic_sign_resnet18.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                          std=[0.229, 0.224, 0.225])
])

st.title("Traffic Sign Classifier")
st.write("Upload a traffic sign image to classify it (GTSRB - 43 classes).")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "ppm"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=250)

    img_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(img_tensor)
        pred = torch.argmax(output, 1).item()

    st.success(f"Predicted Class ID: {pred}")
