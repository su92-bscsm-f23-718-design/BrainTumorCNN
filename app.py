import os
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

st.set_page_config(
    page_title="Brain Tumor MRI Classifier",
    page_icon="🧠",
    layout="centered",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(APP_DIR / "BrainTumorCNN2_best.pth")))
IMG_SIZE = (224, 224)
NUM_CLASSES = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageFolder sorts class folders alphabetically by default.
# Confirm this order matches train_dataset.classes in your Colab notebook.
DEFAULT_CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
CLASS_NAMES = [
    name.strip()
    for name in os.getenv("CLASS_NAMES", ",".join(DEFAULT_CLASS_NAMES)).split(",")
    if name.strip()
]


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class BrainTumorCNN2(nn.Module):
    def __init__(self, num_classes: int = 4, in_ch: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_ch, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
            conv_block(256, 512),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


@st.cache_resource
def load_model(model_path: str):
    model = BrainTumorCNN2(num_classes=NUM_CLASSES, in_ch=1)
    state = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model


preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

st.title("🧠 Brain Tumor MRI Classification")
st.write(
    "Upload a brain MRI image to obtain a prediction from the "
    "**BrainTumorCNN2** model."
)
st.info(
    "Research/educational demonstration only. This tool is not a medical "
    "device and must not be used to diagnose, rule out, or guide treatment "
    "for a brain tumor. Consult a qualified medical professional."
)
