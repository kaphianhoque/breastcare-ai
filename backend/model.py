import os
import torch
import torch.nn as nn
from torchvision import models

CLASS_NAMES = [
    "Benign",
    "Malignant",
    "Normal"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    # Create the same DenseNet121 architecture used during training
    model = models.densenet121(weights=None)

    model.classifier = nn.Linear(
        model.classifier.in_features,
        len(CLASS_NAMES)
    )

    # Get the absolute path of this file (backend folder)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # Path to best_model.pth
    MODEL_PATH = os.path.join(BASE_DIR, "best_model.pth")

    # Check that the model file exists
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_PATH}"
        )

    # Load trained weights
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )

    model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    return model


model = load_model()