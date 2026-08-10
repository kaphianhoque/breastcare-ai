import os

import torch
import torch.nn.functional as F
import numpy as np

from PIL import Image

from model import model, CLASS_NAMES
from utils import preprocess_image


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate_gradcam(image_path, predicted_class):
    """
    Generate a Grad-CAM visualization for the predicted class.
    """

    # Store activations and gradients
    activations = []
    gradients = []

    # DenseNet121's final convolutional feature block
    target_layer = model.features.denseblock4

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        # Preprocess image
        image = preprocess_image(image_path)
        image = image.to(device)

        # Grad-CAM requires gradients
        model.zero_grad()

        outputs = model(image)

        probabilities = F.softmax(outputs, dim=1)

        # Use the class predicted by the model
        class_score = outputs[0, predicted_class]

        # Backpropagate the predicted class score
        class_score.backward()

        # Get activation and gradient
        activation = activations[0]
        gradient = gradients[0]

        # Global average pooling of gradients
        weights = gradient.mean(dim=(2, 3), keepdim=True)

        # Weighted combination of activation maps
        cam = (weights * activation).sum(dim=1, keepdim=True)

        # Only positive influence
        cam = F.relu(cam)

        # Normalize between 0 and 1
        cam = cam - cam.min()

        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize CAM to original image dimensions
        original_image = Image.open(image_path).convert("RGB")

        original_width, original_height = original_image.size

        cam = F.interpolate(
            cam,
            size=(original_height, original_width),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        # Create heatmap
        heatmap = np.uint8(255 * cam)

        # Create RGB heatmap
        heatmap_rgb = np.zeros(
            (heatmap.shape[0], heatmap.shape[1], 3),
            dtype=np.uint8
        )

        # Red intensity represents higher activation
        heatmap_rgb[:, :, 0] = heatmap
        heatmap_rgb[:, :, 1] = np.clip(heatmap * 0.35, 0, 255)
        heatmap_rgb[:, :, 2] = np.clip(255 - heatmap, 0, 255)

        heatmap_image = Image.fromarray(heatmap_rgb).convert("RGBA")

        # Make the heatmap partially transparent
        alpha = Image.fromarray(
            np.uint8(cam * 180)
        )

        heatmap_image.putalpha(alpha)

        # Convert original image to RGBA
        original_rgba = original_image.convert("RGBA")

        # Overlay heatmap
        overlay = Image.alpha_composite(
            original_rgba,
            heatmap_image
        )

        # Save Grad-CAM image beside uploaded image
        base_dir = os.path.dirname(os.path.abspath(image_path))

        filename = os.path.basename(image_path)

        name, _ = os.path.splitext(filename)

        gradcam_filename = f"{name}_gradcam.png"

        gradcam_path = os.path.join(
            base_dir,
            gradcam_filename
        )

        overlay.save(gradcam_path)

        print("Grad-CAM saved to:", gradcam_path)

        return gradcam_filename

    finally:
        # Remove hooks
        forward_handle.remove()
        backward_handle.remove()


def predict(image_path):

    print("========== PREDICT CALLED ==========")
    print("Image:", image_path)

    image = preprocess_image(image_path)
    image = image.to(device)

    # Grad-CAM needs gradients, so DO NOT use torch.no_grad()
    model.zero_grad()

    outputs = model(image)

    print("Raw outputs:", outputs)

    probabilities = F.softmax(outputs, dim=1)

    print("Probabilities:", probabilities)

    confidence, prediction = torch.max(
        probabilities,
        1
    )

    predicted_class = prediction.item()

    prediction_name = CLASS_NAMES[predicted_class]

    # Generate real Grad-CAM
    gradcam_filename = generate_gradcam(
        image_path,
        predicted_class
    )

    result = {
        "prediction": prediction_name,

        "confidence": round(
            confidence.item() * 100,
            2
        ),

        "probabilities": [
            round(float(x), 4)
            for x in probabilities.squeeze().detach().cpu().tolist()
        ],

        "gradcam_filename": gradcam_filename
    }

    print("Prediction result:")
    print(result)

    return result