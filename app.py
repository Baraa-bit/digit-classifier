"""Web demo: draw or upload a digit and see the model's prediction."""

import gradio as gr
import numpy as np
from PIL import Image

from src.predict import default_model_name, predict_probs, preprocess
from src.evaluate import load_model
from src.train import get_device

# Load the model once when the app starts
device = get_device()
MODEL_NAME = default_model_name()
model = load_model(MODEL_NAME, device)


def classify(image):
    """Take a drawing or photo, return confidence per digit and the 28x28 input the model saw."""
    if image is None:
        return None, None

    # Newer Gradio sketchpads return a dict; the finished drawing is under "composite"
    if isinstance(image, dict):
        image = image.get("composite")
        if image is None:
            return None, None

    result = preprocess(image)
    if result is None:
        return None, None   # blank canvas

    tensor, small_image = result
    probs = predict_probs(model, tensor, device)

    confidences = {str(i): float(p) for i, p in enumerate(probs)}
    # Enlarge the 28x28 image so it's visible in the UI
    return confidences, small_image.resize((140, 140), Image.NEAREST)


draw_tab = gr.Interface(
    fn=classify,
    inputs=gr.Sketchpad(label="Draw one digit (use a thick brush)", type="numpy"),
    outputs=[
        gr.Label(num_top_classes=3, label="Prediction"),
        gr.Image(label="What the model sees (28x28)"),
    ],
    live=True,   # predict while you draw
)

if __name__ == "__main__":
    print(f"Using model: {MODEL_NAME}")
    draw_tab.launch()