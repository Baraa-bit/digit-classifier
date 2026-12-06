"""Check the model on your own handwriting in the samples/ folder."""

from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluate import load_model
from src.predict import ROOT, default_model_name, predict_probs, preprocess
from src.train import get_device

if __name__ == "__main__":
    device = get_device()
    name = default_model_name()
    model = load_model(name, device)

    correct, total = 0, 0
    for path in sorted((ROOT / "samples").glob("*.png")):
        true_digit = int(path.stem.split("_")[0])   # "3_b.png" -> 3
        result = preprocess(Image.open(path).convert("RGBA"))
        if result is None:
            print(f"{path.name}: blank image, skipped")
            continue
        probs = predict_probs(model, result[0], device)
        pred = int(np.argmax(probs))
        correct += pred == true_digit
        total += 1
        mark = "OK " if pred == true_digit else "WRONG"
        print(f"{mark} {path.name:12s} predicted {pred} ({probs[pred]:.0%} sure)")

    if total:
        print(f"\n{name} on my handwriting: {correct}/{total} correct ({correct / total:.0%})") 