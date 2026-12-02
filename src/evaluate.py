"""Evaluate trained models on the test set."""

import argparse
from pathlib import Path

import torch

from sklearn.metrics import classification_report
from src.data import get_dataloaders
from src.models import MODELS
from src.train import get_device

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def load_model(name, device):
    """Build the model and load the saved weights."""
    model = MODELS[name]()
    model.load_state_dict(torch.load(MODELS_DIR / f"{name}.pt", map_location=device))
    return model.to(device).eval()   # eval mode turns dropout off


@torch.no_grad()   # no learning here, so no gradients needed
def get_predictions(model, loader, device):
    """Run the model on every image and collect predictions and confidence."""
    all_preds, all_labels, all_conf, all_images = [], [], [], []

    for images, labels in loader:
        outputs = model(images.to(device))
        probs = torch.softmax(outputs, dim=1)    # turn scores into probabilities
        conf, preds = probs.max(dim=1)           # best guess and how sure the model is

        all_preds.append(preds.cpu())
        all_labels.append(labels)
        all_conf.append(conf.cpu())
        all_images.append(images)

    return (
        torch.cat(all_preds).numpy(),
        torch.cat(all_labels).numpy(),
        torch.cat(all_conf).numpy(),
        torch.cat(all_images),
    )

def plot_confusion_matrix(labels, preds, name):
    """Rows = true digit, columns = predicted digit. Off-diagonal cells are mistakes."""
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=range(10)).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name.upper()} - Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{name}_confusion_matrix.png", dpi=150)
    plt.close()
    return cm

def evaluate(name):
    RESULTS_DIR.mkdir(exist_ok=True)
    device = get_device()

    # The test set is used here for the first time
    _, _, test_loader = get_dataloaders(data_dir=ROOT / "data")
    model = load_model(name, device)
    preds, labels, conf, images = get_predictions(model, test_loader, device)

    accuracy = float((preds == labels).mean())
    print(f"\n=== {name.upper()} ===")
    print(f"Test accuracy: {accuracy:.4f} ({(preds != labels).sum()} mistakes out of {len(labels)})")

    # Precision / recall / F1 for each digit
    print(classification_report(labels, preds, digits=4))
    
    cm = plot_confusion_matrix(labels, preds, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained digit classifier")
    parser.add_argument("--model", default="mlp", choices=MODELS.keys())
    args = parser.parse_args()
    evaluate(args.model)