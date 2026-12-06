"""Evaluate trained models on the test set."""

import argparse
from pathlib import Path

import torch
import json

import numpy as np
from sklearn.metrics import classification_report
from src.data import MNIST_MEAN, MNIST_STD, get_dataloaders
from src.models import MODELS
from src.train import get_device

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def load_model(name, device):
    """Build the model and load the saved weights."""
    base = name.replace("_aug", "")   # "cnn_aug" uses the same architecture as "cnn"
    model = MODELS[base]()
    model.load_state_dict(torch.load(MODELS_DIR / f"{name}.pt", map_location=device))
    return model.to(device).eval()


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

def plot_misclassified(images, labels, preds, conf, name, n=15):
    """Show the mistakes the model was MOST confident about."""
    wrong = np.where(preds != labels)[0]
    if len(wrong) == 0:
        print("No mistakes to plot.")
        return
    wrong = wrong[np.argsort(-conf[wrong])][:n]   # wrong ones sorted by confidence, highest first

    fig, axes = plt.subplots(3, 5, figsize=(10, 6.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        image = images[i, 0] * MNIST_STD + MNIST_MEAN   # undo normalization so it looks normal
        ax.imshow(image, cmap="gray")
        ax.set_title(f"True {labels[i]} / Pred {preds[i]}\n({conf[i]:.0%} sure)", fontsize=9)
    plt.suptitle(f"{name.upper()} - Most confident mistakes")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{name}_errors.png", dpi=150)
    plt.close()


def top_confusions(cm, k=5):
    """Find the digit pairs the model mixes up most often."""
    cm = cm.copy()
    np.fill_diagonal(cm, 0)                     # ignore correct predictions
    flat = np.argsort(cm, axis=None)[::-1][:k]  # biggest off-diagonal counts
    return [(int(i // 10), int(i % 10), int(cm.flat[i])) for i in flat]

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

    plot_misclassified(images, labels, preds, conf, name)

    print("Most confused pairs (true -> predicted: count):")
    for true, pred, count in top_confusions(cm):
        print(f"  {true} -> {pred}: {count}")

        # Save the numbers so compare.py (and your README) can use them
    report = classification_report(labels, preds, output_dict=True)
    metrics = {
        "test_accuracy": accuracy,
        "parameters": sum(p.numel() for p in model.parameters()),
        "per_class_f1": {str(d): report[str(d)]["f1-score"] for d in range(10)},
    }
    with open(RESULTS_DIR / f"{name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained digit classifier")
    parser.add_argument("--model", default="mlp", choices=["mlp", "cnn", "cnn_aug"])
    args = parser.parse_args()
    evaluate(args.model)