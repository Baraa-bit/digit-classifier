"""Train a model on MNIST and save the weights and training history."""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.data import get_dataloaders
from src.models import MODELS

# Folders are resolved from the project root, so the script works from anywhere
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def get_device():
    """Use the GPU if available, otherwise the CPU (CPU is fine for MNIST)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():   # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, device, optimizer=None):
    """
    Go through the data once and return (average loss, accuracy).
    If an optimizer is given, the model learns (training mode).
    Otherwise it only measures performance (evaluation mode).
    """
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss, correct, total = 0.0, 0, 0

    # Gradients are only needed when training; skipping them saves memory
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)             # 1. forward pass: get predictions
            loss = criterion(outputs, labels)   # 2. measure how wrong they are

            if training:
                optimizer.zero_grad()           # 3. clear old gradients
                loss.backward()                 # 4. compute new gradients
                optimizer.step()                # 5. update the weights

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def plot_history(history, name):
    """Save loss and accuracy curves (train vs validation) as one image."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"], label="Validation")
    ax1.set_title(f"{name.upper()} - Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["val_acc"], label="Validation")
    ax2.set_title(f"{name.upper()} - Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{name}_curves.png", dpi=150)
    plt.close()


def train(model_name="mlp", epochs=10, lr=1e-3, batch_size=64, augment=False):
    # Augmented runs get their own name so they don't overwrite the normal model
    run_name = f"{model_name}_aug" if augment else model_name

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    train_loader, val_loader, _ = get_dataloaders(
        data_dir=ROOT / "data", batch_size=batch_size, augment=augment
    )
    model = MODELS[model_name]().to(device)
    criterion = nn.CrossEntropyLoss()                        # standard loss for classification
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam: a reliable default optimizer

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    start = time.time()

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:2d}/{epochs} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.4f}"
        )

        # Keep only the weights that did best on validation data
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODELS_DIR / f"{run_name}.pt")

    print(f"\nDone in {time.time() - start:.0f}s. Best validation accuracy: {best_val_acc:.4f}")

    # Save the numbers (useful for comparing models on Day 3) and the plot
    with open(RESULTS_DIR / f"{run_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_history(history, run_name)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a digit classifier")
    parser.add_argument("--model", default="mlp", choices=MODELS.keys())
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--augment", action="store_true", help="use data augmentation")
    args = parser.parse_args()

    train(args.model, args.epochs, args.lr, augment=args.augment)