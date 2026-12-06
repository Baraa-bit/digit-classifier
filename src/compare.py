"""Compare the trained models side by side."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
NAMES = ["mlp", "cnn", "cnn_aug"]

def load_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    metrics = {n: load_json(RESULTS_DIR / f"{n}_metrics.json") for n in NAMES}
    history = {n: load_json(RESULTS_DIR / f"{n}_history.json") for n in NAMES}

    # 1. Table you can paste into the README
    print("| Model | Parameters | Best val accuracy | Test accuracy |")
    print("|-------|------------|-------------------|---------------|")
    for n in NAMES:
        print(
            f"| {n.upper()} | {metrics[n]['parameters']:,} | "
            f"{max(history[n]['val_acc']):.2%} | {metrics[n]['test_accuracy']:.2%} |"
        )

    # 2. Validation accuracy of both models on the same plot
    for n in NAMES:
        epochs = range(1, len(history[n]["val_acc"]) + 1)
        plt.plot(epochs, history[n]["val_acc"], marker="o", label=n.upper())
    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy")
    plt.title("MLP vs CNN")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "comparison.png", dpi=150)
    print("\nSaved results/comparison.png")


if __name__ == "__main__":
    main()