"""Test models on distorted test images (rotated, shifted, zoomed)."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.data import MNIST_MEAN, MNIST_STD
from src.evaluate import load_model
from src.train import get_device

ROOT = Path(__file__).resolve().parent.parent


def make_distorted_test_set():
    """Distort every test image ONCE, so every model gets the same images."""
    transform = transforms.Compose([
        transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.85, 1.15)),
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])
    torch.manual_seed(0)   # fixed seed -> same distortions every run
    dataset = datasets.MNIST(ROOT / "data", train=False, download=True, transform=transform)
    # One giant batch = the whole test set, distorted once
    return next(iter(DataLoader(dataset, batch_size=len(dataset))))


@torch.no_grad()
def accuracy(model, images, labels, device):
    correct = 0
    for i in range(0, len(images), 1000):   # process in chunks to save memory
        outputs = model(images[i:i + 1000].to(device))
        correct += (outputs.argmax(dim=1).cpu() == labels[i:i + 1000]).sum().item()
    return correct / len(images)


if __name__ == "__main__":
    device = get_device()
    images, labels = make_distorted_test_set()

    print("Accuracy on distorted test images:")
    for name in ["mlp", "cnn", "cnn_aug"]:
        model = load_model(name, device)
        print(f"  {name:8s} {accuracy(model, images, labels, device):.2%}")