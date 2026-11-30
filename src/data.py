"""Data loading and preprocessing for MNIST."""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# Average and spread of MNIST pixel values (pre-computed).
# Normalizing with these helps the network train faster and more stably.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def get_transforms():
    """Convert images to tensors and normalize the pixel values."""
    return transforms.Compose([
        transforms.ToTensor(),                              # image -> tensor, values 0 to 1
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),  # center the values around 0
    ])


def get_dataloaders(data_dir="data", batch_size=64, val_size=10000, seed=42):
    """
    Download MNIST and return train, validation and test DataLoaders.

    - train: used to learn the model weights (50,000 images)
    - val:   used to tune settings and spot overfitting (10,000 images)
    - test:  used only once at the end for the final score (10,000 images)
    """
    transform = get_transforms()

    # Download the data (skipped automatically if it already exists)
    full_train = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    # Split the 60,000 training images into train and validation.
    # The fixed seed makes the split identical every time you run it.
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_train, [train_size, val_size], generator=generator)

    # DataLoaders feed the data to the model in small batches.
    # Shuffle only the training data.
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


# This block runs only when you execute: python -m src.data
# It is a quick check that everything works.
if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples:   {len(val_loader.dataset)}")
    print(f"Test samples:  {len(test_loader.dataset)}")

    # Look at one batch to check the shapes
    images, labels = next(iter(train_loader))
    print(f"Batch image shape: {images.shape}")   # expected: [64, 1, 28, 28]
    print(f"Batch label shape: {labels.shape}")   # expected: [64]
    print(f"Pixel range: {images.min():.2f} to {images.max():.2f}")