"""Data loading and preprocessing for MNIST."""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

# Average and spread of MNIST pixel values (pre-computed).
# Normalizing with these helps the network train faster and more stably.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def get_transforms(augment=False):
    """Convert images to tensors and normalize. Optionally add random distortions."""
    steps = []
    if augment:
        # Small random rotation, shift and zoom (applied on the fly, every epoch)
        steps.append(transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)))
    steps += [
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ]
    return transforms.Compose(steps)


def get_dataloaders(data_dir="data", batch_size=64, val_size=10000, seed=42, augment=False):
    """
    Return train, validation and test DataLoaders.
    If augment=True, only the training images are distorted.
    """
    # Two copies of the training data: one with augmentation (for training),
    # one without (for validation). Both are split with the same indices.
    train_full = datasets.MNIST(data_dir, train=True, download=True, transform=get_transforms(augment))
    val_full = datasets.MNIST(data_dir, train=True, download=True, transform=get_transforms(False))
    test_set = datasets.MNIST(data_dir, train=False, download=True, transform=get_transforms(False))

    # Fixed seed -> the same split every time
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_full), generator=generator).tolist()
    train_size = len(train_full) - val_size
    train_set = Subset(train_full, indices[:train_size])
    val_set = Subset(val_full, indices[train_size:])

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