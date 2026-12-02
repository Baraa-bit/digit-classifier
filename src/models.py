"""Neural network models for digit classification."""

import torch.nn as nn


class MLP(nn.Module):
    """
    Simple fully connected network (Multi-Layer Perceptron).

    Image (28x28) -> flatten (784) -> hidden layer -> hidden layer -> 10 scores
    """

    def __init__(self, hidden1=256, hidden2=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                  # turn the 1x28x28 image into a vector of 784 numbers
            nn.Linear(28 * 28, hidden1),   # first hidden layer
            nn.ReLU(),                     # non-linearity: lets the network learn complex patterns
            nn.Dropout(dropout),           # randomly switch off neurons while training to reduce overfitting
            nn.Linear(hidden1, hidden2),   # second hidden layer
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 10),        # output layer: one score per digit (0-9)
        )

    def forward(self, x):
        # We return raw scores (logits). No softmax here, because the loss
        # function we use (CrossEntropyLoss) applies softmax internally.
        return self.net(x)

class CNN(nn.Module):
    """
    Small convolutional network.
    Image (1x28x28) -> conv+pool -> conv+pool -> flatten -> dense -> 10 scores
    Convolutions look at small patches, so the network learns shapes (edges, curves)
    wherever they appear in the image.
    """

    def __init__(self, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            # 32 filters (3x3) scan for simple patterns like edges
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # 1x28x28 -> 32x28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                              # keep strongest signal per 2x2 block -> 32x14x14

            # 64 filters combine simple patterns into bigger ones (loops, strokes)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # -> 64x14x14
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> 64x7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                  # 64*7*7 = 3136 numbers
            nn.Dropout(dropout),           # reduce overfitting
            nn.Linear(64 * 7 * 7, 128),    # dense layer maps patterns to digits
            nn.ReLU(),
            nn.Linear(128, 10),            # 10 scores, one per digit
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# Lets other files pick a model by name: MODELS["cnn"]()
MODELS = {"mlp": MLP, "cnn": CNN}

# Quick check: python -m src.models
if __name__ == "__main__":
    import torch
    
    dummy_batch = torch.randn(64, 1, 28, 28)   # fake batch of 64 images
    for name, model_class in MODELS.items():
        model = model_class()
        print(f"{name.upper()} output shape: {model(dummy_batch).shape}")   # expected: [64, 10]
        print(f"{name.upper()} parameters: {sum(p.numel() for p in model.parameters()):,}")