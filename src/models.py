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


# Quick check: python -m src.models
if __name__ == "__main__":
    import torch

    model = MLP()
    dummy_batch = torch.randn(64, 1, 28, 28)   # fake batch of 64 images
    print(model)
    print("Output shape:", model(dummy_batch).shape)   # expected: [64, 10]
    print("Parameters:", sum(p.numel() for p in model.parameters()))