# digit-classifier
A deep learning project that compares MLP and CNN architectures for handwritten digit classification using the MNIST dataset. Includes model training, performance evaluation, confusion matrix analysis, and an interactive web application for real-time digit prediction.

## Status
Work in progress (Day 1: data pipeline done)

## Planned
- [x] Project setup and data loading
- [x] MLP baseline
- [x] CNN model and comparison
- [ ] Evaluation and error analysis
- [ ] Web demo (draw a digit)

## Setup
    python -m venv .venv
    source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Results
![Average digits](results/average_digits.png)
 - The classifier clearly captured all ten digits, with simpler shapes (0, 1, 7) appearing sharpest and complex digits (2, 5, 8) showing slight blur from handwriting variation. 

 ### Results so far

  | Model | Parameters | Best val accuracy | Test accuracy |
  |-------|------------|-------------------|---------------|
  | MLP   | 235,146    | 97.75%            | 97.80%        |
  | CNN   | 421,642    | 99.09%            | 99.06%        | 

![MLP vs CNN](results/comparison.png)

### Confusion matrix (CNN)
![CNN confusion matrix](results/cnn_confusion_matrix.png)

### Most confident mistakes (CNN)
![CNN errors](results/cnn_errors.png)

## Usage
    python -m src.train --model cnn --epochs 10
    python -m src.evaluate --model cnn
    python -m src.compare