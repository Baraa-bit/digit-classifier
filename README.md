# digit-classifier
A deep learning project that compares MLP and CNN architectures for handwritten digit classification using the MNIST dataset. Includes model training, performance evaluation, confusion matrix analysis, and an interactive web application for real-time digit prediction.

## Status
Work in progress (Day 1: data pipeline done)

## Planned
- [x] Project setup and data loading
- [x] MLP baseline
- [ ] CNN model and comparison
- [ ] Evaluation and error analysis
- [ ] Web demo (draw a digit)

## Setup
    python -m venv .venv
    source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Results
![Average digits](results/average_digits.png)
 - The classifier clearly captured all ten digits, with simpler shapes (0, 1, 7) appearing sharpest and complex digits (2, 5, 8) showing slight blur from handwriting variation. 

 ## Results so far

| Model | Validation accuracy |
|-------|---------------------|
| MLP   | 97.x%               |

![MLP training curves](results/mlp_curves.png)

## Train
    python -m src.train --model mlp --epochs 10