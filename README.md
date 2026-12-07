# digit-classifier

A deep learning project that compares MLP and CNN architectures for handwritten
digit classification on MNIST. It includes training, evaluation, confusion matrix
analysis, data augmentation, and an interactive web app for real-time prediction.

## Status
Day 4: demo and augmentation done

## Progress
- [x] Project setup and data loading
- [x] MLP baseline
- [x] CNN model and comparison
- [x] Evaluation and error analysis
- [x] Web demo (draw a digit)

## Setup
    python -m venv .venv
    source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Data
MNIST has 70,000 grayscale 28x28 images (60,000 train, 10,000 test). The average
image of each digit shows that simple shapes (0, 1, 7) are consistent, while
digits like 2, 5 and 8 vary more between writers.

![Average digits](results/average_digits.png)

## Results

| Model   | Parameters | Best val accuracy | Test accuracy | Mistakes (of 10,000) |
|---------|------------|-------------------|---------------|----------------------|
| MLP     | 235,146    | 97.75%            | 97.80%        | 220                  |
| CNN     | 421,642    | 99.09%            | 99.06%        | 94                   |
| CNN_AUG | 421,642    | 99.36%            | 99.37%        | 63                   |

![MLP vs CNN](results/comparison.png)

### Confusion matrix (CNN)
![CNN confusion matrix](results/cnn_confusion_matrix.png)

### Most confident mistakes (CNN)
![CNN errors](results/cnn_errors.png)

### Most confused pairs (true -> predicted, count)
- **MLP:** 4->9 (14), 6->5 (11), 7->3 (10), 9->3 (10), 5->3 (10)
- **CNN:** 9->8 (12), 7->2 (6), 3->5 (6), 6->0 (6), 3->2 (5)
- **CNN_AUG:** 9->4 (11), 5->3 (4), 7->1 (3), 7->2 (3), 7->4 (3)

## Data augmentation
Training images are randomly rotated (±10°), shifted (±10%) and zoomed (±10%).
Augmentation is applied to training data only.

| Model         | Clean test | Distorted test |
|---------------|------------|----------------|
| MLP           | 97.80%     | 49.70%         |
| CNN           | 99.06%     | 73.02%         |
| CNN + augment | 99.37%     | 97.32%         |

Distorted test = test images randomly rotated (±15°), shifted (±15%) and zoomed
(±15%), identical for every model. Results come from a single training run per model.

## Demo
    python app.py
Open the link in your browser, then draw or upload a digit.

![Demo](results/demo.png)

## My own handwriting
The `cnn_aug` model classified 12/12 of my own digits correctly (`0.png`-`9.png`,
`1_A.png`, `2_A.png`), mostly with 99-100% confidence. This is a small sample,
so it shows the preprocessing pipeline works but is not a precise accuracy
estimate. Preprocessing (invert, crop, center, scale, thicken strokes) is needed
because drawings differ from MNIST, a form of domain shift.

## Limitations
- Works best with one large, centered, dark digit on a plain light background.
- Trained only on digits 0-9, so letters or symbols give meaningless answers.
- Small personal test set (12 images); results from a single training run.

## Usage
    python -m src.train --model cnn --epochs 10
    python -m src.train --model cnn --epochs 10 --augment
    python -m src.evaluate --model cnn_aug
    python -m src.compare
    python -m src.robustness
    python -m src.check_samples

    ## Project structure
```
digit-classifier/
├── app.py                 # Gradio demo (draw / upload)
├── requirements.txt
├── src/
│   ├── data.py            # loading, normalization, augmentation
│   ├── models.py          # MLP and CNN
│   ├── train.py           # training loop
│   ├── evaluate.py        # test metrics, confusion matrix, error analysis
│   ├── compare.py         # model comparison table and plot
│   ├── robustness.py      # test on distorted images
│   ├── predict.py         # preprocessing and prediction for your own images
│   └── check_samples.py   # test on own handwriting
├── notebooks/             # data exploration
├── models/                # trained weights
├── results/               # plots and metrics
├── samples/               # my own handwritten digits
└── tests/
```

## What I learned
- A CNN beats an MLP on images because convolutions detect local shapes
  wherever they appear, while the MLP flattens the image and loses structure.
- Accuracy on a clean test set hides weaknesses: the distorted test and my own
  handwriting showed how models behave on data that differs from training data.
- Preprocessing matters as much as the model when the input comes from real users.
- Looking at the model's confident mistakes showed many are genuinely ambiguous.

## Future work
- Train on EMNIST to recognize letters
- Try a deeper CNN or batch normalization and compare
- Average results over several training seeds to measure run-to-run variation
- Recognize multi-digit numbers