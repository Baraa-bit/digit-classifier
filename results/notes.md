# Day 2 notes: MLP baseline

- Final validation accuracy: 97.71%
- Training accuracy reached 98.x%, slightly above validation, so there is a small
  amount of overfitting.
- Validation loss become worst at epoch N=7 and become 10.28%, then reached its lowest point at epoch N=8 8.04%, after that it increses 
  to 8.77% and 8.97% at epoch N=10.
- Next step: a CNN should do better because it understands spatial patterns in images.

- **Images:**

    ![alt text](mlp_baseline.png)

    ![alt text](mlp_curves.png)

# Day 3 notes: CNN vs MLP

- Test accuracy: MLP 97.80%, CNN 99.06%.
- The CNN made about 126 fewer mistakes out of 10,000 images (94 mistakes vs. 220 mistakes).
- Most confused pairs: 9 -> 4, 4 -> 9, 7 -> 2, 6 -> 0, and 5 -> 8. These digits look similar when written quickly or sloppily (e.g., an open-top 9 looking like a 4, a 7 with a heavy bottom loop/crossbar looking like a 2, or a closed 6 looking like a 0).
- Some of the most confident mistakes are genuinely ambiguous, and a human might also hesitate (for example, the CNN's "True 9 / Pred 4" examples look almost identical to a standard 4, and the MLP's "True 5 / Pred 8" in the top-left looks very clearly like a 5, showing the MLP failing where the CNN would easily recognize the local stroke shapes).
- Why the CNN wins: convolutions detect local shapes regardless of position, while the MLP flattens the image and loses spatial structure.
- Cost: the CNN trains slower than the MLP (and uses nearly twice as many parameters: 421,642 vs. 235,146).

  ![alt text](cnn_errors.png)

  ![alt text](mlp_errors.png)

# Day 4 notes

- cnn_aug got 12/12 (100%) on your handwriting samples (0.png through 9.png, including 1_A.png and 2_A.png), with 99–100% confidence on every single one. That is a big jump over the raw template notes and earlier confusions like 7s being read as 1s.
- On my own handwriting: 12/12 correct. Mainly because I drew the numbers in Microsoft Painting app.
- Mistakes were mostly: (e.g. my 7s predicted as 1, thin strokes). Because MNIST was written by US students and employees with specific styles, and
  my handwriting differs from it (domain shift).
- Fixes I tried: preprocessing (center, scale, thicken strokes) and augmentation.