# CNN for Alzheimer's MRI Classification

Binary classification of brain MRI images into **Healthy** vs. **Mild Dementia** using a convolutional neural network built with TensorFlow/Keras.

Early-stage dementia is hard to see by eye on a scan, so the goal was to check how well a fairly simple CNN can separate the two groups. It reached **89% test accuracy and 0.96 AUC**, with balanced precision and recall across both classes (so it isn't just favoring one label).

![Python](https://img.shields.io/badge/Python-3.x-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-CNN-orange) ![Accuracy](https://img.shields.io/badge/Test%20Accuracy-89%25-green)

---

## Results

| Metric | Score |
|---|---|
| Test Accuracy | 89.01% |
| AUC-ROC | 0.96 |
| Precision (Healthy) | 0.91 |
| Recall (Healthy) | 0.87 |
| F1-Score (Healthy) | 0.89 |
| Precision (Mild Dementia) | 0.87 |
| Recall (Mild Dementia) | 0.91 |
| F1-Score (Mild Dementia) | 0.89 |

### Training curves

| Accuracy | Loss |
|---|---|
| ![Accuracy](Results/Accuracy.png) | ![Loss](Results/loss.png) |

### Evaluation

| Confusion Matrix | ROC Curve |
|---|---|
| ![Confusion Matrix](Results/cnf_matrix.png) | ![ROC](Results/auc.png) |

![Metrics](Results/eval_metrics.png)

---

## Model Architecture

- **Conv2D + MaxPooling2D**: 64 filters, 3×3 kernel, ReLU activation; 2×2 pooling to reduce spatial dimensions while retaining key features
- **Flatten**: converts 2D feature maps to a 1D vector for the dense layer
- **Dropout**: prevents overfitting by randomly zeroing neuron values during training
- **Dense layers**: fully connected layers ending in a single sigmoid neuron for binary output
- **Early stopping**: monitors `val_loss` with `patience=3`; restores best weights automatically

**Compiled with:** Binary Cross-Entropy loss · Adam optimizer · Accuracy metric

---

## Dataset

MRI images organized into two classes: `Healthy (0)` and `Mild Dementia (1)`. TensorFlow's `image_dataset_from_directory` handled:
- Automatic label inference from folder structure
- Grayscale conversion (single color channel)
- Image resizing and batching
- Shuffling for training set; fixed order for validation/test

---

## Files

| File | Description |
|---|---|
| [`Model_Report/CNN_Model.ipynb`](Model_Report/CNN_Model.ipynb) | Full model training, evaluation, and visualization notebook |
| [`Model_Report/Technical_Report.docx`](Model_Report/Technical_Report.docx) | Detailed writeup of architecture decisions and results |
| [`Results/`](Results/) | Accuracy and loss curves, confusion matrix, ROC curve, per-class metrics |
