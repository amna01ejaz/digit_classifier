# Handwritten Digit Classification Pipeline

This repository implements a multi-layer Artificial Neural Network (ANN) to recognize handwritten digits using the MNIST dataset. The codebase leverages an optimized Multi-Layer Perceptron (MLP) classification network architecture designed to handle high-dimensional image inputs natively.

---

## Performance Evaluation

The model evaluates metrics across all 10 target classes (digits 0 through 9). 

### Global Performance Metric
* **Final Test Accuracy:** 97.17%

### Class-Specific Evaluation Metrics

| Target Class | Precision | Recall | F1-Score | Evaluation Support |
| :--- | :--- | :--- | :--- | :--- |
| **0** | 0.99 | 0.98 | 0.98 | 1343 |
| **1** | 0.97 | 0.99 | 0.98 | 1600 |
| **2** | 0.97 | 0.97 | 0.97 | 1380 |
| **3** | 0.97 | 0.97 | 0.97 | 1433 |
| **4** | 0.96 | 0.98 | 0.97 | 1295 |
| **5** | 0.97 | 0.97 | 0.97 | 1273 |
| **6** | 0.98 | 0.99 | 0.98 | 1396 |
| **7** | 0.97 | 0.98 | 0.98 | 1503 |
| **8** | 0.97 | 0.94 | 0.96 | 1357 |
| **9** | 0.97 | 0.95 | 0.96 | 1420 |

---

## Architecture and Data Preprocessing

* **Dataset Ingestion:** Dynamically fetches all 70,000 baseline matrix samples via an OpenML network fetch utilizing a text-based parser structure.
* **Feature Scaling:** Scales raw 8-bit image pixel intensity vectors linearly from an original range of [0, 255] down to [0.0, 1.0]. This normalization addresses gradient explosion tendencies and ensures rapid optimization convergence.
* **Network Structure:** Implements an input transformation tier flattening 28x28 pixel configurations into a unified 784-dimensional feature array, passing through a hidden dense operational layer comprising 128 functional nodes utilizing Rectified Linear Unit (ReLU) activation functions.
* **Optimization Optimization:** Utilizes the Adam optimization algorithm alongside a cross-entropy categorical loss structure computed over a validation holdout split of 20% total data volume.

---

## Project Structural Layout

```text
digit_classifier/
│
├── app.py               # Dataset processing, network initialization, and pipeline metrics
└── README.md            # Technical architecture and performance documentation