
# Computer Vision Tasks

This repository contains practical Computer Vision assignments implemented using Python.

## Task 01: K-Means Clustering

### Objective
Implement the K-Means clustering algorithm on virtual 2D data points.

### Implementation
- Generate virtual data points.
- Initialize cluster centroids.
- Calculate Euclidean distances.
- Assign points to the nearest centroid.
- Update centroids iteratively.
- Visualize the final clusters.

### Technologies
- Python
- NumPy
- Matplotlib

---

## Task 02: CNN vs EfficientNet-B0

### Objective
Build a custom Convolutional Neural Network (CNN) from scratch and compare its performance with a pre-trained EfficientNet-B0 model.

### Dataset
CIFAR-10:
- 10 image classes.
- 10,000 training images used.
- 2,000 testing images used.

### Models

**1. Custom CNN**
- Built from scratch using PyTorch.
- Three convolutional layers.
- ReLU activation.
- Max Pooling.
- Fully connected classification layers.

**2. EfficientNet-B0**
- Pre-trained on ImageNet.
- Transfer Learning.
- Frozen feature extraction layers.
- Modified final classification layer for 10 classes.

### Training Configuration
- Epochs: 3
- Batch Size: 16
- Device: CPU

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Training Time

### Experimental Results

| Metric | Custom CNN | EfficientNet-B0 |
|---|---:|---:|
| Accuracy | 58.55% | 67.35% |
| Precision | 59.08% | 67.40% |
| Recall | 58.33% | 67.01% |
| F1-score | 57.65% | 66.80% |
| Training Time | 48.65 sec | 172.75 sec |

### Conclusion
EfficientNet-B0 achieved better classification performance across all evaluation metrics, while the custom CNN required less training time.

### Output Files
- CNN_EfficientNet.py
- cnn_model.pth
- efficientnet_model.pth
- comparison.csv
- comparison.png

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Tasks

Run K-Means:

```bash
python Kmeans.py
```

Run CNN and EfficientNet:

```bash
python CNN_EfficientNet.py
```

The CIFAR-10 dataset will be downloaded automatically when running Task 02.
# Computer-Vision-Tasks