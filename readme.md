# U-Net Semantic Segmentation on VOC2012

## 📌 Project Overview

This project implements a **U-Net convolutional neural network** for **semantic segmentation** using the Pascal VOC 2012 dataset.

The objective is to perform **pixel-wise classification**, where each pixel in an image is assigned a semantic label (e.g., person, car, dog, background).

This repository contains:

- Full data preprocessing pipeline
- Custom U-Net implementation (from scratch)
- Training + validation pipeline
- Visualization utilities
- Modular, research-style notebook for deep understanding

---

# 🧠 Problem Definition

Given an image:

$$
X \in \mathbb{R}^{H \times W \times 3}
$$

Predict a segmentation mask:

$$
Y \in \{0, 1, ..., C-1\}^{H \times W}
$$

Where:

- $(H, W)$ = height and width
- $(C = 21)$ classes (20 objects + background)

We train a model:

$$
f\_\theta(X) = \hat{Y}
$$

using **Sparse Categorical Cross-Entropy Loss**:

$$
\mathcal{L} = -\sum\_{c=1}^{C} y_c \log(\hat{y}\_c)
$$

---

# 🏗 Architecture: U-Net

The model follows the classic **Encoder–Decoder** structure:

## 🔽 Contracting Path (Encoder)

- 3×3 Convolution → ReLU
- 3×3 Convolution → ReLU
- 2×2 MaxPooling
- Feature channels double at each level

## 🧱 Bottleneck

- Deepest representation
- Dropout regularization

## 🔼 Expanding Path (Decoder)

- Transposed Convolution (Upsampling)
- Skip Connections (concatenation)
- Two 3×3 Convolutions

## 🎯 Output Layer

- 1×1 Convolution
- Softmax activation
- Output shape: `(H, W, 21)`

---

# 📂 Dataset

Dataset used: **Pascal VOC 2012**

Directory structure:

```text
datasets/
└── VOC2012_train_val/
├── JPEGImages/
├── SegmentationClass/
└── ImageSets/Segmentation/train.txt
```

- Images resized to **128×128**
- Masks resized using **nearest neighbor interpolation**
- RGB masks converted to integer class labels
- Void label (255) mapped to background

---

# ⚙️ Installation

## 1️⃣ Clone the repository

```bash
git clone https://github.com/DEmosus/U-Net-Semantic-Segmentation-on-VOC2012.git
cd U-Net-Semantic-Segmentation-on-VOC2012
```

## 2️⃣ Create environment (recommended)

```bash
conda create -n unet_seg python=3.10
conda activate unet_seg
```

## 3️⃣ Install dependencies

```bash
pip install tensorflow matplotlib numpy imageio
```

# 📊 Evaluation

### Prediction per Pixel

In semantic segmentation, the model predicts a class label for each pixel.  
The prediction is obtained by taking the **argmax** over the class probabilities:

$$
\hat{Y}_{i,j} = \arg\max_c \left( \hat{y}_{i,j,c} \right)
$$

Where:

- $(\hat{y}\_{i,j,c})$ is the predicted probability for class $(c)$ at pixel $((i,j))$.
- $(\hat{Y}\_{i,j})$ is the predicted class index at pixel $((i,j))$.

---

### Visualization

We visualize the following to qualitatively assess performance:

- **Input Image**
- **Ground Truth Mask**
- **Predicted Mask**

---

# 📈 Results

- **Pixel-wise Accuracy** used as the primary metric.
- **Visual qualitative evaluation** included for comparison.
- **Training vs Validation curves** plotted to monitor learning dynamics.

---

# 🔬 Key Implementation Details

- **He Initialization**

$$
Var(W) = \frac{2}{n\_{in}}
$$

Optimized for ReLU activations to maintain variance across layers.

- **tf.data Pipeline**  
  Efficient input pipeline using:
  - `map()`
  - `shuffle()`
  - `batch()`
  - `prefetch()`  
    Ensures efficient GPU utilization.

- **Dropout Regularization**  
  Applied in deeper encoder layers to reduce overfitting.

---

# 🧪 Possible Improvements

- **Dice Loss** for better handling of class imbalance.
- **Intersection over Union (IoU)** metric for more informative evaluation.
- **Data Augmentation** to improve generalization.
- **Mixed Precision Training** for faster GPU training.
- **Learning Rate Scheduling** for adaptive convergence.
- **Pretrained Encoder (e.g., ResNet backbone)** for stronger feature extraction.
- **Early Stopping** to prevent overfitting.

---

# 📚 Learning Objectives

This project demonstrates:

- How semantic segmentation works mathematically
- How U-Net architecture is built from scratch
- How skip connections preserve spatial information
- How to build high-performance input pipelines in TensorFlow
- How to visualize and debug segmentation models

---

# 🧾 License

This project is for educational and research purposes.

---

# ✍ Author Notes

This repository is structured as deep study material — not just runnable code.  
It is intended for:

- Deep learning students
- Researchers
- Anyone wanting a full conceptual + implementation understanding of U-Net

---

# ✅ Final Thoughts

This project provides a complete, modular, and extensible implementation of U-Net for semantic segmentation.  
It can serve as:

- A learning reference
- A research starting point
- A baseline model for experimentation
