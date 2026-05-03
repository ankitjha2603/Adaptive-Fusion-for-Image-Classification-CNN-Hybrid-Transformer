# 🚀 Enhancing Image Classification using Adaptive Fusion of CNN and Hybrid CNN–Transformer Models

## 📂 Project Structure


```bash
RESULT_NOW/
├── config.py
├── function.py
├── main.ipynb
├── statistics.pkl
├── model/
│   ├── cnn.py
│   ├── vit.py
│   └── cnn_vit.py
├── image/
│   ├── acc_vs_epoch_patch_4.png
│   ├── acc_vs_epoch_patch_8.png
│   ├── accuracy_vs_time_patch_4.png
│   ├── accuracy_vs_time_patch_8.png
│   ├── time_vs_epoch_patch_4.png
│   ├── time_vs_epoch_patch_8.png
│   ├── bar_4.png
│   └── bar_8.png
├── data/
```

---



# 🚀 CNN vs Vision Transformer vs Hybrid (CNN+ViT)

## 📌 Overview

This project presents a comparative analysis of Convolutional Neural
Networks (CNN), Vision Transformers (ViT), and a hybrid CNN+ViT model
for image classification. The study focuses on evaluating model
performance in terms of accuracy, training time, and computational
efficiency across datasets of varying complexity.

------------------------------------------------------------------------

## 📊 Datasets

### CIFAR-10

-   Image Size: 32 × 32
-   Number of Classes: 10
-   Training Samples: 50,000
-   Test Samples: 10,000

### STL-10

-   Image Size: 96 × 96
-   Number of Classes: 10
-   Training Samples: 5,000
-   Test Samples: 8,000

------------------------------------------------------------------------

## ⚙️ Configuration

### CIFAR-10

-   Batch Size: 128
-   Learning Rate: 0.0002
-   Image Size: 32
-   Embedding Dimension: 256
-   Attention Heads: 8
-   Transformer Layers: 8
-   CNN Output Channels: 64

### STL-10

-   Batch Size: 64
-   Learning Rate: 0.0002
-   Image Size: 96
-   Embedding Dimension: 256
-   Attention Heads: 8
-   Transformer Layers: 8
-   CNN Output Channels: 64

------------------------------------------------------------------------

## 🧠 Models Implemented

-   CNN
-   Vision Transformer (ViT-16, ViT-8)
-   Hybrid CNN + ViT
-   Adaptive Hybrid Model

------------------------------------------------------------------------

## 📈 Evaluation

-   Accuracy vs Epoch
-   Accuracy vs Time
-   Time vs Epoch
-   Final Accuracy Comparison
-   Convergence Analysis

------------------------------------------------------------------------

## ▶️ How to Run

1.  Install dependencies: pip install torch torchvision matplotlib

2.  Open the notebook: main.ipynb

3.  The notebook is divided into two main parts:

  - Model Training and Evaluation
  - Visualization of Results

------------------------------------------------------------------------

## ⚡ Notes

Training may take significant time depending on hardware. Final results are already stored in `statistics.pkl` You can skip the **"Model Training and Evaluation"** section directly run the **"Visualization of Results"** section to generate
    graphs

------------------------------------------------------------------------

## 🎯 Key Insights

-   CNN works well on low-resolution simple data
-   ViT improves with complex images
-   Smaller patches increase accuracy but cost more time
-   Hybrid model gives best balance
-   Adaptive model improves flexibility but needs more data