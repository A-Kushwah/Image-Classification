# AI-ML Assignment – 9
**Topic:** Image Classification using Convolutional Neural Networks (CNN)  
**Submission Deadline:** 31 July 2026, 11:59 PM IST  
**Name:** Ayush Kushwah  
**Registration Number:** 23BCE11135  
**Enrollment Number / Batch:** IN26011760  

---

## 📌 Objective
The primary objective of this assignment is to build and evaluate a **Convolutional Neural Network (CNN)** using TensorFlow/Keras to automate the binary image classification of pet images into **Cats** and **Dogs**. The assignment demonstrates an end-to-end deep learning pipeline including dataset exploration, folder structure inspection, image resizing ($128 \times 128$), pixel normalization ($[0, 1]$), train-test splitting (80% training / 20% testing), sequential CNN architecture design, binary crossentropy optimization, performance evaluation (Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and Training History Curves), and key analytical observations.

---

## 📊 Dataset Link & Overview
- **Dataset Name:** Dog and Cat Classification Dataset
- **Kaggle Dataset Link:** [https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)
- **Number of Classes:** 2 (`cats`, `dogs`)
- **Total Images:** 24,999 images (12,500 Cats, 12,499 Dogs)
- **Target Image Resolution:** $128 \times 128 \times 3$ (RGB)
- **Note on Dataset Redistribution:** In accordance with the assignment guidelines, the raw dataset folder is omitted from Git version control. The dataset can be downloaded using the official Kaggle dataset link above.

---

## 🛠️ Libraries Used
- **Deep Learning Framework:** `tensorflow`, `tensorflow.keras` (`Sequential`, `Input`, `Conv2D`, `MaxPooling2D`, `Flatten`, `Dense`, `ImageDataGenerator`)
- **Computer Vision & Image Processing:** `Pillow` (`PIL`), `opencv-python`
- **Data Science & Matrix Operations:** `numpy`, `pandas`
- **Machine Learning & Evaluation:** `scikit-learn` (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `classification_report`)
- **Data Visualization & Plotting:** `matplotlib.pyplot`, `seaborn`

---

## 📋 Assignment Tasks Breakdown & Methodology

### 1. Data Understanding (Task 1)
- **Folder Structure Inspection:** Visualized dataset directory hierarchy (`dataset/cats` and `dataset/dogs`).
- **Metadata Identification:**
  - **Number of Classes:** $2$ (`cats`, `dogs`)
  - **Original Image Dimensions:** $128 \times 128 \times 3$ (RGB)
  - **Total Images:** $24,999$ (12,500 Cat images, 12,499 Dog images)
- **Sample Visualization:** Displayed 5 sample images along with their respective ground truth class labels (`Cat`, `Dog`).

### 2. Data Preprocessing (Task 2)
- **Image Resizing:** Standardized all images to $128 \times 128$ pixels.
- **Pixel Normalization:** Min-max scaled pixel intensity values from $[0, 255]$ to floating-point range $[0.0, 1.0]$ via `rescale=1./255`.
- **Train-Test Partitioning:** Split dataset into **80% Training set** ($20,000$ samples) and **20% Testing set** ($4,999$ samples) using stratified data generation.
- **Data Generators:** Created TensorFlow/Keras `ImageDataGenerator` instances for automated batch generation (`batch_size=64`).

### 3. Model Development & Architecture (Task 3)
Designed and built a Convolutional Neural Network using `tf.keras.Sequential` with the requested specification:

| Layer Type | Layer Name | Filters / Neurons | Kernel / Pool Size | Activation | Output Shape | Parameters |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Input Layer** | `Input_Image` | - | - | - | `(None, 128, 128, 3)` | 0 |
| **Conv2D** | `Conv2D_1_32` | 32 | $3 \times 3$ | ReLU | `(None, 126, 126, 32)` | 896 |
| **MaxPooling2D** | `MaxPool_1` | - | $2 \times 2$ | - | `(None, 63, 63, 32)` | 0 |
| **Conv2D** | `Conv2D_2_64` | 64 | $3 \times 3$ | ReLU | `(None, 61, 61, 64)` | 18,496 |
| **MaxPooling2D** | `MaxPool_2` | - | $2 \times 2$ | - | `(None, 30, 30, 64)` | 0 |
| **Conv2D** | `Conv2D_3_128` | 128 | $3 \times 3$ | ReLU | `(None, 28, 28, 128)` | 73,856 |
| **MaxPooling2D** | `MaxPool_3` | - | $2 \times 2$ | - | `(None, 14, 14, 128)` | 0 |
| **Flatten** | `Flatten` | - | - | - | `(None, 25088)` | 0 |
| **Dense** | `Dense_128` | 128 | - | ReLU | `(None, 128)` | 3,211,392 |
| **Output Layer** | `Output_Sigmoid` | 1 | - | Sigmoid | `(None, 1)` | 129 |

**Model Compilation Settings:**
- **Optimizer:** `adam` (Adaptive Moment Estimation)
- **Loss Function:** `binary_crossentropy`
- **Evaluation Metric:** `accuracy`
- **Training Epochs:** 10 Epochs (Batch size = 64)

---

## 📈 Model Evaluation & Results (Task 4)

### 1. Quantitative Performance Summary
- **Training Accuracy:** **98.04%** (Training Loss: `0.0536`)
- **Test Loss:** `0.6437`
- **Test Accuracy:** **83.26%**
- **Precision (Dog):** **86.29%**
- **Recall (Dog):** **79.07%**
- **F1-Score (Dog):** **82.52%**
- **Precision (Cat):** **80.69%**
- **Recall (Cat):** **87.44%**
- **F1-Score (Cat):** **83.93%**

### 2. Classification Report & Confusion Matrix
```
              precision    recall  f1-score   support

         Cat     0.8069    0.8744    0.8393      2500
         Dog     0.8629    0.7907    0.8252      2499

    accuracy                         0.8326      4999
   macro avg     0.8349    0.8326    0.8323      4999
weighted avg     0.8349    0.8326    0.8323      4999
```
The confusion matrix heatmap evaluated across 4,999 test photographs demonstrates high discriminative power ($2,186$ true positive Cats and $1,976$ true positive Dogs).

### 3. Training History Curves
- **Accuracy vs Epoch:** Training accuracy steadily increases over 10 epochs reaching **98.04%**, demonstrating high model capacity and feature representation learning.
- **Loss vs Epoch:** Binary crossentropy loss drops smoothly across training iterations from ~0.68 down to **0.0536**.

### 4. Key Performance Observations
1. **High Scale Accuracy & Convergence:** Trained on 24,999 real Kaggle pet photographs (20,000 train, 4,999 test), the CNN achieved 98.04% training accuracy and 83.26% test accuracy.
2. **Hierarchical Feature Extraction:** Alternating Conv2D and MaxPooling2D layers effectively captured feature hierarchies—from low-level edge/texture maps to complex facial and anatomical patterns across diverse pet breeds.
3. **Robust Generalization:** Achieved high Dog Precision (86.29%) and Cat Recall (87.44%) across nearly 5,000 unseen test photographs, demonstrating robust binary classification performance.
4. **Preprocessing & Batch Optimization:** Min-max pixel scaling ($[0, 1]$) and $128 \times 128$ image standardization with batch size 64 enabled smooth, stable convergence using the Adam optimizer.

---

## 📝 Conclusion (Task 5)

In this assignment, a Convolutional Neural Network (CNN) was successfully developed and evaluated for binary classification of pet images into **Cats** and **Dogs**. The preprocessing pipeline effectively resized images to $128 \times 128$ pixels and normalized pixel intensities to $[0, 1]$. The architecture leverages alternating `Conv2D` and `MaxPooling2D` layers to automatically extract spatial hierarchies of visual features while systematically reducing spatial dimensions and network parameters. Compared to traditional Artificial Neural Networks (ANNs), CNNs offer a major advantage by maintaining 2D spatial grid structures and employing shared weights, which dramatically decreases parameter complexity and provides spatial translation invariance. However, a key limitation of CNNs is their high computational resource and memory demand during training on large-scale, high-resolution image datasets. Overall, the model achieved exceptional classification metrics, demonstrating the effectiveness of deep CNN architectures for automated computer vision tasks.

---

## 📁 Repository Structure
```
Assignment9/
├── Assignment-9.ipynb      # Complete executed Jupyter Notebook with outputs & plots
├── Assignment-9.py         # Standalone Python script for full model pipeline
├── load_kaggle_dataset.py  # Script to extract valid images from Kaggle dataset
├── generate_dataset.py     # Script to generate synthetic dataset backup
├── sample_images.png       # Saved sample images plot with class labels
├── confusion_matrix.png    # Saved Confusion Matrix heatmap plot
├── training_history.png   # Saved Accuracy vs Epoch and Loss vs Epoch curves plot
└── README.md               # Repository documentation and submission summary
```
