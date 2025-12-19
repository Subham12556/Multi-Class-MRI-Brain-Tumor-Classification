# Multi-Class-MRI-Brain-Tumor-Classification

This repository presents a deep learning–based framework for **multi-class brain tumor classification** using **MRI images**. The study focuses on evaluating and comparing multiple CNN architectures, including **ResNet, DenseNet, EfficientNet, and a Custom CNN**, to identify the most effective model for tumor classification.

The proposed approach emphasizes **balanced evaluation metrics**, **stratified dataset splitting**, and **reproducible training pipelines** for reliable medical image analysis.

---

##  Project Highlights

- Multi-class classification of brain tumors: **Glioma, Meningioma, Pituitary**
- Use of **transfer learning** with pre-trained CNN models
- Comparison of **ResNet50, ResNet101, ResNet152, DenseNet121, DenseNet169, DenseNet201, EfficientNet (B0–B2)** and a **Custom CNN**
- Emphasis on **F1-score** for imbalanced medical datasets
- Selection of **ResNet152 as the best-performing model**
- Visualization using **confusion matrices and prediction outputs**

---

##  Dataset

- **Dataset:** Figshare Brain Tumor MRI Dataset
- **Total Images:** 3,064
- **Modality:** T1-weighted contrast-enhanced MRI
- **Classes:** Glioma, Meningioma, Pituitary
- **Format:** `.mat` (MATLAB HDF5)

🔗 Dataset Link:  
https://figshare.com/articles/dataset/brain_tumor_dataset/1512427

---

## ⚙️ Methodology

1. Loaded `.mat` MRI images using **h5py**
2. Normalized pixel values and resized images to model-specific input sizes
3. Converted grayscale images to **3-channel RGB**
4. Encoded labels using **LabelEncoder**
5. Split data into **train, validation, and test sets** using **stratified sampling**
6. Applied **data augmentation** to improve generalization
7. Used **two-phase transfer learning**:
   - Phase 1: Feature extraction (frozen base model)
   - Phase 2: Fine-tuning selected layers with a lower learning rate
8. Evaluated models using accuracy, precision, recall, and **F1-score**

---

## 🧠 Models Evaluated

- **ResNet:** ResNet50, ResNet101, ResNet152
- **DenseNet:** DenseNet121, DenseNet169, DenseNet201
- **EfficientNet:** B0, B1, B2
- **Custom CNN**

---

## 📊 Model Performance Summary

| Model | Accuracy | Precision | Recall | F1-Score |
|------|----------|-----------|--------|----------|
| ResNet152 | 0.9657 | 0.9664 | 0.9657 | 0.9659 |
| DenseNet121 | 0.9641 | 0.9639 | 0.9641 | 0.9639 |
| DenseNet169 | 0.9575 | 0.9582 | 0.9575 | 0.9577 |
| Custom CNN | 0.9413 | 0.9400 | 0.9400 | 0.9410 |
| ResNet50 | 0.9363 | 0.9391 | 0.9363 | 0.9371 |
| DenseNet201 | 0.9396 | 0.9467 | 0.9396 | 0.9408 |
| ResNet101 | 0.9135 | 0.9162 | 0.9135 | 0.9139 |
| EfficientNet-B2 | 0.7879 | 0.7839 | 0.7879 | 0.7838 |
| EfficientNet-B1 | 0.7797 | 0.7693 | 0.7797 | 0.7691 |
| EfficientNet-B0 | 0.7438 | 0.7413 | 0.7438 | 0.7063 |

---

## 🏆 Best Model

**ResNet152** achieved the highest performance across all evaluation metrics and demonstrated:
- Strong feature extraction capability
- Stable convergence during training
- Minimal misclassification across tumor classes

---

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- h5py
- scikit-learn
- Matplotlib & Seaborn

---

## 📈 Visualizations

- Training vs validation accuracy and loss curves
- Confusion matrices
- Sample prediction outputs with confidence scores

---

## 🚀 Future Work

- Integrate **segmentation (U-Net)** before classification
- Explore **multi-modal MRI fusion** (T1, T2, FLAIR)
- Perform **hyperparameter optimization**
- Add **explainability techniques** such as Grad-CAM

---

##  Authors

- Subham Kundu  
- Dibbesh Pal  
- Sukamal Pal  
- Joydeep Saha  

**Under the guidance of:**  
Ms. Debasree Mitra

---

## License

This project is for **academic and research purposes**.  
Dataset is licensed under **CC BY 4.0**.

---

##  Acknowledgments

- Figshare Dataset by **Jun Cheng**
- Open-source deep learning community
- ICDMAI 2026 Conference Committee
