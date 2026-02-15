# 🥔 Potato Leaf Disease Classification in Uncontrolled Environments

<p align="center">
  <img src="images/gradcam.png" width="800"/>
</p>

## 📋 Project Overview

Accurate classification of potato leaf diseases in uncontrolled environments using **Deep Learning** (Transfer Learning CNNs + Vision Transformers) and **Machine Learning** approaches. This project implements a comprehensive pipeline covering **18 data science steps** from EDA to model explainability.

### 🎯 Objective
Develop a robust AI system that can support real-world agricultural disease diagnosis and reduce crop losses by accurately classifying 7 types of potato leaf conditions.

---

## 📊 Dataset

| Property | Details |
|----------|---------|
| **Source** | Potato Leaf Disease Dataset in Uncontrolled Environment |
| **Total Images** | 3,076 |
| **Image Size** | 1500×1500 (resized to 224×224) |
| **Classes** | 7 |
| **Split** | 80% Train / 10% Val / 10% Test |

### Class Distribution

| Class | Images | Description |
|-------|--------|-------------|
| Bacteria | 569 | Bacterial infection |
| Fungi | 748 | Fungal disease |
| Healthy | 201 | No disease |
| Nematode | 68 | Nematode damage |
| Pest | 611 | Pest damage |
| Phytopthora | 347 | Phytopthora blight |
| Virus | 532 | Viral infection |

> ⚠️ **Severe class imbalance** — Nematode (68) vs Fungi (748) = 11:1 ratio. Handled with SMOTE + class weights.

---

## 🔧 Methodology

### Image Preprocessing Pipeline
```
Raw Image → Resize (224×224) → CLAHE → Gaussian Blur → Normalize [0,1]
```
- **CLAHE**: Contrast Limited Adaptive Histogram Equalization on LAB color space
- **Gaussian Blur**: Noise reduction (kernel 3×3)
- **PSNR**: 20.50 ± 0.82 dB | **SSIM**: 0.8202 ± 0.0142

### Deep Learning Architecture

#### Transfer Learning CNNs (Feature Extraction + Classifier)
| Model | Test Accuracy | Params |
|-------|--------------|--------|
| EfficientNetB0 | 73.38% | 826K |
| MobileNetV2 | 71.43% | 826K |
| NASNetMobile | 66.56% | 710K |

#### CNNs with CBAM Attention
| Model | Test Accuracy | Δ vs No Attention |
|-------|--------------|-------------------|
| EfficientNetB0_CBAM | **74.35%** | +0.97% ↑ |
| MobileNetV2_CBAM | 70.78% | -0.65% ↓ |
| NASNetMobile_CBAM | 63.64% | -2.92% ↓ |

#### Vision Transformers (timm)
| Model | Test Accuracy |
|-------|--------------|
| MobileViTV2 | **~84%** 🔥 |
| EfficientFormer | ~83% |
| EfficientNetB0_CBAM | ~74% |

### Ensemble Methods
| Method | Test Accuracy |
|--------|--------------|
| Soft Voting | 84.74% |
| Weighted Voting | 85.06% |
| Majority Voting | 84.42% |
| Stacking (CV) | 86.04% |

---

## 📈 Machine Learning Pipeline (18 Points)

| # | Task | Method | Status |
|---|------|--------|--------|
| 1 | EDA | Class distribution, pixel analysis, RGB histograms | ✅ |
| 2 | Encoding | Label Encoding, One-Hot Encoding | ✅ |
| 3 | Missing Values | KNN Imputation, MICE | ✅ |
| 4 | Outlier Detection | Z-Score, IQR, LOF, Winsorization | ✅ |
| 5 | Statistical Tests | One-Way ANOVA, Chi-Square (p=0.05) | ✅ |
| 6 | Feature Importance | Mutual Information, Random Forest, SHAP | ✅ |
| 7 | Feature Selection | SelectKBest, RFE-CV | ✅ |
| 8 | Dataset Splitting | 80-10-10 Stratified Split | ✅ |
| 9 | Label Distribution | Per-split class analysis | ✅ |
| 10 | Class Imbalance | SMOTE, SMOTE-ENN, SMOTE-Tomek | ✅ |
| 11 | Feature Scaling | StandardScaler, MinMaxScaler | ✅ |
| 12 | Model Training | Grid Search + 6 ML models | ✅ |
| 13 | Cross-Validation | 5-Fold CV + Learning Curves | ✅ |
| 14 | Evaluation | ROC, AUC, Kappa, Brier Score | ✅ |
| 15 | McNemar's Test | Pairwise model comparison | ✅ |
| 16 | Ensemble | Voting, Stacking, Bagging | ✅ |
| 17 | Explainability | LIME, SHAP | ✅ |
| 18 | Sensitivity | Permutation Importance, Robustness | ✅ |

---

## 🖼️ Visualizations

### Grad-CAM (Model Attention)
<p align="center">
  <img src="images/gradcam.png" width="700"/>
</p>

### Ensemble Comparison
<p align="center">
  <img src="images/ensemble_comparison.png" width="500"/>
</p>

---

## 🚀 How to Run

### 1. Clone this repository
```bash
git clone https://github.com/AhadMahi-VS/Potato-Leaf-Disease-Classification.git
cd Potato-Leaf-Disease-Classification
```

### 2. Create virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Dataset
Download the [Potato Leaf Disease Dataset](https://data.mendeley.com/public-api/zip/ptz377bwb8/download/1) and place it in the project directory:
```
project/
├── Potato Leaf Disease Dataset in Uncontrolled Environment/
│   ├── Bacteria/
│   ├── Fungi/
│   ├── Healthy/
│   ├── Nematode/
│   ├── Pest/
│   ├── Phytopthora/
│   └── Virus/
```

### 5. Run the notebook
```bash
jupyter notebook potato_project.ipynb
# or open in VS Code
```

---

## 📁 Project Structure

```
Potato-Leaf-Disease-Classification/
│
├── 📓 potato_project.ipynb       # Main notebook (all code)
├── 📄 README.md                  # Project documentation
├── 📄 requirements.txt           # Python dependencies
├── 📄 .gitignore                 # Git ignore rules
├── 📄 LICENSE                    # MIT License
│
├── 📂 images/                    # Result visualizations
│   ├── gradcam.png
│   ├── gradcam_multi.png
│   ├── ensemble_cm.png
│   └── ensemble_comparison.png
│
├── 📂 saved_models/              # Trained models (not in repo)
│   └── .gitkeep
│
└── 📂 Potato Leaf Disease.../    # Dataset (not in repo)
```

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|-------------|
| **Deep Learning** | TensorFlow 2.20, PyTorch 2.10, timm |
| **ML Models** | scikit-learn, RandomForest, SVM, KNN, GradientBoosting |
| **Data Handling** | NumPy, Pandas, OpenCV, imbalanced-learn |
| **Visualization** | Matplotlib, Seaborn, SHAP, LIME |
| **Preprocessing** | CLAHE, Gaussian Blur, SMOTE |
| **Evaluation** | ROC-AUC, Cohen's Kappa, Brier Score, McNemar |

---

## 👤 Author

| | |
|---|---|
| **Name** | Ahad Mahi |
| **GitHub** | [@AhadMahi-VS](https://github.com/AhadMahi-VS) |
| **University** | East West University |
| **Course** | CSE366 |

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Potato Leaf Disease Dataset contributors
- TensorFlow and PyTorch teams
- timm library for Vision Transformer models
- scikit-learn community