# AI-Powered Diabetic Foot Care: Detective Modeling for Early Ulcer Risk Assessment

A deep learning–based **Clinical Decision Support System (CDSS)** for automated early detection of Diabetic Foot Ulcers (DFUs) from standard RGB foot photographs. Developed as a B.Sc. in Computer Science & Engineering thesis project. This repository documents the complete machine learning lifecycle: from data preprocessing and transfer learning to model ensembling and visual explainability.

> **Clinical Disclaimer:** This software is designed strictly as an assistive screening tool for healthcare workers and researchers, not as a standalone diagnostic device. Final clinical decisions must always be made by qualified medical professionals.

## Bachelor’s Thesis

[Download the Bachelor’s Thesis (PDF)](Bachelor_Thesis_Sultan_Mahmud.pdf)

---

## 1. Dataset & Preprocessing Pipeline

### Dataset Overview
The dataset is sourced from Kaggle ([Diabetic Foot Ulcer (DFU) Dataset](https://www.kaggle.com/datasets/laithjj/diabetic-foot-ulcer-dfu)) and contains **1,055 labeled skin patch images** resized to 224 × 224 pixels. Images are strictly divided into training, validation, and test subsets to prevent data leakage:

| Split | Ratio | Image Count | Purpose |
| :--- | :---: | :---: | :--- |
| **Training Set** | 72% | 759 | Model weight optimization & augmentation |
| **Validation Set** | 8% | 85 | Hyperparameter monitoring & early stopping |
| **Test Set** | 20% | 211 | Unseen final evaluation (94 Ulcer, 117 Healthy) |
| **Total** | **100%** | **1,055** | **512 Abnormal (Ulcer) / 543 Normal (Healthy)** |

### Three-Stage Image Enhancement
To standardize varying lighting conditions, skin tones, and camera noise prior to model training, all images pass through a custom three-step OpenCV pipeline:
1. **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Applied in LAB color space (`clipLimit=2.0`, `tileGridSize=(8, 8)`) to sharpen local wound boundaries without over-amplifying background noise.
2. **Gamma Correction (γ = 1.2):** Adjusts luminance and exposure consistency across diverse lighting setups.
3. **Non-Local Means Denoising:** Applied via `cv2.fastNlMeansDenoisingColored` (`h=10`, `hColor=10`) to suppress sensor noise while preserving fine tissue texture.

![Preprocessing Pipeline](assets/methodology_diagram.png)

---

## 2. Architectures & Training Setup

### Baseline Transfer Learning Models
Four ImageNet-pretrained backbones were evaluated with frozen convolutional base layers and a unified classification head (`GlobalAveragePooling2D` → `Dropout` → `Dense(1, sigmoid)`):
* **EfficientNetB0** (`lr = 0.001`, `dropout = 0.3`)
* **ResNet50** (`lr = 0.01`, `dropout = 0.5`)
* **DenseNet121** (`lr = 0.01`, `dropout = 0.5`)
* **MobileNetV2** (`lr = 0.001`, `dropout = 0.3`)

### Proposed Dual-Branch Hybrid Architecture
To combine compound-scaled multi-scale features with dense feature reuse, **EfficientNetB0** and **DenseNet121** were fused via the Keras Functional API:
* **Branch A (EfficientNetB0):** Frozen ImageNet base → `GlobalAveragePooling2D` → `BatchNormalization` → `Dropout(0.3)`
* **Branch B (DenseNet121):** Frozen ImageNet base → `GlobalAveragePooling2D` → `BatchNormalization` → `Dropout(0.4)`
* **Fusion Head:** `Concatenate` → `Dense(256, ReLU)` → `BatchNorm` → `Dropout(0.4)` → `Dense(128, ReLU)` → `BatchNorm` → `Dropout(0.3)` → `Dense(1, sigmoid)`

![Hybrid Model Architecture](assets/hybrid_architecture.png)

### Common Training Configuration
* **Optimizer:** Stochastic Gradient Descent (`SGD`, `momentum = 0.9`)
* **Loss Function:** Binary Cross-Entropy
* **Batch Size & Epochs:** `32` batch size, up to `50` epochs
* **Regularization:** `EarlyStopping` monitoring `val_auc` (`patience = 10`, `restore_best_weights = True`)

---

## 3. Experimental Results

All five models were evaluated on the identical unseen test set of **211 images** (94 Ulcer, 117 Healthy):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | False Negatives (Ulcer) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2** | **99.53%** | **0.9953** | **0.9953** | **0.9953** | 0.9995 | **0 / 94** |
| **EfficientNetB0** | 99.05% | 0.9905 | 0.9905 | 0.9905 | 0.9990 | 1 / 94 |
| **Hybrid (EffNetB0 + DenseNet121)** | 98.58% | 0.9831 | 0.9915 | 0.9858 | **0.9996** | 2 / 94 |
| **ResNet50** | 98.10% | 0.9810 | 0.9810 | 0.9810 | 0.9970 | 2 / 94 |
| **DenseNet121** | 98.10% | 0.9810 | 0.9810 | 0.9810 | 0.9985 | 2 / 94 |

* **Key Takeaway:** **MobileNetV2** achieved the highest overall classification accuracy (**99.53%**) with **zero false negatives** on ulcer cases, making it ideal for lightweight mobile deployment and clinical screening.

---

## 4. Explainable AI (XAI) & Limitations

### Visual Interpretability (Grad-CAM & LIME)
To ensure clinical transparency rather than black-box predictions, **Grad-CAM** and **LIME** were applied to the Hybrid Model. Both methods confirm that predictions focus directly on ulcerated wound regions rather than irrelevant background artifacts.

![XAI Explanations](assets/xai_explanations.png.png)

### Current Limitations & Future Work
* **Dataset Scale:** Evaluated on 1,055 images from a single public benchmark; multi-center clinical datasets across diverse skin tones and lighting environments are needed for broader generalizability.
* **Binary Classification Only:** Distinguishes `Ulcer` vs. `Healthy Skin` without grading wound severity (e.g., Wagner Ulcer Classification Scale) or infection/ischemia subtypes.
* **Frozen Backbone Weights:** Pretrained ImageNet layers remained frozen; selective fine-tuning of upper convolutional blocks on larger clinical cohorts is planned for future iterations.
* **Pre-Clinical Validation:** Tested offline in a controlled environment; prospective clinical trials and mobile edge deployment remain future milestones.

---

## 5. How to Run

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/sultan-mahmud-sayem/AI-Powered-Diabetic-Foot-Care-Detective-Modeling-for-Early-Ulcer-Risk-Assessment.git
cd AI-Powered-Diabetic-Foot-Care-Detective-Modeling-for-Early-Ulcer-Risk-Assessment
pip install -r requirements.txt
```

### 2. Open and Run the Jupyter Notebook
Open [`DFU_Final_Code.ipynb`](DFU_Final_Code.ipynb) in Google Colab or a local Jupyter environment, then run the notebook cells in order. In Colab, use **File → Open notebook → GitHub** and enter this repository URL, or open the notebook directly from the repository.
