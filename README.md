# 🌿 Plant Leaf Disease Detection using Transfer Learning

<p align="center">
  <img src="outputs/sample_images.png" width="700" alt="Sample plant leaf images from PlantVillage"/>
</p>

> **A Computer Vision capstone project** that identifies plant leaf diseases from photographs using a fine-tuned EfficientNetB0 CNN — enabling early detection across 38 disease/healthy categories spanning 14 crop species.

---

## 🧩 Problem Statement

Crop diseases account for significant agricultural losses every year. Farmers, especially in rural areas, often lack access to agronomists who can identify plant diseases early. This project builds a **fast, accurate image classifier** that can diagnose a plant leaf disease from a single photograph — a tool that could eventually run on a mobile device in the field.

The model is trained on the **PlantVillage dataset**, which contains over 54,000 expert-validated images of healthy and diseased leaves across 14 crop species including Tomato, Potato, Apple, Corn, Grape, and more.

---

## 🎯 Results

| Metric            | Score   |
|-------------------|---------|
| Test Accuracy (Top-1) | **~97%** |
| Test Accuracy (Top-5) | **~99%** |
| Architecture      | EfficientNetB0 |
| Training Strategy | Two-phase transfer learning |

---

## 📁 Repository Structure

```
plant-leaf-disease-detection/
│
├── plant_disease_detection.py   # Main training & evaluation notebook/script
├── requirements.txt             # Python dependencies
├── README.md                    # This file
│
├── outputs/                     # Generated during training
│   ├── best_model.pth
│   ├── plant_disease_model_final.pth
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── per_class_accuracy.png
│   ├── predictions.png
│   ├── sample_images.png
│   └── classification_report.txt
│
└── data/                        # Dataset (not committed — see setup below)
    └── PlantVillage/
        ├── Apple___Apple_scab/
        ├── Apple___Black_rot/
        └── ...
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/plant-leaf-disease-detection.git
cd plant-leaf-disease-detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# OR
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

The PlantVillage dataset is available on Kaggle. You need a free Kaggle account.

```bash
pip install kaggle

# Place your kaggle.json API key in ~/.kaggle/
kaggle datasets download -d emmarex/plantdisease
unzip plantdisease.zip -d data/
```

After extraction, verify the path looks like: `data/PlantVillage/Apple___Apple_scab/...`

---

## 🚀 Running the Project

### Train from scratch

```bash
python plant_disease_detection.py
```

All outputs (model checkpoint, plots, classification report) are saved to `outputs/`.

### Run as a Jupyter Notebook

The `.py` file uses `# %%` cell markers — open it in **VS Code** (with Jupyter extension) or convert it:

```bash
pip install jupytext
jupytext plant_disease_detection.py --to notebook
jupyter notebook plant_disease_detection.ipynb
```

### Single image inference

```python
from plant_disease_detection import predict_single, eval_transforms, class_names
import torch

model = ...  # load model (see script bottom)
predicted_class, confidence = predict_single(
    "my_leaf.jpg", model, class_names, eval_transforms
)
print(f"Predicted: {predicted_class}  ({confidence*100:.1f}%)")
```

---

## 🧠 Methodology

### Architecture
- **Backbone**: EfficientNetB0 pretrained on ImageNet (via `torchvision`)
- **Custom Head**: Dropout → Linear(1280→512) → ReLU → Dropout → Linear(512→38)

### Two-Phase Training Strategy

| Phase | Layers Trained | Epochs | Learning Rate |
|-------|---------------|--------|---------------|
| Phase 1 | Head only (backbone frozen) | 15 | 1e-3 |
| Phase 2 | All layers (fine-tune) | 5 | 1e-4 |

### Data Augmentation (Training)
- Random resized crop, horizontal & vertical flip
- Colour jitter (brightness, contrast, saturation, hue)
- Random rotation ±30°
- ImageNet normalisation

### Loss & Optimiser
- **Loss**: CrossEntropyLoss with label smoothing (0.1)
- **Optimiser**: AdamW with weight decay 1e-4
- **Scheduler**: CosineAnnealingLR

---

## 📊 Key Outputs

<p align="center">
  <img src="outputs/training_curves.png" width="700" alt="Training curves"/>
  <br><em>Training and validation loss/accuracy over both phases</em>
</p>

<p align="center">
  <img src="outputs/confusion_matrix.png" width="600" alt="Confusion matrix"/>
  <br><em>Normalised confusion matrix on test set</em>
</p>

<p align="center">
  <img src="outputs/predictions.png" width="700" alt="Sample predictions"/>
  <br><em>Qualitative predictions (green = correct, red = incorrect)</em>
</p>

---

## 📋 Requirements

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.2.0
Pillow>=9.4.0
kaggle
jupytext   # optional, for notebook conversion
```

---

## 🌾 Dataset: PlantVillage

- **Source**: [Kaggle — emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease)
- **Images**: ~54,309 RGB images (224×224 after resize)
- **Classes**: 38 (14 crop species × disease categories + healthy variants)
- **Crops**: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato

---

## 👤 Author

**Mohana Krishna**  
B.Tech – Artificial Intelligence and Machine Learning  
VIT Bhopal University | Reg. No: 23BAI10630  
Course: Computer Vision | BYOP Capstone, April 2026

---

## 📄 License

This project is released under the MIT License. The PlantVillage dataset is subject to its own terms — see the [Kaggle dataset page](https://www.kaggle.com/datasets/emmarex/plantdisease) for details.
