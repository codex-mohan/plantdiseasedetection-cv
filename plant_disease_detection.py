# %% [markdown]
# # 🌿 Plant Leaf Disease Detection using Transfer Learning
# **Course:** Computer Vision | **Project:** BYOP Capstone
# **Author:** Mohana Krishna | **Reg No:** 23BAI10630 | VIT Bhopal
#
# This notebook implements a deep learning pipeline to classify plant leaf diseases
# using a fine-tuned EfficientNetB0 pretrained on ImageNet. The model is evaluated
# on the PlantVillage dataset (38 disease/healthy classes across 14 crop species).

# %% [markdown]
# ## 1. Environment Setup & Imports

# %%
import os
import time
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_B0_Weights

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    top_k_accuracy_score
)
from sklearn.preprocessing import LabelEncoder

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# %% [markdown]
# ## 2. Dataset Setup
#
# **Dataset:** PlantVillage — publicly available on Kaggle.
#
# **Download instructions:**
# ```bash
# pip install kaggle
# kaggle datasets download -d emmarex/plantdisease
# unzip plantdisease.zip -d ./data/
# ```
# Expected structure:
# ```
# data/PlantVillage/
# ├── Apple___Apple_scab/
# ├── Apple___Black_rot/
# ├── ...
# └── Tomato___healthy/
# ```
#
# If you already have the dataset locally, set DATA_DIR accordingly.

# %%
# ─────────────────────────────────────────────
#  Configuration — adjust paths as needed
# ─────────────────────────────────────────────
DATA_DIR    = Path("data/PlantVillage")   # Root folder of the dataset
OUTPUT_DIR  = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

IMG_SIZE    = 224        # EfficientNet-B0 native resolution
BATCH_SIZE  = 32
NUM_EPOCHS  = 15
LR          = 1e-3       # Initial learning rate (head only)
FINE_LR     = 1e-4       # Learning rate for full fine-tune phase
FINE_EPOCH  = 5          # Epochs of full fine-tuning after head training
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.10
NUM_WORKERS = 4

# ─────────────────────────────────────────────
#  Transforms
# ─────────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3,
                           saturation=0.2, hue=0.05),
    transforms.RandomRotation(30),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

eval_transforms = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.14)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# %% [markdown]
# ### Load and Split the Dataset

# %%
# Full dataset with train transforms (we'll swap for val/test later)
full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transforms)
class_names  = full_dataset.classes
NUM_CLASSES  = len(class_names)
print(f"Total images : {len(full_dataset)}")
print(f"Total classes: {NUM_CLASSES}")
print(f"Sample classes: {class_names[:5]} ...")

# Deterministic split
n_total = len(full_dataset)
n_test  = int(n_total * TEST_SPLIT)
n_val   = int(n_total * VAL_SPLIT)
n_train = n_total - n_val - n_test

train_ds, val_ds, test_ds = random_split(
    full_dataset, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(SEED)
)

# Override transforms for val/test (no augmentation)
val_ds.dataset  = datasets.ImageFolder(DATA_DIR, transform=eval_transforms)
test_ds.dataset = datasets.ImageFolder(DATA_DIR, transform=eval_transforms)

print(f"\nSplit sizes — Train: {n_train} | Val: {n_val} | Test: {n_test}")

# DataLoaders
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# %% [markdown]
# ### Visualise Sample Images

# %%
def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)

def show_samples(loader, class_names, n=16, title="Sample Images"):
    images, labels = next(iter(loader))
    images = images[:n]
    labels = labels[:n]

    cols = 4
    rows = n // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 3.5))
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.01)

    for i, ax in enumerate(axes.flat):
        img = denormalize(images[i]).permute(1, 2, 0).numpy()
        ax.imshow(img)
        label = class_names[labels[i]].replace("___", "\n").replace("_", " ")
        ax.set_title(label, fontsize=7)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sample_images.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved → outputs/sample_images.png")

show_samples(train_loader, class_names, title="PlantVillage — Training Samples")

# %% [markdown]
# ### Class Distribution

# %%
from collections import Counter

all_labels = [label for _, label in full_dataset.samples]
counts = Counter(all_labels)
sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)

fig, ax = plt.subplots(figsize=(18, 5))
xs  = [class_names[c].split("___")[-1].replace("_", " ") for c, _ in sorted_counts]
ys  = [cnt for _, cnt in sorted_counts]
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(xs)))

bars = ax.bar(range(len(xs)), ys, color=colors, edgecolor='white', linewidth=0.5)
ax.set_xticks(range(len(xs)))
ax.set_xticklabels(xs, rotation=75, ha='right', fontsize=6.5)
ax.set_ylabel("Image Count", fontweight='bold')
ax.set_title("Class Distribution — PlantVillage Dataset", fontweight='bold', fontsize=13)
ax.axhline(np.mean(ys), color='steelblue', linestyle='--', linewidth=1.5,
           label=f'Mean: {np.mean(ys):.0f}')
ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved → outputs/class_distribution.png")

# %% [markdown]
# ## 3. Model Architecture — EfficientNetB0 with Custom Head
#
# We use a two-phase training strategy:
# - **Phase 1**: Freeze backbone, train only the classification head (fast convergence)
# - **Phase 2**: Unfreeze all layers and fine-tune end-to-end with a lower LR

# %%
def build_model(num_classes: int, freeze_backbone: bool = True):
    """EfficientNet-B0 with custom classification head."""
    model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Freeze backbone
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace classifier
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes),
    )

    return model

model = build_model(NUM_CLASSES, freeze_backbone=True).to(DEVICE)

# Parameter count
total_params    = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters     : {total_params:,}")
print(f"Trainable parameters : {trainable_params:,}")
print(f"Frozen parameters    : {total_params - trainable_params:,}")

# %% [markdown]
# ## 4. Training

# %%
def train_epoch(model, loader, criterion, optimizer, scaler=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(imgs)
                loss    = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(imgs)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        outputs = model(imgs)
        loss    = criterion(outputs, labels)

        total_loss += loss.item() * imgs.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


def run_training(model, train_loader, val_loader,
                 num_epochs, lr, label="Phase"):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    scaler    = torch.cuda.amp.GradScaler() if DEVICE.type == "cuda" else None

    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  []}
    best_val_acc  = 0.0
    best_ckpt     = OUTPUT_DIR / "best_model.pth"

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, scaler)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        is_best = vl_acc > best_val_acc
        if is_best:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), best_ckpt)

        elapsed = time.time() - t0
        marker  = " ✓ [BEST]" if is_best else ""
        print(f"[{label}] Epoch {epoch:02d}/{num_epochs} | "
              f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
              f"Val Loss: {vl_loss:.4f} Acc: {vl_acc:.4f} | "
              f"{elapsed:.1f}s{marker}")

    print(f"\nBest val accuracy ({label}): {best_val_acc:.4f}")
    return history, best_ckpt


# ─── Phase 1: Head-only training ───────────────────────────────────────────
print("=" * 70)
print("PHASE 1: Training classification head (backbone frozen)")
print("=" * 70)
history_p1, ckpt = run_training(
    model, train_loader, val_loader,
    num_epochs=NUM_EPOCHS, lr=LR, label="P1"
)

# ─── Phase 2: Full fine-tuning ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("PHASE 2: Full fine-tuning (all layers unfrozen)")
print("=" * 70)
model.load_state_dict(torch.load(ckpt, map_location=DEVICE))  # start from best P1 ckpt
for param in model.parameters():                              # unfreeze everything
    param.requires_grad = True

history_p2, ckpt = run_training(
    model, train_loader, val_loader,
    num_epochs=FINE_EPOCH, lr=FINE_LR, label="P2"
)

# %% [markdown]
# ### Training Curves

# %%
def plot_history(h1, h2, save_path):
    epochs_p1 = range(1, len(h1["train_acc"]) + 1)
    epochs_p2 = range(len(h1["train_acc"]) + 1,
                      len(h1["train_acc"]) + len(h2["train_acc"]) + 1)

    all_train_acc = h1["train_acc"] + h2["train_acc"]
    all_val_acc   = h1["val_acc"]   + h2["val_acc"]
    all_train_loss= h1["train_loss"]+ h2["train_loss"]
    all_val_loss  = h1["val_loss"]  + h2["val_loss"]
    all_epochs    = list(range(1, len(all_train_acc) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    split_e   = len(h1["train_acc"])

    for ax, train_vals, val_vals, title, ylabel in zip(
        axes,
        [all_train_acc, all_train_loss],
        [all_val_acc,   all_val_loss],
        ["Model Accuracy", "Model Loss"],
        ["Accuracy", "Loss"]
    ):
        ax.plot(all_epochs, train_vals, label="Train", color="#2196F3", linewidth=2)
        ax.plot(all_epochs, val_vals,   label="Validation", color="#FF5722",
                linewidth=2, linestyle="--")
        ax.axvline(split_e + 0.5, color='gray', linestyle=':', linewidth=1.5,
                   label="Fine-tune starts")
        ax.set_xlabel("Epoch", fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')
        ax.set_title(title, fontweight='bold', fontsize=13)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("EfficientNetB0 — Training History (Phase 1 + Phase 2)",
                 fontweight='bold', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved → {save_path}")

plot_history(history_p1, history_p2, OUTPUT_DIR / "training_curves.png")

# %% [markdown]
# ## 5. Final Evaluation on Test Set

# %%
# Load best checkpoint
model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
model.eval()

all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs   = imgs.to(DEVICE)
        logits = model(imgs)
        probs  = torch.softmax(logits, dim=1)
        preds  = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs  = np.array(all_probs)

# Metrics
test_acc = accuracy_score(all_labels, all_preds)
top5_acc = top_k_accuracy_score(all_labels, all_probs, k=5)

print("=" * 50)
print(f"  Test Accuracy (Top-1) : {test_acc * 100:.2f}%")
print(f"  Test Accuracy (Top-5) : {top5_acc * 100:.2f}%")
print("=" * 50)

# Per-class report (truncated for display)
print("\nClassification Report (first 10 classes):")
short_names = [c.replace("___", " - ").replace("_", " ") for c in class_names]
report = classification_report(all_labels, all_preds,
                                target_names=short_names, digits=3)
print(report)

# Save full report
with open(OUTPUT_DIR / "classification_report.txt", "w") as f:
    f.write(f"Test Accuracy (Top-1): {test_acc * 100:.2f}%\n")
    f.write(f"Test Accuracy (Top-5): {top5_acc * 100:.2f}%\n\n")
    f.write(report)
print("Saved → outputs/classification_report.txt")

# %% [markdown]
# ### Confusion Matrix

# %%
cm   = confusion_matrix(all_labels, all_preds)
norm_cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

short_labels = [c.split("___")[-1].replace("_", " ")[:18] for c in class_names]

fig, ax = plt.subplots(figsize=(20, 18))
sns.heatmap(norm_cm, annot=False, fmt=".2f",
            xticklabels=short_labels, yticklabels=short_labels,
            cmap="Blues", linewidths=0.3, linecolor='white',
            vmin=0, vmax=1, ax=ax)
ax.set_xlabel("Predicted Label", fontweight='bold', fontsize=11)
ax.set_ylabel("True Label",      fontweight='bold', fontsize=11)
ax.set_title("Normalised Confusion Matrix — Test Set",
             fontweight='bold', fontsize=14)
ax.tick_params(axis='x', rotation=75, labelsize=7)
ax.tick_params(axis='y', rotation=0,  labelsize=7)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved → outputs/confusion_matrix.png")

# %% [markdown]
# ### Per-Class Accuracy Bar Chart

# %%
per_class_acc = norm_cm.diagonal()
sorted_idx    = np.argsort(per_class_acc)

fig, ax = plt.subplots(figsize=(10, 14))
colors  = ["#D32F2F" if acc < 0.80 else
           "#FFA000" if acc < 0.90 else "#388E3C"
           for acc in per_class_acc[sorted_idx]]

ax.barh(range(NUM_CLASSES), per_class_acc[sorted_idx] * 100,
        color=colors, edgecolor='white', linewidth=0.5)
ax.set_yticks(range(NUM_CLASSES))
ax.set_yticklabels([short_labels[i] for i in sorted_idx], fontsize=8)
ax.set_xlabel("Accuracy (%)", fontweight='bold')
ax.set_title("Per-Class Test Accuracy", fontweight='bold', fontsize=13)
ax.axvline(90, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax.set_xlim(0, 105)

red_patch   = mpatches.Patch(color='#D32F2F', label='< 80%')
amber_patch = mpatches.Patch(color='#FFA000', label='80–90%')
green_patch = mpatches.Patch(color='#388E3C', label='≥ 90%')
ax.legend(handles=[red_patch, amber_patch, green_patch],
          loc='lower right', fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "per_class_accuracy.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved → outputs/per_class_accuracy.png")

# %% [markdown]
# ### Qualitative Predictions — Correct vs Incorrect

# %%
@torch.no_grad()
def show_predictions(model, loader, class_names, n=12, title="Predictions"):
    images, labels = next(iter(loader))
    images_dev = images.to(DEVICE)
    outputs    = model(images_dev)
    probs      = torch.softmax(outputs, dim=1)
    preds      = outputs.argmax(dim=1).cpu()
    confs      = probs.max(dim=1).values.cpu()

    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 3.5))
    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.01)

    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis('off'); continue
        img   = denormalize(images[i]).permute(1, 2, 0).numpy()
        pred  = preds[i].item()
        gt    = labels[i].item()
        conf  = confs[i].item()
        color = "green" if pred == gt else "red"

        ax.imshow(img)
        pred_name = class_names[pred].split("___")[-1].replace("_", " ")
        gt_name   = class_names[gt].split("___")[-1].replace("_", " ")
        ax.set_title(f"Pred: {pred_name}\n({conf*100:.1f}%)\nGT: {gt_name}",
                     fontsize=7, color=color)
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "predictions.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved → outputs/predictions.png")

show_predictions(model, test_loader, class_names, n=12,
                 title="Sample Predictions (Green = Correct, Red = Incorrect)")

# %% [markdown]
# ## 6. Inference — Single Image

# %%
def predict_single(image_path: str, model, class_names, transform):
    """Run inference on a single image and return top-5 predictions."""
    img   = Image.open(image_path).convert("RGB")
    inp   = transform(img).unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = model(inp)
        probs  = torch.softmax(logits, dim=1)[0]

    top5_probs, top5_idx = probs.topk(5)

    print(f"\nPredictions for: {Path(image_path).name}")
    print("-" * 50)
    for rank, (prob, idx) in enumerate(zip(top5_probs, top5_idx), 1):
        label = class_names[idx].replace("___", " — ").replace("_", " ")
        print(f"  Top-{rank}: {label:<40} {prob.item()*100:6.2f}%")

    return class_names[top5_idx[0]], top5_probs[0].item()

# Example usage (replace path with your test image):
# predicted_class, confidence = predict_single(
#     "path/to/leaf_image.jpg", model, class_names, eval_transforms
# )

# %% [markdown]
# ## 7. Save Final Model

# %%
torch.save({
    "model_state_dict" : model.state_dict(),
    "class_names"      : class_names,
    "num_classes"      : NUM_CLASSES,
    "img_size"         : IMG_SIZE,
    "test_accuracy"    : test_acc,
    "top5_accuracy"    : top5_acc,
    "architecture"     : "efficientnet_b0",
}, OUTPUT_DIR / "plant_disease_model_final.pth")

print("Final model saved → outputs/plant_disease_model_final.pth")
print(f"\n{'='*60}")
print(f"  FINAL RESULTS SUMMARY")
print(f"{'='*60}")
print(f"  Architecture : EfficientNetB0 (pretrained ImageNet)")
print(f"  Dataset      : PlantVillage ({NUM_CLASSES} classes)")
print(f"  Test Top-1   : {test_acc * 100:.2f}%")
print(f"  Test Top-5   : {top5_acc * 100:.2f}%")
print(f"  Checkpoint   : outputs/plant_disease_model_final.pth")
print(f"{'='*60}")
