# ============================================================
# EDGE MED - MAMMOGRAPHY MODALITY
# MONAI + DenseNet121
# Full Training + Validation + Testing + Graphs + ONNX Export
# ============================================================

import os
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)
from torch.utils.data import DataLoader

from monai.data import Dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityd,
    Resized,
    RepeatChanneld,
    RandFlipd,
    RandRotate90d,
    RandAdjustContrastd,
    EnsureTyped,
)
from monai.networks.nets import DenseNet121


# ============================================================
# 1. CONFIGURATION
# ============================================================
# IMPORTANT:
# Replace this with the actual folder on YOUR computer.
# Expected structure:
# CLAHE_images/
#   benign/
#   malignant/
#   normal/
#
# Do not use your friend's C:/Users/DELL/... path unless the
# dataset really exists at that location on your computer.

DATA_ROOT = r"C:\PATH\TO\YOUR\CLAHE_images"

CLASS_NAMES = ["benign", "malignant", "normal"]

# Full training configuration
QUICK_TEST_MODE = False

CONFIG = {
    "data_root": DATA_ROOT,
    "img_size": 96 if QUICK_TEST_MODE else 224,
    "batch_size": 16 if QUICK_TEST_MODE else 64,
    "epochs": 10 if QUICK_TEST_MODE else 25,
    "max_samples_per_class": 20 if QUICK_TEST_MODE else None,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "val_split": 0.15,
    "test_split": 0.15,
    "num_workers": 0,
    "seed": 42,
    # Outputs are created relative to the directory from which
    # you launch this script. Prefer running it from the
    # mammography project folder.
    "checkpoint_dir": "./checkpoints",
    "onnx_export_path": "./checkpoints/mammography_densenet121.onnx",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


# ============================================================
# 2. SETUP OUTPUTS AND RANDOM SEED
# ============================================================

OUTPUT_DIR = Path(CONFIG["checkpoint_dir"])
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(CONFIG["device"])


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Improve reproducibility. This may reduce training speed.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(CONFIG["seed"])

print("=" * 70)
print("EDGE MED - MAMMOGRAPHY TRAINING")
print("=" * 70)
print(f"Dataset: {CONFIG['data_root']}")
print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Image size: {CONFIG['img_size']} x {CONFIG['img_size']}")
print(f"Batch size: {CONFIG['batch_size']}")
print(f"Epochs: {CONFIG['epochs']}")
print(f"Quick test mode: {QUICK_TEST_MODE}")
print("=" * 70)


# ============================================================
# 3. BUILD DATA LIST
# ============================================================

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def build_data_list():
    data = []
    root = Path(CONFIG["data_root"])

    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}\n"
            "Edit DATA_ROOT near the top of this script."
        )

    print("\nScanning dataset...")
    for class_index, class_name in enumerate(CLASS_NAMES):
        class_dir = root / class_name
        if not class_dir.is_dir():
            print(f"WARNING: Class folder not found: {class_dir}")
            continue

        files = sorted(
            file_path for file_path in class_dir.iterdir()
            if file_path.is_file()
            and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        if CONFIG["max_samples_per_class"] is not None:
            # Deterministically select a subset for quick smoke tests.
            files = files[:CONFIG["max_samples_per_class"]]

        print(f"{class_name}: {len(files)} images")
        data.extend(
            {"image": str(file_path), "label": class_index}
            for file_path in files
        )

    missing = [name for name in CLASS_NAMES if not (root / name).is_dir()]
    if missing:
        raise RuntimeError(
            f"Missing class folders: {missing}. "
            f"Expected {CLASS_NAMES} under {root}"
        )

    counts = [sum(item["label"] == i for item in data) for i in range(len(CLASS_NAMES))]
    if any(count == 0 for count in counts):
        raise RuntimeError(
            f"At least one class has no supported images. Counts: {dict(zip(CLASS_NAMES, counts))}"
        )

    return data


all_data = build_data_list()
all_labels = [item["label"] for item in all_data]

print("\n" + "=" * 70)
print("DATASET SUMMARY")
print("=" * 70)
print(f"Total images: {len(all_data)}")
for i, class_name in enumerate(CLASS_NAMES):
    print(f"{class_name}: {all_labels.count(i)}")


# ============================================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# ============================================================
# This script expects class folders, not pre-made train/val/test
# folders. If images from the same patient or study occur more
# than once, split by patient/study instead to prevent leakage.

train_data, temp_data = train_test_split(
    all_data,
    test_size=CONFIG["val_split"] + CONFIG["test_split"],
    stratify=all_labels,
    random_state=CONFIG["seed"],
)

temp_labels = [item["label"] for item in temp_data]
relative_test_size = CONFIG["test_split"] / (
    CONFIG["val_split"] + CONFIG["test_split"]
)

val_data, test_data = train_test_split(
    temp_data,
    test_size=relative_test_size,
    stratify=temp_labels,
    random_state=CONFIG["seed"],
)

print("\n" + "=" * 70)
print("DATA SPLIT")
print("=" * 70)
print(f"Training images:   {len(train_data)}")
print(f"Validation images: {len(val_data)}")
print(f"Testing images:    {len(test_data)}")
print(
    "Split ratio: "
    f"{len(train_data) / len(all_data) * 100:.2f}% / "
    f"{len(val_data) / len(all_data) * 100:.2f}% / "
    f"{len(test_data) / len(all_data) * 100:.2f}%"
)


def print_class_distribution(data, name):
    labels = [item["label"] for item in data]
    print(f"\n{name} class distribution:")
    for i, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_name}: {labels.count(i)}")


print_class_distribution(train_data, "Training")
print_class_distribution(val_data, "Validation")
print_class_distribution(test_data, "Testing")

split_information = {
    "total_images": len(all_data),
    "train_images": len(train_data),
    "validation_images": len(val_data),
    "test_images": len(test_data),
    "train_percentage": len(train_data) / len(all_data) * 100,
    "validation_percentage": len(val_data) / len(all_data) * 100,
    "test_percentage": len(test_data) / len(all_data) * 100,
    "classes": CLASS_NAMES,
    "seed": CONFIG["seed"],
    "quick_test_mode": QUICK_TEST_MODE,
    "image_size": CONFIG["img_size"],
}

with open(OUTPUT_DIR / "mammography_data_split.json", "w", encoding="utf-8") as f:
    json.dump(split_information, f, indent=4)


# ============================================================
# 5. MONAI TRANSFORMS
# ============================================================
train_transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    ScaleIntensityd(keys=["image"]),
    Resized(
        keys=["image"],
        spatial_size=(CONFIG["img_size"], CONFIG["img_size"]),
    ),
    RepeatChanneld(keys=["image"], repeats=3),
    RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
    RandRotate90d(keys=["image"], prob=0.5),
    RandAdjustContrastd(keys=["image"], prob=0.3),
    EnsureTyped(keys=["image"], dtype=torch.float32),
])

val_test_transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    ScaleIntensityd(keys=["image"]),
    Resized(
        keys=["image"],
        spatial_size=(CONFIG["img_size"], CONFIG["img_size"]),
    ),
    RepeatChanneld(keys=["image"], repeats=3),
    EnsureTyped(keys=["image"], dtype=torch.float32),
])


# ============================================================
# 6. DATASETS AND DATALOADERS
# ============================================================
train_dataset = Dataset(data=train_data, transform=train_transforms)
val_dataset = Dataset(data=val_data, transform=val_test_transforms)
test_dataset = Dataset(data=test_data, transform=val_test_transforms)

train_loader = DataLoader(
    train_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=True,
    num_workers=CONFIG["num_workers"],
    pin_memory=torch.cuda.is_available(),
)
val_loader = DataLoader(
    val_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=False,
    num_workers=CONFIG["num_workers"],
    pin_memory=torch.cuda.is_available(),
)
test_loader = DataLoader(
    test_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=False,
    num_workers=CONFIG["num_workers"],
    pin_memory=torch.cuda.is_available(),
)


# ============================================================
# 7. MODEL, LOSS, OPTIMIZER, SCHEDULER
# ============================================================
print("\nCreating DenseNet121...")
model = DenseNet121(
    spatial_dims=2,
    in_channels=3,
    out_channels=len(CLASS_NAMES),
    pretrained=True,
).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(
    model.parameters(),
    lr=CONFIG["lr"],
    weight_decay=CONFIG["weight_decay"],
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=CONFIG["epochs"],
)

print(f"Model: {model.__class__.__name__}")
print(f"Classes in output order: {CLASS_NAMES}")
print(f"Input shape: 3 x {CONFIG['img_size']} x {CONFIG['img_size']}")


# ============================================================
# 8. EPOCH RUNNER AND METRICS
# ============================================================
def run_epoch(model, loader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0.0
    all_labels, all_predictions, all_probabilities = [], [], []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, dtype=torch.long, non_blocking=True)

        if is_training:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                outputs = model(images)
                loss = criterion(outputs, labels)

        probabilities = torch.softmax(outputs, dim=1)
        predictions = torch.argmax(probabilities, dim=1)

        total_loss += loss.item() * images.size(0)
        all_labels.extend(labels.detach().cpu().numpy())
        all_predictions.extend(predictions.detach().cpu().numpy())
        all_probabilities.extend(probabilities.detach().cpu().numpy())

    y_true = np.asarray(all_labels)
    y_pred = np.asarray(all_predictions)
    y_prob = np.asarray(all_probabilities)

    average_loss = total_loss / max(len(loader.dataset), 1)
    try:
        auc = roc_auc_score(
            y_true,
            y_prob,
            labels=list(range(len(CLASS_NAMES))),
            multi_class="ovr",
            average="macro",
        )
    except ValueError:
        auc = float("nan")

    return {
        "loss": float(average_loss),
        "acc": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc": float(auc),
    }


# ============================================================
# 9. TRAINING LOOP AND CHECKPOINT
# ============================================================
history = []
best_val_f1 = -1.0
best_model_path = OUTPUT_DIR / "best_model.pt"

print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)

for epoch in range(1, CONFIG["epochs"] + 1):
    print(f"\nEpoch {epoch}/{CONFIG['epochs']}")

    train_metrics = run_epoch(
        model, train_loader, criterion, DEVICE, optimizer=optimizer
    )
    val_metrics = run_epoch(
        model, val_loader, criterion, DEVICE, optimizer=None
    )
    scheduler.step()
    current_lr = optimizer.param_groups[0]["lr"]

    history.append({
        "epoch": epoch,
        "train": train_metrics,
        "val": val_metrics,
        "learning_rate": current_lr,
    })

    for split_name, metrics in (("Train", train_metrics), ("Validation", val_metrics)):
        print(
            f"{split_name}: loss={metrics['loss']:.4f}, "
            f"accuracy={metrics['acc']:.4f}, "
            f"precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}, AUC={metrics['auc']:.4f}"
        )
    print(f"Learning rate: {current_lr:.8f}")

    if val_metrics["f1"] > best_val_f1:
        best_val_f1 = val_metrics["f1"]
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_f1": best_val_f1,
            "class_names": CLASS_NAMES,
            "img_size": CONFIG["img_size"],
            "architecture": "MONAI DenseNet121",
        }, best_model_path)
        print(f"*** Best model saved: {best_model_path} ***")

with open(OUTPUT_DIR / "history.json", "w", encoding="utf-8") as f:
    json.dump(history, f, indent=4)


# ============================================================
# 10. TRAINING GRAPHS
# ============================================================
def save_training_graphs(history, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [item["epoch"] for item in history]

    for metric, title, filename in [
        ("acc", "Training and Validation Accuracy", "mammography_accuracy.png"),
        ("loss", "Training and Validation Loss", "mammography_loss.png"),
        ("f1", "Training and Validation F1 Score", "mammography_f1.png"),
        ("auc", "Training and Validation AUC", "mammography_auc.png"),
    ]:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, [item["train"][metric] for item in history], marker="o", label="Training")
        plt.plot(epochs, [item["val"][metric] for item in history], marker="o", label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(metric.upper() if metric != "acc" else "Accuracy")
        plt.title(f"Mammography {title}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=300)
        plt.close()
        print(f"Saved graph: {output_dir / filename}")


save_training_graphs(history, OUTPUT_DIR)


# ============================================================
# 11. LOAD BEST CHECKPOINT
# ============================================================
print("\nLoading best model...")
checkpoint = torch.load(best_model_path, map_location=DEVICE, weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print(f"Best epoch: {checkpoint['epoch']}")
print(f"Best validation F1: {checkpoint['val_f1']:.4f}")


# ============================================================
# 12. FINAL TEST EVALUATION
# ============================================================
test_metrics = run_epoch(model, test_loader, criterion, DEVICE)
print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)
for name, value in test_metrics.items():
    print(f"{name}: {value:.4f}")

with open(OUTPUT_DIR / "mammography_test_metrics.json", "w", encoding="utf-8") as f:
    json.dump(test_metrics, f, indent=4)


def get_test_predictions(model, loader, device):
    model.eval()
    all_labels, all_predictions, all_probabilities = [], [], []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, dtype=torch.long, non_blocking=True)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    return np.asarray(all_labels), np.asarray(all_predictions), np.asarray(all_probabilities)


test_labels, test_predictions, test_probabilities = get_test_predictions(
    model, test_loader, DEVICE
)


# ============================================================
# 13. CONFUSION MATRIX AND CLASSIFICATION REPORT
# ============================================================
cm = confusion_matrix(
    test_labels,
    test_predictions,
    labels=list(range(len(CLASS_NAMES))),
)
print("\nConfusion matrix (rows=true, columns=predicted):")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
fig, ax = plt.subplots(figsize=(8, 7))
disp.plot(ax=ax, cmap="Blues", values_format="d")
plt.title("Mammography Test Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "mammography_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

report = classification_report(
    test_labels,
    test_predictions,
    labels=list(range(len(CLASS_NAMES))),
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0,
)
print("\nClassification report:")
print(report)

with open(OUTPUT_DIR / "mammography_classification_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

np.savez(
    OUTPUT_DIR / "mammography_test_predictions.npz",
    true_labels=test_labels,
    predictions=test_predictions,
    probabilities=test_probabilities,
)

per_class_results = {}
for class_index, class_name in enumerate(CLASS_NAMES):
    mask = test_labels == class_index
    count = int(mask.sum())
    per_class_results[class_name] = {
        "test_samples": count,
        "accuracy": float(np.mean(test_predictions[mask] == class_index)) if count else 0.0,
    }

with open(OUTPUT_DIR / "mammography_per_class_results.json", "w", encoding="utf-8") as f:
    json.dump(per_class_results, f, indent=4)


# ============================================================
# 14. EXPORT BEST MODEL TO ONNX
# ============================================================
print("\nExporting best model to ONNX...")
onnx_path = Path(CONFIG["onnx_export_path"])
onnx_path.parent.mkdir(parents=True, exist_ok=True)

dummy_input = torch.randn(
    1, 3, CONFIG["img_size"], CONFIG["img_size"], device=DEVICE
)
model.eval()

torch.onnx.export(
    model,
    dummy_input,
    str(onnx_path),
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    opset_version=17,
)

print(f"ONNX model saved to: {onnx_path}")


# ============================================================
# 15. SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("MAMMOGRAPHY TRAINING COMPLETED")
print("=" * 70)
print(f"Total images: {len(all_data)}")
print(f"Training: {len(train_data)} | Validation: {len(val_data)} | Testing: {len(test_data)}")
print(f"Best validation F1: {best_val_f1:.4f}")
print(f"Test accuracy: {test_metrics['acc']:.4f}")
print(f"Test macro F1: {test_metrics['f1']:.4f}")
print("\nGenerated files:")
for filename in [
    "best_model.pt",
    "history.json",
    "mammography_data_split.json",
    "mammography_accuracy.png",
    "mammography_loss.png",
    "mammography_f1.png",
    "mammography_auc.png",
    "mammography_confusion_matrix.png",
    "mammography_classification_report.txt",
    "mammography_test_metrics.json",
    "mammography_test_predictions.npz",
    "mammography_per_class_results.json",
]:
    print(f"  - {OUTPUT_DIR / filename}")
print(f"  - {onnx_path}")
print("=" * 70)
