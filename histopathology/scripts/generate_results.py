from pathlib import Path
import csv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import swin_t, Swin_T_Weights
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Run this script from the histopathology folder.
ROOT = Path(".")
TEST_CSV = ROOT / "splits" / "test.csv"
CHECKPOINT_PATH = ROOT / "checkpoints" / "swin_t_baseline_best.pth"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Normal", "Benign", "Malignant"]
NUM_CLASSES = 3
BATCH_SIZE = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training history copied from the completed run's terminal output.
# This is the recorded five-epoch run, not a new training run.
epochs = np.array([1, 2, 3, 4, 5])
train_loss = np.array([0.4274, 0.1843, 0.1346, 0.1134, 0.0993])
val_loss = np.array([0.1406, 0.0914, 0.0845, 0.0706, 0.1287])
train_accuracy = np.array([0.8268, 0.9332, 0.9536, 0.9585, 0.9646]) * 100
val_accuracy = np.array([0.9499, 0.9653, 0.9715, 0.9792, 0.9491]) * 100


class HistopathologyDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data.iloc[idx]["path"]
        label = int(self.data.iloc[idx]["label"])
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, str(image_path)


def save_training_curves():
    # Accuracy graph
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accuracy, marker="o", label="Training accuracy")
    plt.plot(epochs, val_accuracy, marker="o", label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("EdgeMed Swin-T: Training and Validation Accuracy")
    plt.xticks(epochs)
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_validation_accuracy.png", dpi=200)
    plt.close()

    # Loss graph
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker="o", label="Training loss")
    plt.plot(epochs, val_loss, marker="o", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("EdgeMed Swin-T: Training and Validation Loss")
    plt.xticks(epochs)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_validation_loss.png", dpi=200)
    plt.close()

    pd.DataFrame({
        "epoch": epochs,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "train_accuracy": train_accuracy / 100,
        "validation_accuracy": val_accuracy / 100,
    }).to_csv(RESULTS_DIR / "training_history.csv", index=False)


def main():
    if not TEST_CSV.exists():
        raise FileNotFoundError(f"Missing test split: {TEST_CSV}")
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing checkpoint: {CHECKPOINT_PATH}")

    weights = Swin_T_Weights.DEFAULT
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=weights.transforms().mean,
            std=weights.transforms().std,
        ),
    ])

    dataset = HistopathologyDataset(TEST_CSV, transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print("Device:", DEVICE)
    print("Test images:", len(dataset))
    print("Loading saved best checkpoint:", CHECKPOINT_PATH)

    model = swin_t(weights=None)
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    all_labels = []
    all_predictions = []
    all_paths = []

    with torch.no_grad():
        for images, labels, paths in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1).cpu().numpy()
            all_predictions.extend(predictions.tolist())
            all_labels.extend(labels.numpy().tolist())
            all_paths.extend(paths)

    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, average="macro", zero_division=0)
    recall = recall_score(all_labels, all_predictions, average="macro", zero_division=0)
    macro_f1 = f1_score(all_labels, all_predictions, average="macro", zero_division=0)

    report_dict = classification_report(
        all_labels, all_predictions, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0
    )
    report_text = classification_report(
        all_labels, all_predictions, target_names=CLASS_NAMES,
        digits=4, zero_division=0
    )
    cm = confusion_matrix(all_labels, all_predictions, labels=[0, 1, 2])

    # Confusion matrix image
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title("EdgeMed Swin-T: Test Confusion Matrix")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="Actual label",
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", rotation_mode="anchor")
    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "test_confusion_matrix.png", dpi=200)
    plt.close(fig)

    # Per-class metric bar chart
    metric_names = ["precision", "recall", "f1-score"]
    x = np.arange(len(CLASS_NAMES))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9, 5))
    for index, metric in enumerate(metric_names):
        values = [report_dict[name][metric] * 100 for name in CLASS_NAMES]
        ax.bar(x + (index - 1) * width, values, width, label=metric.replace("-", " ").title())
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_title("EdgeMed Swin-T: Test Metrics by Class")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "per_class_metrics.png", dpi=200)
    plt.close(fig)

    # CSV files
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        RESULTS_DIR / "test_confusion_matrix.csv", index_label="Actual_Predicted"
    )
    pd.DataFrame(report_dict).transpose().to_csv(RESULTS_DIR / "classification_report.csv")
    pd.DataFrame({
        "image_path": all_paths,
        "actual_label": [CLASS_NAMES[i] for i in all_labels],
        "predicted_label": [CLASS_NAMES[i] for i in all_predictions],
        "correct": [actual == pred for actual, pred in zip(all_labels, all_predictions)],
    }).to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    with open(RESULTS_DIR / "summary_metrics.txt", "w", encoding="utf-8") as f:
        f.write("EdgeMed Swin-T Test Evaluation\n")
        f.write(f"Device: {DEVICE}\n")
        f.write(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}\n")
        f.write(f"Test samples: {len(dataset)}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Macro precision: {precision:.4f}\n")
        f.write(f"Macro recall: {recall:.4f}\n")
        f.write(f"Macro F1: {macro_f1:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(report_text)
        f.write("\nConfusion matrix (rows=actual, columns=predicted):\n")
        f.write(np.array2string(cm))

    save_training_curves()

    print("\nTest accuracy:", f"{accuracy:.4f}")
    print("Macro precision:", f"{precision:.4f}")
    print("Macro recall:", f"{recall:.4f}")
    print("Macro F1:", f"{macro_f1:.4f}")
    print(f"\nSaved graphs and reports to: {RESULTS_DIR.resolve()}")
    for item in sorted(RESULTS_DIR.iterdir()):
        if item.is_file():
            print(" -", item.name)


if __name__ == "__main__":
    main()
