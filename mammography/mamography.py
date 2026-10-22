# ============================================================
# EDGE MED - MAMMOGRAPHY MODALITY
# MONAI + DenseNet121
# Complete Training + Validation + Testing + Graphs
# + Confusion Matrix + Classification Report + ONNX Export
# ============================================================

import os
import json
import random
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
    ConfusionMatrixDisplay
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
    EnsureTyped
)

from monai.networks.nets import DenseNet121


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_ROOT = (
    "C:/Users/DELL/Desktop/dhakshita/7th SEM/"
    "Edge Med/mamography/archive (2)/CLAHE_images"
)

CLASS_NAMES = [
    "benign",
    "malignant",
    "normal"
]

QUICK_TEST_MODE = True


CONFIG = {
    "data_root": DATA_ROOT,

    # 224 for complete training
    # 96 only for quick testing
    "img_size": 96 if QUICK_TEST_MODE else 224,

    # Batch size
    "batch_size": 16 if QUICK_TEST_MODE else 64,

    # Epochs
    "epochs": 10 if QUICK_TEST_MODE else 25,

    # Number of images per class for quick testing
    "max_samples_per_class": 20 if QUICK_TEST_MODE else None,

    # Learning rate
    "lr": 3e-4,

    # AdamW weight decay
    "weight_decay": 1e-4,

    # Validation split
    "val_split": 0.15,

    # Test split
    "test_split": 0.15,

    # Workers
    "num_workers": 0,

    # Random seed
    "seed": 42,

    # Checkpoint directory
    "checkpoint_dir": "./checkpoints",

    # ONNX output
    "onnx_export_path":
        "./checkpoints/mammography_densenet121.onnx",

    # CUDA if available
    "device":
        "cuda" if torch.cuda.is_available() else "cpu",
}


# ============================================================
# 2. CREATE CHECKPOINT DIRECTORY
# ============================================================

os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)


# ============================================================
# 3. RANDOM SEED
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Makes results more reproducible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(CONFIG["seed"])


# ============================================================
# 4. PRINT DEVICE
# ============================================================

DEVICE = torch.device(CONFIG["device"])

print("=" * 70)
print("EDGE MED - MAMMOGRAPHY TRAINING")
print("=" * 70)

print(f"Device: {DEVICE}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print(f"Image size: {CONFIG['img_size']} x {CONFIG['img_size']}")
print(f"Batch size: {CONFIG['batch_size']}")
print(f"Epochs: {CONFIG['epochs']}")
print("=" * 70)


# ============================================================
# 5. BUILD DATA LIST
# ============================================================

def build_data_list():

    data = []

    print("\nScanning dataset...")

    for class_index, class_name in enumerate(CLASS_NAMES):

        class_dir = os.path.join(
            CONFIG["data_root"],
            class_name
        )

        if not os.path.exists(class_dir):

            print(
                f"WARNING: Class folder not found: "
                f"{class_dir}"
            )

            continue

        files = []

        for file_name in os.listdir(class_dir):

            file_path = os.path.join(
                class_dir,
                file_name
            )

            if not os.path.isfile(file_path):
                continue

            extension = os.path.splitext(
                file_name
            )[1].lower()

            if extension in [
                ".png",
                ".jpg",
                ".jpeg"
            ]:
                files.append(file_path)

        # Sort files for reproducibility
        files = sorted(files)

        # Quick testing
        if CONFIG["max_samples_per_class"] is not None:

            files = files[
                :CONFIG["max_samples_per_class"]
            ]

        print(
            f"{class_name}: {len(files)} images"
        )

        for file_path in files:

            data.append({
                "image": file_path,
                "label": class_index
            })

    return data


# ============================================================
# 6. LOAD DATA
# ============================================================

all_data = build_data_list()

if len(all_data) == 0:

    raise RuntimeError(
        "No images found. Check DATA_ROOT and class folders."
    )


# ============================================================
# 7. DISPLAY TOTAL DATASET
# ============================================================

all_labels = [
    item["label"]
    for item in all_data
]

print("\n" + "=" * 70)
print("DATASET SUMMARY")
print("=" * 70)

print(f"Total images: {len(all_data)}")

for class_index, class_name in enumerate(CLASS_NAMES):

    count = all_labels.count(class_index)

    print(
        f"{class_name}: {count}"
    )


# ============================================================
# 8. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train_data, temp_data = train_test_split(
    all_data,
    test_size=(
        CONFIG["val_split"] +
        CONFIG["test_split"]
    ),
    stratify=all_labels,
    random_state=CONFIG["seed"]
)


temp_labels = [
    item["label"]
    for item in temp_data
]


relative_test_size = (
    CONFIG["test_split"] /
    (
        CONFIG["val_split"] +
        CONFIG["test_split"]
    )
)


val_data, test_data = train_test_split(
    temp_data,
    test_size=relative_test_size,
    stratify=temp_labels,
    random_state=CONFIG["seed"]
)


print("\n" + "=" * 70)
print("DATA SPLIT")
print("=" * 70)

print(f"Training images:   {len(train_data)}")
print(f"Validation images: {len(val_data)}")
print(f"Testing images:    {len(test_data)}")

print(
    f"\nSplit ratio: "
    f"{len(train_data) / len(all_data) * 100:.2f}% / "
    f"{len(val_data) / len(all_data) * 100:.2f}% / "
    f"{len(test_data) / len(all_data) * 100:.2f}%"
)


# ============================================================
# 9. PRINT CLASS DISTRIBUTION
# ============================================================

def print_class_distribution(
    data,
    name
):

    labels = [
        item["label"]
        for item in data
    ]

    print(f"\n{name} class distribution:")

    for index, class_name in enumerate(CLASS_NAMES):

        count = labels.count(index)

        print(
            f"  {class_name}: {count}"
        )


print_class_distribution(
    train_data,
    "Training"
)

print_class_distribution(
    val_data,
    "Validation"
)

print_class_distribution(
    test_data,
    "Testing"
)


# ============================================================
# 10. SAVE DATA SPLIT INFORMATION
# ============================================================

split_information = {

    "total_images": len(all_data),

    "train_images": len(train_data),

    "validation_images": len(val_data),

    "test_images": len(test_data),

    "train_percentage":
        len(train_data) / len(all_data) * 100,

    "validation_percentage":
        len(val_data) / len(all_data) * 100,

    "test_percentage":
        len(test_data) / len(all_data) * 100,

    "classes": CLASS_NAMES
}


with open(
    os.path.join(
        CONFIG["checkpoint_dir"],
        "mammography_data_split.json"
    ),
    "w"
) as f:

    json.dump(
        split_information,
        f,
        indent=4
    )


# ============================================================
# 11. TRAINING TRANSFORMS
# ============================================================

train_transforms = Compose([

    # Load image
    LoadImaged(
        keys=["image"]
    ),

    # Add channel dimension
    EnsureChannelFirstd(
        keys=["image"]
    ),

    # Scale pixel intensity to 0-1
    ScaleIntensityd(
        keys=["image"]
    ),

    # Resize
    Resized(
        keys=["image"],
        spatial_size=(
            CONFIG["img_size"],
            CONFIG["img_size"]
        )
    ),

    # Convert grayscale to 3 channels
    RepeatChanneld(
        keys=["image"],
        repeats=3
    ),

    # Random horizontal/vertical flip
    RandFlipd(
        keys=["image"],
        prob=0.5,
        spatial_axis=0
    ),

    # Random rotation
    RandRotate90d(
        keys=["image"],
        prob=0.5
    ),

    # Random contrast adjustment
    RandAdjustContrastd(
        keys=["image"],
        prob=0.3
    ),

    # Convert to float32 tensor
    EnsureTyped(
        keys=["image"],
        dtype=torch.float32
    )
])


# ============================================================
# 12. VALIDATION / TEST TRANSFORMS
# ============================================================

val_test_transforms = Compose([

    # Load image
    LoadImaged(
        keys=["image"]
    ),

    # Add channel
    EnsureChannelFirstd(
        keys=["image"]
    ),

    # Scale intensity
    ScaleIntensityd(
        keys=["image"]
    ),

    # Resize
    Resized(
        keys=["image"],
        spatial_size=(
            CONFIG["img_size"],
            CONFIG["img_size"]
        )
    ),

    # Grayscale -> 3 channels
    RepeatChanneld(
        keys=["image"],
        repeats=3
    ),

    # Float32
    EnsureTyped(
        keys=["image"],
        dtype=torch.float32
    )
])


# ============================================================
# 13. CREATE MONAI DATASETS
# ============================================================

train_dataset = Dataset(
    data=train_data,
    transform=train_transforms
)

val_dataset = Dataset(
    data=val_data,
    transform=val_test_transforms
)

test_dataset = Dataset(
    data=test_data,
    transform=val_test_transforms
)


# ============================================================
# 14. CREATE DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=True,
    num_workers=CONFIG["num_workers"],
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=False,
    num_workers=CONFIG["num_workers"],
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=False,
    num_workers=CONFIG["num_workers"],
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# 15. CREATE DENSENET121 MODEL
# ============================================================

print("\nCreating DenseNet121...")

model = DenseNet121(
    spatial_dims=2,
    in_channels=3,
    out_channels=len(CLASS_NAMES),
    pretrained=True
)

model = model.to(DEVICE)


print("\nModel:")
print(model.__class__.__name__)

print(
    f"Number of classes: {len(CLASS_NAMES)}"
)

print(
    f"Input size: "
    f"3 x {CONFIG['img_size']} x {CONFIG['img_size']}"
)

print("Pretrained weights: Yes")


# ============================================================
# 16. LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# 17. OPTIMIZER
# ============================================================

optimizer = optim.AdamW(
    model.parameters(),
    lr=CONFIG["lr"],
    weight_decay=CONFIG["weight_decay"]
)


# ============================================================
# 18. LEARNING RATE SCHEDULER
# ============================================================

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=CONFIG["epochs"]
)


# ============================================================
# 19. RUN ONE EPOCH
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None
):

    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0

    all_labels = []
    all_predictions = []
    all_probabilities = []

    for batch in loader:

        images = batch["image"].to(
            device,
            non_blocking=True
        )

        labels = batch["label"].to(
            device,
            non_blocking=True
        )

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        if is_training:

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            # ------------------------------------------------
            # Backpropagation
            # ------------------------------------------------

            loss.backward()

            optimizer.step()

        else:

            with torch.no_grad():

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

        # ----------------------------------------------------
        # Probabilities
        # ----------------------------------------------------

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        total_loss += (
            loss.item() *
            images.size(0)
        )

        all_labels.extend(
            labels.detach()
            .cpu()
            .numpy()
        )

        all_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
        )

        all_probabilities.extend(
            probabilities.detach()
            .cpu()
            .numpy()
        )

    # ========================================================
    # CALCULATE METRICS
    # ========================================================

    all_labels = np.array(
        all_labels
    )

    all_predictions = np.array(
        all_predictions
    )

    all_probabilities = np.array(
        all_probabilities
    )

    average_loss = (
        total_loss /
        len(loader.dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    # --------------------------------------------------------
    # Multiclass AUC
    # --------------------------------------------------------

    try:

        auc = roc_auc_score(
            all_labels,
            all_probabilities,
            multi_class="ovr",
            average="macro"
        )

    except ValueError:

        auc = 0.0

    metrics = {

        "loss": float(average_loss),

        "acc": float(accuracy),

        "precision": float(precision),

        "recall": float(recall),

        "f1": float(f1),

        "auc": float(auc)
    }

    return metrics


# ============================================================
# 20. TRAINING LOOP
# ============================================================

history = []

best_val_f1 = -1.0

best_model_path = os.path.join(
    CONFIG["checkpoint_dir"],
    "best_model.pt"
)


print("\n")
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)


for epoch in range(
    1,
    CONFIG["epochs"] + 1
):

    print(
        f"\nEpoch "
        f"{epoch}/{CONFIG['epochs']}"
    )

    # ========================================================
    # TRAINING
    # ========================================================

    train_metrics = run_epoch(
        model=model,
        loader=train_loader,
        criterion=criterion,
        device=DEVICE,
        optimizer=optimizer
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    val_metrics = run_epoch(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=DEVICE,
        optimizer=None
    )

    # ========================================================
    # LEARNING RATE UPDATE
    # ========================================================

    scheduler.step()

    current_lr = optimizer.param_groups[0]["lr"]

    # ========================================================
    # STORE HISTORY
    # ========================================================

    epoch_history = {

        "epoch": epoch,

        "train": train_metrics,

        "val": val_metrics,

        "learning_rate": current_lr
    }

    history.append(
        epoch_history
    )

    # ========================================================
    # PRINT METRICS
    # ========================================================

    print(
        f"Train Loss: "
        f"{train_metrics['loss']:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{train_metrics['acc']:.4f}"
    )

    print(
        f"Train Precision: "
        f"{train_metrics['precision']:.4f}"
    )

    print(
        f"Train Recall: "
        f"{train_metrics['recall']:.4f}"
    )

    print(
        f"Train F1: "
        f"{train_metrics['f1']:.4f}"
    )

    print(
        f"Train AUC: "
        f"{train_metrics['auc']:.4f}"
    )

    print(
        f"\nValidation Loss: "
        f"{val_metrics['loss']:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_metrics['acc']:.4f}"
    )

    print(
        f"Validation Precision: "
        f"{val_metrics['precision']:.4f}"
    )

    print(
        f"Validation Recall: "
        f"{val_metrics['recall']:.4f}"
    )

    print(
        f"Validation F1: "
        f"{val_metrics['f1']:.4f}"
    )

    print(
        f"Validation AUC: "
        f"{val_metrics['auc']:.4f}"
    )

    print(
        f"Learning Rate: "
        f"{current_lr:.8f}"
    )

    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if val_metrics["f1"] > best_val_f1:

        best_val_f1 = val_metrics["f1"]

        torch.save(
            {
                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "val_f1":
                    best_val_f1,

                "class_names":
                    CLASS_NAMES,

                "img_size":
                    CONFIG["img_size"]
            },
            best_model_path
        )

        print(
            "\n*** Best model saved ***"
        )


# ============================================================
# 21. SAVE TRAINING HISTORY
# ============================================================

history_path = os.path.join(
    CONFIG["checkpoint_dir"],
    "history.json"
)

with open(
    history_path,
    "w"
) as f:

    json.dump(
        history,
        f,
        indent=4
    )


print(
    f"\nTraining history saved to: "
    f"{history_path}"
)


# ============================================================
# 22. GRAPH GENERATION
# ============================================================

def save_training_graphs(
    history,
    output_dir
):

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    epochs = [
        item["epoch"]
        for item in history
    ]

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    train_acc = [
        item["train"]["acc"]
        for item in history
    ]

    val_acc = [
        item["val"]["acc"]
        for item in history
    ]

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        epochs,
        train_acc,
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        val_acc,
        marker="o",
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.title(
        "Mammography Training and Validation Accuracy"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "mammography_accuracy.png"
        ),
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    train_loss = [
        item["train"]["loss"]
        for item in history
    ]

    val_loss = [
        item["val"]["loss"]
        for item in history
    ]

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        epochs,
        train_loss,
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        epochs,
        val_loss,
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title(
        "Mammography Training and Validation Loss"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "mammography_loss.png"
        ),
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # F1 Score
    # --------------------------------------------------------

    train_f1 = [
        item["train"]["f1"]
        for item in history
    ]

    val_f1 = [
        item["val"]["f1"]
        for item in history
    ]

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        epochs,
        train_f1,
        marker="o",
        label="Training F1"
    )

    plt.plot(
        epochs,
        val_f1,
        marker="o",
        label="Validation F1"
    )

    plt.xlabel("Epoch")
    plt.ylabel("F1 Score")

    plt.title(
        "Mammography Training and Validation F1 Score"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "mammography_f1.png"
        ),
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # AUC
    # --------------------------------------------------------

    train_auc = [
        item["train"]["auc"]
        for item in history
    ]

    val_auc = [
        item["val"]["auc"]
        for item in history
    ]

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        epochs,
        train_auc,
        marker="o",
        label="Training AUC"
    )

    plt.plot(
        epochs,
        val_auc,
        marker="o",
        label="Validation AUC"
    )

    plt.xlabel("Epoch")
    plt.ylabel("AUC")

    plt.title(
        "Mammography Training and Validation AUC"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "mammography_auc.png"
        ),
        dpi=300
    )

    plt.close()

    print("\n" + "=" * 70)
    print("TRAINING GRAPHS SAVED")
    print("=" * 70)

    print(
        os.path.join(
            output_dir,
            "mammography_accuracy.png"
        )
    )

    print(
        os.path.join(
            output_dir,
            "mammography_loss.png"
        )
    )

    print(
        os.path.join(
            output_dir,
            "mammography_f1.png"
        )
    )

    print(
        os.path.join(
            output_dir,
            "mammography_auc.png"
        )
    )


# Generate graphs
save_training_graphs(
    history,
    CONFIG["checkpoint_dir"]
)


# ============================================================
# 23. LOAD BEST MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)

checkpoint = torch.load(
    best_model_path,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)

model.eval()

print(
    f"Best epoch: "
    f"{checkpoint['epoch']}"
)

print(
    f"Best validation F1: "
    f"{checkpoint['val_f1']:.4f}"
)


# ============================================================
# 24. FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)


test_metrics = run_epoch(
    model=model,
    loader=test_loader,
    criterion=criterion,
    device=DEVICE,
    optimizer=None
)


print(
    f"\nTest Loss: "
    f"{test_metrics['loss']:.4f}"
)

print(
    f"Test Accuracy: "
    f"{test_metrics['acc']:.4f}"
)

print(
    f"Test Precision: "
    f"{test_metrics['precision']:.4f}"
)

print(
    f"Test Recall: "
    f"{test_metrics['recall']:.4f}"
)

print(
    f"Test F1: "
    f"{test_metrics['f1']:.4f}"
)

print(
    f"Test AUC: "
    f"{test_metrics['auc']:.4f}"
)


# ============================================================
# 25. SAVE TEST METRICS
# ============================================================

test_metrics_path = os.path.join(
    CONFIG["checkpoint_dir"],
    "mammography_test_metrics.json"
)

with open(
    test_metrics_path,
    "w"
) as f:

    json.dump(
        test_metrics,
        f,
        indent=4
    )


# ============================================================
# 26. TEST PREDICTIONS
# ============================================================

def get_test_predictions(
    model,
    test_loader,
    device
):

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for batch in test_loader:

            images = batch["image"].to(
                device,
                non_blocking=True
            )

            labels = batch["label"].to(
                device,
                non_blocking=True
            )

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    return (
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_probabilities)
    )


(
    test_labels,
    test_predictions,
    test_probabilities
) = get_test_predictions(
    model,
    test_loader,
    DEVICE
)


# ============================================================
# 27. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


cm = confusion_matrix(
    test_labels,
    test_predictions,
    labels=list(
        range(len(CLASS_NAMES))
    )
)


print(cm)


# Display confusion matrix

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)


fig, ax = plt.subplots(
    figsize=(8, 7)
)

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title(
    "Mammography Test Confusion Matrix"
)

plt.tight_layout()


confusion_matrix_path = os.path.join(
    CONFIG["checkpoint_dir"],
    "mammography_confusion_matrix.png"
)


plt.savefig(
    confusion_matrix_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    f"\nConfusion matrix saved to:"
)

print(
    confusion_matrix_path
)


# ============================================================
# 28. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


classification_report_text = classification_report(
    test_labels,
    test_predictions,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)


print(
    classification_report_text
)


classification_report_path = os.path.join(
    CONFIG["checkpoint_dir"],
    "mammography_classification_report.txt"
)


with open(
    classification_report_path,
    "w"
) as f:

    f.write(
        classification_report_text
    )


print(
    f"\nClassification report saved to:"
)

print(
    classification_report_path
)


# ============================================================
# 29. SAVE TEST PREDICTIONS
# ============================================================

predictions_path = os.path.join(
    CONFIG["checkpoint_dir"],
    "mammography_test_predictions.npz"
)


np.savez(
    predictions_path,

    true_labels=test_labels,

    predictions=test_predictions,

    probabilities=test_probabilities
)


print(
    f"\nTest predictions saved to:"
)

print(
    predictions_path
)


# ============================================================
# 30. PER-CLASS ACCURACY
# ============================================================

print("\n" + "=" * 70)
print("PER-CLASS ACCURACY")
print("=" * 70)


for class_index, class_name in enumerate(
    CLASS_NAMES
):

    class_mask = (
        test_labels == class_index
    )

    class_total = np.sum(
        class_mask
    )

    if class_total == 0:

        class_accuracy = 0.0

    else:

        class_accuracy = np.mean(
            test_predictions[class_mask]
            == class_index
        )

    print(
        f"{class_name}: "
        f"{class_accuracy:.4f}"
    )


# ============================================================
# 31. SAVE PER-CLASS RESULTS
# ============================================================

per_class_results = {}

for class_index, class_name in enumerate(
    CLASS_NAMES
):

    class_mask = (
        test_labels == class_index
    )

    class_total = int(
        np.sum(class_mask)
    )

    if class_total == 0:

        class_accuracy = 0.0

    else:

        class_accuracy = float(
            np.mean(
                test_predictions[class_mask]
                == class_index
            )
        )

    per_class_results[class_name] = {

        "test_samples":
            class_total,

        "accuracy":
            class_accuracy
    }


per_class_path = os.path.join(
    CONFIG["checkpoint_dir"],
    "mammography_per_class_results.json"
)


with open(
    per_class_path,
    "w"
) as f:

    json.dump(
        per_class_results,
        f,
        indent=4
    )


# ============================================================
# 32. EXPORT BEST MODEL TO ONNX
# ============================================================

print("\n" + "=" * 70)
print("EXPORTING MODEL TO ONNX")
print("=" * 70)


onnx_path = CONFIG[
    "onnx_export_path"
]


dummy_input = torch.randn(
    1,
    3,
    CONFIG["img_size"],
    CONFIG["img_size"]
).to(DEVICE)


model.eval()


torch.onnx.export(

    model,

    dummy_input,

    onnx_path,

    input_names=[
        "input"
    ],

    output_names=[
        "output"
    ],

    dynamic_axes={
        "input": {
            0: "batch"
        },

        "output": {
            0: "batch"
        }
    },

    opset_version=17
)


print(
    f"\nONNX model saved to:"
)

print(
    onnx_path
)


# ============================================================
# 33. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("MAMMOGRAPHY TRAINING COMPLETED")
print("=" * 70)

print(
    f"\nDataset:"
)

print(
    f"  Total images: {len(all_data)}"
)

print(
    f"  Training: {len(train_data)}"
)

print(
    f"  Validation: {len(val_data)}"
)

print(
    f"  Testing: {len(test_data)}"
)


print(
    "\nModel:"
)

print(
    "  DenseNet121"
)

print(
    "  Pretrained: Yes"
)

print(
    f"  Input: 3 x "
    f"{CONFIG['img_size']} x "
    f"{CONFIG['img_size']}"
)


print(
    "\nFinal Test Results:"
)

print(
    f"  Accuracy:  "
    f"{test_metrics['acc']:.4f}"
)

print(
    f"  Precision: "
    f"{test_metrics['precision']:.4f}"
)

print(
    f"  Recall:    "
    f"{test_metrics['recall']:.4f}"
)

print(
    f"  F1 Score:  "
    f"{test_metrics['f1']:.4f}"
)

print(
    f"  AUC:       "
    f"{test_metrics['auc']:.4f}"
)


print(
    "\nGenerated files:"
)

print(
    "  ✓ best_model.pt"
)

print(
    "  ✓ history.json"
)

print(
    "  ✓ mammography_data_split.json"
)

print(
    "  ✓ mammography_accuracy.png"
)

print(
    "  ✓ mammography_loss.png"
)

print(
    "  ✓ mammography_f1.png"
)

print(
    "  ✓ mammography_auc.png"
)

print(
    "  ✓ mammography_confusion_matrix.png"
)

print(
    "  ✓ mammography_classification_report.txt"
)

print(
    "  ✓ mammography_test_metrics.json"
)

print(
    "  ✓ mammography_test_predictions.npz"
)

print(
    "  ✓ mammography_per_class_results.json"
)

print(
    "  ✓ mammography_densenet121.onnx"
)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)