
import os
import random
import torch
import numpy as np
from PIL import Image
from collections import defaultdict
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from monai.transforms import Resize
from monai.networks.nets import DenseNet121


# ==========================================
# SETTINGS
# ==========================================
DATA_DIR = "data"
MODEL_PATH = os.path.join("models", "best_model_v3.pth")
IMG_SIZE = 224
IMAGES_PER_CLASS = 20
SEED = 42

CLASSES = ["benign", "malignant", "normal"]
EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ==========================================
# DEVICE AND MODEL
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("EdgeMed Version 3 - Multiple Image Test")
print("=" * 45)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = DenseNet121(
    spatial_dims=2,
    in_channels=3,
    out_channels=3,
)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True,
)

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

resize = Resize(spatial_size=(IMG_SIZE, IMG_SIZE))


# ==========================================
# COLLECT IMAGES
# ==========================================
random.seed(SEED)
test_images = []

for label, class_name in enumerate(CLASSES):
    folder = os.path.join(DATA_DIR, class_name)

    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Class folder not found: {folder}")

    paths = [
        os.path.join(folder, filename)
        for filename in os.listdir(folder)
        if filename.lower().endswith(EXTENSIONS)
        and "mask" not in filename.lower()
        and "segmentation" not in filename.lower()
    ]

    if not paths:
        raise RuntimeError(f"No images found in {folder}")

    random.shuffle(paths)
    selected = paths[:min(IMAGES_PER_CLASS, len(paths))]

    for path in selected:
        test_images.append((path, label))

    print(f"{class_name.capitalize()}: selected {len(selected)} images")

print("-" * 45)
print("Total images selected:", len(test_images))


# ==========================================
# RUN PREDICTIONS
# ==========================================
y_true = []
y_pred = []
class_results = defaultdict(lambda: {"correct": 0, "total": 0})

with torch.no_grad():
    for i, (path, true_label) in enumerate(test_images, start=1):
        try:
            image = Image.open(path).convert("RGB")
            image = np.array(image).astype(np.float32) / 255.0
            image = np.transpose(image, (2, 0, 1))
            image = resize(image)

            tensor = torch.as_tensor(
                np.asarray(image).copy(),
                dtype=torch.float32,
            ).unsqueeze(0).to(DEVICE)

            output = model(tensor)
            probabilities = torch.softmax(output, dim=1)[0]
            predicted_label = int(torch.argmax(probabilities).item())
            confidence = float(probabilities[predicted_label].item()) * 100

            y_true.append(true_label)
            y_pred.append(predicted_label)

            actual_class = CLASSES[true_label]
            predicted_class = CLASSES[predicted_label]

            class_results[actual_class]["total"] += 1
            if predicted_label == true_label:
                class_results[actual_class]["correct"] += 1

            print(
                f"{i:3}. Actual: {actual_class:9} | "
                f"Predicted: {predicted_class:9} | "
                f"Confidence: {confidence:6.2f}%"
            )

        except Exception as error:
            print(f"Could not process {path}: {error}")


# ==========================================
# SUMMARY
# ==========================================
if not y_true:
    raise RuntimeError("No images could be processed.")

print("\n" + "=" * 45)
print("MULTIPLE IMAGE TEST RESULTS")
print("=" * 45)

print(f"Successfully tested: {len(y_true)} images")
print(f"Accuracy on this sample: {accuracy_score(y_true, y_pred) * 100:.2f}%")

print("\nAccuracy by actual class:")
for class_name in CLASSES:
    result = class_results[class_name]
    if result["total"]:
        accuracy = 100 * result["correct"] / result["total"]
        print(
            f"{class_name.capitalize():10}: "
            f"{result['correct']}/{result['total']} correct "
            f"({accuracy:.2f}%)"
        )

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASSES,
        zero_division=0,
    )
)

print("Confusion Matrix (actual rows, predicted columns):")
print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))

print("\nNote: This is a small sample from the dataset,")
print("not an independent test-set evaluation or clinical validation.")
