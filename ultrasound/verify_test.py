
import os
import random
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from monai.networks.nets import DenseNet121

DATA_DIR = "data"
MODEL_PATH = os.path.join("models", "best_model_v3.pth")
CLASSES = ["benign", "malignant", "normal"]
IMG_SIZE = 224
BATCH_SIZE = 8

# Match the training split seed.
SEED = 42

# Match the image collection order used in train.py.
image_paths = []
labels = []

for label, class_name in enumerate(CLASSES):
    folder = os.path.join(DATA_DIR, class_name)
    for filename in os.listdir(folder):
        if (
            filename.lower().endswith(
                (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
            )
            and "mask" not in filename.lower()
            and "segmentation" not in filename.lower()
        ):
            image_paths.append(os.path.join(folder, filename))
            labels.append(label)

# Reproduce the exact two-stage split from train.py.
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    image_paths, labels, test_size=0.30,
    stratify=labels, random_state=SEED
)

val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths, temp_labels, test_size=0.50,
    stratify=temp_labels, random_state=SEED
)

class TestDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert("L")
        image = np.asarray(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)
        image = torch.nn.functional.interpolate(
            image, size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear", align_corners=False
        )
        image = image.squeeze(0).repeat(3, 1, 1)
        return image, self.labels[index]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

model = DenseNet121(spatial_dims=2, in_channels=3, out_channels=3)
state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
model.load_state_dict(state)
model.to(device).eval()

loader = DataLoader(
    TestDataset(test_paths, test_labels),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

y_true, y_pred = [], []

with torch.no_grad():
    for images, targets in loader:
        outputs = model(images.to(device))
        predictions = outputs.argmax(dim=1).cpu().tolist()
        y_pred.extend(predictions)
        y_true.extend(targets.tolist())

print("\nTest images:", len(y_true))
print(f"Accuracy: {accuracy_score(y_true, y_pred) * 100:.2f}%")
print("\nClassification report:")
print(classification_report(
    y_true, y_pred, labels=[0, 1, 2],
    target_names=CLASSES, zero_division=0
))
print("Confusion matrix (actual rows, predicted columns):")
print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))

