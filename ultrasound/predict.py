
import os
import torch
from PIL import Image
import numpy as np

from monai.transforms import Resize
from monai.networks.nets import DenseNet121


# ==========================================
# SETTINGS
# ==========================================
IMAGE_PATH = os.path.join(
    "data", "benign", "00001.bmp"
)

MODEL_PATH = os.path.join(
    "models", "best_model_v3.pth"
)

IMG_SIZE = 224

CLASSES = [
    "benign",
    "malignant",
    "normal"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# CHECK FILES
# ==========================================
if not os.path.isfile(IMAGE_PATH):
    raise FileNotFoundError(
        f"Test image not found: {IMAGE_PATH}"
    )

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )


# ==========================================
# LOAD MODEL
# ==========================================
print("Loading EdgeMed Version 3 model...")
print(f"Device: {DEVICE}")

if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

model = DenseNet121(
    spatial_dims=2,
    in_channels=3,
    out_channels=3
)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model = model.to(DEVICE)
model.eval()


# ==========================================
# IMAGE PREPROCESSING
# ==========================================
image = Image.open(IMAGE_PATH).convert("RGB")

image = np.array(image).astype(np.float32) / 255.0

# Convert HWC to CHW: (height, width, channels)
image = np.transpose(image, (2, 0, 1))

# Resize to 224 x 224
resize = Resize(
    spatial_size=(IMG_SIZE, IMG_SIZE)
)
image = resize(image)

# Add batch dimension: (1, 3, 224, 224)
image = torch.as_tensor(
    np.asarray(image).copy(),
    dtype=torch.float32
).unsqueeze(0)

image = image.to(DEVICE)


# ==========================================
# PREDICTION
# ==========================================
with torch.no_grad():
    output = model(image)

    probabilities = torch.softmax(output, dim=1)

    predicted_index = probabilities.argmax(dim=1).item()

    confidence = (
        probabilities[0, predicted_index].item() * 100
    )


# ==========================================
# DISPLAY RESULT
# ==========================================
predicted_class = CLASSES[predicted_index]

print()
print("=" * 38)
print("       BREAST ULTRASOUND RESULT")
print("=" * 38)
print(f"Prediction : {predicted_class.upper()}")
print(f"Confidence : {confidence:.2f}%")
print("-" * 38)
print("Class probabilities:")

for index, class_name in enumerate(CLASSES):
    probability = probabilities[0, index].item() * 100
    print(f"{class_name.capitalize():12s}: {probability:.2f}%")

print("=" * 38)
print("Model: EdgeMed MONAI Version 3")
print("Note: Experimental result, not a clinical diagnosis.")
