"""
EdgeMed :: Mammography — ONNX Full Dataset Evaluation
========================================================
Loads the exported mammography_densenet121.onnx and evaluates it
on ALL images found under:

CLAHE_images/
    benign/
    malignant/
    normal/

Reports:
- Total images tested
- Correct / incorrect predictions
- Overall accuracy
- Per-class precision, recall, F1-score
- Confusion matrix
- Prediction confidence
"""

import os
import glob
import numpy as np
import onnxruntime as ort
from PIL import Image

# For evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==============================================================================
# CONFIG
# ==============================================================================

ONNX_PATH = "./checkpoints/mammography_densenet121.onnx"

DATA_ROOT = (
    "C:/Users/DELL/Desktop/dhakshita/7th SEM/Edge Med/"
    "mamography/archive (2)/CLAHE_images"
)

IMG_SIZE = 96
BATCH_SIZE = 32
CLASS_NAMES = ["benign", "malignant", "normal"]

# Supported image formats
IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")

# ==============================================================================


def preprocess_image(img_path, img_size):
    """
    Preprocess one mammography image in the same basic format
    expected by the ONNX model.
    """

    img = Image.open(img_path).convert("L")

    img = img.resize((img_size, img_size))

    arr = np.array(img, dtype=np.float32) / 255.0

    # Convert grayscale -> 3 channels
    arr = np.stack([arr, arr, arr], axis=0)

    # Add batch dimension
    arr = np.expand_dims(arr, axis=0)

    return arr


def get_all_images(data_root):
    """
    Collect every image from benign, malignant and normal folders.
    """

    image_paths = []
    true_labels = []

    for class_index, class_name in enumerate(CLASS_NAMES):

        class_dir = os.path.join(data_root, class_name)

        if not os.path.isdir(class_dir):
            print(f"WARNING: Folder not found: {class_dir}")
            continue

        class_images = []

        for ext in IMAGE_EXTENSIONS:
            class_images.extend(
                glob.glob(os.path.join(class_dir, ext))
            )

        class_images.sort()

        print(f"{class_name:>10}: {len(class_images)} images")

        for image_path in class_images:
            image_paths.append(image_path)
            true_labels.append(class_index)

    return image_paths, true_labels


def softmax(logits):
    """
    Convert model logits to probabilities.
    """

    logits = logits - np.max(logits)

    exp = np.exp(logits)

    return exp / exp.sum()


def main():

    # --------------------------------------------------------------------------
    # Check files
    # --------------------------------------------------------------------------

    if not os.path.exists(ONNX_PATH):
        raise FileNotFoundError(
            f"ONNX model not found:\n{ONNX_PATH}\n\n"
            "Run train_mammography_monai.py first."
        )

    if not os.path.exists(DATA_ROOT):
        raise FileNotFoundError(
            f"Dataset folder not found:\n{DATA_ROOT}"
        )

    # --------------------------------------------------------------------------
    # Load all images
    # --------------------------------------------------------------------------

    print("\n============================================")
    print(" EdgeMed Mammography Full Dataset Evaluation")
    print("============================================\n")

    print("Dataset:")
    print(DATA_ROOT)
    print()

    image_paths, true_labels = get_all_images(DATA_ROOT)

    if len(image_paths) == 0:
        raise RuntimeError(
            "No images found. Check your DATA_ROOT and class folders."
        )

    print("\n--------------------------------------------")
    print(f"Total images found: {len(image_paths)}")
    print("--------------------------------------------\n")

    # --------------------------------------------------------------------------
    # Load ONNX model
    # --------------------------------------------------------------------------

    print("Loading ONNX model...")

    session = ort.InferenceSession(
        ONNX_PATH,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print(f"Input name : {input_name}")
    print(f"Output name: {output_name}")

    # --------------------------------------------------------------------------
    # Run predictions
    # --------------------------------------------------------------------------

    predicted_labels = []

    confidence_scores = []

    correct = 0

    print("\nStarting evaluation...\n")

    for i, (image_path, true_label) in enumerate(
        zip(image_paths, true_labels),
        start=1
    ):

        try:

            input_tensor = preprocess_image(
                image_path,
                IMG_SIZE
            )

            logits = session.run(
                [output_name],
                {input_name: input_tensor}
            )[0][0]

            probs = softmax(logits)

            predicted_idx = int(np.argmax(probs))

            confidence = float(probs[predicted_idx])

            predicted_labels.append(predicted_idx)
            confidence_scores.append(confidence)

            if predicted_idx == true_label:
                correct += 1

            # Print progress every 25 images
            if i % 25 == 0 or i == len(image_paths):

                current_accuracy = correct / i

                print(
                    f"Processed {i}/{len(image_paths)} "
                    f"| Current accuracy: "
                    f"{current_accuracy:.4f}"
                )

        except Exception as e:

            print(
                f"\nERROR processing image:\n"
                f"{image_path}\n"
                f"Reason: {e}\n"
            )

            # Mark failed image as invalid
            predicted_labels.append(-1)
            confidence_scores.append(0.0)

    # --------------------------------------------------------------------------
    # Remove failed predictions
    # --------------------------------------------------------------------------

    valid_indices = [
        i for i, prediction in enumerate(predicted_labels)
        if prediction != -1
    ]

    valid_true = [
        true_labels[i]
        for i in valid_indices
    ]

    valid_pred = [
        predicted_labels[i]
        for i in valid_indices
    ]

    valid_confidence = [
        confidence_scores[i]
        for i in valid_indices
    ]

    # --------------------------------------------------------------------------
    # Overall accuracy
    # --------------------------------------------------------------------------

    accuracy = accuracy_score(
        valid_true,
        valid_pred
    )

    # --------------------------------------------------------------------------
    # Results
    # --------------------------------------------------------------------------

    print("\n")
    print("============================================")
    print("              FINAL RESULTS")
    print("============================================")

    print(f"\nTotal images found      : {len(image_paths)}")
    print(f"Successfully evaluated  : {len(valid_true)}")
    print(f"Failed images           : {len(image_paths) - len(valid_true)}")

    print(f"\nCorrect predictions     : "
          f"{sum(np.array(valid_true) == np.array(valid_pred))}")

    print(f"Incorrect predictions   : "
          f"{sum(np.array(valid_true) != np.array(valid_pred))}")

    print(f"\nOverall Accuracy        : {accuracy:.4f}")
    print(f"Overall Accuracy (%)    : {accuracy * 100:.2f}%")

    # --------------------------------------------------------------------------
    # Classification report
    # --------------------------------------------------------------------------

    print("\n============================================")
    print("         CLASSIFICATION REPORT")
    print("============================================\n")

    report = classification_report(
        valid_true,
        valid_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    print(report)

    # --------------------------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------------------------

    cm = confusion_matrix(
        valid_true,
        valid_pred,
        labels=[0, 1, 2]
    )

    print("============================================")
    print("           CONFUSION MATRIX")
    print("============================================\n")

    print("                 Predicted")
    print("              benign  malignant  normal")

    for i, class_name in enumerate(CLASS_NAMES):

        print(
            f"Actual {class_name:<10}"
            f"{cm[i][0]:>7}"
            f"{cm[i][1]:>11}"
            f"{cm[i][2]:>8}"
        )

    # --------------------------------------------------------------------------
    # Average confidence
    # --------------------------------------------------------------------------

    if valid_confidence:

        avg_confidence = np.mean(valid_confidence)

        print(
            f"\nAverage prediction confidence: "
            f"{avg_confidence:.4f}"
        )

    # --------------------------------------------------------------------------
    # Per-class accuracy
    # --------------------------------------------------------------------------

    print("\n============================================")
    print("          PER-CLASS PERFORMANCE")
    print("============================================\n")

    for i, class_name in enumerate(CLASS_NAMES):

        total_class = cm[i].sum()

        if total_class > 0:

            class_accuracy = cm[i][i] / total_class

            print(
                f"{class_name:>10}: "
                f"{class_accuracy * 100:.2f}% "
                f"({cm[i][i]}/{total_class})"
            )

    print("\n============================================")
    print("              EVALUATION DONE")
    print("============================================\n")


if __name__ == "__main__":
    main()