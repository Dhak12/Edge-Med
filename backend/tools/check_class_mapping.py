"""Check your configured class order against how PyTorch ImageFolder maps folders.

ImageFolder sorts class folders ALPHABETICALLY, so index 0 = first folder name
alphabetically. If your config lists ["Healthy", "Benign", "Malignant"] but the
folders sort as Benign, Healthy, Malignant, the labels are wrong.

Usage:
  python tools/check_class_mapping.py --dataset path/to/mri/train --classes "Healthy,Benign,Malignant"
"""
import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True, help="folder containing one subfolder per class")
p.add_argument("--classes", required=True, help="comma-separated order used in your config")
a = p.parse_args()

folders = sorted(d.name for d in Path(a.dataset).iterdir() if d.is_dir())
configured = [c.strip() for c in a.classes.split(",")]

print("Training index order (alphabetical folders):")
for i, name in enumerate(folders):
    print(f"  {i}: {name}")
print("Configured order:")
for i, name in enumerate(configured):
    print(f"  {i}: {name}")

if [f.lower() for f in folders] == [c.lower() for c in configured]:
    print("\nOK: orders match.")
else:
    print("\nMISMATCH: set class_names in models/mri_model.py to the training index order above.")
