
import os
import numpy as np
from datetime import date

BASE = "dataset/processed"
OUT = "results/preprocessing"

os.makedirs(OUT, exist_ok=True)

files = [
    "train_baseline_patches.npy",
    "train_slic_features.npy",
    "train_labels.npy",
    "test_baseline_patches.npy",
    "test_slic_features.npy",
    "test_labels.npy"
]

report = []

report.append("SAT-6 PREPROCESSING AND SUPERPIXEL REPORT")
report.append("=" * 50)
report.append(f"Generated on: {date.today()}")
report.append("")
report.append("1. PREPROCESSING")
report.append("Original image: 28 x 28 x 4")
report.append("Padded image: 32 x 32 x 4")
report.append("Normalization: Pixel values divided by 255")
report.append("Spectral bands: RGB + NIR")
report.append("")
report.append("2. BASELINE ENCODING")
report.append("Method: Fixed 4 x 4 patch extraction")
report.append("Patches per image: 64")
report.append("Values per patch: 64")
report.append("Trainable projection to 9 features is performed later")
report.append("")
report.append("3. PROPOSED SLIC ENCODING")
report.append("Method: SLIC superpixel segmentation")
report.append("Target regions: 64")
report.append("Features per region: 9")
report.append("Features: 4 means, 4 standard deviations, 1 area")
report.append("Regions are spatially sorted and padded/truncated to 64")
report.append("")

report.append("4. SAVED DATASET SHAPES")

for filename in files:
    path = os.path.join(BASE, filename)

    if os.path.exists(path):
        arr = np.load(path, mmap_mode="r")
        report.append(f"{filename}: {arr.shape}")
    else:
        report.append(f"{filename}: NOT FOUND")

report.append("")
report.append("5. CONCLUSION")
report.append(
    "Baseline patch tensors and proposed SLIC superpixel features "
    "were generated for downstream model experiments."
)
report.append(
    "Classification performance improvement has not yet been established."
)

path = os.path.join(OUT, "preprocessing_report.txt")

with open(path, "w", encoding="utf-8") as f:
    f.write("\n".join(report))

print("\n".join(report))
print("\nReport saved:", path)
