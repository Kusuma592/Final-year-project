
import scipy.io
import numpy as np
import os
from datetime import date
from class_mapping import CLASS_NAMES

# Load dataset
data = scipy.io.loadmat("dataset/raw/sat-6-full.mat")

train_x = data["train_x"]
test_x = data["test_x"]
train_y = data["train_y"]
test_y = data["test_y"]

train_labels = np.argmax(train_y, axis=0)
test_labels = np.argmax(test_y, axis=0)

# Create report list
report = []

report.append("SAT-6 DATASET ANALYSIS REPORT")
report.append("=" * 40)
report.append(f"Generated on: {date.today()}")
report.append("")

# 1. Dataset overview
report.append("1. DATASET OVERVIEW")
report.append("-" * 30)
report.append(f"Training images: {train_x.shape[3]}")
report.append(f"Testing images: {test_x.shape[3]}")
report.append(f"Total images: {train_x.shape[3] + test_x.shape[3]}")
report.append("")

# 2. Image information
report.append("2. IMAGE INFORMATION")
report.append("-" * 30)
report.append(f"Image dimensions: {train_x.shape[:3]}")
report.append(f"Data type: {train_x.dtype}")
report.append(f"Pixel range: {train_x.min()} to {train_x.max()}")
report.append("Image bands: 4 (RGB + NIR)")
report.append("")

# 3. Class information
report.append("3. CLASS INFORMATION")
report.append("-" * 30)
report.append(f"Number of classes: {len(CLASS_NAMES)}")

for i, class_name in enumerate(CLASS_NAMES):
    train_count = int(np.sum(train_labels == i))
    test_count = int(np.sum(test_labels == i))

    report.append(
        f"{i} - {class_name}: "
        f"Train={train_count}, "
        f"Test={test_count}, "
        f"Total={train_count + test_count}"
    )

report.append("")

# 4. Data quality
report.append("4. DATA QUALITY")
report.append("-" * 30)
report.append(f"Training NaN count: {np.isnan(train_x).sum()}")
report.append(f"Testing NaN count: {np.isnan(test_x).sum()}")
report.append(f"Training Inf count: {np.isinf(train_x).sum()}")
report.append(f"Testing Inf count: {np.isinf(test_x).sum()}")
report.append(
    f"Training one-hot labels: {np.all(train_y.sum(axis=0) == 1)}"
)
report.append(
    f"Testing one-hot labels: {np.all(test_y.sum(axis=0) == 1)}"
)
report.append("")

# 5. Conclusion
report.append("5. CONCLUSION")
report.append("-" * 30)
report.append(
    "SAT-6 dataset loading, class mapping, class distribution "
    "and basic data quality inspection were performed."
)

# Save report
os.makedirs("dataset/analysis", exist_ok=True)

output_path = "dataset/analysis/dataset_report.txt"

with open(output_path, "w", encoding="utf-8") as file:
    file.write("\n".join(report))

print("\n".join(report))
print(f"\nReport saved successfully: {output_path}")
