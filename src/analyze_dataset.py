
import os
import scipy.io
import numpy as np
import pandas as pd

FILE_PATH = "dataset/raw/sat-6-full.mat"

CLASS_NAMES = [
    "Building",
    "Barren Land",
    "Trees",
    "Grassland",
    "Road",
    "Water"
]

os.makedirs("dataset/analysis", exist_ok=True)

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(
        "Dataset not found. Check dataset/raw folder."
    )

print("Loading SAT-6 dataset...")
data = scipy.io.loadmat(FILE_PATH)

required_keys = ["train_x", "train_y", "test_x", "test_y"]

for key in required_keys:
    if key not in data:
        raise KeyError(f"Missing dataset key: {key}")

train_x = data["train_x"]
train_y = data["train_y"]
test_x = data["test_x"]
test_y = data["test_y"]

print("\nDATASET INFORMATION")
print("-------------------")

print("Training images:", train_x.shape)
print("Training labels:", train_y.shape)
print("Testing images:", test_x.shape)
print("Testing labels:", test_y.shape)

# Check image dimensions
assert train_x.shape[:3] == (28, 28, 4)
assert test_x.shape[:3] == (28, 28, 4)

# Convert one-hot labels into class indexes
def get_class_indices(labels):
    if labels.shape[0] == 6:
        return np.argmax(labels, axis=0)
    elif labels.shape[1] == 6:
        return np.argmax(labels, axis=1)
    else:
        raise ValueError("Unexpected label shape")

train_classes = get_class_indices(train_y)
test_classes = get_class_indices(test_y)

# Count class distribution
train_counts = np.bincount(train_classes, minlength=6)
test_counts = np.bincount(test_classes, minlength=6)

print("\nCLASS DISTRIBUTION")
print("------------------")

rows = []

for i in range(6):
    print(
        CLASS_NAMES[i],
        "| Train:", train_counts[i],
        "| Test:", test_counts[i]
    )

    rows.append({
        "Class": CLASS_NAMES[i],
        "Train_Count": int(train_counts[i]),
        "Test_Count": int(test_counts[i]),
        "Total": int(train_counts[i] + test_counts[i])
    })

df = pd.DataFrame(rows)

df.to_csv(
    "dataset/analysis/class_distribution.csv",
    index=False
)

# Save report
with open("dataset/analysis/dataset_report.txt", "w") as f:
    f.write("SAT-6 DATASET REPORT\n")
    f.write("====================\n")
    f.write(f"Training images: {train_x.shape[3]}\n")
    f.write(f"Testing images: {test_x.shape[3]}\n")
    f.write("Image size: 28 x 28\n")
    f.write("Channels: 4 (RGB + NIR)\n")
    f.write("Classes: 6\n\n")
    f.write(df.to_string(index=False))

print("\nAnalysis completed!")
print("CSV and report saved in dataset/analysis/")
