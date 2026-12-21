
import scipy.io
import numpy as np
import pandas as pd
from class_mapping import CLASS_NAMES

data = scipy.io.loadmat("dataset/raw/sat-6-full.mat")

train_y = data["train_y"]
test_y = data["test_y"]

train_labels = np.argmax(train_y, axis=0)
test_labels = np.argmax(test_y, axis=0)

rows = []

for i, class_name in enumerate(CLASS_NAMES):
    train_count = int(np.sum(train_labels == i))
    test_count = int(np.sum(test_labels == i))

    rows.append({
        "Class Index": i,
        "Class Name": class_name,
        "Training Images": train_count,
        "Testing Images": test_count,
        "Total Images": train_count + test_count
    })

df = pd.DataFrame(rows)

print("\nSAT-6 CLASS DISTRIBUTION")
print(df.to_string(index=False))

df.to_csv("dataset/analysis/class_distribution.csv", index=False)

print("\nTraining images:", len(train_labels))
print("Testing images:", len(test_labels))
print("Total images:", len(train_labels) + len(test_labels))
print("\nSaved: dataset/analysis/class_distribution.csv")
