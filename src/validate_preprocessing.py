
import os
import numpy as np

BASE = "dataset/processed"

FILES = {
    "train_baseline_patches.npy": (64, 64),
    "train_slic_features.npy": (64, 9),
    "train_labels.npy": (6,),
    "test_baseline_patches.npy": (64, 64),
    "test_slic_features.npy": (64, 9),
    "test_labels.npy": (6,)
}

print("PREPROCESSING VALIDATION")
print("=" * 40)

all_passed = True

for filename, expected_shape in FILES.items():

    path = os.path.join(BASE, filename)

    if not os.path.exists(path):
        print(f"{filename}: MISSING")
        all_passed = False
        continue

    arr = np.load(path, mmap_mode="r")

    shape_ok = arr.shape[1:] == expected_shape
    finite_ok = np.isfinite(arr).all()

    print(f"\nFile: {filename}")
    print("Shape:", arr.shape)
    print("Expected item shape:", expected_shape)
    print("Shape valid:", shape_ok)
    print("All values finite:", finite_ok)

    if "labels" in filename:
        label_ok = np.all(arr.sum(axis=1) == 1)
        print("One-hot labels valid:", label_ok)

        if not label_ok:
            all_passed = False

    if "slic_features" in filename:
        range_ok = arr.min() >= 0 and arr.max() <= 1
        print("Feature values in [0,1]:", range_ok)

        if not range_ok:
            all_passed = False

    if not shape_ok or not finite_ok:
        all_passed = False

print("\n" + "=" * 40)

if all_passed:
    print("ALL PREPROCESSING CHECKS PASSED!")
else:
    print("SOME CHECKS FAILED. Inspect the output.")
