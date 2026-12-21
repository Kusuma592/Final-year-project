
import scipy.io
import numpy as np

data = scipy.io.loadmat("dataset/raw/sat-6-full.mat")

train_x = data["train_x"]
train_y = data["train_y"]
test_x = data["test_x"]
test_y = data["test_y"]

print("DATA QUALITY VALIDATION")
print("-----------------------")

# Image checks
print("Train images finite:", np.isfinite(train_x).all())
print("Test images finite:", np.isfinite(test_x).all())

print("Train pixel minimum:", train_x.min())
print("Train pixel maximum:", train_x.max())

print("Test pixel minimum:", test_x.min())
print("Test pixel maximum:", test_x.max())

# Label checks
def check_labels(labels):
    if labels.shape[0] == 6:
        class_sums = labels.sum(axis=0)
    elif labels.shape[1] == 6:
        class_sums = labels.sum(axis=1)
    else:
        raise ValueError("Unexpected label shape")

    print("Every label has exactly one class:",
          np.all(class_sums == 1))

    print("Label values:", np.unique(labels))

check_labels(train_y)
check_labels(test_y)

# Image and label count checks
train_count = train_x.shape[3]
test_count = test_x.shape[3]

print("Train images and labels match:",
      train_count == train_y.shape[-1]
      if train_y.shape[0] == 6
      else train_count == train_y.shape[0])

print("Test images and labels match:",
      test_count == test_y.shape[-1]
      if test_y.shape[0] == 6
      else test_count == test_y.shape[0])

print("\nValidation completed!")
