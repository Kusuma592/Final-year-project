
import scipy.io

path = "dataset/raw/sat-6-full.mat"

print("Loading SAT-6 dataset...")

data = scipy.io.loadmat(path)

for key in ["train_x", "train_y", "test_x", "test_y", "annotations"]:

    value = data[key]

    print("\n", key)
    print("Shape:", value.shape)
    print("Data type:", value.dtype)

print("\nDataset inspection completed!")
