
import scipy.io

data = scipy.io.loadmat("dataset/raw/sat-6-full.mat")
annotations = data["annotations"]

print("SAT-6 CLASS ANNOTATIONS")
print("=======================")
print("Shape:", annotations.shape)
print("Data type:", annotations.dtype)

for i in range(annotations.shape[0]):
    print(f"\nClass index: {i}")
    print("Annotation:", repr(annotations[i]))

print("\nAnnotation inspection completed!")
