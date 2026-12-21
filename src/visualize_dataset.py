
import scipy.io
import numpy as np
import matplotlib.pyplot as plt
import os
from class_mapping import CLASS_NAMES

data = scipy.io.loadmat("dataset/raw/sat-6-full.mat")

images = data["train_x"]
labels = data["train_y"]

output_dir = "results/dataset_visualizations"
os.makedirs(output_dir, exist_ok=True)

fig, axes = plt.subplots(3, 4, figsize=(12, 9))

for i, ax in enumerate(axes.flat):
    image = images[:, :, :3, i].astype(np.float32) / 255.0
    class_index = int(np.argmax(labels[:, i]))
    class_name = CLASS_NAMES[class_index]

    ax.imshow(image)
    ax.set_title(f"Image {i + 1}: {class_name}")
    ax.axis("off")

plt.tight_layout()

output_path = os.path.join(output_dir, "sat6_sample_images.png")
plt.savefig(output_path, dpi=150)
plt.show()

print("Saved:", output_path)
