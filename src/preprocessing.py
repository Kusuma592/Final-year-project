
import os
import argparse
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from skimage.segmentation import slic, mark_boundaries

# -------------------------------------------------
# PATHS
# -------------------------------------------------

DATA_PATH = "dataset/raw/sat-6-full.mat"
OUTPUT_DIR = "dataset/processed"
RESULT_DIR = "results/preprocessing"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# -------------------------------------------------
# IMAGE PREPROCESSING
# -------------------------------------------------

def preprocess_image(image):
    image = image.astype(np.float32)
    image = image / 255.0

    image = np.pad(
        image,
        ((2, 2), (2, 2), (0, 0)),
        mode="constant"
    )

    return image


# -------------------------------------------------
# BASELINE: FIXED 4x4 PATCH ENCODING
# -------------------------------------------------

def extract_fixed_patches(image):
    patches = image.reshape(
        8, 4, 8, 4, 4
    ).transpose(
        0, 2, 1, 3, 4
    )

    patches = patches.reshape(64, 64)

    return patches


# -------------------------------------------------
# PROPOSED: SLIC SUPERPIXEL ENCODING
# -------------------------------------------------

def extract_slic_features(image):

    segments = slic(
        image,
        n_segments=64,
        compactness=10,
        sigma=0,
        start_label=0,
        channel_axis=-1,
        convert2lab=False
    )

    unique_segments = np.unique(segments)
    region_data = []

    for segment_id in unique_segments:

        mask = segments == segment_id
        pixels = image[mask]

        mean_values = np.mean(pixels, axis=0)
        std_values = np.std(pixels, axis=0)

        area = np.sum(mask) / (32 * 32)

        features = np.concatenate([
            mean_values,
            std_values,
            [area]
        ])

        y, x = np.where(mask)

        center_y = np.mean(y)
        center_x = np.mean(x)

        region_data.append(
            (center_y, center_x, features)
        )

    region_data.sort(
        key=lambda item: (item[0], item[1])
    )

    output = np.zeros(
        (64, 9),
        dtype=np.float32
    )

    for i, item in enumerate(region_data[:64]):
        output[i] = item[2]

    return output, segments


# -------------------------------------------------
# VISUALIZATION
# -------------------------------------------------

def save_visualization(image, patches, segments, split_name):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
        dpi=150
    )

    rgb_image = image[:, :, :3]

    # Original image
    axes[0].imshow(
        rgb_image,
        interpolation="nearest"
    )
    axes[0].set_title(
        "Original RGB Image",
        fontsize=12,
        fontweight="bold"
    )

    # Fixed patch visualization
    axes[1].imshow(
        rgb_image,
        interpolation="nearest"
    )
    axes[1].set_title(
        "Fixed 4x4 Patch Encoding",
        fontsize=12,
        fontweight="bold"
    )

    for i in range(0, 33, 4):

        axes[1].axhline(
            i - 0.5,
            color="cyan",
            linewidth=0.6,
            alpha=0.7
        )

        axes[1].axvline(
            i - 0.5,
            color="cyan",
            linewidth=0.6,
            alpha=0.7
        )

    # SLIC visualization
    slic_image = mark_boundaries(
        rgb_image,
        segments,
        color=(1, 0, 0),
        mode="inner"
    )

    axes[2].imshow(
        slic_image,
        interpolation="nearest"
    )
    axes[2].set_title(
        "Proposed SLIC Superpixels",
        fontsize=12,
        fontweight="bold"
    )

    for ax in axes:
        ax.axis("off")

    plt.tight_layout(pad=2)

    output_path = os.path.join(
        RESULT_DIR,
        f"{split_name}_encoding_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Visualization saved:", output_path)


# -------------------------------------------------
# VISUALIZATION ONLY
# -------------------------------------------------

def generate_visualizations(data):

    print("\nGenerating train visualization...")

    train_image = preprocess_image(
        data["train_x"][:, :, :, 0]
    )

    train_patches = extract_fixed_patches(train_image)

    _, train_segments = extract_slic_features(
        train_image
    )

    save_visualization(
        train_image,
        train_patches,
        train_segments,
        "train"
    )

    print("\nGenerating test visualization...")

    test_image = preprocess_image(
        data["test_x"][:, :, :, 0]
    )

    test_patches = extract_fixed_patches(test_image)

    _, test_segments = extract_slic_features(
        test_image
    )

    save_visualization(
        test_image,
        test_patches,
        test_segments,
        "test"
    )

    print("\nBoth visualizations generated successfully.")


# -------------------------------------------------
# PROCESS DATASET
# -------------------------------------------------

def process_split(images, labels, split_name, limit):

    total = images.shape[3]

    if limit > 0:
        total = min(total, limit)

    print(f"\nProcessing {split_name} images: {total}")

    baseline_path = os.path.join(
        OUTPUT_DIR,
        f"{split_name}_baseline_patches.npy"
    )

    proposed_path = os.path.join(
        OUTPUT_DIR,
        f"{split_name}_slic_features.npy"
    )

    label_path = os.path.join(
        OUTPUT_DIR,
        f"{split_name}_labels.npy"
    )

    baseline = np.lib.format.open_memmap(
        baseline_path,
        mode="w+",
        dtype=np.float16,
        shape=(total, 64, 64)
    )

    proposed = np.lib.format.open_memmap(
        proposed_path,
        mode="w+",
        dtype=np.float16,
        shape=(total, 64, 9)
    )

    saved_labels = np.lib.format.open_memmap(
        label_path,
        mode="w+",
        dtype=np.uint8,
        shape=(total, 6)
    )

    for i in range(total):

        original = images[:, :, :, i]

        image = preprocess_image(original)

        patches = extract_fixed_patches(image)

        slic_features, _ = extract_slic_features(image)

        baseline[i] = patches
        proposed[i] = slic_features
        saved_labels[i] = labels[:, i]

        if (i + 1) % 100 == 0 or i + 1 == total:
            print(
                f"{split_name}: {i + 1}/{total}"
            )

    baseline.flush()
    proposed.flush()
    saved_labels.flush()

    del baseline
    del proposed
    del saved_labels

    print(f"\n{split_name} processing completed.")


# -------------------------------------------------
# MAIN
# -------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Images per split. Use 0 for all images."
    )

    parser.add_argument(
        "--visualize-only",
        action="store_true",
        help="Generate only train and test PNG visualizations."
    )

    args = parser.parse_args()

    print("Loading SAT-6 dataset...")

    data = scipy.io.loadmat(DATA_PATH)

    print("Dataset loaded successfully.")

    if args.visualize_only:

        generate_visualizations(data)

    else:

        process_split(
            data["train_x"],
            data["train_y"],
            "train",
            args.limit
        )

        process_split(
            data["test_x"],
            data["test_y"],
            "test",
            args.limit
        )

        print("\nALL PREPROCESSING COMPLETED!")
