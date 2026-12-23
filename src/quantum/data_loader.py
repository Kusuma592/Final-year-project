import numpy as np
import torch
from torch.utils.data import Dataset
from .config import PROCESSED_DIR, SEED

class SAT6QuantumDataset(Dataset):
    """Memory-mapped SAT-6 dataset; loads only requested samples."""
    def __init__(self, branch="slic", split="train", limit=128, seed=SEED):
        if branch not in ("slic", "baseline"):
            raise ValueError("branch must be 'slic' or 'baseline'")
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")

        feature_name = f"{split}_{'slic_features' if branch == 'slic' else 'baseline_patches'}.npy"
        label_name = f"{split}_labels.npy"
        self.features = np.load(PROCESSED_DIR / feature_name, mmap_mode="r")
        self.labels = np.load(PROCESSED_DIR / label_name, mmap_mode="r")

        total = len(self.labels)
        count = total if limit is None or limit <= 0 else min(total, int(limit))
        rng = np.random.default_rng(seed if split == "train" else seed + 1)
        self.indices = np.sort(rng.choice(total, size=count, replace=False))

        expected = (64, 9) if branch == "slic" else (64, 64)
        if tuple(self.features.shape[1:]) != expected:
            raise ValueError(f"{feature_name} has shape {self.features.shape}; expected (*,{expected})")
        if self.labels.shape[1:] != (6,):
            raise ValueError(f"{label_name} must have shape (N,6)")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        real_index = int(self.indices[index])
        # Copy avoids read-only memmap warnings from PyTorch.
        x = np.array(self.features[real_index], dtype=np.float32, copy=True)
        y = np.array(self.labels[real_index], dtype=np.float32, copy=True)
        return torch.from_numpy(x), torch.tensor(int(np.argmax(y)), dtype=torch.long)
