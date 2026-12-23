import torch
from torch import nn
from .quantum_circuit import QuantumFeatureExtractor
from .config import DEFAULT_LAYERS

class HybridQuantumModel(nn.Module):
    """
    branch='baseline': (B,64,64) -> shared trainable projection -> (B,64,9)
    branch='slic':     (B,64,9)  -> (B,64,9)
    Shared compact VQC -> region quantum features -> mean/max pooling -> classifier.
    """
    def __init__(self, branch="slic", n_layers=DEFAULT_LAYERS, num_classes=6):
        super().__init__()
        if branch not in ("baseline", "slic"):
            raise ValueError("branch must be baseline or slic")
        self.branch = branch
        self.projection = nn.Sequential(
            nn.Linear(64, 9),
            nn.ReLU(),
            nn.Linear(9, 9),
            nn.Sigmoid(),
        ) if branch == "baseline" else nn.Identity()

        self.quantum = QuantumFeatureExtractor(n_layers=n_layers)
        self.classifier = nn.Sequential(
            nn.Linear(6, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, num_classes),
        )

    def encode(self, x):
        if self.branch == "baseline":
            if x.ndim != 3 or x.shape[1:] != (64, 64):
                raise ValueError("Baseline input must be (batch,64,64)")
            x = self.projection(x)
        else:
            if x.ndim != 3 or x.shape[1:] != (64, 9):
                raise ValueError("SLIC input must be (batch,64,9)")
            x = x.clamp(0.0, 1.0)

        region_q = self.quantum(x)                 # (B,64,3)
        mean_pool = region_q.mean(dim=1)           # (B,3)
        max_pool = region_q.max(dim=1).values      # (B,3)
        return torch.cat([mean_pool, max_pool], dim=1)  # (B,6)

    def forward(self, x):
        features = self.encode(x)
        return self.classifier(features)
