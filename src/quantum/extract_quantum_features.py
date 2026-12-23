import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from .config import MODEL_DIR, RESULT_DIR, ensure_dirs
from .data_loader import SAT6QuantumDataset
from .quantum_model import HybridQuantumModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=["baseline", "slic"], required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    ensure_dirs()
    checkpoint_path = MODEL_DIR / f"{args.branch}_quantum_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Train this branch first.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = HybridQuantumModel(args.branch, checkpoint["n_layers"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    ds = SAT6QuantumDataset(args.branch, args.split, args.samples)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    feature_parts, label_parts = [], []
    with torch.no_grad():
        for x, y in loader:
            z = model.encode(x)
            feature_parts.append(z.cpu().numpy().astype(np.float32))
            label_parts.append(y.numpy().astype(np.int64))

    features = np.concatenate(feature_parts, axis=0)
    labels = np.concatenate(label_parts, axis=0)
    prefix = f"{args.split}_{args.branch}"
    feature_path = RESULT_DIR / "features" / f"{prefix}_quantum_features.npy"
    label_path = RESULT_DIR / "features" / f"{prefix}_labels.npy"
    np.save(feature_path, features)
    np.save(label_path, labels)

    print("Feature extraction completed")
    print("Features shape:", features.shape, "(N, 6)")
    print("Labels shape:", labels.shape)
    print("Finite features:", bool(np.isfinite(features).all()))
    print("Saved:", feature_path)
    print("Saved:", label_path)

if __name__ == "__main__":
    main()
