import argparse
import numpy as np
import torch
from .config import MODEL_DIR, RESULT_DIR, ensure_dirs
from .quantum_model import HybridQuantumModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=["baseline", "slic"], required=True)
    args = parser.parse_args()
    ensure_dirs()

    ckpt_path = MODEL_DIR / f"{args.branch}_quantum_model.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = HybridQuantumModel(args.branch, ckpt["n_layers"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    input_shape = (2, 64, 64) if args.branch == "baseline" else (2, 64, 9)
    dummy = torch.rand(input_shape)
    with torch.no_grad():
        features = model.encode(dummy)
        logits = model(dummy)

    report = [
        f"Branch: {args.branch}",
        f"Input shape: {tuple(dummy.shape)}",
        f"Quantum image feature shape: {tuple(features.shape)}",
        f"Classifier logits shape: {tuple(logits.shape)}",
        f"Finite outputs: {bool(torch.isfinite(logits).all())}",
        f"Qubit count: 3",
        f"Quantum circuit layers: {ckpt['n_layers']}",
        f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}",
    ]
    path = RESULT_DIR / "reports" / f"{args.branch}_quantum_validation.txt"
    path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print("Saved:", path)

if __name__ == "__main__":
    main()
