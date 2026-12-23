import argparse
import csv
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from .config import SEED, MODEL_DIR, RESULT_DIR, ensure_dirs
from .data_loader import SAT6QuantumDataset
from .quantum_model import HybridQuantumModel

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def run_epoch(model, loader, optimizer, criterion, device, training):
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=["baseline", "slic"], required=True)
    parser.add_argument("--train-samples", type=int, default=32)
    parser.add_argument("--val-samples", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    ensure_dirs()
    set_seed(args.seed)
    device = torch.device("cpu")  # PennyLane default.qubit CPU simulator
    train_ds = SAT6QuantumDataset(args.branch, "train", args.train_samples, args.seed)
    val_ds = SAT6QuantumDataset(args.branch, "test", args.val_samples, args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = HybridQuantumModel(args.branch, args.layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    history_path = RESULT_DIR / "training" / f"{args.branch}_training_history.csv"
    checkpoint_path = MODEL_DIR / f"{args.branch}_quantum_model.pt"
    best_val_loss = float("inf")
    rows = []

    print(f"Branch: {args.branch} | train={len(train_ds)} | validation={len(val_ds)}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, criterion, device, True)
        val_loss, val_acc = run_epoch(model, val_loader, optimizer, criterion, device, False)
        elapsed = time.perf_counter() - start
        row = [epoch, train_loss, train_acc, val_loss, val_acc, elapsed]
        rows.append(row)
        print(f"Epoch {epoch}/{args.epochs} | train loss={train_loss:.4f} acc={train_acc:.4f} "
              f"| val loss={val_loss:.4f} acc={val_acc:.4f} | {elapsed:.1f}s")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "branch": args.branch,
                "n_layers": args.layers,
                "model_state_dict": model.state_dict(),
                "seed": args.seed,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
            }, checkpoint_path)

    with open(history_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "epoch_seconds"])
        writer.writerows(rows)

    print(f"Saved best checkpoint: {checkpoint_path}")
    print(f"Saved history: {history_path}")

if __name__ == "__main__":
    main()
