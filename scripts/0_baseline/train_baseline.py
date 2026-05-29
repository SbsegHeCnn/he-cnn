"""Train BaselineCNN on PneumoniaMNIST (binary classification).

Run from project root:
    python scripts/0_baseline/train_baseline.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from he_cnn.data import get_dataloaders
from he_cnn.models.cnn_relu import BaselineCNN


CKPT_DIR = "checkpoints"
CKPT_PATH = os.path.join(CKPT_DIR, "cnn_relu_baseline.pt")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, n = 0.0, 0
    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long().squeeze(1)

        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        n += x.size(0)
    return running_loss / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, n = 0.0, 0
    all_probs, all_preds, all_targets = [], [], []

    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long().squeeze(1)

        logits = model(x)
        loss = criterion(logits, y)

        running_loss += loss.item() * x.size(0)
        n += x.size(0)
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_probs.append(probs.cpu().numpy())
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(y.cpu().numpy())

    probs   = np.concatenate(all_probs, axis=0)
    preds   = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    auc = roc_auc_score(targets, probs) if len(np.unique(targets)) > 1 else float("nan")
    acc = float((preds == targets).mean())

    return running_loss / n, auc, acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    epochs, batch_size = 30, 128
    lr, weight_decay = 1e-3, 1e-4

    os.makedirs(CKPT_DIR, exist_ok=True)
    train_loader, val_loader, test_loader, n_classes = get_dataloaders(
        "pneumoniamnist", batch_size=batch_size
    )

    model = BaselineCNN(num_classes=n_classes).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_auc = 0.0
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_auc, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} "
              f"| val_loss={val_loss:.4f} | val_AUC={val_auc:.4f} | val_acc={val_acc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), CKPT_PATH)

    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    test_loss, test_auc, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nBest val AUC: {best_val_auc:.4f}")
    print(f"Test AUC:     {test_auc:.4f}")
    print(f"Test acc:     {test_acc:.4f}")


if __name__ == "__main__":
    main()
