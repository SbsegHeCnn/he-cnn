"""Generate outputs/3_he_packed/inputs/img{0000..0009}.npy.

Each file is a 32768-slot vector: first 1024 slots = 28x28 image top-left
zero-padded into 32x32 and row-major flattened; remaining 31744 slots are 0.
Mirrors `pack_28_to_32_padded` from compute_reference_auc.py.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from he_cnn.data import get_dataloaders

OUT_DIR = "outputs/3_he_packed/inputs"
N_IMAGES = 10
N_SLOTS = 32768
USED = 1024

def pack(img32: np.ndarray) -> np.ndarray:
    out = np.zeros(N_SLOTS, dtype=np.float64)
    out[:USED] = img32.reshape(-1)
    return out

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    _, _, test_loader, _ = get_dataloaders(
        "pneumoniamnist", batch_size=1, num_workers=0, augment=False)
    n = 0
    for x, y in test_loader:
        img32 = x.numpy().reshape(32, 32).astype(np.float64)
        path = os.path.join(OUT_DIR, f"img{n:04d}.npy")
        np.save(path, pack(img32))
        print(f"  wrote {path}  label={int(y.squeeze())}")
        n += 1
        if n >= N_IMAGES:
            break
    print(f"done, {n} images.")

if __name__ == "__main__":
    main()
