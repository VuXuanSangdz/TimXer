"""Fit age V3 on original training data, CV22-vi and ordinal supervision from LSVSC."""
import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training.age_transfer import train
from src.training.vietnamese_data import load_augmented


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/processed")
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints/age_v3")
    args = p.parse_args()
    torch.set_num_threads(2)
    model = ROOT / "app/model"
    meta, old, voice, primary, auxiliary, counts = load_augmented(args.data, args.cache or args.data, model)
    print("Training sample counts", counts, flush=True)
    val = (meta.split == "val").to_numpy()
    train(primary, auxiliary, (voice[val], meta.label.to_numpy()[val], old[val]), counts,
          model / "age_head_v2.npz", args.out)


if __name__ == "__main__":
    main()
