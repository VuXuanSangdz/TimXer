"""Retrain the TimeXer classification head. This stage never scores test labels."""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training.age_features import encode_timexer
from src.training.age_refit import fit_candidates, load_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints/age_v2")
    parser.add_argument("--reuse-encoder", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    cache = args.cache or args.data
    checkpoint = ROOT / "app/model/timexer_dinov3_head.pt"
    if not args.reuse_encoder:
        encode_timexer(args.data, checkpoint, cache / "timexer_features.npz")
    meta, features, original = load_inputs(args.data, cache, checkpoint)
    result = fit_candidates(meta, features, original, args.out)
    (args.out / "fit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
