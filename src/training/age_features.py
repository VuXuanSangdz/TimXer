"""Freeze the trained TimeXer encoder and cache its pooled representation for refitting the classifier."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from src.common.constants import AGE_GROUPS, PROSODY_COLS
from src.data.dataset import VoiceAgeArrays
from src.models.timexer_dinov3 import TimeXerDINOv3


class CachedViTS16(nn.Module):
    """Only the dimensions are needed by forward_from_cache. Never synthesize missing tokens."""
    embed_dim = 384
    patch_embed = SimpleNamespace(patch_size=(16, 16))


def check_splits(meta):
    if set(meta.split) != {"train", "val", "test"} or meta.speaker_id.isna().any():
        raise ValueError("Require train/val/test and complete speaker IDs")
    if not meta.clip_id.is_unique or not np.array_equal(meta.sample_index, np.arange(len(meta))):
        raise ValueError("Duplicate or misaligned samples")
    for col in ["speaker_id", "clip_hash"]:
        if meta.groupby(col).split.nunique().max() != 1:
            raise ValueError(f"{col} crosses split boundaries")
    if not np.array_equal(meta.age_group, np.asarray(AGE_GROUPS)[meta.label]):
        raise ValueError("Age group mapping changed")


@torch.inference_mode()
def encode_timexer(data: Path, checkpoint: Path, out: Path):
    arrays = VoiceAgeArrays.load(data, data / "dino_tokens_vits16_grid.npy")
    check_splits(arrays.meta)
    n = len(arrays.meta)
    if arrays.dino_tokens is None or arrays.dino_tokens.shape != (n, 197, 384):
        raise ValueError("Run 04_cache_dinov3_tokens.py with the ViT-S/16 grid first")
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cfg = ck["cfg"]["model"]
    if ck["prosody_cols"] != PROSODY_COLS or not np.allclose(ck["prosody_mean"], arrays.prosody_mean, rtol=1e-4, atol=1e-5):
        raise ValueError("Training statistics do not match the frozen encoder")
    model = TimeXerDINOv3(
        arrays.seq_len, arrays.n_exog, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        e_layers=cfg["e_layers"], d_ff=cfg["d_ff"], dropout=cfg["dropout"],
        dino_token_mode=cfg["dino_token_mode"], dino_backbone=CachedViTS16(),
        n_prosody=arrays.n_prosody,
    )
    model.load_state_dict(ck["state_dict"])
    model.eval()
    # The original classification head concatenates the global token and mean patch token.
    original = model.head.net
    model.head.net = nn.Identity()
    hidden, logits = [], []
    for i in range(0, n, 80):
        sl = slice(i, i + 80)
        z = model.forward_from_cache(
            torch.tensor(arrays.dino_tokens[sl], dtype=torch.float32),
            torch.tensor(arrays.exog[sl], dtype=torch.float32).transpose(1, 2),
            torch.tensor(arrays.prosody[sl]),
        )
        hidden.append(z.numpy())
        logits.append(original(z).numpy())
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, timexer=np.concatenate(hidden), original=np.concatenate(logits),
             prosody=arrays.prosody, metadata_sha256=sha256((data / "metadata.csv").read_bytes()).hexdigest(),
             checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest())
    print(f"Cached {n} TimeXer representations, {arrays.meta.speaker_id.nunique()} disjoint speakers", flush=True)
