"""Refit a five-class head on frozen TimeXer-DINOv3 and optional CAM++ features."""
from hashlib import sha256
from pathlib import Path
import copy

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
import torch
from torch import nn
from torch.nn import functional as F

from src.common.constants import AGE_GROUPS
from src.models.voice_features import DIGEST
from src.training.age_features import check_splits

SEEDS = (42, 73, 101)
# TimeXer scale, CAM++ scale, speaker-count exponent, inverse class-count exponent.
# All variants keep the TimeXer representation. Configuration is selected on validation only.
CONFIGS = {
    "timexer": (1., 0., .25, .35),
    "fusion": (.35, 1., .25, .35),
    "fusion_equal": (.35, 1., 0., 0.),
    "fusion_balanced": (.20, 1., .30, .60),
    "fusion_regularized": (.12, 1., .15, .25),
}


def load_inputs(data: Path, cache: Path, checkpoint: Path):
    file = data / "metadata.csv"
    meta = pd.read_csv(file, dtype={"speaker_id": str, "clip_id": str})
    check_splits(meta)
    digest = sha256(file.read_bytes()).hexdigest()
    with np.load(cache / "timexer_features.npz") as old, np.load(cache / "voice_features.npz") as voice:
        if old["metadata_sha256"] != digest or voice["metadata_sha256"] != digest:
            raise ValueError("Mismatched clips or metadata order")
        if old["checkpoint_sha256"] != sha256(checkpoint.read_bytes()).hexdigest() or voice["encoder"] != DIGEST:
            raise ValueError("Cached encoders differ from serving weights")
        x = np.column_stack([old["timexer"], old["prosody"], voice["vectors"]])
        original = old["original"]
    if x.shape != (len(meta), 499) or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return meta, x, original


def metrics(labels, logits):
    pred = logits.argmax(1)
    matrix = np.bincount(labels * 5 + pred, minlength=25).reshape(5, 5)
    correct = matrix.diagonal()
    denom = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * correct / np.maximum(denom, 1)
    error = np.abs(labels - pred)
    return {
        "n": len(labels), "accuracy": float(np.mean(error == 0)),
        "macro_f1": float(np.mean(f1)), "balanced_accuracy": float(np.mean(correct / np.maximum(matrix.sum(1), 1))),
        "ordinal_mae": float(error.mean()), "within_one": float(np.mean(error <= 1)),
        "log_loss": float(-log_softmax(logits, axis=1)[np.arange(len(labels)), labels].mean()),
        "per_class_f1": dict(zip(AGE_GROUPS, f1.tolist())), "confusion": matrix.tolist(),
    }


def normalize(x_train, config):
    # Fit only on train. Elementwise scaling is folded into the first affine layer at export.
    tx, voice, _, _ = config
    scale = np.repeat([tx, .55, voice], [256, 51, 192]).astype("float32")
    return x_train.mean(0), scale / np.maximum(x_train.std(0), 1e-5)


def sample_weights(labels, speakers, config):
    _, _, by_speaker, by_class = config
    _, inverse, counts = np.unique(speakers, return_inverse=True, return_counts=True)
    freq = np.bincount(labels, minlength=5)
    w = counts[inverse].astype(float) ** -by_speaker * freq[labels].astype(float) ** -by_class
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def fit_one(train, val, config, seed):
    """Do not pass test observations to this function."""
    torch.manual_seed(seed)
    x, y, speakers = train
    vx, vy = val
    mean, scale = normalize(x, config)
    weights = sample_weights(y, speakers, config)
    xt = torch.from_numpy((x - mean) * scale)
    y = torch.as_tensor(y, dtype=torch.long)
    xv = torch.from_numpy((vx - mean) * scale)
    vy = torch.as_tensor(vy, dtype=torch.long)
    head = nn.Sequential(nn.Dropout(.24), nn.Linear(xt.shape[1], 192), nn.ReLU(), nn.Dropout(.45), nn.Linear(192, 5))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.06)
    best_loss, best_epoch = np.inf, 0
    history = []
    for epoch in range(1, 41):
        head.train()
        for idx in torch.randperm(len(xt)).split(192):
            batch = xt[idx]
            if config[1]:
                # Hide the original, highly train-fitted representation on some examples.
                batch[:, :256] *= (torch.rand(len(idx), 1) > .35)
            pred = head(batch)
            ce = F.cross_entropy(pred, y[idx], label_smoothing=.06, reduction="none")
            # Penalize large ordinal mistakes via the ranked probability score.
            cdf = pred.softmax(1).cumsum(1)[:, :4]
            target = y[idx, None] <= torch.arange(4)
            ordinal = ((cdf - target.float()) ** 2).mean(1)
            loss = ((ce + .5 * ordinal) * weights[idx]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            logits = head(xv)
            nll = F.cross_entropy(logits, vy).item()
            acc = (logits.argmax(1) == vy).float().mean().item()
        history.append({"epoch": epoch, "val_loss": nll, "val_accuracy": acc})
        if nll < best_loss - 1e-5:
            best_loss, best_epoch = nll, epoch
            best = copy.deepcopy(head.state_dict())
        if epoch - best_epoch >= 6:
            break
    first = best["1.weight"].numpy().T * scale[:, None]
    bias = best["1.bias"].numpy() - mean @ first
    return (first, bias, best["4.weight"].numpy().T, best["4.bias"].numpy()), {
        "seed": seed, "best_epoch": best_epoch, "history": history,
    }


def ensemble_logits(x, models):
    return np.mean([np.maximum(0, x @ w + b) @ v + c for w, b, v, c in models], axis=0)


def fit_candidates(meta, x, original, out):
    train = (meta.split == "train").to_numpy()
    valid = (meta.split == "val").to_numpy()
    y = meta.label.to_numpy()
    vx, vy = x[valid], y[valid]
    logs = {}
    best_score = -np.inf
    for name, config in CONFIGS.items():
        models, runs = [], []
        for seed in SEEDS:
            params, history = fit_one((x[train], y[train], meta.speaker_id.to_numpy()[train]),
                                      (vx, vy), config, seed)
            models.append(params)
            runs.append(history)
        logits = ensemble_logits(vx, models)
        result = metrics(vy, logits)
        # Prefer exact accuracy with a macro-F1 guard against majority collapse.
        score = .65 * result["accuracy"] + .35 * result["macro_f1"]
        logs[name] = {"validation": result, "score": score, "config": config, "runs": runs}
        print(name, "val:", {k: round(result[k], 4) for k in ("accuracy", "macro_f1", "log_loss")},
              "epochs:", [run["best_epoch"] for run in runs], flush=True)
        if score > best_score:
            selected, best_score, chosen, best_logits = name, score, models, logits
    temp = minimize_scalar(lambda t: -log_softmax(best_logits / t, axis=1)[np.arange(len(vy)), vy].mean(),
                           method="bounded", bounds=(.5, 3.)).x
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "age_head_v2.npz", w=np.stack([m[0] for m in chosen]),
                        b=np.stack([m[1] for m in chosen]), v=np.stack([m[2] for m in chosen]),
                        c=np.stack([m[3] for m in chosen]), temperature=np.float32(temp))
    print(f"Selected {selected} by validation. Temperature = {temp:.3f}", flush=True)
    return {"selected": selected, "temperature": float(temp), "validation_baseline": metrics(vy, original[valid]),
            "candidates": logs}
