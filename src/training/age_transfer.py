"""Fit an explicit five-bin task and an independent, ordinal LSVSC auxiliary task."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
import torch
from torch import nn
from torch.nn import functional as F

from src.models.age_fusion import AgeFusion
from src.training.age_refit import ensemble_logits, metrics, sample_weights

SEEDS = (42, 73, 101, 2026)
# CAM++ scale, ResNet scale, inverse speaker frequency, inverse class frequency, ordinal weight.
CONFIGS = {
    "dual": (1., 1., .30, .45, .25),
    "balanced": (1., 1., .40, .65, .40),
    "light": (1., 1., .15, .20, .15),
    "resnet": (.35, 1., .30, .50, .25),
    "cam": (1., .35, .30, .50, .25),
    "ordinal": (1., 1., .30, .40, .85),
}


def fit_one(primary, auxiliary, val, config, seed):
    torch.manual_seed(seed)
    x, y, speakers, quality = primary
    ax, ay, clusters = auxiliary
    vx, vy = val
    cam, resnet, _, _, strength = config
    weights = sample_weights(y, speakers, config[:4]) * torch.from_numpy(quality)
    aux_weights = sample_weights(ay, clusters, (0, 0, .4, .35))
    scale = np.repeat([cam, resnet], [192, 256]).astype("float32") / np.maximum(x.std(0), 1e-6)
    mean = x.mean(0)
    tx, ta, tv = (torch.from_numpy((block - mean) * scale) for block in (x, ax, vx))
    ty, tyv = (torch.tensor(z, dtype=torch.long) for z in (y, vy))
    # LSVSC has ordered descriptions only. Learn a separate set of four binary cutoffs.
    target = (torch.from_numpy(ay)[:, None] > torch.arange(4)).float()
    trunk = nn.Sequential(nn.Dropout(.24), nn.Linear(448, 192), nn.ReLU(), nn.Dropout(.45))
    main = nn.Linear(192, 5)
    aux = nn.Linear(192, 4)
    optimizer = torch.optim.AdamW(nn.ModuleList([trunk, main, aux]).parameters(), lr=.002, weight_decay=.06)
    best_epoch, best_loss = 0, float("inf")
    for epoch in range(1, 36):
        trunk.train()
        primary_batches = torch.randperm(len(ty)).split(192)
        aux_batches = torch.randperm(len(ta)).tensor_split(len(primary_batches))
        for idx, ia in zip(primary_batches, aux_batches):
            age = main(trunk(tx[idx]))
            ce = F.cross_entropy(age, ty[idx], reduction="none", label_smoothing=.055)
            cdf = age.softmax(1).cumsum(1)[:, :4]
            ranked = (cdf - (ty[idx, None] <= torch.arange(4)).float()).square().mean(1)
            loss = ((ce + .6 * ranked) * weights[idx]).mean()
            if strength and len(ia):
                binary = F.binary_cross_entropy_with_logits(aux(trunk(ta[ia])), target[ia], reduction="none")
                loss = loss + strength * (binary.mean(1) * aux_weights[ia]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        trunk.eval()
        with torch.no_grad():
            nll = F.cross_entropy(main(trunk(tv)), tyv).item()
        if nll < best_loss - 1e-5:
            best_epoch, best_loss = epoch, nll
            a, b = deepcopy(trunk[1].state_dict()), deepcopy(main.state_dict())
        if epoch - best_epoch >= 6:
            break
    w = a["weight"].numpy().T * scale[:, None]
    params = (w, a["bias"].numpy() - mean @ w, b["weight"].numpy().T, b["bias"].numpy())
    return params, best_epoch


def baseline(x, base):
    with np.load(base) as h:
        return ensemble_logits(x, list(zip(h["w"], h["b"], h["v"], h["c"]))) / h["temperature"]


def calibrate(y, scores):
    return float(minimize_scalar(lambda t: -log_softmax(scores / t, axis=1)[np.arange(len(y)), y].mean(),
                                 bounds=(.5, 3.), method="bounded").x)


def measure(y, scores):
    report = metrics(y, scores)
    return {k: report[k] for k in ("accuracy", "macro_f1", "log_loss")}


def train(primary, auxiliary, validation, counts, base, out):
    """All candidates, blending, stopping and calibration use only training and validation sets."""
    x, y, v2_inputs = validation
    v2 = baseline(v2_inputs, base)
    v2_digest = sha256(base.read_bytes()).hexdigest()
    log = {"data": counts, "seeds": SEEDS, "validation_v2": measure(y, v2), "runs": {}}
    best_score = -np.inf
    for name, config in CONFIGS.items():
        runs = [fit_one(primary, auxiliary, (x, y), config, seed) for seed in SEEDS]
        params = [r[0] for r in runs]
        epochs = [r[1] for r in runs]
        logits = ensemble_logits(x, params)
        initial_temp = calibrate(y, logits)
        logits /= initial_temp
        result = {"config": config, "epochs": epochs, "voice_only": measure(y, logits), "mixtures": {}}
        for weight in (.2, .4, .6, .8):
            mix = weight * v2 + (1. - weight) * logits
            val = measure(y, mix)
            score = .65 * val["accuracy"] + .35 * val["macro_f1"]
            result["mixtures"][weight] = {**val, "score": score}
            if score > best_score:
                best_score, choice, fraction, scores, chosen, t = score, name, weight, mix, params, initial_temp
        log["runs"][name] = result
        print(name, epochs, "validation", {k: round(v["score"], 4) for k, v in result["mixtures"].items()}, flush=True)
    temp = calibrate(y, scores)
    out.mkdir(exist_ok=True, parents=True)
    head = out / "age_head_v3.npz"
    w, b, v, c = map(np.stack, zip(*chosen))
    np.savez_compressed(head, w=w, b=b, v=v / t, c=c / t, v2_sha256=v2_digest,
                        baseline=np.float32(fraction), temperature=np.float32(temp))
    final = AgeFusion(head, v2_digest)
    exported = final(v2, x)
    np.testing.assert_allclose(exported, scores / temp, atol=1e-5)
    log.update(selected=choice, v2_fraction=fraction, temperature=temp, voice_temperature=t,
               validation_v3=measure(y, exported), head_sha256=final.sha256, v2_sha256=v2_digest)
    print("Selected", choice, fraction, log["validation_v3"], flush=True)
    # Fixed-configuration comparisons on validation only. No test labels inform these controls.
    n = counts["original_train"]
    for name, subset in [("original_only", tuple(a[:n] for a in primary)), ("with_cv22", primary)]:
        config = (*CONFIGS[choice][:4], 0.)
        ablated = [fit_one(subset, auxiliary, (x, y), config, seed)[0] for seed in SEEDS]
        raw = ensemble_logits(x, ablated)
        mix = fraction * v2 + (1 - fraction) * raw / calibrate(y, raw)
        log["validation_" + name] = measure(y, mix / calibrate(y, mix))
        print(name, log["validation_" + name], flush=True)
    (out / "fit.json").write_text(json.dumps(log, indent=2), encoding="utf8")
