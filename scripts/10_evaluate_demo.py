"""Rebuild the public evaluation from the historical runs and paired ONNX aggregates."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.constants import AGE_GROUPS as GROUPS  # noqa: E402

RUNS = {
    "timexer_dinov3_vits16": "DINOv3 nối dải tần + ngữ điệu",
    "timexer_baseline_linear_patch": "Linear + ngữ điệu",
    "timexer_dinov3_vits16_noprosody": "DINOv3 nối dải tần",
    "timexer_baseline_linear_patch_noprosody": "Linear",
    "timexer_dinov3_vits16_temporal_mean": "DINOv3 trung bình tần số",
    "timexer_dinov3_vits16_grid": "DINOv3 lưới 196 token",
}
K = len(GROUPS)
DRAWS = 2000
SEED = 42
OUTPUT = ROOT / "app/frontend/evaluation.json"


def read_run(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["clip_id"])
    keys = [(r["clip_id"], r["speaker_id"], r["age_group"], r["locale"]) for r in rows]
    if not rows or len({k[0] for k in keys}) != len(rows) or any(not all(k) for k in keys):
        raise ValueError(f"{path} contains missing or duplicate identifiers")
    prob = np.array([[float(r["p_" + g]) for g in GROUPS] for r in rows])
    pred = np.array([GROUPS.index(r["pred_group"]) for r in rows])
    if not (np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(1), 1)
            and np.array_equal(pred, prob.argmax(1))):
        raise ValueError(f"Inconsistent probabilities in {path}")
    return keys, pred, prob.max(1)


def f1(cm):
    """Last two axes are true and predicted class. Fixed K, zero_division=0."""
    numerator = 2 * np.diagonal(cm, axis1=-2, axis2=-1)
    return numerator / np.maximum(cm.sum(-2) + cm.sum(-1), 1)


def summarize(y, pred, conf, speaker):
    cm = np.bincount(K * y + pred, minlength=K*K).reshape(K, K)
    correct = pred == y
    thresholds = []
    for pct in range(0, 100, 10):
        keep = conf >= pct / 100
        thresholds.append({"pct": pct, "kept": int(keep.sum()), "correct": int(correct[keep].sum())})
    return {
        "clips": len(y), "speakers": len(np.unique(speaker)),
        "speakers_by_class": [len(np.unique(speaker[y == i])) for i in range(K)],
        "matrix": cm.tolist(), "macro_f1": float(f1(cm).mean()), "f1": f1(cm).tolist(),
        "accuracy": float(correct.mean()), "mean_score": float(conf.mean()),
        "within_one": float((np.abs(pred - y) <= 1).mean()), "thresholds": thresholds,
    }


def paired_intervals(y, predictions, speaker):
    """Resample speakers with replacement. Keep their clips together across all runs."""
    unique, index = np.unique(speaker, return_inverse=True)
    rng = np.random.default_rng(SEED)
    draw = rng.integers(len(unique), size=(DRAWS, len(unique)))
    samples = []
    for pred in predictions:
        by_speaker = np.zeros((len(unique), K, K), dtype=np.int32)
        np.add.at(by_speaker, (index, y, pred), 1)
        # Limit peak memory when each draw contains hundreds of speakers.
        matrices = np.concatenate([by_speaker[part].sum(1) for part in np.array_split(draw, 40)])
        samples.append(f1(matrices).mean(1))
    return [np.quantile(samples[0] - scores, [.025, .975]).tolist() for scores in samples]


def build():
    keys = None
    runs = []
    for run in RUNS:
        ids, pred, score = read_run(ROOT / "checkpoints" / run / "test_predictions.csv")
        if keys is not None and keys != ids:
            raise ValueError(f"Different evaluation samples or labels in {run}")
        keys = ids
        runs.append((pred, score))
    speaker = np.array([k[1] for k in keys])
    y = np.array([GROUPS.index(k[2]) for k in keys])
    locale = np.array([k[3] for k in keys])
    refit = ROOT / "checkpoints/age_v3/demo_aggregate.json"
    if not refit.exists():
        refit = ROOT / "checkpoints/age_v2/demo_aggregate.json"
    if refit.exists():
        report = json.loads(refit.read_text(encoding="utf-8"))
        intervals, models = report["intervals"], report["models"]
        for model in models:
            model["delta_ci"] = intervals[model["run"]]
            if model["slices"]["all"]["clips"] != len(keys):
                raise ValueError("Historical and ONNX evaluation sizes differ")
    else:
        intervals = dict(zip(RUNS, paired_intervals(y, [p for p, _ in runs], speaker)))
        models = []
    for (run, title), (pred, conf) in zip(RUNS.items(), runs):
        slices = {}
        for lang in ["all", *sorted(set(locale))]:
            mask = np.ones(len(y), dtype=bool) if lang == "all" else locale == lang
            slices[lang] = summarize(y[mask], pred[mask], conf[mask], speaker[mask])
        models.append({"run": run, "name": title, "delta_ci": intervals[run], "slices": slices})
    return {"groups": GROUPS, "draws": DRAWS, "seed": SEED, "models": models}


def export_html(target, data):
    base = OUTPUT.parent
    page = (base / "evaluation.html").read_text(encoding="utf-8")
    css = (base / "evaluation.css").read_text(encoding="utf-8")
    js = (base / "evaluation.js").read_text(encoding="utf-8")
    embedded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    page = page.replace('<link rel="stylesheet" href="evaluation.css">', f"<style>{css}</style>")
    page = page.replace('<script src="evaluation.js"></script>',
                        f'<script type="application/json" id="embedded">{embedded}</script><script>{js}</script>')
    target.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="Optional path to a self-contained offline report")
    args = parser.parse_args()
    data = build()
    if args.html:
        export_html(args.html, data)
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                      encoding="utf-8")
    for model in data["models"]:
        s = model["slices"]["all"]
        print(f"{model['run']}  F1={s['macro_f1']:.4f}  accuracy={s['accuracy']:.2%}  "
              f"95% CI (proposed - run)={model['delta_ci']}")
