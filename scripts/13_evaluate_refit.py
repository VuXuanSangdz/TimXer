"""Compare V2 with V1 on held-out speakers using both outputs of a single ONNX graph."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import runpy
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training.age_refit import ensemble_logits, load_inputs, metrics


def bootstrap(labels, previous, current, speakers):
    _, inv, counts = np.unique(speakers, return_inverse=True, return_counts=True)
    delta = (current.argmax(1) == labels).astype(int) - (previous.argmax(1) == labels)
    gains = np.bincount(inv, weights=delta)
    ix = np.random.default_rng(42).integers(len(counts), size=(5000, len(counts)))
    boot = gains[ix].sum(1) / counts[ix].sum(1)
    return {"speakers": len(counts), "delta": float(delta.mean()),
            "ci95": np.quantile(boot, [.025, .975]).tolist(),
            "mean_per_speaker_delta": float(np.mean(gains / counts))}


def compare(labels, old, new, speakers):
    return {"baseline": metrics(labels, old), "refit": metrics(labels, new),
            "paired": bootstrap(labels, old, new, speakers)}


def dashboard(folder, test, new, old, *, transfer=None, promote=False):
    """Save aggregates only. Align all predictions by clip before paired resampling."""
    demo = runpy.run_path(str(ROOT / "scripts/10_evaluate_demo.py"))
    order = np.argsort(test.clip_id.to_numpy())
    rows = test.iloc[order]
    keys = list(zip(rows.clip_id, rows.speaker_id, rows.age_group, rows.locale))
    speaker = rows.speaker_id.to_numpy()
    truth = rows.label.to_numpy()
    models, predictions = [], []
    models_to_score = [("V2 · DINOv3 + CAM++", "age_v2", new),
                       ("V1 · DINOv3 (ONNX)", "age_v1_onnx", old)]
    if transfer is not None:
        models_to_score.insert(0 if promote else 1, ("V3 · V2 + WeSpeaker", "age_v3", transfer))
    for name, key, raw in models_to_score:
        probs = softmax(raw[order], axis=1)
        pred, conf = probs.argmax(1), probs.max(1)
        slices = {}
        for lang in ("all", "en", "vi"):
            mask = np.ones(len(rows), bool) if lang == "all" else (rows.locale == lang).to_numpy()
            slices[lang] = demo["summarize"](truth[mask], pred[mask], conf[mask], speaker[mask])
        models.append({"name": name, "run": key, "slices": slices})
        predictions.append(pred)
    for run in demo["RUNS"]:
        labels, pred, _ = demo["read_run"](ROOT / "checkpoints" / run / "test_predictions.csv")
        if labels != keys:
            raise ValueError(f"Mismatched test split for {run}")
        predictions.append(pred)
    ci = demo["paired_intervals"](truth, predictions, speaker)
    data = {"models": models, "intervals": dict(zip([m["run"] for m in models] + list(demo["RUNS"]), ci))}
    (folder / "demo_aggregate.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/processed")
    p.add_argument("--cache", type=Path)
    p.add_argument("--directory", type=Path, default=ROOT / "checkpoints/age_v2")
    args = p.parse_args()
    folder = args.directory
    manifest = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    head = folder / "age_head_v2.npz"
    meta, features, base = load_inputs(args.data, args.cache or args.data, ROOT / "app/model/timexer_dinov3_head.pt")
    indices = np.flatnonzero(meta.split == "test")
    mel = np.load(args.data / "mel_logspec.npy", mmap_mode="r")
    exog = np.load(args.data / "exog_series.npy", mmap_mode="r")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 5
    sess = ort.InferenceSession(str(folder / "timexer_age_v2.onnx"), options, providers=["CPUExecutionProvider"])
    digest = sha256(head.read_bytes()).hexdigest()
    if sess.get_modelmeta().custom_metadata_map["head_sha256"] != digest:
        raise ValueError("Rebuild the model after training")
    old, new = [], []
    for i in range(0, len(indices), 8):
        ids = indices[i:i+8]
        pred, ref = sess.run(None, {
            "mel": mel[ids].astype("float32"), "x_ex": exog[ids].astype("float32").transpose(0, 2, 1),
            "prosody": features[ids, 256:307], "voice": features[ids, 307:],
        })
        old.append(ref)
        new.append(pred)
        if i % 160 == 0:
            print(f"ONNX test {i + len(ids)}/{len(indices)}", flush=True)
    old, new = np.vstack(old), np.vstack(new)
    with np.load(head) as h:
        cached = ensemble_logits(features[indices], list(zip(h["w"], h["b"], h["v"], h["c"]))) / h["temperature"]
    check = {"onnx_vs_cache_agreement": float((new.argmax(1) == cached.argmax(1)).mean()),
             "onnx_vs_cache_max_abs_error": float(np.max(np.abs(cached - new))),
             "baseline_onnx_vs_cache_agreement": float((old.argmax(1) == base[indices].argmax(1)).mean())}
    if not np.isfinite(new).all() or min(check["onnx_vs_cache_agreement"], check["baseline_onnx_vs_cache_agreement"]) < .99:
        raise ValueError(f"Encoder/cache parity failed: {check}")
    test = meta.iloc[indices]
    labels, speakers = test.label.to_numpy(), test.speaker_id.to_numpy()
    result = {"head_sha256": digest, "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "variant": manifest["selected"], "check": check}
    for key, mask in [("test", np.ones(len(test), dtype=bool)), ("vi", test.locale == "vi"), ("en", test.locale == "en")]:
        result[key] = compare(labels[mask], old[mask], new[mask], speakers[mask])
        print(key, result[key]["baseline"]["accuracy"], result[key]["refit"]["accuracy"], result[key]["paired"])
    result["n_train"] = int((meta.split == "train").sum())
    result["n_val"] = int((meta.split == "val").sum())
    dashboard(folder, test, new, old)
    (folder / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Parity", check)


if __name__ == "__main__":
    main()
