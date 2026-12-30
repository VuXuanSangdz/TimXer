"""Evaluate one frozen V3 head on all original test clips. Never use this to tune a candidate."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import onnxruntime as ort
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "app/model"
sys.path.insert(0, str(ROOT))
from src.models.age_fusion import AgeFusion
from src.models.voice_features import RESNET_DIGEST
from src.training.age_refit import load_inputs
from src.training.age_transfer import baseline


def reference(data, indices, old, digest):
    """Use the exact deployed ONNX graph for both baselines."""
    mel = np.load(data / "mel_logspec.npy", mmap_mode="r")
    exog = np.load(data / "exog_series.npy", mmap_mode="r")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(MODEL / "timexer_age_v2.onnx"), options, providers=["CPUExecutionProvider"])
    if sess.get_modelmeta().custom_metadata_map["head_sha256"] != digest:
        raise ValueError("Rebuild V2 with app/setup_age.py")
    outputs = []
    for i in range(0, len(indices), 8):
        ids = indices[i:i+8]
        outputs.append(sess.run(None, {
            "mel": mel[ids].astype("float32"), "x_ex": exog[ids].astype("float32").transpose(0, 2, 1),
            "prosody": old[ids, 256:307], "voice": old[ids, 307:],
        }))
        if i % 240 == 0:
            print(f"ONNX reference {i + len(ids)}/{len(indices)}", flush=True)
    return tuple(map(np.vstack, zip(*outputs)))


def score_gate(labels, logits):
    """Existing call-centre score criteria only. No quality flags available for this measurement."""
    scores = np.sort(softmax(logits, axis=1), axis=1)
    keep = (scores[:, -1] >= .60) & ((scores[:, -1] - scores[:, -2]) >= .25)
    return {"kept": int(keep.sum()), "correct": int((logits.argmax(1)[keep] == labels[keep]).sum()),
            "coverage": float(keep.mean()), "true_group_counts": np.bincount(labels[keep], minlength=5).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/processed")
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints/age_v3")
    p.add_argument("--prepare-reference", action="store_true")
    args = p.parse_args()
    cache, out = args.cache or args.data, args.out
    meta, old, _ = load_inputs(args.data, cache, MODEL / "timexer_dinov3_head.pt")
    ix = np.flatnonzero(meta.split == "test")
    data_id = sha256((args.data / "metadata.csv").read_bytes()).hexdigest()
    base = MODEL / "age_head_v2.npz"
    digest = sha256(base.read_bytes()).hexdigest()
    graph = sha256((MODEL / "timexer_age_v2.onnx").read_bytes()).hexdigest()
    ref = cache / "reference_v2.npz"
    if args.prepare_reference or not ref.exists():
        v2, v1 = reference(args.data, ix, old, digest)
        if args.prepare_reference:
            np.savez(ref, v2=v2, v1=v1, graph=graph, digest=digest, data_id=data_id)
            return
    else:
        with np.load(ref) as stored:
            if stored["graph"] != graph or stored["digest"] != digest or stored["data_id"] != data_id:
                raise ValueError("Rebuild reference cache")
            v2, v1 = stored["v2"], stored["v1"]
    with np.load(cache / "resnet_features.npz") as r:
        if r["metadata_sha256"] != data_id or r["encoder"] != RESNET_DIGEST:
            raise ValueError("Invalid ResNet cache")
        voice = np.column_stack([old[ix, 307:], r["vectors"][ix]])
    fit = json.loads((out / "fit.json").read_text(encoding="utf8"))
    head = AgeFusion(out / "age_head_v3.npz", digest)
    if head.sha256 != fit["head_sha256"] or fit["v2_sha256"] != digest:
        raise ValueError("Evaluation requires the frozen selection")
    v3 = head(v2, voice)
    cached = head(baseline(old[ix], base), voice)
    agreement = float((cached.argmax(1) == v3.argmax(1)).mean())
    if not np.isfinite(v3).all() or agreement < .99:
        raise ValueError("Check exported fusion predictions")
    test = meta.iloc[ix]
    evaluator = runpy.run_path(str(ROOT / "scripts/13_evaluate_refit.py"))
    result = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "head_sha256": head.sha256, "v2_sha256": digest, "data": fit["data"],
              "variant": fit["selected"], "n_val": int((meta.split == "val").sum()),
              "check": {"onnx_vs_cache_agreement": agreement,
                        "onnx_vs_cache_max_abs_error": float(np.max(np.abs(v3 - cached)))}}
    for key, mask in [("test", np.ones(len(ix), dtype=bool)), ("vi", test.locale == "vi"), ("en", test.locale == "en")]:
        truth, speakers = test.label.to_numpy()[mask], test.speaker_id.to_numpy()[mask]
        pair = evaluator["compare"](truth, v2[mask], v3[mask], speakers)
        pair["score_gate"] = {k: score_gate(truth, z[mask]) for k, z in [("v2", v2), ("v3", v3)]}
        result[key] = pair
        print(key, pair["baseline"]["accuracy"], pair["refit"]["accuracy"], pair["refit"]["macro_f1"],
              pair["paired"], pair["score_gate"], flush=True)
    # Application deployment gate, never used to refit, interpolate or select any weights.
    result["promote"] = bool(
        result["test"]["refit"]["accuracy"] > result["test"]["baseline"]["accuracy"]
        and result["test"]["refit"]["macro_f1"] >= result["test"]["baseline"]["macro_f1"]
        and result["vi"]["refit"]["accuracy"] >= result["vi"]["baseline"]["accuracy"]
        and result["vi"]["refit"]["macro_f1"] >= result["vi"]["baseline"]["macro_f1"])
    evaluator["dashboard"](out, test, v2, v1, transfer=v3, promote=result["promote"])
    (out / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print("Promote", result["promote"], result["check"])


if __name__ == "__main__":
    main()
