"""Check exported artifacts, old-model compatibility and the measured comparison."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from app.backend.inference import VoiceAgePredictor

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "app/model"
HEAD = MODEL / "age_head_v2.npz"


def test_head_and_report():
    report = json.loads((MODEL / "age_v2_comparison.json").read_text(encoding="utf-8"))
    assert sha256(HEAD.read_bytes()).hexdigest() == report["head_sha256"]
    with np.load(HEAD) as data:
        assert data["w"].shape == (3, 499, 192)
        assert data["v"].shape == (3, 192, 5)
        assert all(np.isfinite(data[k]).all() for k in data.files)
        assert .5 <= data["temperature"] <= 3
    for which in ("baseline", "refit"):
        cm = np.array(report["test"][which]["confusion"])
        vi = np.array(report["vi"][which]["confusion"])
        en = np.array(report["en"][which]["confusion"])
        np.testing.assert_array_equal(cm, vi + en)
        assert cm.sum() == report["test"][which]["n"]
        assert cm.trace() / cm.sum() == pytest.approx(report["test"][which]["accuracy"])
    assert report["check"]["onnx_vs_cache_agreement"] > .99
    assert report["test"]["paired"]["speakers"] == 454
    assert report["test"]["refit"]["accuracy"] > report["test"]["baseline"]["accuracy"]
    assert report["test"]["refit"]["macro_f1"] > report["test"]["baseline"]["macro_f1"]


@pytest.mark.skipif(not (MODEL / "timexer_age_v2.onnx").is_file(), reason="Run python app/setup_age.py")
def test_serving_preserves_old_logits():
    enhanced = VoiceAgePredictor(version="v2")
    assert enhanced.voice is not None
    assert enhanced.info["model_file"] == "timexer_age_v2.onnx"
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    original = ort.InferenceSession(str(MODEL / "timexer_dinov3.onnx"), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    batch = {k: rng.normal(size=shape).astype(np.float32) for k, shape in
             [("mel", (1, 128, 251)), ("prosody", (1, 51)), ("x_ex", (1, 251, 13))]}
    voice = enhanced.voice(rng.normal(size=80000).astype(np.float32))[None]
    new, old = enhanced.sess.run(None, {**batch, "voice": voice})
    np.testing.assert_allclose(old, original.run(None, batch)[0], atol=1e-4)
    served = enhanced._run(**batch, voice=voice)
    np.testing.assert_allclose(served, new[0], atol=1e-5)
    assert not np.allclose(new, old)
