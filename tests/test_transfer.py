"""Integrity, separation, deployment and fixed-test checks for the Vietnamese transfer experiment."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from app.backend.inference import VoiceAgePredictor
from src.models.age_fusion import AgeFusion

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "app/model"
V3 = MODEL / "age_head_v3.npz"
REPORT = MODEL / "age_v3_comparison.json"


def test_fusion_integrity():
    fit = json.loads((ROOT / "checkpoints/age_v3/fit.json").read_text(encoding="utf8"))
    report = json.loads(REPORT.read_text(encoding="utf8"))
    digest = sha256((MODEL / "age_head_v2.npz").read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        AgeFusion(V3, "wrong")
    fusion = AgeFusion(V3, digest)
    assert fusion.sha256 == report["head_sha256"] == fit["head_sha256"]
    assert fit["v2_sha256"] == digest == report["v2_sha256"]
    assert report["data"] == fit["data"]
    counts = fit["data"]
    assert counts["lsv"] == sum(counts["lsv_ordered_counts"])
    assert counts["cv22"] == sum(counts["cv22_counts"])
    assert counts["lsv_ordered_counts"][-1] > 0
    assert counts["quality_passed"] == (counts["cv22"] + counts["lsv"] + counts["excluded_cap"]
                                         + counts["excluded_similarity"])
    with pytest.raises(ValueError):
        fusion(np.zeros((1, 5)), np.zeros((1, 192)))
    x = np.random.default_rng(7).normal(size=(4, 448)).astype("float32")
    logits = np.zeros((4, 5), dtype="float32")
    np.testing.assert_allclose(fusion(logits, x), np.vstack([fusion(a[None], b[None])
                               for a, b in zip(logits, x)]), atol=2e-5)


def test_validation_selection_and_test_coverage():
    report = json.loads(REPORT.read_text(encoding="utf8"))
    fit = json.loads((ROOT / "checkpoints/age_v3/fit.json").read_text(encoding="utf8"))
    best = fit["runs"][fit["selected"]]["mixtures"][str(fit["v2_fraction"])]
    assert best["score"] == max(m["score"] for r in fit["runs"].values() for m in r["mixtures"].values())
    old = json.loads((MODEL / "age_v2_comparison.json").read_text(encoding="utf8"))
    assert report["check"]["onnx_vs_cache_agreement"] >= .99
    assert report["test"]["paired"]["speakers"] == 454
    for key, n in [("vi", 361), ("en", 894), ("test", 1255)]:
        r = report[key]
        assert r["baseline"]["confusion"] == old[key]["refit"]["confusion"]
        matrix = np.array(r["refit"]["confusion"])
        np.testing.assert_array_equal(matrix.sum(1), np.array(r["baseline"]["confusion"]).sum(1))
        assert matrix.sum() == n
        assert r["refit"]["accuracy"] == pytest.approx(matrix.trace() / n)
        for gate in r["score_gate"].values():
            assert gate["kept"] == sum(gate["true_group_counts"])
            assert 0 <= gate["correct"] <= gate["kept"] <= n
            assert gate["coverage"] == pytest.approx(gate["kept"] / n)


@pytest.mark.skipif(not (MODEL / "resnet34.onnx").is_file(), reason="Run python app/setup_age.py --v3")
def test_fusion_serving():
    model = VoiceAgePredictor(version="v3")
    rng = np.random.default_rng(11)
    audio = rng.normal(size=80000).astype("float32")
    x = np.concatenate([model.voice(audio), model.resnet(audio)])[None]
    batch = {k: rng.normal(size=shape).astype("float32") for k, shape in
             [("mel", (1, 128, 251)), ("prosody", (1, 51)), ("x_ex", (1, 251, 13))]}
    old = model.sess.run(["age_logits"], {**batch, "voice": x[:, :192]})[0]
    assert model.info["fusion_file"] == V3.name
    served = model._run(**batch, voice=x)
    np.testing.assert_allclose(served, model.fusion(old, x)[0], atol=1e-5)
    assert not np.allclose(served, old[0])
    assert VoiceAgePredictor(version="auto").info.get("fusion_file") == (
        None if model.info["experimental"] else V3.name)
