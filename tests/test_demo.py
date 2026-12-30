"""Exercise the shipped ONNX graph, HTTP flow and frozen evaluation. No microphone or network."""
import io
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.backend import main
from app.backend.inference import AudioInputError, VoiceAgePredictor, check_signal
from src.common.constants import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[1]


def wav(samples):
    stream = io.BytesIO()
    sf.write(stream, samples, SAMPLE_RATE, format="WAV")
    return {"file": ("demo.wav", stream.getvalue(), "audio/wav")}


def test_signal():
    for samples in [np.ones(10), np.zeros(SAMPLE_RATE), np.ones(SAMPLE_RATE), np.full(SAMPLE_RATE, np.nan)]:
        with pytest.raises(AudioInputError):
            check_signal(samples)
    assert any("vỡ" in msg for msg in check_signal(np.tile([-1., 1.], SAMPLE_RATE)))


def test_sensitivity_uses_original_class_and_does_not_mutate(monkeypatch):
    model = VoiceAgePredictor.__new__(VoiceAgePredictor)
    mel = np.arange(251, dtype=np.float32).reshape(1, 1, 251)
    pro = np.ones((1, 51))
    calls = []

    def infer(m, x, p, voice=None):
        calls.append((m.copy(), p.copy()))
        return np.log([.1, .6, .1, .1, .1])

    monkeypatch.setattr(model, "_run", infer)
    out = model._analyze(mel, None, pro, 0, .5)
    assert out["drop_pp"] == [40.] * 5
    assert out["neutral_prosody"]["pred_group"] == "18-29"
    assert out["neutral_prosody"]["original_group_score"] == pytest.approx(.1)
    assert len(calls) == 6 and not calls[-1][1].any()
    assert calls[0][0][0, 0, 49] == calls[4][0][0, 0, 250] == 125
    assert calls[0][0][0, 0, 50] == 50
    np.testing.assert_array_equal(mel.ravel(), np.arange(251))
    assert pro.min() == 1


def test_api(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(main, "PRIVATE_RAW_DIR", tmp_path / "private")
    with TestClient(main.app) as client:
        assert client.get("/api/health").json()["backend"] == "onnxruntime"
        assert client.get("/api/history").json() == []
        assert client.get("/api/history?limit=-1").status_code == 422
        assert client.post("/api/predict", files=wav(np.zeros(SAMPLE_RATE))).status_code == 422
        assert client.post("/api/predict", files={"file": ("bad.wav", b"broken")}).status_code == 422
        assert client.get("/api/history").json() == []
        # Variable-frequency test signal for integration only, not a labeled speech sample.
        t = np.arange(SAMPLE_RATE * 4) / SAMPLE_RATE
        audio = wav((.3 + .25 * np.sin(15 * t)) * np.sin(2 * np.pi * (150 * t + 8 * t**2)))
        data = {"recorded_at": "2026-01-01T12:00:00", "source": "mic"}
        fast = client.post("/api/predict", data=data, files=audio).json()
        full = client.post("/api/predict", data={**data, "explain": "true"}, files=audio).json()
        assert "analysis" not in fast and fast["probs"] == pytest.approx(full["probs"])
        assert sum(full["probs"].values()) == pytest.approx(1)
        assert np.shape(full["analysis"]["mel"]) == (128, 251)
        assert len(full["analysis"]["drop_pp"]) == 5
        assert 0 <= full["analysis"]["neutral_prosody"]["original_group_score"] <= 1
        assert not main.PRIVATE_RAW_DIR.exists()
        entries = client.get("/api/history").json()
        assert len(entries) == 2 and "analysis" not in entries[0]
        owner = client.cookies["timexer_history"]
        client.cookies.clear()
        assert client.get("/api/history").json() == []
        assert client.delete("/api/history").status_code == 200
        client.cookies.clear()
        client.cookies.set("timexer_history", owner)
        assert len(client.get("/api/history").json()) == 2
        assert client.delete("/api/history").status_code == 200
        assert client.get("/api/history").json() == []
        assert client.post("/api/collect", data={"age": "25"}, files=audio).status_code == 400
        meta = {"age": "25", "consent": "true", "speaker_id": "spk_test"}
        for invalid in [{"age": "nan"}, {"age": "-1"}, {"age_group": "65+"}]:
            assert client.post("/api/collect", data=meta | invalid, files=audio).status_code == 400
        assert client.post("/api/collect", data=meta, files=wav(np.zeros(SAMPLE_RATE))).status_code == 422
        assert client.post("/api/collect", data=meta, files={"file": ("bad.wav", b"bad")}).status_code == 422
        assert not main.PRIVATE_RAW_DIR.exists()
        saved = client.post("/api/collect", data=meta, files=audio).json()
        assert saved["age_group"] == "18-29"
        record = main.PRIVATE_RAW_DIR / (saved["clip_id"] + ".json")
        assert json.loads(record.read_text(encoding="utf-8"))["speaker_id"] == "spk_test"
        assert client.get("/api/collect/stats").json()["total"] == 1


def test_evaluation_matches_runs():
    module = runpy.run_path(str(ROOT / "scripts/10_evaluate_demo.py"))
    data = module["build"]()
    assert json.loads(module["OUTPUT"].read_text(encoding="utf-8")) == data
    for model in data["models"]:
        if model["run"] in ("age_v2", "age_v1_onnx", "age_v3"):
            report = "age_v3_comparison.json" if model["run"] == "age_v3" else "age_v2_comparison.json"
            refit = json.loads((ROOT / "app/model" / report).read_text(encoding="utf-8"))
            key = "baseline" if model["run"] == "age_v1_onnx" else "refit"
            for lang, subset in [("all", "test"), ("vi", "vi"), ("en", "en")]:
                assert model["slices"][lang]["matrix"] == refit[subset][key]["confusion"]
                assert model["slices"][lang]["accuracy"] == pytest.approx(refit[subset][key]["accuracy"])
            continue
        ref = json.loads((ROOT / "checkpoints" / model["run"] / "train_meta.json").read_text(encoding="utf-8"))
        s = model["slices"]["all"]
        assert s["matrix"] == ref["test_metrics"]["confusion_matrix"]
        assert s["macro_f1"] == pytest.approx(ref["test_metrics"]["macro_f1"])
        assert s["thresholds"][0]["kept"] == s["clips"]
        assert s["thresholds"][0]["correct"] / s["clips"] == s["accuracy"]
    vi = data["models"][0]["slices"]["vi"]
    assert vi["speakers"] == 17 and vi["speakers_by_class"][-1] == 0
