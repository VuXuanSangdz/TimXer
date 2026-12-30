"""
Suy luận TimeXer-DINOv3: audio bytes -> tiền xử lý -> (mel, exog) -> mô hình -> xác suất 5 nhóm tuổi.

Ưu tiên ONNX (app/model/timexer_dinov3.onnx, xuất bởi scripts/07_export_model.py);
nếu không có thì dựng model PyTorch (backbone DINOv3 từ timm + trọng số TimeXer trong checkpoint).
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
for p in (ROOT,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.common.constants import AGE_GROUP_LABELS_VI, AGE_GROUPS, SAMPLE_RATE  # noqa: E402
from src.data.audio_processing import load_audio, process_samples  # noqa: E402

MODEL_DIR = APP_DIR / "model"


class AudioInputError(ValueError):
    """Lỗi bản ghi có thể hướng dẫn người dùng khắc phục."""


def check_signal(samples: np.ndarray, *, short_reply: bool = False) -> list[str]:
    """Check amplitude before peak normalization. This is not speech detection."""
    if len(samples) < 0.8 * SAMPLE_RATE:
        raise AudioInputError("Bản ghi quá ngắn. Hãy nói liên tục trong 3–8 giây.")
    if not np.isfinite(samples).all():
        raise AudioInputError("Âm thanh chứa giá trị không hợp lệ. Hãy chọn tệp khác.")
    frame = SAMPLE_RATE // 50
    frames = samples[:len(samples) // frame * frame].reshape(-1, frame)
    rms = np.std(frames, axis=1)
    # A spoken "có" can last less than 400 ms. Only conversational STT opts in.
    active_frames = np.count_nonzero(rms >= 0.001)
    if active_frames < (6 if short_reply else 20):
        raise AudioInputError("Tín hiệu quá yếu hoặc gần như im lặng. Kiểm tra micro và ghi lại.")
    warnings = []
    if np.mean(np.abs(samples) >= 0.999) > 0.01:
        warnings.append("Âm thanh có dấu hiệu vỡ tiếng. Hãy giảm âm lượng đầu vào.")
    if active_frames < 100:
        warnings.append("Có ít hơn 2 giây tín hiệu rõ. Thử đọc một câu dài hơn.")
    return warnings


def softmax(logits: np.ndarray) -> np.ndarray:
    if not np.isfinite(logits).all():
        raise RuntimeError("Invalid model output")
    scores = np.exp(logits - logits.max())
    return scores / scores.sum()


class VoiceAgePredictor:
    def __init__(self, model_dir: Path = MODEL_DIR, checkpoint: Path | None = None, *, version=None):
        self.model_dir = Path(model_dir)
        self.backend = None
        self.info: dict = {}
        # Chuẩn hoá prosody token (mean/std train) — lấy từ model_card.json hoặc checkpoint
        self.prosody_cols: list[str] | None = None
        self.prosody_mean: np.ndarray | None = None
        self.prosody_std: np.ndarray | None = None
        onnx_path = self.model_dir / "timexer_dinov3.onnx"
        meta_path = self.model_dir / "model_card.json"
        if meta_path.exists():
            self.info = json.loads(meta_path.read_text(encoding="utf-8"))
            if self.info.get("prosody"):
                self._set_prosody(self.info["prosody"]["cols"], self.info["prosody"]["mean"], self.info["prosody"]["std"])
        self.voice = None
        self.fusion = self.resnet = None
        version = version or os.getenv("TIMEXER_AGE_VERSION", "auto")
        if version not in ("auto", "v2", "v3"):
            raise ValueError("Expected auto, v2 or v3 for TIMEXER_AGE_VERSION")
        enhanced = self.model_dir / "timexer_age_v2.onnx"
        comparison = self.model_dir / "age_v2_comparison.json"
        cam = self.model_dir / "campplus.onnx"
        if enhanced.is_file() and comparison.is_file() and cam.is_file():
            from src.models.voice_features import VoiceFeatures

            report = json.loads(comparison.read_text(encoding="utf-8"))
            self.voice = VoiceFeatures(cam)
            self._init_onnx(enhanced)
            if self.sess.get_modelmeta().custom_metadata_map.get("head_sha256") != report["head_sha256"]:
                raise RuntimeError("Age graph and evaluation are from different runs. Rebuild with app/setup_age.py.")
            v3 = self.model_dir / "age_v3_comparison.json"
            extra = self.model_dir / "resnet34.onnx"
            head = self.model_dir / "age_head_v3.npz"
            if version != "v2" and v3.is_file() and extra.is_file() and head.is_file():
                from src.models.age_fusion import AgeFusion

                latest = json.loads(v3.read_text(encoding="utf8"))
                if version == "v3" or latest["promote"]:
                    self.fusion = AgeFusion(head, report["head_sha256"])
                    if latest["head_sha256"] != self.fusion.sha256 or latest["v2_sha256"] != report["head_sha256"]:
                        raise RuntimeError("V3 evaluation and weights do not match")
                    self.resnet = VoiceFeatures(extra, resnet=True)
                    report = latest
                    report["n_train"] = report["data"]["original_train"] + report["data"]["cv22"]
            tested = report["test"]["refit"]
            self.info.pop("best_epoch", None)
            self.info.update({
                "run_name": "TimeXer-DINOv3 + CAM++ v2", "exported_at": report["time_utc"],
                "architecture": "Frozen DINOv3 ViT-S/16 and TimeXer, CAM++, three refitted classification heads",
                "onnx_inputs": self.in_names, "trainable_params": 3 * ((499 + 1) * 192 + 193 * 5),
                "n_train": report["n_train"], "n_val": report["n_val"], "n_test": tested["n"],
                "test_vi_accuracy": report["vi"]["refit"]["accuracy"],
                "test_vi_speakers": report["vi"]["paired"]["speakers"],
                "baseline_accuracy": report["test"]["baseline"]["accuracy"],
                **{"test_" + key: tested[key] for key in (
                    "accuracy", "balanced_accuracy", "macro_f1", "ordinal_mae", "within_one", "per_class_f1"
                )},
            })
            if self.fusion is not None:
                self.info.update({
                    "run_name": "TimeXer-DINOv3 + CAM++ + WeSpeaker v3",
                    "architecture": "Frozen V2 and WeSpeaker ResNet34-LM, four heads trained with ordinal LSVSC supervision",
                    "n_auxiliary": report["data"]["lsv"], "fusion_file": head.name,
                    "trainable_params": 4 * (449 * 192 + 193 * 9),
                    "experimental": not report["promote"],
                })
            elif version == "v3":
                raise RuntimeError("Missing V3 files. Run python app/setup_age.py --v3")
        elif version != "auto":
            raise RuntimeError("Requested age model needs the V2 graph. Run python app/setup_age.py")
        elif onnx_path.exists():
            self._init_onnx(onnx_path)
        else:
            self._init_torch(checkpoint or self._find_checkpoint())

    def _set_prosody(self, cols, mean, std) -> None:
        self.prosody_cols = list(cols)
        self.prosody_mean = np.asarray(mean, dtype=np.float32)
        self.prosody_std = np.asarray(std, dtype=np.float32)

    def _prosody_vector(self, scalars: dict) -> np.ndarray | None:
        if self.prosody_cols is None:
            return None
        v = np.array([float(scalars.get(c, np.nan)) for c in self.prosody_cols], dtype=np.float32)
        v = np.where(np.isfinite(v), v, self.prosody_mean)  # thiếu -> mean train
        z = (v - self.prosody_mean) / self.prosody_std
        return np.clip(z, -6.0, 6.0).astype(np.float32)[None]  # [1, n_prosody]

    # ------------------------------------------------------------------ init
    def _find_checkpoint(self) -> Path:
        cands = [self.model_dir / "timexer_dinov3_head.pt", *sorted((ROOT / "checkpoints").glob("timexer_dinov3*/best_model.pt"))]
        for c in cands:
            if c.exists():
                return c
        raise FileNotFoundError("Không tìm thấy model ONNX hoặc checkpoint TimeXer-DINOv3.")

    def _init_onnx(self, path: Path) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.in_names = [i.name for i in self.sess.get_inputs()]
        self.backend = "onnxruntime"
        self.info.setdefault("model_file", path.name)

    def _init_torch(self, ckpt_path: Path) -> None:
        import torch
        import yaml

        from src.models.timexer_dinov3 import TimeXerDINOv3

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg") or yaml.safe_load(open(ROOT / "configs" / "voice_age_dinov3.yaml", encoding="utf-8"))
        m = cfg["model"]
        if "prosody_cols" in ck and self.prosody_cols is None:
            self._set_prosody(ck["prosody_cols"], ck["prosody_mean"], ck["prosody_std"])
        n_prosody = len(self.prosody_cols) if (self.prosody_cols and m.get("use_prosody", False)) else 0
        if n_prosody == 0:
            self.prosody_cols = None
        self.model = TimeXerDINOv3(
            seq_len=int(ck.get("seq_len", 251)), n_exog=int(ck.get("n_exog", 13)), n_classes=len(AGE_GROUPS),
            d_model=m["d_model"], n_heads=m["n_heads"], e_layers=m["e_layers"], d_ff=m["d_ff"], dropout=m["dropout"],
            dino_model=m["dino_model"], dino_pretrained=True, dino_img_size=m["dino_img_size"],
            dino_freeze=True, dino_token_mode=m["dino_token_mode"], n_prosody=n_prosody,
        )
        self.model.load_state_dict(ck["state_dict"], strict=False)
        self.model.eval()
        torch.set_num_threads(4)
        self.backend = "pytorch"
        self.info.setdefault("run_name", cfg.get("run_name", "timexer_dinov3"))
        self.info.setdefault("model_file", str(ckpt_path.name))

    # ------------------------------------------------------------------ predict
    def predict(self, audio: bytes | str, recorded_at: datetime | None = None, source_mic: bool = False,
                explain: bool = False) -> dict:
        t0 = time.perf_counter()
        try:
            raw, orig_sr = load_audio(audio)
        except Exception as exc:
            raise AudioInputError("Không đọc được âm thanh. Hãy thử tệp WAV hợp lệ.") from exc
        warnings = check_signal(raw)
        y, feats = process_samples(raw, orig_sr, recorded_at=recorded_at or datetime.now(), source_mic=source_mic)
        if np.std(y) < 1e-5:
            raise AudioInputError("Đoạn giữa bản ghi bị im lặng. Hãy chọn đoạn có tiếng nói.")
        if feats.scalars["voiced_ratio"] < 0.1:
            warnings.append("Khó xác định cao độ. Hãy thử ghi lại ở nơi yên tĩnh.")
        mel = feats.log_mel.astype(np.float32)[None]  # [1,128,T]
        x_ex = feats.exog.astype(np.float32).T[None]  # [1,T,13]
        prosody = self._prosody_vector(feats.scalars)  # [1,51] hoặc None
        # Compute CAM++ once per clip, keep it fixed for the spectral ablation.
        voice = self.voice(y)[None] if self.voice is not None else None
        if self.resnet is not None:
            voice = np.column_stack([voice, self.resnet(y)[None]])
        probs = softmax(self._run(mel, x_ex, prosody, voice))
        k = int(probs.argmax())
        result = {
            "warnings": warnings,
            "pred_group": AGE_GROUPS[k],
            "pred_label_vi": AGE_GROUP_LABELS_VI[AGE_GROUPS[k]],
            "confidence": float(probs[k]),
            "probs": {g: float(p) for g, p in zip(AGE_GROUPS, probs)},
            "features": {
                "speech_duration_s": round(float(feats.scalars.get("speech_duration_s", 0)), 2),
                "raw_duration_s": round(float(feats.scalars.get("raw_duration_s", 0)), 2),
                "f0_mean_hz": round(float(feats.scalars.get("f0_mean", 0)), 1),
                "formant_f1_hz": round(float(feats.scalars.get("formant_f1", 0)), 0),
                "formant_f2_hz": round(float(feats.scalars.get("formant_f2", 0)), 0),
                "snr_db": round(float(feats.scalars.get("snr_db", 0)), 1),
                "orig_sr": int(feats.scalars.get("orig_sr", 16000)),
            },
            "backend": self.backend,
            "model": self.info.get("run_name", "timexer_dinov3"),
        }
        if explain:
            result["analysis"] = self._analyze(mel, x_ex, prosody, k, float(probs[k]), voice)
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        return result

    def _analyze(self, mel, x_ex, prosody, target, base_score, voice=None):
        """Measure score changes for the ORIGINAL winner. Never alter the primary prediction."""
        mean_band = mel.mean(axis=2, keepdims=True)
        deltas = []
        # 251 frames at 20 ms, include the endpoint in the last second.
        for indices in np.array_split(np.arange(mel.shape[-1] - 1), 5):
            stop = int(indices[-1]) + 1
            if stop == mel.shape[-1] - 1:
                stop += 1
            masked = mel.copy()
            masked[:, :, indices[0]:stop] = mean_band
            score = softmax(self._run(masked, x_ex, prosody, voice))[target]
            deltas.append(round(100 * (base_score - float(score)), 2))
        # Quantize the display only. Keep the full precision features for inference.
        image = np.rint((np.clip(mel[0], -80, 0) + 80) * (255 / 80)).astype(np.uint8)
        analysis = {"mel": image[::-1].tolist(), "drop_pp": deltas}
        if prosody is not None:
            neutral = softmax(self._run(mel, x_ex, np.zeros_like(prosody), voice))
            analysis["neutral_prosody"] = {
                "pred_group": AGE_GROUPS[int(neutral.argmax())],
                "original_group_score": float(neutral[target]),
            }
        return analysis

    def _run(self, mel: np.ndarray, x_ex: np.ndarray, prosody: np.ndarray | None,
             voice: np.ndarray | None = None) -> np.ndarray:
        if self.backend == "onnxruntime":
            feed = {"mel": mel, "x_ex": x_ex}
            if "prosody" in self.in_names:
                if prosody is None:
                    raise RuntimeError("Model ONNX cần đầu vào 'prosody' nhưng model_card.json thiếu thông tin chuẩn hoá.")
                feed["prosody"] = prosody
            if "voice" in self.in_names:
                if voice is None:
                    raise RuntimeError("Missing voice features for V2")
                feed["voice"] = voice[:, :192]
                logits = self.sess.run(["age_logits"], feed)[0]
                if self.fusion is not None:
                    logits = self.fusion(logits, voice)
                return logits[0]
            return self.sess.run(None, feed)[0][0]
        import torch

        with torch.no_grad():
            pro = torch.from_numpy(prosody) if (prosody is not None and self.model.prosody_embedding is not None) else None
            return self.model(torch.from_numpy(mel), torch.from_numpy(x_ex), pro)[0].numpy()
