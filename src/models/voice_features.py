"""Frozen CAM++ features for the age classifier. No lookup or identity matching."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
DIGEST = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"


def download(path):
    if path.is_file():
        if sha256(path.read_bytes()).hexdigest() != DIGEST:
            raise ValueError(f"Unexpected existing file: {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with urlopen(URL, timeout=120) as response:
        data = response.read(30_000_000)
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("CAM++ digest mismatch")
    path.write_bytes(data)


class VoiceFeatures:
    def __init__(self, path: Path):
        import sherpa_onnx as sherpa

        if sha256(Path(path).read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Unexpected CAM++ weights. Run scripts/11_cache_voice_features.py --download.")
        config = sherpa.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=1, provider="cpu")
        self.extractor = sherpa.SpeakerEmbeddingExtractor(config)

    def __call__(self, y: np.ndarray) -> np.ndarray:
        stream = self.extractor.create_stream()
        stream.accept_waveform(16000, y)
        stream.input_finished()
        vec = np.asarray(self.extractor.compute(stream), dtype=np.float32)
        norm = np.linalg.norm(vec)
        if not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("Invalid acoustic representation")
        return vec / norm
