"""Frozen CAM++ and WeSpeaker encoders for age estimation."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
DIGEST = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"
RESNET_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"
RESNET_DIGEST = "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"


def download(path, *, resnet=False):
    url, digest = (RESNET_URL, RESNET_DIGEST) if resnet else (URL, DIGEST)
    if path.is_file():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected existing file: {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with urlopen(url, timeout=120) as response:
        data = response.read(30_000_000)
    if sha256(data).hexdigest() != digest:
        raise ValueError("Voice encoder digest mismatch")
    path.write_bytes(data)


class VoiceFeatures:
    def __init__(self, path: Path, *, resnet=False):
        import sherpa_onnx as sherpa

        if sha256(Path(path).read_bytes()).hexdigest() != (RESNET_DIGEST if resnet else DIGEST):
            raise ValueError("Unexpected voice encoder weights. Check the selected model.")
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
