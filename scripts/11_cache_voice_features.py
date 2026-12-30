"""Cache local, normalized CAM++ vectors in metadata order. Requires 03_build_dataset.py --save-wav."""
import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.voice_features import DIGEST, VoiceFeatures, download


def init(model):
    global features
    features = VoiceFeatures(model)


def encode(path):
    audio, rate = sf.read(path, dtype="float32")
    if rate != 16000 or audio.shape != (80000,):
        raise ValueError(f"Expected processed 5 s mono WAV at 16000 Hz: {path}")
    return features(audio)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/processed")
    p.add_argument("--model", type=Path, default=ROOT / "app/model/campplus.onnx")
    p.add_argument("--download", action="store_true")
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.download or args.download_only:
        download(args.model)
    if args.download_only:
        return
    out = args.out or args.data / "voice_features.npz"
    meta = args.data / "metadata.csv"
    with meta.open(encoding="utf-8-sig", newline="") as handle:
        ids = [r["clip_id"] for r in csv.DictReader(handle)]
    paths = [args.data / "audio_16k" / (cid + ".wav") for cid in ids]
    if any(f.parent != args.data / "audio_16k" or not f.is_file() for f in paths):
        raise ValueError("Expected audio_16k/<clip_id>.wav for every clip")
    start = time.perf_counter()
    vectors = []
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.model,)) as pool:
        for i, vec in enumerate(pool.map(encode, paths, chunksize=16), 1):
            vectors.append(vec)
            if i % 400 == 0 or i == len(ids):
                print(f"CAM++ {i}/{len(ids)} in {time.perf_counter()-start:.1f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, vectors=np.stack(vectors), metadata_sha256=sha256(meta.read_bytes()).hexdigest(), encoder=DIGEST)


if __name__ == "__main__":
    main()
