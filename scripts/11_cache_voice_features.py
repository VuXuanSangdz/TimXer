"""Cache CAM++ or WeSpeaker vectors in metadata order. Requires 03_build_dataset.py --save-wav."""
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
from src.models.voice_features import DIGEST, RESNET_DIGEST, VoiceFeatures, download


def init(model, resnet):
    global features
    features = VoiceFeatures(model, resnet=resnet)


def encode(path):
    audio, rate = sf.read(path, dtype="float32")
    if rate != 16000 or audio.shape != (80000,):
        raise ValueError(f"Expected processed 5 s mono WAV at 16000 Hz: {path}")
    return features(audio)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/processed")
    p.add_argument("--model", type=Path)
    p.add_argument("--resnet", action="store_true", help="Use the WeSpeaker ResNet34-LM encoder")
    p.add_argument("--download", action="store_true")
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.model = args.model or ROOT / "app/model" / ("resnet34.onnx" if args.resnet else "campplus.onnx")
    digest = RESNET_DIGEST if args.resnet else DIGEST
    if args.download or args.download_only:
        download(args.model, resnet=args.resnet)
    if args.download_only:
        return
    out = args.out or args.data / ("resnet_features.npz" if args.resnet else "voice_features.npz")
    meta = args.data / "metadata.csv"
    with meta.open(encoding="utf-8-sig", newline="") as handle:
        ids = [r["clip_id"] for r in csv.DictReader(handle)]
    paths = [args.data / "audio_16k" / (cid + ".wav") for cid in ids]
    if any(f.parent != args.data / "audio_16k" or not f.is_file() for f in paths):
        raise ValueError("Expected audio_16k/<clip_id>.wav for every clip")
    start = time.perf_counter()
    vectors = []
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.model, args.resnet)) as pool:
        for i, vec in enumerate(pool.map(encode, paths, chunksize=16), 1):
            vectors.append(vec)
            if i % 400 == 0 or i == len(ids):
                print(f"{args.model.name} {i}/{len(ids)} in {time.perf_counter()-start:.1f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, vectors=np.stack(vectors), metadata_sha256=sha256(meta.read_bytes()).hexdigest(), encoder=digest)


if __name__ == "__main__":
    main()
