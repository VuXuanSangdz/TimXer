"""Extract local-only training vectors from the selected CV22-vi and LSVSC train clips."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.constants import AGE_GROUP_TO_ID, COMMON_VOICE_AGE_MAP
from src.data.audio_processing import load_audio, preprocess_waveform
from src.models.voice_features import DIGEST, RESNET_DIGEST, VoiceFeatures

LSV_ORDER = ("children", "young", "middle age", "old", "very old")


def candidates(folder, original):
    seen = set(original.clip_id)
    known = set(original.speaker_id)
    for split in ("other", "test"):
        df = pd.read_csv(folder / f"cv22_{split}.tsv", sep="\t", quoting=3, on_bad_lines="skip", low_memory=False)
        for r in df.dropna(subset=["age", "client_id"]).itertuples():
            path = folder / "cv22" / Path(r.path).name
            key = "cvvi_" + path.stem
            person = r.client_id[:24]
            if key in seen or person in known or not path.is_file() or r.age not in COMMON_VOICE_AGE_MAP:
                continue
            seen.add(key)
            yield (path, split, AGE_GROUP_TO_ID[COMMON_VOICE_AGE_MAP[r.age]], person)
    rows = [r for f in sorted((folder / "lsv").glob("train_*.group.json"))
            for r in json.loads(f.read_text(encoding="utf8"))]
    selected = pd.DataFrame(rows).sample(frac=1, random_state=734)
    for r in selected.groupby("age").head(600).itertuples():
        yield (folder / "lsv" / Path(r.file).name, "lsv", LSV_ORDER.index(r.age), "")


def init(cam, resnet):
    global encoders
    encoders = (VoiceFeatures(cam), VoiceFeatures(resnet, resnet=True))


def extract(row):
    samples, _ = load_audio(str(row[0]))
    if len(samples) < 24000 or not np.isfinite(samples).all() or np.sqrt(np.mean(samples**2)) < .001:
        return None
    audio, stats = preprocess_waveform(samples)
    if stats["speech_duration_s"] < 1.5 or np.count_nonzero(np.abs(audio) > .01) < 4000:
        return None
    return sha256(audio.tobytes()).digest(), np.concatenate([encoder(audio) for encoder in encoders])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cam", type=Path, default=ROOT / "app/model/campplus.onnx")
    p.add_argument("--resnet", type=Path, default=ROOT / "app/model/resnet34.onnx")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    meta = args.data / "metadata.csv"
    rows = list(candidates(args.folder, pd.read_csv(meta, dtype={"speaker_id": str})))
    vectors, labels, people, sources, seen = [], [], [], [], set()
    start = time.perf_counter()
    print(f"Screening {len(rows)} clips", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.cam, args.resnet)) as pool:
        for i, result in enumerate(pool.map(extract, rows, chunksize=8), 1):
            if result is not None and result[0] not in seen:
                seen.add(result[0])
                vectors.append(result[1])
                _, source, label, person = rows[i-1]
                sources.append(source)
                labels.append(label)
                people.append(person)
            if i % 200 == 0 or i == len(rows):
                print(f"{i}/{len(rows)} after {time.perf_counter()-start:.1f}s, retained {len(vectors)}", flush=True)
    np.savez(args.out, vectors=np.stack(vectors), label=labels, speaker=people, source=sources,
             metadata_sha256=sha256(meta.read_bytes()).hexdigest(), cam=DIGEST, resnet=RESNET_DIGEST)


if __name__ == "__main__":
    main()
