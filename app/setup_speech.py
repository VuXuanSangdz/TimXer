"""Download only public Vietnamese speech weights. No user audio or runtime network calls."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "model" / "speech"
BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
ASR = "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09"
TTS = "vits-piper-vi_VN-vais1000-medium"
ASR_FILES = ("encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt")
TTS_FILES = ("vi_VN-vais1000-medium.onnx", "tokens.txt")
ASSETS = [
    (f"asr-models/{ASR}.tar.bz2", "da8b637947091829d7ee9eda23da2a4ec7caa399233a3f4e34eb719fb2ea6b9b",
     {f"{ASR}/{name}": f"stt/{name}" for name in (*ASR_FILES, "README.md")}),
    (f"tts-models/{TTS}.tar.bz2", "fa1367710767d36ed5cf13b4a449e20c35ffd12791c2e47c2e64142bfa55551a",
     {f"{TTS}/{name}": f"tts/{name}" for name in (*TTS_FILES, "MODEL_CARD")}),
]


def install(cache: Path | None = None):
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        for url, digest, files in ASSETS:
            basename = Path(url).name
            print(f"Checking {basename}", flush=True)
            path = (cache or Path(tmp)) / basename
            if not path.is_file():
                path = Path(tmp) / basename
                with urllib.request.urlopen(BASE + url, timeout=120) as r, path.open("wb") as f:
                    shutil.copyfileobj(r, f)
            with path.open("rb") as f:
                actual = hashlib.sha256()
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    actual.update(block)
                if actual.hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch for {basename}")
            with tarfile.open(path, "r|bz2") as archive:
                for member in archive:
                    dest = files.get(member.name)
                    if member.name.startswith(f"{TTS}/espeak-ng-data/"):
                        dest = "tts/" + member.name.split("/", 1)[1]
                    if not dest or not member.isfile():
                        continue
                    output = (Path(tmp) / "ready" / dest).resolve()
                    if not output.is_relative_to(Path(tmp) / "ready"):
                        raise ValueError(member.name)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as f, output.open("wb") as out:
                        shutil.copyfileobj(f, out)
            if not all((Path(tmp) / "ready" / dest).is_file() for dest in files.values()):
                raise ValueError(f"Incomplete archive {basename}")
        ready = Path(tmp) / "ready"
        for src in ready.rglob("*"):
            if src.is_file():
                dest = OUT / src.relative_to(ready)
                dest.parent.mkdir(parents=True, exist_ok=True)
                src.replace(dest)
    print("Vietnamese STT + TTS ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Use already downloaded release files if available")
    install(parser.parse_args().cache)
