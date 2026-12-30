"""Prepare pinned public Vietnamese supplements locally. Never uploads audio or metadata."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.request import Request, urlopen

import pandas as pd
import pyarrow.parquet as pq

CV = "https://huggingface.co/datasets/fsicoli/common_voice_22_0/resolve/ae911de250fe9375d08e2daa2105b671d659d446/"
LSV = "https://huggingface.co/datasets/doof-ferb/LSVSC/resolve/269de0604fd94765648cbfcaed4341ef65a31e50/"
# Pinned train parquet file lengths. Read only footers and selected contiguous row groups.
SIZES = (446824131, 522439748, 538784892, 541470622, 540135633, 546995782, 476648842, 522029617,
         507058628, 525615959, 547050472, 479934450, 562743012, 492592553, 517091231, 524341287,
         475041670, 505348332)


def common_voice(folder, original):
    dest = folder / "cv22"
    dest.mkdir(parents=True, exist_ok=True)
    for split in ("other", "test"):
        transcript = folder / f"cv22_{split}.tsv"
        if not transcript.exists():
            with urlopen(CV + f"transcript/vi/{split}.tsv", timeout=90) as response:
                transcript.write_bytes(response.read())
        df = pd.read_csv(transcript, sep="\t", quoting=3, on_bad_lines="skip", low_memory=False)
        df = df.dropna(subset=["age", "client_id"]).copy()
        df["id"] = df.client_id.str[:24]
        df = df[~df.id.isin(original.speaker_id) & ~("cvvi_" + df.path.str[:-4]).isin(original.clip_id)]
        selected = df.sample(frac=1, random_state=734).groupby("id").head(45)
        wanted = {x for x in selected.path if Path(x).name == x and x.endswith(".mp3") and not (dest / x).is_file()}
        if not wanted:
            continue
        with urlopen(CV + f"audio/vi/{split}/vi_{split}_0.tar", timeout=120) as response:
            with tarfile.open(fileobj=response, mode="r|*") as archive:
                for item in archive:
                    name = Path(item.name).name
                    if name in wanted and item.isfile() and 500 < item.size < 3000000:
                        (dest / name).write_bytes(archive.extractfile(item).read())
                        wanted.remove(name)
        if wanted:
            raise ValueError(f"Missing {len(wanted)} files from {split}")


def fetch_part(url, start, end, size, path):
    if path.is_file() and path.stat().st_size == end - start + 1:
        return path.read_bytes()
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=120) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
            raise ValueError("Expected a byte-range response from the pinned dataset")
        data = response.read(end - start + 2)
    if len(data) != end - start + 1:
        raise ValueError("Incomplete parquet range")
    path.write_bytes(data)
    return data


class GroupReader(io.RawIOBase):
    """Expose a parquet footer and a single row group at the original byte offsets."""
    def __init__(self, size, footer, start, data):
        self.size, self.pos = size, 0
        self.sections = [(size - len(footer), footer), (start, data)]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def read(self, n=-1):
        if self.pos == self.size:
            return b""
        for start, block in self.sections:
            i = self.pos - start
            if 0 <= i < len(block):
                result = block[i:] if n < 0 else block[i:i+n]
                self.pos += len(result)
                return result
        raise OSError("Requested bytes outside this row group")


def lsvsc(folder):
    dest = folder / "lsv"
    dest.mkdir(parents=True, exist_ok=True)
    for i, size in enumerate(SIZES):
        url = LSV + f"data/train-{i:05d}-of-00018.parquet"
        tail = fetch_part(url, size-65536, size-1, size, folder / f"lsv_{i}.meta")
        meta = pq.ParquetFile(io.BytesIO(tail)).metadata
        for j in range(meta.num_row_groups):
            group = meta.row_group(j)
            first, last = group.column(0), group.column(7)
            stat = last.statistics
            if not stat or not stat.has_min_max or not {"old", "very old", "children"} & {stat.min, stat.max}:
                continue
            start = first.dictionary_page_offset or first.data_page_offset
            end = (last.dictionary_page_offset or last.data_page_offset) + last.total_compressed_size - 1
            name = f"train_{i}_{j}.group"
            data = fetch_part(url, start, end, size, folder / name)
            table = pq.ParquetFile(GroupReader(size, tail, start, data)).read_row_group(j, columns=["age", "audio"])
            saved = []
            for k, row in enumerate(table.to_pylist()):
                raw = row["audio"]["bytes"]
                if not raw or row["age"] not in ("children", "young", "middle age", "old", "very old"):
                    continue
                key = f"{i:02d}_{j:02d}_{k:02d}_{hashlib.sha256(raw).hexdigest()[:24]}.wav"
                if not (dest / key).exists():
                    (dest / key).write_bytes(raw)
                saved.append({"file": key, "age": row["age"]})
            (dest / (name + ".json")).write_text(json.dumps(saved), encoding="utf8")
            print(name, len(saved), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    common_voice(args.folder, pd.read_csv(args.data / "metadata.csv", dtype={"speaker_id": str}))
    lsvsc(args.folder)
