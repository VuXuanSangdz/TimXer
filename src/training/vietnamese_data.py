"""Combine a fixed speaker-disjoint benchmark and two training-only Vietnamese supplements."""
from hashlib import sha256

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.models.voice_features import DIGEST, RESNET_DIGEST
from src.training.age_refit import load_inputs


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)


def screen(original, train_vi, new, people, auxiliary):
    """Heuristic duplicate screening, never used as an identity feature or speaker count."""
    # Centre using old Vietnamese train rows only. Each encoder has equal weight.
    center = original[train_vi].mean(0)

    def project(x):
        x = x - center
        return np.column_stack((unit(x[:, :192]), unit(x[:, 192:]))) / np.float32(np.sqrt(2))

    a, b = project(original), project(new)
    close = np.concatenate([(block @ a.T).max(1) >= .55 for block in np.array_split(b, 12)])
    # Common Voice has IDs. For LSVSC limit repeated recordings using similarity components.
    groups = people.astype("U40")
    # Use a stricter within-corpus link. At .55 transitive chaining connected
    # 1,826 unrelated or weakly similar rows and discarded almost all of LSVSC.
    _, components = connected_components(csr_matrix(b[auxiliary] @ b[auxiliary].T >= .75), directed=False)
    groups[auxiliary] = [f"lsv-{i}" for i in components]
    duplicate = np.isin(groups, groups[close])
    keep = ~duplicate
    for g in np.unique(groups[auxiliary]):
        keep[np.flatnonzero(groups == g)[20:]] = False
    return keep, groups, int(duplicate.sum())


def load_augmented(data, cache, model):
    meta, old, _ = load_inputs(data, cache, model / "timexer_dinov3_head.pt")
    digest = sha256((data / "metadata.csv").read_bytes()).hexdigest()
    with np.load(cache / "resnet_features.npz") as r, np.load(cache / "new_v3.npz") as extra:
        if (r["metadata_sha256"] != digest or extra["metadata_sha256"] != digest
                or r["encoder"] != RESNET_DIGEST or extra["resnet"] != RESNET_DIGEST or extra["cam"] != DIGEST):
            raise ValueError("Cache and original metadata or encoders differ")
        x = np.column_stack([old[:, 307:], r["vectors"]])
        new, label, people, src = (extra[k] for k in ("vectors", "label", "speaker", "source"))
    aux = src == "lsv"
    if x.shape != (len(meta), 448) or new.shape != (len(src), 448):
        raise ValueError("Check encoder dimensions")
    if not (np.isfinite(x).all() and np.isfinite(new).all() and (0 <= label).all() and (label < 5).all()):
        raise ValueError("Invalid training data")
    if (not set(src).issubset({"test", "other", "lsv"}) or (people[~aux] == "").any()
            or np.isin(people[~aux], meta.speaker_id).any()):
        raise ValueError("Unknown source or possible overlap with Common Voice 17")
    train = (meta.split == "train").to_numpy()
    train_vi = train & (meta.locale == "vi").to_numpy()
    keep, groups, n_dup = screen(x, train_vi, new, people, aux)
    cv = keep & ~aux
    lsv = keep & aux
    if not (cv.any() and lsv.any()):
        raise ValueError("Empty supplement")
    summary = {
        "original_train": int(train.sum()), "original_vi": int(train_vi.sum()),
        "quality_passed": len(new), "excluded_similarity": n_dup,
        "excluded_cap": int((~keep).sum()) - n_dup,
        "cv22": int(cv.sum()), "cv22_people": int(len(np.unique(people[cv]))),
        "cv22_other": int((cv & (src == "other")).sum()),
        "cv22_counts": np.bincount(label[cv], minlength=5).tolist(),
        "lsv": int(lsv.sum()), "lsv_ordered_counts": np.bincount(label[lsv], minlength=5).tolist(),
    }
    # CV22 'other' has weaker quality assurance. Retain its relative weight in the primary loss.
    primary = (np.vstack([x[train], new[cv]]), np.r_[meta.label.to_numpy()[train], label[cv]],
               np.concatenate([meta.speaker_id.to_numpy()[train], people[cv]]),
               np.r_[np.ones(train.sum()), np.where(src[cv] == "other", .5, 1.)].astype("float32"))
    return meta, old, x, primary, (new[lsv], label[lsv], groups[lsv]), summary
