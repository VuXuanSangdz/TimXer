"""Frozen V2 logits plus a supervised ensemble on two complementary voice encoders."""
from hashlib import sha256

import numpy as np


class AgeFusion:
    def __init__(self, path, v2_digest):
        with np.load(path, allow_pickle=False) as h:
            if h["v2_sha256"].item() != v2_digest:
                raise ValueError("Fusion head requires the same V2 weights used during fitting")
            self.params = [h[k] for k in ("w", "b", "v", "c")]
            self.baseline = float(h["baseline"])
            self.temperature = float(h["temperature"])
        n = len(self.params[0])
        if (n == 0 or [a.shape for a in self.params] != [(n, 448, 192), (n, 192), (n, 192, 5), (n, 5)]
                or not all(np.isfinite(a).all() for a in self.params)
                or not 0 < self.baseline < 1 or not .49 < self.temperature < 3.01):
            raise ValueError("Invalid V3 classifier")
        self.sha256 = sha256(path.read_bytes()).hexdigest()

    def __call__(self, v2_logits, voice):
        if voice.shape != (len(v2_logits), 448) or v2_logits.shape != (len(voice), 5):
            raise ValueError("Expected V2 predictions and both voice encoders in batch order")
        logits = [np.maximum(0., voice @ w + b) @ v + c for w, b, v, c in zip(*self.params)]
        mix = self.baseline * v2_logits + (1. - self.baseline) * np.mean(logits, axis=0)
        return mix / self.temperature
