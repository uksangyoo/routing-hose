"""Centerline geometry utilities for the R-HDLO dynamics model.

A raw simulated centerline has a per-cable node count (the segment count varies
with cable length); the model consumes a fixed-N arc-length-uniform resampling.
"""
from __future__ import annotations

import numpy as np


def resample_centerline(pts: np.ndarray, n_out: int) -> np.ndarray:
    """Arc-length-uniform resampling of an ordered polyline. pts: (..., n, 3) ->
    (..., n_out, 3). Vectorized over leading batch dims."""
    pts = np.asarray(pts, np.float32)
    lead = pts.shape[:-2]
    n = pts.shape[-2]
    flat = pts.reshape(-1, n, 3)
    seg = np.linalg.norm(np.diff(flat, axis=1), axis=2)          # (B, n-1)
    s = np.concatenate([np.zeros((flat.shape[0], 1), np.float32),
                        np.cumsum(seg, axis=1)], axis=1)         # (B, n)
    total = s[:, -1:] + 1e-9
    s = s / total
    t = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
    out = np.empty((flat.shape[0], n_out, 3), np.float32)
    for b in range(flat.shape[0]):                               # np.interp per axis
        for a in range(3):
            out[b, :, a] = np.interp(t, s[b], flat[b, :, a])
    return out.reshape(*lead, n_out, 3)
