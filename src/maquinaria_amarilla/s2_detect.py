"""Sub-pixel yellow anomaly detector for 10 m Sentinel-2 reflectance.

A ~30 m2 machine fills about a third of a 10 m pixel, so it cannot be *seen*;
it can only raise green/red reflectance while blue stays low. We flag tiny
(1-4 px) clusters whose yellowness index is high and that are brighter than
their neighbourhood. Results are always low confidence ('baja').
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

NDVI_BARE = 0.3  # below: bare soil, mining pits, roads
NDVI_MAX = 0.4
YELLOWNESS_MIN = 0.4  # (B03 - B02) / (B03 + B02); laterite ~0.2
ANOMALY_MIN = 0.06  # B03 above its 7x7 neighbourhood median
MAX_CLUSTER_PX = 4


def ndvi(b04: np.ndarray, b08: np.ndarray) -> np.ndarray:
    return (b08 - b04) / np.maximum(b08 + b04, 1e-6)


def bare_soil_mask(b04: np.ndarray, b08: np.ndarray) -> np.ndarray:
    return ndvi(b04, b08) < NDVI_BARE


def yellow_anomalies(b02, b03, b04, b08, valid: np.ndarray | None = None) -> list[dict]:
    yel = (b03 - b02) / np.maximum(b03 + b02, 1e-6)
    cand = (yel >= YELLOWNESS_MIN) & (ndvi(b04, b08) < NDVI_MAX)
    if valid is not None:
        cand &= valid
    labels, n = ndimage.label(cand, structure=np.ones((3, 3)))
    if n == 0:
        return []
    anomaly = b03 - ndimage.median_filter(b03, size=7, mode="nearest")
    out = []
    for idx, sl in enumerate(ndimage.find_objects(labels), start=1):
        blob = labels[sl] == idx
        if blob.sum() > MAX_CLUSTER_PX:
            continue
        a = np.where(blob, anomaly[sl], -np.inf)
        r, c = np.unravel_index(np.argmax(a), a.shape)
        peak = float(a[r, c])
        if peak < ANOMALY_MIN:
            continue
        y = float(yel[sl][r, c])
        score = 0.5 * min(1.0, (y - YELLOWNESS_MIN) / 0.3) + 0.5 * min(1.0, peak / 0.2)
        out.append({
            "row": float(r + sl[0].start),
            "col": float(c + sl[1].start),
            "pixels": int(blob.sum()),
            "score": round(score, 3),
        })
    return out
