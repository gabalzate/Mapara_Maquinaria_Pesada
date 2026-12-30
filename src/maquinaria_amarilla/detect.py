"""Colour + shape detector for yellow and orange heavy machinery in RGB rasters.

Construction machinery paint ("CAT yellow") is a saturated yellow, hue around
40-60 degrees. Tropical soils (laterite) are orange (hue < 35) and dry grass is
yellowish but pale (low saturation), so hue + saturation + value plus a size
window in square metres separates machines from most landscape features.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

DETECTOR_VERSION = 2  # bump on any detection change: forces a full rescan
MIN_AREA_M2 = 4.0
MAX_AREA_M2 = 120.0
TYPICAL_AREA_M2 = (8.0, 60.0)  # excavators, bulldozers, dump trucks
RING_M = 3.0  # context ring width around a blob
RING_MAX_SIMILAR = 0.35  # machines contrast with their surroundings

# Per colour: (hue_min, hue_max, sat_min, val_min) of the paint, and of the
# broader "similar surroundings" class used for the context ring.
# Yellow paint: hue 38-56 (sunlit vegetation dominates above ~56).
# Orange paint (Hitachi, Kubota, Doosan): hue 15-38 like laterite soil, so it
# must be far more saturated and brighter (laterite ~ sat .75, val .78).
COLOURS = {
    "amarillo": {"paint": (38.0, 56.0, 0.5, 0.45), "similar": (30.0, 80.0, 0.3, 0.0)},
    "naranja": {"paint": (15.0, 38.0, 0.8, 0.8), "similar": (12.0, 40.0, 0.65, 0.65)},
}


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return hue in degrees [0, 360), saturation and value in [0, 1]."""
    x = rgb[..., :3].astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = x.max(axis=-1)
    mn = x.min(axis=-1)
    delta = mx - mn
    safe = np.where(delta == 0, 1.0, delta)
    hue = np.where(
        mx == r, ((g - b) / safe) % 6.0,
        np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0),
    ) * 60.0
    hue = np.where(delta == 0, 0.0, hue)
    sat = np.where(mx == 0, 0.0, delta / np.where(mx == 0, 1.0, mx))
    return hue, sat, mx


def hsv_range(hsv, hue_min, hue_max, sat_min, val_min) -> np.ndarray:
    hue, sat, val = hsv
    return (hue >= hue_min) & (hue <= hue_max) & (sat >= sat_min) & (val >= val_min)


def detect_yellow_objects(
    rgb: np.ndarray,
    pixel_size_m: float,
    valid: np.ndarray | None = None,
    min_area_m2: float = MIN_AREA_M2,
    max_area_m2: float = MAX_AREA_M2,
) -> list[dict]:
    """Find machine-sized blobs painted in machinery yellow or orange.

    Returns dicts with pixel centre (row, col), bbox (r0, c0, r1, c1),
    area_m2, color ('amarillo' | 'naranja') and a heuristic score in [0, 1].
    """
    hsv = rgb_to_hsv(rgb)
    out: list[dict] = []
    for colour, spec in COLOURS.items():
        out += _detect_colour(hsv, colour, spec, pixel_size_m, valid, min_area_m2, max_area_m2)
    return out


def _detect_colour(hsv, colour, spec, pixel_size_m, valid, min_area_m2, max_area_m2) -> list[dict]:
    mask = hsv_range(hsv, *spec["paint"])
    if valid is not None:
        mask &= valid
    if pixel_size_m < 0.5:
        mask = ndimage.binary_opening(mask, iterations=1)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return []

    sat = hsv[1]
    sat_min = spec["paint"][2]
    similar = hsv_range(hsv, *spec["similar"])
    ring_px = max(1, int(round(RING_M / pixel_size_m)))
    h, w = mask.shape
    px_area = pixel_size_m ** 2
    out = []
    for idx, sl in enumerate(ndimage.find_objects(labels), start=1):
        blob = labels[sl] == idx
        count = int(blob.sum())
        area = count * px_area
        if not (min_area_m2 <= area <= max_area_m2):
            continue
        fill = count / blob.size  # compact machines fill their bbox
        if fill < 0.35:
            continue
        r0, c0 = max(sl[0].start - ring_px, 0), max(sl[1].start - ring_px, 0)
        r1, c1 = min(sl[0].stop + ring_px, h), min(sl[1].stop + ring_px, w)
        own = labels[r0:r1, c0:c1] == idx
        ring = ndimage.binary_dilation(own, iterations=ring_px) & ~own
        if valid is not None:
            ring &= valid[r0:r1, c0:c1]
        if ring.any() and similar[r0:r1, c0:c1][ring].mean() > RING_MAX_SIMILAR:
            continue
        rows, cols = np.nonzero(blob)
        sat_term = float(np.clip((sat[sl][blob].mean() - sat_min) / (1 - sat_min), 0, 1))
        lo, hi = TYPICAL_AREA_M2
        area_term = 1.0 if lo <= area <= hi else 0.5
        score = 0.4 * sat_term + 0.3 * fill + 0.3 * area_term
        out.append({
            "row": float(rows.mean() + sl[0].start),
            "col": float(cols.mean() + sl[1].start),
            "bbox": (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop),
            "area_m2": round(area, 1),
            "color": colour,
            "score": round(score, 3),
        })
    return out
