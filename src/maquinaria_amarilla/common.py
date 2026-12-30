"""Shared helpers: Colombia boundary, confidence labels and GeoJSON output."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import box, shape
from shapely.prepared import prep

ROOT = Path(__file__).resolve().parents[2]
BOUNDARY = ROOT / "data" / "colombia.geojson"
SITE = ROOT / "docs"
SITE_DATA = SITE / "data"
THUMBS = SITE / "thumbs"
COLOMBIA_BBOX = (-79.1, -4.3, -66.8, 12.6)


@lru_cache(maxsize=1)
def colombia():
    with BOUNDARY.open() as fh:
        geom = shape(json.load(fh)["features"][0]["geometry"])
    return geom, prep(geom)


def bbox_intersects_colombia(bbox) -> bool:
    return colombia()[1].intersects(box(*bbox))


def point_in_colombia(lon: float, lat: float) -> bool:
    from shapely.geometry import Point

    return colombia()[1].contains(Point(lon, lat))


def confidence_label(score: float, cap: str | None = None) -> str:
    """Map a 0-1 score to alta/media/baja, optionally capped (e.g. 'baja')."""
    order = ["baja", "media", "alta"]
    label = "alta" if score >= 0.8 else "media" if score >= 0.6 else "baja"
    if cap is not None and order.index(label) > order.index(cap):
        label = cap
    return label


def make_feature(det_id: str, lon: float, lat: float, props: dict) -> dict:
    return {
        "type": "Feature",
        "id": det_id,
        "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
        "properties": {"id": det_id, **props},
    }


def dedupe(features: list[dict], radius_m: float) -> list[dict]:
    """Keep the highest-score feature among points closer than radius_m."""
    kept: list[dict] = []
    for f in sorted(features, key=lambda f: -f["properties"]["score"]):
        lon, lat = f["geometry"]["coordinates"]
        close = False
        for k in kept:
            klon, klat = k["geometry"]["coordinates"]
            dx = (lon - klon) * 111_320 * math.cos(math.radians(lat))
            dy = (lat - klat) * 110_540
            if dx * dx + dy * dy < radius_m * radius_m:
                close = True
                break
        if not close:
            kept.append(f)
    return kept


def load_collection(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return json.load(fh)["features"]


def write_collection(path: Path, features: list[dict], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"type": "FeatureCollection", "metadata": meta, "features": features}
    write_atomic(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def write_atomic(path: Path, text: str) -> None:
    """Write via a temp file + rename so an interrupted run never leaves a truncated file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def load_state(path: Path, version: int) -> tuple[dict, bool]:
    """Processed-item state; (state, reset). A different detector version resets it."""
    if not path.exists():
        return {}, False
    data = json.loads(path.read_text())
    if data.get("detector") != version or not isinstance(data.get("items"), dict):
        return {}, True
    return data["items"], False


def save_state(path: Path, items: dict, version: int) -> None:
    write_atomic(path, json.dumps({"detector": version, "items": items}, indent=0, sort_keys=True))


def save_thumb(rgb: np.ndarray, row: float, col: float, half: int, name: str,
               bbox: tuple[int, int, int, int] | None = None) -> str:
    """Crop a square around (row, col), outline bbox, save JPEG under docs/thumbs."""
    from PIL import ImageDraw

    r, c = int(row), int(col)
    top, left = max(r - half, 0), max(c - half, 0)
    crop = rgb[top: r + half, left: c + half, :3]
    THUMBS.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.ascontiguousarray(crop))
    if bbox is not None:
        r0, c0, r1, c1 = bbox
        ImageDraw.Draw(img).rectangle(
            (c0 - left - 2, r0 - top - 2, c1 - left + 1, r1 - top + 1), outline=(255, 0, 0), width=2)
    if max(img.size) > 256:
        img.thumbnail((256, 256))
    img.save(THUMBS / f"{name}.jpg", quality=80)
    return f"thumbs/{name}.jpg"
