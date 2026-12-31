"""OpenAerialMap (CC-BY 4.0, mostly drone) imagery over Colombia.

Sub-metre imagery resolves individual machines, so these detections can reach
'alta' confidence. Processing is incremental: processed item ids are stored in
data/oam_processed.json so scheduled runs only scan new imagery.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

from .common import (
    COLOMBIA_BBOX,
    ROOT,
    SITE_DATA,
    bbox_intersects_colombia,
    confidence_label,
    dedupe,
    THUMBS,
    load_collection,
    load_state,
    make_feature,
    point_in_colombia,
    save_state,
    save_thumb,
    write_collection,
)
from .detect import DETECTOR_VERSION, detect_yellow_objects

STAC = "https://api.imagery.hotosm.org/stac/search"
TARGET_GSD = 0.2  # metres per pixel used for detection
MAX_GSD = 1.0  # coarser imagery cannot resolve machines
TILE = 2048
MAX_PER_ITEM = 60
OUT = SITE_DATA / "oam.geojson"
STATE = ROOT / "data" / "oam_processed.json"
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.TIF",
    "GDAL_HTTP_MAX_RETRY": "3",
}


def search_items() -> list[dict]:
    body = {"collections": ["openaerialmap"], "bbox": list(COLOMBIA_BBOX), "limit": 200}
    items: list[dict] = []
    while body:
        page = requests.post(STAC, json=body, timeout=60).json()
        items.extend(page.get("features", []))
        nxt = [l for l in page.get("links", []) if l.get("rel") == "next"]
        body = nxt[0].get("body") if nxt else None
    keep = []
    for it in items:
        gsd = it["properties"].get("gsd") or 0
        if "visual" in it["assets"] and 0 < gsd <= MAX_GSD and bbox_intersects_colombia(it["bbox"]):
            keep.append(it)
    return keep


def to_uint8(a: np.ndarray) -> np.ndarray:
    """Normalise uint16 / float imagery to the 0-255 range the detector expects."""
    if a.dtype == np.uint8:
        return a
    if np.issubdtype(a.dtype, np.integer):
        if a.size and a.max() > 255:
            return np.rint(a / 257.0).clip(0, 255).astype(np.uint8)
        return a.clip(0, 255).astype(np.uint8)
    a = np.nan_to_num(a.astype(np.float32))
    if a.size and np.nanmax(a) <= 1.5:  # 0-1 reflectance
        a = a * 255.0
    return np.rint(a).clip(0, 255).astype(np.uint8)


def scan_item(item: dict) -> list[dict] | None:
    """Detections for one item, or None when it has no colour (single band)."""
    props = item["properties"]
    href = item["assets"]["visual"]["href"]
    gsd = float(props["gsd"])
    dec = max(1.0, TARGET_GSD / gsd)
    px_m = gsd * dec
    provider = ", ".join(p.get("name", "") for p in props.get("providers", [])) or "OpenAerialMap"
    date = (props.get("datetime") or "")[:10]
    found = []
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as ds:
        if ds.count < 3:  # greyscale (e.g. historical aerial photos): no colour to detect
            return None
        step = int(TILE * dec)
        for row0 in range(0, ds.height, step):
            for col0 in range(0, ds.width, step):
                win = Window(col0, row0, min(step, ds.width - col0), min(step, ds.height - row0))
                shape = (max(1, int(win.height / dec)), max(1, int(win.width / dec)))
                rgb = ds.read([1, 2, 3], window=win, out_shape=(3, *shape),
                              resampling=Resampling.average).transpose(1, 2, 0)
                rgb = to_uint8(rgb)
                valid = ds.read_masks(1, window=win, out_shape=shape) > 0
                valid &= rgb.max(axis=-1) > 0
                if not valid.any():
                    continue
                dets = detect_yellow_objects(rgb, px_m, valid=valid)
                if not dets:
                    continue
                tf = window_transform(win, ds.transform) * rasterio.Affine.scale(
                    win.width / shape[1], win.height / shape[0])
                xs, ys = zip(*[tf * (d["col"] + 0.5, d["row"] + 0.5) for d in dets])
                lons, lats = warp_transform(ds.crs, "EPSG:4326", list(xs), list(ys))
                for d, lon, lat in zip(dets, lons, lats):
                    found.append((d, lon, lat, rgb))
    found.sort(key=lambda t: -t[0]["score"])
    features = []
    for n, (d, lon, lat, rgb) in enumerate(found[:MAX_PER_ITEM]):
        if not point_in_colombia(lon, lat):
            continue
        det_id = f"oam-{item['id'][-8:]}-{n:03d}"
        thumb = save_thumb(rgb, d["row"], d["col"], int(12 / px_m), det_id, d["bbox"])
        features.append(make_feature(det_id, lon, lat, {
            "fuente": "OpenAerialMap",
            "imagen": props.get("title") or item["id"],
            "item": item["id"],
            "fecha": date,
            "resolucion_m": round(gsd, 3),
            "area_m2": d["area_m2"],
            "color": d["color"],
            "score": d["score"],
            "confianza": confidence_label(d["score"]),
            "metodo": "color HSV (amarillo/naranja) + forma + contraste (detect.py)",
            "verificado": False,
            "miniatura": thumb,
            "licencia": f"CC-BY-4.0 © {provider} vía OpenAerialMap",
        }))
    return dedupe(features, radius_m=4)


def publishable(features: list[dict]) -> list[dict]:
    """Merge detections of the same object seen in overlapping images (8 m radius)."""
    return dedupe(features, radius_m=8)


def run(max_items: int | None = None) -> None:
    state, reset = load_state(STATE, DETECTOR_VERSION)
    features = [] if reset else load_collection(OUT)
    if reset:
        print(f"OAM: detector v{DETECTOR_VERSION} differs from saved state, rescanning all", file=sys.stderr)
        for old in THUMBS.glob("oam-*.jpg"):
            old.unlink()
    items = [it for it in search_items() if it["id"] not in state]
    print(f"OAM: {len(items)} new items to scan", file=sys.stderr)
    for i, item in enumerate(items[:max_items]):
        try:
            feats = scan_item(item)
        except Exception as exc:  # network or corrupt COG: skip, retry next run
            print(f"  [{i + 1}] {item['id']} failed: {exc}", file=sys.stderr)
            continue
        if feats is None:
            print(f"  [{i + 1}] {item['properties'].get('title')}: skipped (single band, no colour)",
                  file=sys.stderr)
            feats = []
        else:
            print(f"  [{i + 1}] {item['properties'].get('title')}: {len(feats)}", file=sys.stderr)
        features = [f for f in features if f["properties"]["item"] != item["id"]] + feats
        state[item["id"]] = len(feats)
        write_collection(OUT, publishable(features), {
            "fuente": "OpenAerialMap",
            "actualizado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "imagenes_procesadas": len(state),
            "detector": DETECTOR_VERSION,
        })
        save_state(STATE, state, DETECTOR_VERSION)  # after data: crash-safe
