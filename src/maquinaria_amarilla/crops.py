"""High-resolution crops of every OpenAerialMap candidate, for labelling (S3).

Reads docs/data/oam.geojson, opens each OAM item's COG once and writes a
224 x 224 px JPEG covering 32 m x 32 m around every detection to
training/oam_crops/<id>.jpg, plus training/oam_crops/index.csv.
Incremental: ids whose JPEG already exists are skipped (``--force`` rewrites them).

    uv run python -m maquinaria_amarilla.crops [--force]
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

from .oam import GDAL_ENV, to_uint8

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "data" / "oam.geojson"
OUT_DIR = ROOT / "training" / "oam_crops"
ITEM_URL = "https://api.imagery.hotosm.org/stac/collections/openaerialmap/items/{}"
SIZE_M = 32.0
OUT_PX = 224
FIELDS = ["id", "item", "imagen", "color", "score", "confianza", "area_m2", "lon", "lat", "file"]


def crs_size(crs, lon: float, lat: float, size_m: float) -> tuple[float, float]:
    """Width/height in `crs` units of a size_m x size_m ground square centred on lon/lat.

    Handles geographic rasters (degrees) and projected ones (UTM, Web Mercator scale).
    """
    half = size_m / 2
    dlat = half / 110_574.0
    dlon = half / (111_320.0 * np.cos(np.radians(lat)))
    xs, ys = warp_transform("EPSG:4326", crs, [lon - dlon, lon + dlon, lon, lon],
                            [lat, lat, lat - dlat, lat + dlat])
    return float(np.hypot(xs[1] - xs[0], ys[1] - ys[0])), float(np.hypot(xs[3] - xs[2], ys[3] - ys[2]))


def window_for(transform, x: float, y: float, size_m) -> Window:
    """Window of size_m (CRS units; a number or a (width, height) pair) centred on CRS (x, y)."""
    sx, sy = size_m if isinstance(size_m, (tuple, list)) else (size_m, size_m)
    col, row = ~transform @ (x, y)
    w = sx / abs(transform.a)
    h = sy / abs(transform.e)
    return Window(col - w / 2, row - h / 2, w, h)


def clip_window(win: Window, width: int, height: int, out_px: int):
    """Intersect win with a width x height raster.

    Returns (inner_window, (r0, r1, c0, c1)) where the slice is where the inner
    window lands in an out_px x out_px rendering of win; inner is None when
    nothing of win lies inside the raster.
    """
    c_lo, r_lo = max(win.col_off, 0), max(win.row_off, 0)
    c_hi = min(win.col_off + win.width, width)
    r_hi = min(win.row_off + win.height, height)
    sx, sy = out_px / win.width, out_px / win.height
    c0, c1 = round((c_lo - win.col_off) * sx), round((c_hi - win.col_off) * sx)
    r0, r1 = round((r_lo - win.row_off) * sy), round((r_hi - win.row_off) * sy)
    if c_hi <= c_lo or r_hi <= r_lo or c1 <= c0 or r1 <= r0:
        return None, (0, 0, 0, 0)
    return Window(c_lo, r_lo, c_hi - c_lo, r_hi - r_lo), (r0, r1, c0, c1)


def pad_to_square(arr: np.ndarray, slices, out_px: int) -> np.ndarray:
    """Place an (h, w, 3) array at slices inside a zero-filled out_px square."""
    r0, r1, c0, c1 = slices
    out = np.zeros((out_px, out_px, 3), np.uint8)
    out[r0:r1, c0:c1] = arr
    return out


def read_crop(ds, lon: float, lat: float) -> np.ndarray:
    xs, ys = warp_transform("EPSG:4326", ds.crs, [lon], [lat])
    win = window_for(ds.transform, xs[0], ys[0], crs_size(ds.crs, lon, lat, SIZE_M))
    inner, slices = clip_window(win, ds.width, ds.height, OUT_PX)
    if inner is None:
        return np.zeros((OUT_PX, OUT_PX, 3), np.uint8)
    r0, r1, c0, c1 = slices
    bands = [1, 2, 3] if ds.count >= 3 else [1, 1, 1]
    rgb = ds.read(bands, window=inner, out_shape=(3, r1 - r0, c1 - c0),
                  resampling=Resampling.average).transpose(1, 2, 0)
    return pad_to_square(to_uint8(rgb), slices, OUT_PX)


def item_href(item: str, cache: dict) -> str:
    if item not in cache:
        r = requests.get(ITEM_URL.format(item), timeout=60)
        r.raise_for_status()
        cache[item] = r.json()["assets"]["visual"]["href"]
    return cache[item]


def feature_crop(ds, f: dict) -> np.ndarray:
    """224 x 224 px RGB uint8 crop covering 32 m x 32 m around a point feature of open COG `ds`."""
    lon, lat = f["geometry"]["coordinates"][:2]
    return read_crop(ds, lon, lat)


def item_crops(item: str, feats: list[dict], hrefs: dict | None = None):
    """Open OAM item `item`'s COG once and yield (feature, crop) for each of `feats`.

    A per-feature failure yields (feature, exception) and continues; failing to
    resolve or open the COG raises for the whole item.
    """
    href = item_href(item, {} if hrefs is None else hrefs)
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as ds:
        for f in feats:
            try:
                yield f, feature_crop(ds, f)
            except Exception as e:  # noqa: BLE001
                yield f, e


def row_for(f: dict) -> dict:
    p = f["properties"]
    lon, lat = f["geometry"]["coordinates"][:2]
    return {"id": p["id"], "item": p.get("item"), "imagen": p.get("imagen"), "color": p.get("color"),
            "score": p.get("score"), "confianza": p.get("confianza"), "area_m2": p.get("area_m2"),
            "lon": lon, "lat": lat, "file": f"{p['id']}.jpg"}


def main(argv: list[str] | None = None) -> None:
    force = "--force" in (sys.argv[1:] if argv is None else argv)
    features = json.loads(SOURCE.read_text())["features"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_item: dict[str, list[dict]] = defaultdict(list)
    written = skipped = failed = 0
    for f in features:
        if not force and (OUT_DIR / f"{f['properties']['id']}.jpg").exists():
            skipped += 1
        else:
            by_item[f["properties"]["item"]].append(f)
    hrefs: dict[str, str] = {}
    for item, feats in by_item.items():
        handled = 0
        try:
            for f, crop in item_crops(item, feats, hrefs):
                handled += 1
                pid = f["properties"]["id"]
                try:
                    if isinstance(crop, Exception):
                        raise crop
                    Image.fromarray(crop).save(OUT_DIR / f"{pid}.jpg", quality=90)
                    written += 1
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    print(f"{pid} ({item}): {e}", file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            failed += len(feats) - handled
            print(f"{item}: {e}", file=sys.stderr)
    with open(OUT_DIR / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for f in features:
            if (OUT_DIR / f"{f['properties']['id']}.jpg").exists():
                w.writerow(row_for(f))
    print(f"crops: {written} written, {skipped} skipped, {failed} failed")


if __name__ == "__main__":
    main()
