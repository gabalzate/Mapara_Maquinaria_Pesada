"""National Sentinel-2 L2A scan over Colombia (Microsoft Planetary Computer).

Strategy per MGRS tile (least-cloudy recent scene):
1. Coarse pass at 60 m from COG overviews: bare soil (NDVI) that is not
   cloud/water (SCL) and not built-up (ESA WorldCover class 50).
2. Fine pass at 10 m only on 512x512 blocks containing coarse candidates:
   sub-pixel yellow anomalies (s2_detect.py).
Detections are capped at 'baja' confidence: 10 m pixels cannot resolve machines.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import planetary_computer
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from scipy import ndimage

from .common import (
    ROOT,
    SITE_DATA,
    colombia,
    confidence_label,
    load_collection,
    make_feature,
    point_in_colombia,
    save_thumb,
    write_atomic,
    write_collection,
)
from .oam import GDAL_ENV
from .s2_detect import bare_soil_mask, yellow_anomalies

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
COARSE = 6  # 10 m -> 60 m
BLOCK = 512
MAX_PER_TILE = 25
MAX_CLOUD = 30
BAD_SCL = [0, 1, 3, 6, 8, 9, 10, 11]  # nodata, saturated, shadow, water, clouds, snow
OUT = SITE_DATA / "s2.geojson"
STATE = ROOT / "data" / "s2_processed.json"


def catalog() -> Client:
    return Client.open(STAC, modifier=planetary_computer.sign_inplace)


def mgrs_tile(item) -> str:
    p = item.properties
    if "mgrs:grid_square" in p:
        return f"{p['mgrs:utm_zone']}{p['mgrs:latitude_band']}{p['mgrs:grid_square']}"
    match = re.search(r"_T(\d{2}[A-Z]{3})_", item.id)
    return match.group(1) if match else item.id


def best_scenes(months: int = 6) -> dict[str, object]:
    """Least-cloudy scene per MGRS tile intersecting Colombia."""
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=30 * months)
    search = catalog().search(
        collections=["sentinel-2-l2a"],
        intersects=colombia()[0].simplify(0.05).__geo_interface__,
        datetime=f"{start:%Y-%m-%d}/{end:%Y-%m-%d}",
        query={"eo:cloud_cover": {"lt": MAX_CLOUD}},
        max_items=20000,
    )
    best: dict[str, object] = {}
    for it in search.items():
        tile = mgrs_tile(it)
        if tile not in best or it.properties["eo:cloud_cover"] < best[tile].properties["eo:cloud_cover"]:
            best[tile] = it
    return best


def strip_signatures(item):
    """Copy of item with SAS query strings removed from asset hrefs."""
    clean = item.clone()
    for asset in clean.assets.values():
        asset.href = asset.href.split("?", 1)[0]
    return clean


def fresh_sign(item):
    """Planetary Computer SAS tokens expire (~1 h); re-sign right before reading."""
    return planetary_computer.sign(strip_signatures(item))


def reflectance(dn: np.ndarray, item) -> np.ndarray:
    offset = 1000 if str(item.properties.get("s2:processing_baseline", "00")) >= "04.00" else 0
    return (dn.astype(np.float32) - offset) / 10000.0


def built_up(shape, transform, crs, bounds_ll) -> np.ndarray:
    """ESA WorldCover built-up mask (class 50) on the given grid."""
    out = np.zeros(shape, dtype=np.uint8)
    items = catalog().search(collections=["esa-worldcover"], bbox=bounds_ll).item_collection()
    for it in items:
        with rasterio.open(it.assets["map"].href) as src:
            buf = np.zeros(shape, dtype=np.uint8)
            reproject(rasterio.band(src, 1), buf, dst_transform=transform, dst_crs=crs,
                      resampling=Resampling.mode)
            out = np.where(buf > 0, buf, out)
    return out == 50


def scan_tile(item) -> list[dict]:
    a = item.assets
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(a["B04"].href) as r4, rasterio.open(a["B08"].href) as r8, \
                rasterio.open(a["SCL"].href) as rs:
            H, W = r4.height, r4.width
            cs = (H // COARSE, W // COARSE)
            c4 = reflectance(r4.read(1, out_shape=cs, resampling=Resampling.average), item)
            c8 = reflectance(r8.read(1, out_shape=cs, resampling=Resampling.average), item)
            cscl = rs.read(1, out_shape=cs, resampling=Resampling.nearest)
            crs, tf = r4.crs, r4.transform
        ctf = tf * rasterio.Affine.scale(W / cs[1], H / cs[0])
        lons, lats = warp_transform(crs, "EPSG:4326", [tf.c, tf.c + W * tf.a], [tf.f + H * tf.e, tf.f])
        urban = ndimage.binary_dilation(built_up(cs, ctf, crs, (lons[0], lats[0], lons[1], lats[1])), iterations=2)
        cvalid = ~np.isin(cscl, BAD_SCL)
        coarse = bare_soil_mask(c4, c8) & cvalid & ~urban
        coarse = ndimage.binary_dilation(coarse, iterations=1) & cvalid & ~urban

        dets = []
        srcs = {k: rasterio.open(a[k].href) for k in ("B02", "B03", "B04", "B08", "SCL")}
        try:
            for r0 in range(0, H, BLOCK):
                for c0 in range(0, W, BLOCK):
                    h, w = min(BLOCK, H - r0), min(BLOCK, W - c0)
                    cblk = coarse[r0 // COARSE:(r0 + h) // COARSE + 1, c0 // COARSE:(c0 + w) // COARSE + 1]
                    if not cblk.any():
                        continue
                    win = Window(c0, r0, w, h)
                    b = [reflectance(srcs[k].read(1, window=win), item) for k in ("B02", "B03", "B04", "B08")]
                    scl = srcs["SCL"].read(1, window=Window(c0 / 2, r0 / 2, w / 2, h / 2),
                                           out_shape=(h, w), resampling=Resampling.nearest)
                    ctx = np.kron(cblk, np.ones((COARSE, COARSE), bool))[:h, :w]
                    valid = ~np.isin(scl, BAD_SCL) & ctx
                    for d in yellow_anomalies(*b, valid=valid):
                        dets.append((d, r0, c0, b))
        finally:
            for s in srcs.values():
                s.close()

    dets.sort(key=lambda t: -t[0]["score"])
    date = item.datetime.strftime("%Y-%m-%d")
    tile = mgrs_tile(item)
    features = []
    for d, r0, c0, b in dets[:MAX_PER_TILE]:
        x, y = tf * (c0 + d["col"] + 0.5, r0 + d["row"] + 0.5)
        (lon,), (lat,) = warp_transform(crs, "EPSG:4326", [x], [y])
        if not point_in_colombia(lon, lat):
            continue
        det_id = f"s2-{tile}-{date.replace('-', '')}-{len(features):03d}"
        rgb = np.clip(np.dstack([b[2], b[1], b[0]]) / 0.3 * 255, 0, 255).astype(np.uint8)
        rgb = np.kron(rgb, np.ones((4, 4, 1), np.uint8))  # nearest upscaling for display
        r, c = int(d["row"]) * 4 + 2, int(d["col"]) * 4 + 2
        thumb = save_thumb(rgb, r, c, 96, det_id, (r - 6, c - 6, r + 6, c + 6))
        features.append(make_feature(det_id, lon, lat, {
            "fuente": "Sentinel-2 L2A",
            "imagen": item.id,
            "item": item.id,
            "tile": tile,
            "fecha": date,
            "resolucion_m": 10,
            "pixeles": d["pixels"],
            "color": "amarillo",
            "score": d["score"],
            "confianza": confidence_label(d["score"], cap="baja"),
            "metodo": "anomalía espectral sub-píxel en suelo desnudo (s2_detect.py)",
            "verificado": False,
            "miniatura": thumb,
            "licencia": f"Contiene datos modificados de Copernicus Sentinel {date[:4]}",
        }))
    return features


def run(tiles: list[str] | None = None, max_tiles: int | None = None, months: int = 6) -> None:
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    features = load_collection(OUT)
    scenes = best_scenes(months)
    todo = [(t, it) for t, it in sorted(scenes.items())
            if (not tiles or t in tiles) and state.get(t) != it.id]
    print(f"S2: {len(scenes)} tiles over Colombia, {len(todo)} to scan", file=sys.stderr)
    for i, (tile, item) in enumerate(todo[:max_tiles]):
        try:
            feats = scan_tile(fresh_sign(item))
        except Exception as exc:  # transient network/COG failure: retry next run
            print(f"  [{i + 1}] {tile} failed: {exc}", file=sys.stderr)
            continue
        features = [f for f in features if f["properties"].get("tile") != tile] + feats
        state[tile] = item.id
        print(f"  [{i + 1}] {tile} {item.id}: {len(feats)}", file=sys.stderr)
        write_collection(OUT, features, {
            "fuente": "Sentinel-2 L2A (Planetary Computer)",
            "actualizado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tiles_procesados": len(state),
            "tiles_totales": len(scenes),
        })
        write_atomic(STATE, json.dumps(state, indent=0, sort_keys=True))  # after data: crash-safe
