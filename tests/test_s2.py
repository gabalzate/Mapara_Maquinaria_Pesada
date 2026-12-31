import numpy as np

from maquinaria_amarilla.s2_detect import bare_soil_mask, yellow_anomalies

SOIL = (0.08, 0.12, 0.18, 0.25)  # B02, B03, B04, B08 reflectance (laterite)
FOREST = (0.03, 0.06, 0.04, 0.40)
MIXED = (0.08, 0.25, 0.32, 0.38)  # ~30 % of the pixel is yellow paint


def bands(bg, size=60):
    return [np.full((size, size), v, dtype=np.float32) for v in bg]


def put(bs, r, c, val):
    for b, v in zip(bs, val):
        b[r, c] = v


def test_yellow_subpixel_on_bare_soil_is_found():
    bs = bands(SOIL)
    put(bs, 30, 20, MIXED)
    dets = yellow_anomalies(*bs)
    assert [(d["row"], d["col"]) for d in dets] == [(30.0, 20.0)]
    assert 0 < dets[0]["score"] <= 1


def test_uniform_soil_gives_nothing():
    assert yellow_anomalies(*bands(SOIL)) == []


def test_invalid_pixels_are_ignored():
    bs = bands(SOIL)
    put(bs, 30, 20, MIXED)
    valid = np.ones((60, 60), bool)
    valid[30, 20] = False
    assert yellow_anomalies(*bs, valid=valid) == []


def test_large_bright_yellowish_area_is_not_a_machine():
    bs = bands(SOIL)
    for b, v in zip(bs, MIXED):
        b[10:30, 10:30] = v
    assert yellow_anomalies(*bs) == []


def test_bare_soil_mask_separates_soil_from_forest():
    soil = bands(SOIL, 10)
    forest = bands(FOREST, 10)
    b04 = np.hstack([soil[2], forest[2]])
    b08 = np.hstack([soil[3], forest[3]])
    m = bare_soil_mask(b04, b08)
    assert m[:, :10].all() and not m[:, 10:].any()


def test_strip_signatures_removes_expired_sas_tokens():
    import pystac
    from datetime import datetime

    from maquinaria_amarilla.s2 import strip_signatures

    item = pystac.Item("x", None, None, datetime(2026, 1, 1), {})
    item.add_asset("B04", pystac.Asset("https://a.blob/B04.tif?st=1&se=2&sig=abc"))
    item.add_asset("SCL", pystac.Asset("https://a.blob/SCL.tif"))
    clean = strip_signatures(item)
    assert clean.assets["B04"].href == "https://a.blob/B04.tif"
    assert clean.assets["SCL"].href == "https://a.blob/SCL.tif"
    assert item.assets["B04"].href.endswith("sig=abc")  # original untouched
