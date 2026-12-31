import numpy as np
import pytest
from affine import Affine

from maquinaria_amarilla.crops import clip_window, crs_size, pad_to_square, window_for

# North-up raster: origin (1000, 2000), 0.1 m pixels.
T = Affine(0.1, 0.0, 1000.0, 0.0, -0.1, 2000.0)


def test_window_centred_on_point():
    w = window_for(T, 1050.0, 1950.0, 32.0)  # point at col 500, row 500
    assert w.col_off + w.width / 2 == pytest.approx(500.0)
    assert w.row_off + w.height / 2 == pytest.approx(500.0)


def test_window_size_in_pixels():
    w = window_for(T, 1050.0, 1950.0, 32.0)
    assert (w.width, w.height) == (pytest.approx(320.0), pytest.approx(320.0))
    coarse = Affine(0.5, 0.0, 0.0, 0.0, -0.5, 0.0)
    w2 = window_for(coarse, 10.0, -10.0, 32.0)
    assert (w2.width, w2.height) == (pytest.approx(64.0), pytest.approx(64.0))
    assert (w2.col_off, w2.row_off) == (pytest.approx(-12.0), pytest.approx(-12.0))


def test_window_accepts_separate_x_y_sizes_for_geographic_rasters():
    geo = Affine(1e-6, 0.0, -75.7, 0.0, -1e-6, 6.2)
    w = window_for(geo, -75.6995, 6.1995, (2.9e-4, 2.9e-4))
    assert (w.width, w.height) == (pytest.approx(290.0), pytest.approx(290.0))
    assert w.col_off + w.width / 2 == pytest.approx(500.0)
    assert w.row_off + w.height / 2 == pytest.approx(500.0)


def test_crs_size_converts_metres_to_degrees_for_epsg4326():
    sx, sy = crs_size("EPSG:4326", -75.67, 6.2, 32.0)
    assert sy == pytest.approx(32.0 / 110_574, rel=0.01)
    assert sx == pytest.approx(32.0 / (111_320 * np.cos(np.radians(6.2))), rel=0.01)


def test_crs_size_is_metres_for_utm():
    sx, sy = crs_size("EPSG:32618", -75.0, 6.2, 32.0)
    assert (sx, sy) == (pytest.approx(32.0, rel=0.01), pytest.approx(32.0, rel=0.01))


def test_clip_window_inside_raster_is_unchanged():
    w = window_for(T, 1050.0, 1950.0, 32.0)
    inner, (r0, r1, c0, c1) = clip_window(w, 2000, 2000, 224)
    assert (inner.col_off, inner.row_off) == (pytest.approx(340.0), pytest.approx(340.0))
    assert (r0, r1, c0, c1) == (0, 224, 0, 224)


def test_clip_window_at_top_left_edge():
    # 320 px window whose left/top half lies outside the raster
    w = window_for(T, 1000.0, 2000.0, 32.0)  # centre at col 0, row 0
    inner, (r0, r1, c0, c1) = clip_window(w, 2000, 2000, 224)
    assert (inner.col_off, inner.row_off) == (0, 0)
    assert (inner.width, inner.height) == (pytest.approx(160.0), pytest.approx(160.0))
    assert (r0, r1, c0, c1) == (112, 224, 112, 224)


def test_clip_window_fully_outside():
    w = window_for(T, 0.0, 0.0, 32.0)
    inner, _ = clip_window(w, 2000, 2000, 224)
    assert inner is None


def test_pad_to_square_places_data_and_zero_fills():
    data = np.full((112, 112, 3), 200, np.uint8)
    out = pad_to_square(data, (112, 224, 112, 224), 224)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
    assert (out[112:, 112:] == 200).all()
    assert (out[:112] == 0).all() and (out[:, :112] == 0).all()
