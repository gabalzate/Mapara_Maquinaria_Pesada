import numpy as np

from maquinaria_amarilla.oam import to_uint8


def test_uint8_passes_through_unchanged():
    a = np.array([[0, 128, 255]], dtype=np.uint8)
    out = to_uint8(a)
    assert out.dtype == np.uint8 and out.tolist() == [[0, 128, 255]]


def test_float_rgb_in_0_255_range_is_clipped_and_cast():
    a = np.array([[-17.3, 0.4, 128.6, 263.3]], dtype=np.float32)
    out = to_uint8(a)
    assert out.dtype == np.uint8
    assert out.tolist() == [[0, 0, 129, 255]]


def test_uint16_full_range_is_scaled_down():
    a = np.array([[0, 257 * 128, 65535]], dtype=np.uint16)
    out = to_uint8(a)
    assert out.dtype == np.uint8 and out.tolist() == [[0, 128, 255]]


def test_float_reflectance_0_1_is_scaled_up():
    a = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    assert to_uint8(a).tolist() == [[0, 128, 255]]


def test_publishable_merges_same_object_seen_in_overlapping_images():
    from maquinaria_amarilla.common import make_feature
    from maquinaria_amarilla.oam import publishable

    a = make_feature("oam-a-000", -75.0, 6.0, {"item": "A", "score": 0.6})
    b = make_feature("oam-b-000", -75.00003, 6.00002, {"item": "B", "score": 0.7})  # ~4 m away
    c = make_feature("oam-b-001", -75.001, 6.0, {"item": "B", "score": 0.5})  # ~110 m away
    assert sorted(f["id"] for f in publishable([a, b, c])) == ["oam-b-000", "oam-b-001"]
