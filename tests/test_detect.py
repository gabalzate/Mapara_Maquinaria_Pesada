import numpy as np

from maquinaria_amarilla.detect import detect_yellow_objects

PX = 0.25  # metres per pixel
SOIL = (139, 94, 60)  # brown exposed soil
YELLOW = (240, 190, 20)  # construction-machinery yellow
LATERITE = (200, 110, 50)  # orange tropical soil


def scene(bg=SOIL, size=400):
    img = np.empty((size, size, 3), dtype=np.uint8)
    img[:] = bg
    return img


def paint(img, row, col, h_m, w_m, color):
    h, w = int(h_m / PX), int(w_m / PX)
    img[row:row + h, col:col + w] = color
    return img


def test_single_machine_is_detected_at_its_centre():
    img = paint(scene(), 100, 200, 3, 8, YELLOW)
    dets = detect_yellow_objects(img, PX)
    assert len(dets) == 1
    d = dets[0]
    assert abs(d["row"] - (100 + 6)) <= 1 and abs(d["col"] - (200 + 16)) <= 1
    assert abs(d["area_m2"] - 24) < 1
    assert 0.5 <= d["score"] <= 1.0


def test_two_machines_give_two_detections():
    img = paint(scene(), 50, 50, 3, 8, YELLOW)
    paint(img, 300, 250, 4, 10, YELLOW)
    assert len(detect_yellow_objects(img, PX)) == 2


def test_orange_laterite_is_not_machinery():
    img = paint(scene(), 100, 100, 4, 10, LATERITE)
    assert detect_yellow_objects(img, PX) == []


def test_speck_below_min_area_is_ignored():
    img = paint(scene(), 100, 100, 1, 1, YELLOW)
    assert detect_yellow_objects(img, PX) == []


def test_large_yellow_field_is_ignored():
    img = paint(scene(), 0, 0, 60, 60, YELLOW)
    assert detect_yellow_objects(img, PX) == []


def test_pale_dry_grass_is_ignored():
    img = paint(scene(), 100, 100, 4, 10, (190, 180, 120))
    assert detect_yellow_objects(img, PX) == []


def test_sunlit_yellow_green_vegetation_is_ignored():
    img = paint(scene(), 100, 100, 4, 10, (200, 215, 40))
    assert detect_yellow_objects(img, PX) == []


def test_yellow_blob_inside_yellowish_patch_is_ignored():
    # a saturated spot embedded in a larger sunlit yellow-green canopy patch
    img = paint(scene(), 60, 60, 20, 20, (170, 190, 60))
    paint(img, 100, 100, 3, 8, YELLOW)
    assert detect_yellow_objects(img, PX) == []


def test_machine_next_to_green_vegetation_is_still_detected():
    img = paint(scene(bg=(40, 90, 40)), 100, 100, 3, 8, YELLOW)
    assert len(detect_yellow_objects(img, PX)) == 1


def test_nodata_pixels_are_ignored():
    img = paint(scene(bg=(0, 0, 0)), 100, 100, 3, 8, YELLOW)
    mask = np.ones(img.shape[:2], dtype=bool)
    mask[:, :] = False  # everything invalid
    assert detect_yellow_objects(img, PX, valid=mask) == []
