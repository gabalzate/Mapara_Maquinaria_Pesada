from PIL import Image

from maquinaria_amarilla.datasets import crop_square, map_class, square_box


def test_square_box_centres_and_enlarges():
    # 40x20 box centred at (120, 110) in a large image: side = 40 * 1.2 = 48
    x0, y0, x1, y1 = square_box(100, 100, 40, 20, 1000, 1000, 1.2)
    assert (x1 - x0, y1 - y0) == (48, 48)
    assert (x0 + x1) / 2 == 120
    assert (y0 + y1) / 2 == 110


def test_square_box_uses_longest_side():
    x0, y0, x1, y1 = square_box(300, 300, 10, 50, 1000, 1000, 1.2)
    assert (x1 - x0, y1 - y0) == (60, 60)
    assert (x0 + x1) / 2 == 305
    assert (y0 + y1) / 2 == 325


def test_square_box_is_shifted_inside_at_top_left_border():
    x0, y0, x1, y1 = square_box(0, 0, 50, 50, 640, 480, 1.2)
    assert (x0, y0, x1, y1) == (0, 0, 60, 60)


def test_square_box_is_shifted_inside_at_bottom_right_border():
    x0, y0, x1, y1 = square_box(590, 430, 50, 50, 640, 480, 1.2)
    assert (x0, y0, x1, y1) == (580, 420, 640, 480)


def test_square_box_larger_than_image_is_centred_for_padding():
    # side 600 exceeds the 480 px height: centred vertically, padded both sides;
    # horizontally it still fits and is shifted inside the left border
    x0, y0, x1, y1 = square_box(0, 0, 500, 480, 640, 480, 1.2)
    assert (x1 - x0, y1 - y0) == (600, 600)
    assert (x0, x1) == (0, 600)
    assert (y0, y1) == (-60, 540)


def test_crop_square_pads_outside_and_resizes():
    img = Image.new("RGB", (64, 32), (255, 255, 255))
    out = crop_square(img, (0, -16, 64, 48), 224)
    assert out.size == (224, 224)
    assert out.getpixel((112, 112)) == (255, 255, 255)
    assert out.getpixel((112, 2)) == (0, 0, 0)


def test_map_class_machinery():
    for name in ["Excavator", "bulldozer", "Loader", "roller", "Piling-Machine",
                 "lifting_equipment", "concrete pump", "mobile-crane"]:
        assert map_class(name) == "maquina", name


def test_map_class_trucks():
    for name in ["dump-truck", "Dump Truck", "Concrete-Mixer", "concrete_mixer_truck"]:
        assert map_class(name) == "camion", name


def test_map_class_other_and_skipped():
    assert map_class("Tower-Crane") == "otro"
    assert map_class("person") == "otro"
    # Roboflow COCO root super-category carries no boxes and is skipped
    assert map_class("construction-equipment") is None


# --------------------------------------------------------------------------- VisDrone

import json  # noqa: E402

import pytest  # noqa: E402

from maquinaria_amarilla.datasets import (  # noqa: E402
    build_visdrone,
    cap_otro,
    main,
    parse_visdrone_line,
    parse_yolo_line,
)


def test_parse_visdrone_line_maps_bus_truck_car_van():
    assert parse_visdrone_line("10,20,60,30,1,9,0,0") == ("bus", (10, 20, 60, 30))
    assert parse_visdrone_line("10,20,60,30,1,6,0,0") == ("camion", (10, 20, 60, 30))
    assert parse_visdrone_line("10,20,30,40,1,4,0,0") == ("otro", (10, 20, 30, 40))
    assert parse_visdrone_line("10,20,30,40,1,5,1,1") == ("otro", (10, 20, 30, 40))
    # some official files end every line with a trailing comma / CRLF
    assert parse_visdrone_line("10,20,60,30,1,9,0,0,\r\n") == ("bus", (10, 20, 60, 30))


@pytest.mark.parametrize("category", [0, 1, 2, 3, 7, 8, 10, 11])
def test_parse_visdrone_line_skips_other_categories(category):
    assert parse_visdrone_line(f"10,20,60,30,1,{category},0,0") is None


def test_parse_visdrone_line_skips_ignored_regions_and_blank_lines():
    assert parse_visdrone_line("10,20,60,30,0,9,0,0") is None  # score 0 = ignored
    assert parse_visdrone_line("10,20,60,30,0,0,0,0") is None
    assert parse_visdrone_line("") is None
    assert parse_visdrone_line("  \n") is None


def test_parse_visdrone_line_truncation_and_occlusion_filters():
    assert parse_visdrone_line("10,20,60,30,1,9,1,0") is not None
    assert parse_visdrone_line("10,20,60,30,1,9,2,0") is None
    assert parse_visdrone_line("10,20,60,30,1,9,0,1") is not None
    assert parse_visdrone_line("10,20,60,30,1,9,0,2") is None


def test_parse_visdrone_line_size_filter_uses_longest_side():
    assert parse_visdrone_line("10,20,23,23,1,9,0,0") is None
    assert parse_visdrone_line("10,20,24,5,1,9,0,0") == ("bus", (10, 20, 24, 5))
    assert parse_visdrone_line("10,20,5,24,1,6,0,0") == ("camion", (10, 20, 5, 24))


def test_parse_yolo_line_maps_mirror_classes_to_pixels():
    # mirror ids are VisDrone categories minus one: 8 bus, 5 truck, 3 car, 4 van
    assert parse_yolo_line("8 0.5 0.5 0.1 0.05", 1000, 500) == ("bus", (450.0, 237.5, 100.0, 25.0))
    assert parse_yolo_line("5 0.5 0.5 0.1 0.05", 1000, 500)[0] == "camion"
    assert parse_yolo_line("3 0.5 0.5 0.1 0.05", 1000, 500)[0] == "otro"
    assert parse_yolo_line("4 0.5 0.5 0.1 0.05", 1000, 500)[0] == "otro"
    for cls in (0, 1, 2, 6, 7, 9, 10):
        assert parse_yolo_line(f"{cls} 0.5 0.5 0.1 0.05", 1000, 500) is None
    assert parse_yolo_line("", 1000, 500) is None


def test_parse_yolo_line_size_filter():
    assert parse_yolo_line("8 0.5 0.5 0.023 0.02", 1000, 1000) is None  # 23 px
    assert parse_yolo_line("8 0.5 0.5 0.024 0.002", 1000, 1000) is not None  # 24 px


def _rec(cls, i):
    return {"split": "train", "stem": f"img{i:03d}", "n": 0, "cls": cls, "box": (0, 0, 30, 30)}


def test_cap_otro_is_deterministic_and_keeps_other_classes():
    records = [_rec("otro", i) for i in range(50)] + [_rec("bus", i) for i in range(5)]
    first = cap_otro(records, 10)
    again = cap_otro(list(reversed(records)), 10)
    assert first == again
    assert sum(r["cls"] == "otro" for r in first) == 10
    assert sum(r["cls"] == "bus" for r in first) == 5
    assert cap_otro(records, 10, seed=1) != first


def test_cap_otro_under_cap_keeps_everything():
    records = [_rec("otro", i) for i in range(3)] + [_rec("camion", 0)]
    assert sorted(map(str, cap_otro(records, 10))) == sorted(map(str, records))


def _fake_visdrone(raw):
    base = raw / "VisDrone_Dataset"
    labels = {
        "train": "8 0.25 0.25 0.2 0.2\n5 0.75 0.75 0.2 0.2\n3 0.5 0.5 0.2 0.2\n"
                 "4 0.5 0.2 0.2 0.2\n0 0.5 0.5 0.2 0.2\n8 0.5 0.5 0.01 0.01\n",
        "val": "3 0.5 0.5 0.3 0.3\n",
        "test-dev": "8 0.5 0.5 0.4 0.4\n",
    }
    for split, text in labels.items():
        d = base / f"VisDrone2019-DET-{split}"
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir()
        Image.new("RGB", (200, 200), (200, 180, 0)).save(d / "images" / "0001_x.jpg")
        (d / "labels" / "0001_x.txt").write_text(text)
    return raw


def test_build_visdrone_offline_writes_crops_and_summary(tmp_path):
    raw = _fake_visdrone(tmp_path / "raw")
    out = tmp_path / "crops"
    summary = build_visdrone(raw=raw, out=out, download=False, max_otro=2)
    counts = summary["counts"]
    assert counts["bus"] == {"train": 1, "val": 0, "test": 1, "total": 2}
    assert counts["camion"] == {"train": 1, "val": 0, "test": 0, "total": 1}
    # 3 car/van candidates (2 train, 1 val) capped to 2
    assert counts["otro"]["total"] == 2
    assert len(list((out / "otro").iterdir())) == 2
    assert (out / "bus" / "train_0001_x_0.jpg").exists()
    assert (out / "bus" / "test_0001_x_0.jpg").exists()
    assert (out / "camion" / "train_0001_x_1.jpg").exists()
    with Image.open(out / "bus" / "train_0001_x_0.jpg") as im:
        assert im.size == (224, 224)
    saved = json.loads((out / "summary.json").read_text())
    assert saved["counts"] == summary["counts"]
    assert "CC BY-NC-SA 3.0" in saved["licence"]
    assert saved["source"].endswith("silveroupti/VisDrone/resolve/main/VisDrone_Dataset.zip")
    assert saved["filters"]["min_box_px"] == 24
    assert saved["filters"]["max_otro"] == 2


def test_build_visdrone_is_deterministic(tmp_path):
    raw = _fake_visdrone(tmp_path / "raw")
    a = build_visdrone(raw=raw, out=tmp_path / "a", download=False, max_otro=1)
    b = build_visdrone(raw=raw, out=tmp_path / "b", download=False, max_otro=1)
    assert a["counts"] == b["counts"]
    assert sorted(p.name for p in (tmp_path / "a" / "otro").iterdir()) == \
        sorted(p.name for p in (tmp_path / "b" / "otro").iterdir())


def test_main_usage_lists_both_sources(capsys):
    assert main([]) == 2
    out = capsys.readouterr().out
    assert "apoce" in out and "visdrone" in out
    assert main(["visdrone", "--max-otro", "abc"]) == 2
