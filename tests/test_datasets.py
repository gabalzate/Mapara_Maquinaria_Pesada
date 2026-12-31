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
