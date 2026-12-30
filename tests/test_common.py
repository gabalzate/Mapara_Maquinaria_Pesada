from maquinaria_amarilla.common import confidence_label, dedupe, make_feature, point_in_colombia


def test_confidence_thresholds():
    assert confidence_label(0.85) == "alta"
    assert confidence_label(0.8) == "alta"
    assert confidence_label(0.7) == "media"
    assert confidence_label(0.6) == "media"
    assert confidence_label(0.59) == "baja"


def test_confidence_cap_lowers_but_never_raises():
    assert confidence_label(0.95, cap="baja") == "baja"
    assert confidence_label(0.7, cap="media") == "media"
    assert confidence_label(0.3, cap="media") == "baja"


def test_feature_carries_id_and_properties():
    f = make_feature("oam-x-001", -75.1234567, 7.7654321, {"score": 0.9})
    assert f["id"] == "oam-x-001"
    assert f["properties"] == {"id": "oam-x-001", "score": 0.9}
    assert f["geometry"]["coordinates"] == [-75.123457, 7.765432]


def test_dedupe_keeps_best_of_close_points_only():
    a = make_feature("a", -75.0, 7.0, {"score": 0.6})
    b = make_feature("b", -75.00001, 7.0, {"score": 0.9})  # ~1 m from a
    c = make_feature("c", -75.001, 7.0, {"score": 0.5})  # ~110 m away
    ids = {f["id"] for f in dedupe([a, b, c], radius_m=4)}
    assert ids == {"b", "c"}


def test_colombia_boundary():
    assert point_in_colombia(-74.08, 4.60)  # Bogotá
    assert not point_in_colombia(-66.9, 10.5)  # Caracas
