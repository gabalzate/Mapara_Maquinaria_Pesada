import json

from maquinaria_amarilla.common import load_state, save_state


def test_missing_state_starts_empty(tmp_path):
    state, reset = load_state(tmp_path / "s.json", version=2)
    assert state == {} and reset is False


def test_same_detector_version_keeps_processed_items(tmp_path):
    p = tmp_path / "s.json"
    save_state(p, {"item-a": 3}, version=2)
    assert load_state(p, version=2) == ({"item-a": 3}, False)


def test_new_detector_version_discards_processed_items(tmp_path):
    p = tmp_path / "s.json"
    save_state(p, {"item-a": 3}, version=1)
    assert load_state(p, version=2) == ({}, True)


def test_legacy_state_without_version_is_reset(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"item-a": 3}))
    assert load_state(p, version=2) == ({}, True)
