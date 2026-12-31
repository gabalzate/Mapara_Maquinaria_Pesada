"""Offline tests for the classifier training helpers (no network, no GPU, no ultralytics)."""

import csv
import json

from PIL import Image

from maquinaria_amarilla.train import (
    CLASSES,
    build_dataset,
    classification_metrics,
    resolve_label,
    split_ids,
)


def _ids(prefix, n):
    return [f"{prefix}-{i:03d}" for i in range(n)]


# --- split_ids -------------------------------------------------------------


def test_split_is_deterministic_for_a_seed():
    by_class = {"otro": _ids("o", 50), "maquina": _ids("m", 4)}
    assert split_ids(by_class, seed=0) == split_ids(by_class, seed=0)


def test_split_ignores_input_order():
    by_class = {"otro": _ids("o", 30)}
    shuffled = {"otro": list(reversed(_ids("o", 30)))}
    assert split_ids(by_class, seed=3) == split_ids(shuffled, seed=3)


def test_split_changes_with_seed():
    by_class = {"otro": _ids("o", 50)}
    assert split_ids(by_class, seed=0) != split_ids(by_class, seed=1)


def test_split_assigns_every_id_exactly_once():
    by_class = {"otro": _ids("o", 37), "bus": _ids("b", 9)}
    result = split_ids(by_class, seed=0)
    assert set(result) == set(_ids("o", 37)) | set(_ids("b", 9))
    assert set(result.values()) <= {"train", "val", "test"}


def test_split_follows_fractions():
    by_class = {"otro": _ids("o", 100)}
    result = split_ids(by_class, seed=0, fractions=(0.6, 0.2, 0.2))
    counts = {s: list(result.values()).count(s) for s in ("train", "val", "test")}
    assert counts == {"train": 60, "val": 20, "test": 20}


def test_split_custom_fractions():
    by_class = {"otro": _ids("o", 100)}
    result = split_ids(by_class, seed=0, fractions=(0.8, 0.1, 0.1))
    counts = {s: list(result.values()).count(s) for s in ("train", "val", "test")}
    assert counts == {"train": 80, "val": 10, "test": 10}


def test_split_guarantees_one_in_test_for_tiny_classes():
    for n in (2, 3, 4):
        for seed in range(5):
            result = split_ids({"maquina": _ids("m", n)}, seed=seed)
            values = list(result.values())
            assert values.count("test") >= 1, (n, seed)
            assert values.count("train") >= 1, (n, seed)


def test_split_single_example_goes_to_train():
    assert split_ids({"camion": ["c-000"]}, seed=0) == {"c-000": "train"}


def test_split_empty_class():
    assert split_ids({"bus": []}, seed=0) == {}


# --- resolve_label ---------------------------------------------------------


def test_human_label_overrides_agent_label():
    human = {"a": {"label": "maquina", "reviewed": True, "prelabel": "otro"}}
    agent = {"a": {"label": "otro"}}
    assert resolve_label("a", human, agent) == ("maquina", "human")


def test_agent_label_used_without_human_label():
    assert resolve_label("a", {}, {"a": {"label": "bus", "note": "x"}}) == ("bus", "agent")


def test_unlabelled_or_invalid_id_is_none():
    assert resolve_label("a", {}, {}) is None
    assert resolve_label("a", {}, {"a": {"label": "perro"}}) is None


def test_invalid_human_label_falls_back_to_agent():
    assert resolve_label("a", {"a": {"label": ""}}, {"a": {"label": "otro"}}) == ("otro", "agent")


# --- classification_metrics ------------------------------------------------


def test_classification_metrics_per_class_and_confusion():
    y_true = ["maquina", "maquina", "otro", "otro", "bus"]
    y_pred = ["maquina", "otro", "otro", "maquina", "bus"]
    m = classification_metrics(y_true, y_pred, CLASSES)
    assert m["n"] == 5
    assert m["accuracy"] == 3 / 5
    assert m["per_class"]["maquina"]["precision"] == 0.5
    assert m["per_class"]["maquina"]["recall"] == 0.5
    assert m["per_class"]["maquina"]["support"] == 2
    assert m["per_class"]["bus"]["f1"] == 1.0
    assert m["per_class"]["camion"]["precision"] is None
    assert m["confusion"]["labels"] == CLASSES
    row = m["confusion"]["matrix"][CLASSES.index("maquina")]
    assert row[CLASSES.index("maquina")] == 1 and row[CLASSES.index("otro")] == 1


# --- build_dataset ---------------------------------------------------------


def _img(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (200, 180, 0)).save(path)


def test_build_dataset_layout_and_manifest(tmp_path, capsys):
    apoce = tmp_path / "apoce"
    _img(apoce / "maquina" / "train_a_0.jpg")
    _img(apoce / "maquina" / "valid_b_0.jpg")
    _img(apoce / "camion" / "test_c_0.jpg")
    oam = tmp_path / "oam"
    rows = []
    for i in range(4):
        rows.append({"id": f"oam-m-{i}", "file": f"oam-m-{i}.jpg"})
        _img(oam / f"oam-m-{i}.jpg")
    with (oam / "index.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "item", "file"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "item": "x"})
    (oam / "prelabels.json").write_text(json.dumps({r["id"]: {"label": "otro"} for r in rows}))
    (oam / "labels.json").write_text(json.dumps(
        {r["id"]: {"label": "maquina", "reviewed": True, "prelabel": "otro"} for r in rows}))
    out = tmp_path / "ds"
    (out / "stale").mkdir(parents=True)

    manifest = build_dataset(apoce_dir=apoce, oam_dir=oam, out_dir=out, seed=0)

    assert not (out / "stale").exists()
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            assert (out / split / cls).is_dir()
    assert (out / "train" / "maquina" / "train_a_0.jpg").exists()
    assert (out / "val" / "maquina" / "valid_b_0.jpg").exists()
    assert (out / "test" / "camion" / "test_c_0.jpg").exists()
    saved = json.loads((out / "manifest.json").read_text())
    assert saved == manifest
    oam_entries = [e for e in saved["files"] if e["source"] == "oam"]
    assert len(oam_entries) == 4
    assert {e["class"] for e in oam_entries} == {"maquina"}
    assert {e["origin"] for e in oam_entries} == {"human"}
    assert any(e["split"] == "test" for e in oam_entries)
    apoce_entries = [e for e in saved["files"] if e["source"] == "apoce"]
    assert {e["origin"] for e in apoce_entries} == {"apoce"}
    for e in saved["files"]:
        assert (out / e["path"]).exists()
    assert "warning" in capsys.readouterr().out.lower()
