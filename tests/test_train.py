"""Offline tests for the classifier training helpers (no network, no GPU, no ultralytics)."""

import csv
import json

from PIL import Image

from maquinaria_amarilla.train import (
    CLASSES,
    build_dataset,
    cap_sample,
    classification_metrics,
    external_cap,
    oam_key_counts,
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


# --- external sources: VisDrone + capping ---------------------------------

def test_cap_sample_is_deterministic_and_order_independent():
    items = [f"x{i:03d}" for i in range(50)]
    a = cap_sample(items, 10, seed=0, key="visdrone:bus:train")
    assert a == cap_sample(list(reversed(items)), 10, seed=0, key="visdrone:bus:train")
    assert len(a) == 10 and len(set(a)) == 10 and set(a) <= set(items)
    assert a == sorted(a)
    assert a != cap_sample(items, 10, seed=1, key="visdrone:bus:train")
    assert a != cap_sample(items, 10, seed=0, key="visdrone:camion:train")


def test_cap_sample_limits():
    items = ["c", "a", "b"]
    assert cap_sample(items, None, seed=0, key="k") == ["a", "b", "c"]
    assert cap_sample(items, 3, seed=0, key="k") == ["a", "b", "c"]
    assert cap_sample(items, 5, seed=0, key="k") == ["a", "b", "c"]
    assert cap_sample(items, 0, seed=0, key="k") == []


def test_cap_sample_larger_cap_keeps_smaller_selection():
    items = [f"x{i:03d}" for i in range(40)]
    small = cap_sample(items, 5, seed=0, key="k")
    big = cap_sample(items, 20, seed=0, key="k")
    assert set(small) <= set(big)


def test_external_cap_per_split():
    assert external_cap("train", 1200) == 1200
    assert external_cap("val", 1200) == 300
    assert external_cap("test", 1200) == 300
    assert external_cap("val", 3) == 1  # never zero for a positive cap
    assert external_cap("train", None) is None
    assert external_cap("test", None) is None


def test_oam_key_counts_reads_confusion():
    y_true = ["bus", "bus", "bus", "maquina", "maquina", "otro"]
    y_pred = ["maquina", "maquina", "bus", "maquina", "otro", "maquina"]
    k = oam_key_counts(classification_metrics(y_true, y_pred, CLASSES))
    assert k == {"bus_support": 3, "bus_pred_maquina": 2, "maquina_support": 2,
                 "maquina_found": 1, "maquina_predicted": 4}


def _sources(tmp_path, n_oam_otro=10):
    apoce = tmp_path / "apoce"
    for i in range(6):
        _img(apoce / "maquina" / f"train_a{i}_0.jpg")
    _img(apoce / "maquina" / "valid_b_0.jpg")
    _img(apoce / "camion" / "test_c_0.jpg")
    oam = tmp_path / "oam"
    oam.mkdir(parents=True)
    rows, human, agent = [], {}, {}
    plan = [("maquina", 3), ("bus", 5), ("otro", n_oam_otro)]
    for cls, n in plan:
        for i in range(n):
            item_id = f"oam-{cls}-{i:03d}"
            rows.append({"id": item_id, "item": "x", "file": f"{item_id}.jpg"})
            _img(oam / f"{item_id}.jpg")
            agent[item_id] = {"label": "otro"}
            human[item_id] = {"label": cls, "reviewed": True}
    with (oam / "index.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "item", "file"])
        w.writeheader()
        w.writerows(rows)
    (oam / "prelabels.json").write_text(json.dumps(agent))
    (oam / "labels.json").write_text(json.dumps(human))
    vis = tmp_path / "visdrone"
    for cls, per_split in (("camion", {"train": 12, "val": 5, "test": 6}),
                           ("bus", {"train": 3, "val": 1, "test": 2}),
                           ("otro", {"train": 2, "val": 0, "test": 1})):
        for split, n in per_split.items():
            for i in range(n):
                _img(vis / cls / f"{split}_img{i:02d}_{i}.jpg")
    # APOCE-style name that would collide with an APOCE file in the same class folder
    _img(vis / "camion" / "test_c_0.jpg")
    return apoce, oam, vis


def _oam_split(manifest):
    return {e["id"]: e["split"] for e in manifest["files"] if e["source"] == "oam"}


def test_visdrone_split_mapping_and_manifest_labels(tmp_path):
    apoce, oam, vis = _sources(tmp_path)
    out = tmp_path / "ds"
    manifest = build_dataset(apoce_dir=apoce, oam_dir=oam, out_dir=out, seed=0,
                             visdrone_dir=vis)
    vd = [e for e in manifest["files"] if e["source"] == "visdrone"]
    assert len(vd) == 12 + 5 + 6 + 3 + 1 + 2 + 2 + 0 + 1 + 1
    assert {e["origin"] for e in vd} == {"visdrone"}
    for e in vd:
        prefix = e["file"].split("_", 1)[0]
        assert e["split"] == prefix
        assert e["path"].startswith(f"{e['split']}/{e['class']}/")
        assert (out / e["path"]).exists()
    # no collision: both the APOCE and the VisDrone test_c_0.jpg are present
    assert (out / "test" / "camion" / "test_c_0.jpg").exists()
    assert any(e["file"] == "test_c_0.jpg" for e in vd)
    assert len({e["path"] for e in manifest["files"]}) == len(manifest["files"])
    assert manifest["counts"]["train"]["camion"]["visdrone"] == 12
    assert manifest["counts"]["val"]["bus"]["visdrone"] == 1
    saved = json.loads((out / "manifest.json").read_text())
    assert saved == manifest


def test_cap_limits_external_sources_but_never_oam(tmp_path):
    apoce, oam, vis = _sources(tmp_path, n_oam_otro=30)
    out = tmp_path / "ds"
    manifest = build_dataset(apoce_dir=apoce, oam_dir=oam, out_dir=out, seed=0,
                             visdrone_dir=vis, cap_external=4)
    c = manifest["counts"]
    assert c["train"]["camion"]["visdrone"] == 4
    assert c["val"]["camion"]["visdrone"] == 1
    assert c["test"]["camion"]["visdrone"] == 1
    assert c["train"]["bus"]["visdrone"] == 3  # under the cap: all kept
    assert c["train"]["maquina"]["apoce"] == 4  # APOCE is external too
    assert sum(c[s]["otro"]["oam"] for s in ("train", "val", "test")) == 30
    assert sum(c[s]["bus"]["oam"] for s in ("train", "val", "test")) == 5
    assert manifest["external"]["cap"] == 4
    avail = manifest["external"]["available"]
    assert avail["visdrone"]["camion"]["train"] == 12
    assert avail["apoce"]["maquina"]["train"] == 6
    # files on disk match the manifest (no capped file leaked into the folder)
    on_disk = {p.relative_to(out).as_posix() for p in out.rglob("*.jpg")}
    assert on_disk == {e["path"] for e in manifest["files"]}


def test_capping_is_deterministic(tmp_path):
    apoce, oam, vis = _sources(tmp_path)
    a = build_dataset(apoce_dir=apoce, oam_dir=oam, out_dir=tmp_path / "a", seed=0,
                      visdrone_dir=vis, cap_external=4)
    b = build_dataset(apoce_dir=apoce, oam_dir=oam, out_dir=tmp_path / "b", seed=0,
                      visdrone_dir=vis, cap_external=4)
    assert a["files"] == b["files"]
    c = build_dataset(apoce_dir=apoce, oam_dir=oam, out_dir=tmp_path / "c", seed=1,
                      visdrone_dir=vis, cap_external=4)
    pick = lambda m: {e["path"] for e in m["files"] if e["source"] == "visdrone"}  # noqa: E731
    assert pick(a) != pick(c)


def test_oam_split_unchanged_by_visdrone_and_cap(tmp_path):
    apoce, oam, vis = _sources(tmp_path, n_oam_otro=25)
    base = build_dataset(apoce_dir=apoce, oam_dir=oam, out_dir=tmp_path / "base", seed=0)
    vis_m = build_dataset(apoce_dir=apoce, oam_dir=oam, out_dir=tmp_path / "vis", seed=0,
                          visdrone_dir=vis, cap_external=2)
    assert _oam_split(base) == _oam_split(vis_m)
    by_class = {"maquina": [f"oam-maquina-{i:03d}" for i in range(3)],
                "bus": [f"oam-bus-{i:03d}" for i in range(5)],
                "otro": [f"oam-otro-{i:03d}" for i in range(25)]}
    assert _oam_split(vis_m) == split_ids(by_class, seed=0)


def test_apoce_oam_only_dataset_unchanged_without_visdrone(tmp_path):
    apoce, oam, _ = _sources(tmp_path)
    manifest = build_dataset(apoce_dir=apoce, oam_dir=oam, out_dir=tmp_path / "ds", seed=0)
    assert set(manifest) == {"seed", "fractions", "classes", "counts", "files"}
    assert {e["source"] for e in manifest["files"]} == {"apoce", "oam"}
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            assert set(manifest["counts"][split][cls]) == {"apoce", "oam"}
    assert manifest["counts"]["train"]["maquina"]["apoce"] == 6  # no cap by default
    apoce_files = sorted((e["path"], e["origin"]) for e in manifest["files"]
                         if e["source"] == "apoce")
    assert apoce_files == sorted([(f"train/maquina/train_a{i}_0.jpg", "apoce") for i in range(6)]
                                 + [("val/maquina/valid_b_0.jpg", "apoce"),
                                    ("test/camion/test_c_0.jpg", "apoce")])
    oam_entries = [e for e in manifest["files"] if e["source"] == "oam"]
    assert set(oam_entries[0]) == {"path", "source", "class", "split", "origin", "id"}
    assert len(oam_entries) == 18 and {e["origin"] for e in oam_entries} == {"human"}
