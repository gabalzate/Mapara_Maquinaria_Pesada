import json
import sys

import numpy as np
import pytest

from maquinaria_amarilla import classify
from maquinaria_amarilla.classify import Classifier, class_confidence, classify_features, preprocess

NAMES = ["bus", "camion", "maquina", "otro"]


# --- preprocessing -----------------------------------------------------------

def test_preprocess_shape_dtype_and_scale():
    rgb = np.zeros((224, 224, 3), np.uint8)
    rgb[0, 0] = (255, 128, 0)  # R, G, B of the top-left pixel
    x = preprocess(rgb)
    assert x.shape == (1, 3, 224, 224)
    assert x.dtype == np.float32
    assert x.min() == 0.0 and x.max() == 1.0
    # channel order stays RGB (no BGR swap), values /255
    assert x[0, :, 0, 0] == pytest.approx([1.0, 128 / 255, 0.0])


def test_preprocess_rejects_wrong_size():
    with pytest.raises(ValueError):
        preprocess(np.zeros((100, 100, 3), np.uint8))


class FakeSession:
    """Stands in for onnxruntime.InferenceSession."""

    def __init__(self, out):
        self.out = np.asarray([out], np.float32)
        self.seen = None

    def get_inputs(self):
        return [type("I", (), {"name": "images"})()]

    def run(self, _outputs, feeds):
        self.seen = feeds["images"]
        return [self.out]


def test_predict_returns_label_prob_and_probs_dict_from_softmaxed_graph():
    sess = FakeSession([0.01, 0.02, 0.95, 0.02])
    clf = Classifier(sess, NAMES, "m1")
    label, prob, probs = clf.predict(np.zeros((224, 224, 3), np.uint8))
    assert label == "maquina"
    assert prob == pytest.approx(0.95)
    assert set(probs) == set(NAMES) and probs["bus"] == pytest.approx(0.01)
    assert sess.seen.shape == (1, 3, 224, 224) and sess.seen.dtype == np.float32


def test_predict_applies_softmax_when_graph_outputs_logits():
    clf = Classifier(FakeSession([2.0, 0.0, 0.0, 0.0]), NAMES, "m1")
    label, prob, probs = clf.predict(np.zeros((224, 224, 3), np.uint8))
    assert label == "bus"
    assert sum(probs.values()) == pytest.approx(1.0)
    assert prob == pytest.approx(np.exp(2) / (np.exp(2) + 3))


# --- label / confidence mapping ---------------------------------------------

@pytest.mark.parametrize("prob,expected", [(0.97, "alta"), (0.9, "alta"), (0.89, "media"),
                                           (0.6, "media"), (0.59, "baja"), (0.3, "baja")])
def test_machinery_confidence_from_classifier(prob, expected):
    assert class_confidence("maquina", prob, {"confianza": "baja", "score": 0.5}) == expected


@pytest.mark.parametrize("clase", ["bus", "camion", "otro"])
def test_non_machinery_keeps_colour_confidence(clase):
    assert class_confidence(clase, 0.99, {"confianza": "media", "score": 0.7}) == "media"
    assert class_confidence(clase, 0.99, {"confianza": "baja"}) == "baja"


def test_non_machinery_restores_colour_confidence_after_reclassification():
    # previously classified as maquina (alta); colour score 0.55 -> baja
    assert class_confidence("otro", 0.8, {"confianza": "alta", "score": 0.55}) == "baja"


# --- classify command ---------------------------------------------------------

def feat(fid, item="it1", fuente="OpenAerialMap", **props):
    p = {"id": fid, "fuente": fuente, "item": item, "score": 0.55, "confianza": "baja", **props}
    return {"type": "Feature", "id": fid, "geometry": {"type": "Point", "coordinates": [-75.0, 6.0]},
            "properties": p}


class FakeClassifier:
    modelo = "fake-model"

    def __init__(self, table):
        self.table = table  # mean pixel value -> (label, prob)

    def predict(self, rgb):
        label, prob = self.table[int(rgb.mean())]
        return label, prob, {n: (prob if n == label else 0.0) for n in NAMES}


def stub_extractor(values, fail=(), calls=None):
    """Crop extractor: one uniform 224 px crop per feature; ids in `fail` raise."""

    def extract(item, feats):
        if calls is not None:
            calls.append((item, [f["properties"]["id"] for f in feats]))
        for f in feats:
            pid = f["properties"]["id"]
            if pid in fail:
                yield f, RuntimeError(f"boom {pid}")
            else:
                yield f, np.full((224, 224, 3), values[pid], np.uint8)

    return extract


CLF = FakeClassifier({10: ("maquina", 0.9734), 20: ("bus", 0.81), 30: ("maquina", 0.65)})


def write_fc(path, features, meta=None):
    path.write_text(json.dumps({"type": "FeatureCollection", "metadata": meta or {"fuente": "OpenAerialMap"},
                                "features": features}))


def test_classify_features_adds_properties_and_groups_by_item():
    feats = [feat("a", "it1"), feat("b", "it2"), feat("c", "it1")]
    calls = []
    stats = classify_features(feats, CLF, stub_extractor({"a": 10, "b": 20, "c": 30}, calls=calls))
    assert sorted(calls) == [("it1", ["a", "c"]), ("it2", ["b"])]
    a, b, c = (f["properties"] for f in feats)
    assert (a["clase"], a["prob_clase"], a["modelo"], a["confianza"]) == ("maquina", 0.973, "fake-model", "alta")
    assert (b["clase"], b["prob_clase"], b["confianza"]) == ("bus", 0.81, "baja")
    assert (c["clase"], c["confianza"]) == ("maquina", "media")
    assert stats == {"classified": 3, "skipped": 0, "failed": [], "confianza_changed": 2,
                     "por_clase": {"maquina": 2, "bus": 1}}


def read_classes(path):
    return json.loads((path.parent / "oam_clases.json").read_text())


def entry(clase="otro", prob=0.9, modelo="old", confianza="baja", coords=(-75.0, 6.0), item="it1"):
    return {"clase": clase, "prob_clase": prob, "modelo": modelo, "confianza": confianza,
            "coords": list(coords), "item": item}


def write_classes(path, clases, modelo="old"):
    (path.parent / "oam_clases.json").write_text(json.dumps({"modelo": modelo, "clases": clases}))


def test_run_writes_classes_file_and_leaves_oam_untouched(tmp_path, capsys):
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a"), feat("b", "it2"), feat("s", fuente="Sentinel-2 L2A")])
    before = path.read_bytes()
    stats = classify.run(path, classifier=CLF, extract=stub_extractor({"a": 10, "b": 20}))
    assert path.read_bytes() == before
    data = read_classes(path)
    assert data == {"modelo": "fake-model", "clases": {
        "a": entry("maquina", 0.973, "fake-model", "alta"),
        "b": entry("bus", 0.81, "fake-model", "baja", item="it2")}}
    assert stats["classified"] == 2 and stats["skipped"] == 0
    assert "2 classified, 0 skipped, 0 failed" in capsys.readouterr().out
    assert sorted(x.name for x in tmp_path.iterdir() if x.suffix == ".tmp") == []


def test_run_classes_path_parameter(tmp_path):
    path = tmp_path / "oam.geojson"
    out = tmp_path / "sub" / "elsewhere.json"
    out.parent.mkdir()
    write_fc(path, [feat("a")])
    classify.run(path, classifier=CLF, extract=stub_extractor({"a": 10}), classes_path=out)
    assert json.loads(out.read_text())["clases"]["a"]["clase"] == "maquina"
    assert not (tmp_path / "oam_clases.json").exists()


def test_run_skips_already_classified_unchanged_and_ignores_sentinel2(tmp_path, capsys):
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a"), feat("b"), feat("s", fuente="Sentinel-2 L2A")])
    write_classes(path, {"a": entry()})
    calls = []
    stats = classify.run(path, classifier=CLF, extract=stub_extractor({"b": 20}, calls=calls))
    assert calls == [("it1", ["b"])]
    clases = read_classes(path)["clases"]
    assert clases["a"] == entry()
    assert clases["b"]["clase"] == "bus" and "s" not in clases
    assert stats["classified"] == 1 and stats["skipped"] == 1
    assert "1 classified, 1 skipped, 0 failed" in capsys.readouterr().out


def test_run_nothing_to_do_writes_nothing(tmp_path):
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a"), feat("s", fuente="Sentinel-2 L2A")])
    write_classes(path, {"a": entry()})
    before = (tmp_path / "oam_clases.json").read_bytes()
    stats = classify.run(path, classifier=CLF, extract=stub_extractor({}))
    assert stats["classified"] == 0 and stats["skipped"] == 1
    assert (tmp_path / "oam_clases.json").read_bytes() == before
    assert not (tmp_path / "oam_clases.json.lock").exists()


@pytest.mark.parametrize("change", ["moved", "item"])
def test_run_reclassifies_feature_that_moved_or_changed_item(tmp_path, change):
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a")])
    old = entry(coords=(-75.5, 6.5)) if change == "moved" else entry(item="it0")
    write_classes(path, {"a": old})
    calls = []
    stats = classify.run(path, classifier=CLF, extract=stub_extractor({"a": 10}, calls=calls))
    assert calls == [("it1", ["a"])] and stats["skipped"] == 0
    assert read_classes(path)["clases"]["a"] == entry("maquina", 0.973, "fake-model", "alta")


def test_run_force_reclassifies(tmp_path):
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a")])
    write_classes(path, {"a": entry()})
    stats = classify.run(path, force=True, classifier=CLF, extract=stub_extractor({"a": 10}))
    assert stats["skipped"] == 0
    assert read_classes(path)["clases"]["a"] == entry("maquina", 0.973, "fake-model", "alta")


def test_run_failures_leave_no_entry_and_continue(tmp_path, capsys):
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a"), feat("b"), feat("c", "it2")])
    before = path.read_bytes()

    def extract(item, feats):
        if item == "it2":
            raise OSError("cannot open COG")
        yield from stub_extractor({"b": 20}, fail={"a"})(item, feats)

    stats = classify.run(path, classifier=CLF, extract=extract)
    assert set(read_classes(path)["clases"]) == {"b"}
    assert path.read_bytes() == before
    assert sorted(i for i, _ in stats["failed"]) == ["a", "c"]
    out = capsys.readouterr()
    assert "1 classified, 0 skipped, 2 failed" in out.out
    assert "boom a" in out.err and "cannot open COG" in out.err


def test_run_preserves_entries_for_other_ids(tmp_path):
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a")])
    gone = entry(coords=(-74.0, 5.0), item="it7")
    write_classes(path, {"gone": gone})

    def extract(item, feats):
        # another writer lands while we classify: its entry must survive our commit
        clases = read_classes(path)["clases"]
        write_classes(path, {**clases, "late": entry(item="it9")})
        yield from stub_extractor({"a": 10})(item, feats)

    classify.run(path, classifier=CLF, extract=extract)
    clases = read_classes(path)["clases"]
    assert clases["gone"] == gone and clases["late"] == entry(item="it9")
    assert clases["a"]["clase"] == "maquina"


def test_concurrent_runs_on_different_ids_both_land(tmp_path, monkeypatch):
    """Two runs committing at the same time: flock serializes the read-merge-write."""
    import threading
    import time

    out = tmp_path / "oam_clases.json"
    srcs = []
    for fid, item in (("a", "it1"), ("b", "it2")):
        src = tmp_path / f"{fid}.geojson"
        write_fc(src, [feat(fid, item)])
        srcs.append(src)
    barrier = threading.Barrier(2)
    real_read = classify._read_classes

    def slow_read(p):
        data = real_read(p)
        time.sleep(0.2)  # widen the read-merge-write window: unlocked writers would lose an id
        return data

    monkeypatch.setattr(classify, "_read_classes", slow_read)

    def extract(item, feats):
        barrier.wait(timeout=5)  # both runs have computed results before either commits
        yield from stub_extractor({"a": 10, "b": 20})(item, feats)

    errors = []

    def worker(src):
        try:
            classify.run(src, classifier=CLF, extract=extract, classes_path=out)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(s,)) for s in srcs]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert errors == []
    clases = json.loads(out.read_text())["clases"]
    assert set(clases) == {"a", "b"}
    assert [x.name for x in tmp_path.iterdir() if x.name.endswith(".tmp")] == []


def test_cli_wires_classify_command(monkeypatch):
    import maquinaria_amarilla as pkg

    seen = {}
    monkeypatch.setattr(classify, "run", lambda **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", ["maquinaria-amarilla", "classify", "--force"])
    pkg.main()
    assert seen == {"force": True}
    monkeypatch.setattr(sys, "argv", ["maquinaria-amarilla", "classify"])
    pkg.main()
    assert seen == {"force": False}


def test_run_leaves_only_data_files_in_published_dir(tmp_path):
    """The flock file lives outside docs/ so the weekly commit never publishes it."""
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a")])
    classify.run(path, classifier=CLF, extract=stub_extractor({"a": 10}))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["oam.geojson", "oam_clases.json"]
    assert tmp_path not in classify.lock_path(tmp_path / "oam_clases.json").parents


def test_run_rejects_classes_path_equal_to_source_and_keeps_bytes(tmp_path):
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a")])
    before = path.read_bytes()
    for alias in (path, tmp_path / "." / "oam.geojson"):
        with pytest.raises(ValueError, match="must differ"):
            classify.run(path, classifier=CLF, extract=stub_extractor({"a": 10}), classes_path=alias)
    assert path.read_bytes() == before
