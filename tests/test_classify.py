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


def test_run_skips_already_classified_and_ignores_sentinel2(tmp_path, capsys):
    path = tmp_path / "oam.geojson"
    done = feat("a", clase="otro", prob_clase=0.9, modelo="old")
    write_fc(path, [done, feat("b"), feat("s", fuente="Sentinel-2 L2A")], {"fuente": "OpenAerialMap", "x": 1})
    calls = []
    stats = classify.run(path, classifier=CLF, extract=stub_extractor({"b": 20}, calls=calls))
    assert calls == [("it1", ["b"])]
    data = json.loads(path.read_text())
    assert data["metadata"]["x"] == 1
    a, b, s = (f["properties"] for f in data["features"])
    assert (a["clase"], a["modelo"]) == ("otro", "old")
    assert b["clase"] == "bus"
    assert "clase" not in s and s["confianza"] == "baja"
    assert stats["classified"] == 1 and stats["skipped"] == 1
    assert "1 classified, 1 skipped, 0 failed" in capsys.readouterr().out


def test_run_force_reclassifies(tmp_path):
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a", clase="otro", prob_clase=0.9, modelo="old")])
    classify.run(path, force=True, classifier=CLF, extract=stub_extractor({"a": 10}))
    p = json.loads(path.read_text())["features"][0]["properties"]
    assert (p["clase"], p["modelo"], p["confianza"]) == ("maquina", "fake-model", "alta")


def test_run_failures_leave_features_untouched_and_continue(tmp_path, capsys):
    path = tmp_path / "oam.geojson"
    original = [feat("a"), feat("b"), feat("c", "it2")]
    write_fc(path, original)

    def extract(item, feats):
        if item == "it2":
            raise OSError("cannot open COG")
        yield from stub_extractor({"b": 20}, fail={"a"})(item, feats)

    stats = classify.run(path, classifier=CLF, extract=extract)
    a, b, c = (f["properties"] for f in json.loads(path.read_text())["features"])
    assert a == original[0]["properties"] and c == original[2]["properties"]
    assert b["clase"] == "bus"
    assert sorted(i for i, _ in stats["failed"]) == ["a", "c"]
    out = capsys.readouterr()
    assert "1 classified, 0 skipped, 2 failed" in out.out
    assert "boom a" in out.err and "cannot open COG" in out.err


def test_run_merges_into_file_rewritten_during_classification(tmp_path):
    """Another process (weekly scan) may rewrite oam.geojson meanwhile: results merge by id."""
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a")])

    def extract(item, feats):
        write_fc(path, [feat("a"), feat("new", "it9")], {"fuente": "OpenAerialMap", "v": 2})
        yield from stub_extractor({"a": 10})(item, feats)

    classify.run(path, classifier=CLF, extract=extract)
    data = json.loads(path.read_text())
    assert data["metadata"]["v"] == 2
    a, new = (f["properties"] for f in data["features"])
    assert a["clase"] == "maquina" and "clase" not in new


def test_run_retries_when_file_changes_between_merge_and_commit(tmp_path):
    """A writer landing after the re-read must not be lost: the merge is redone on fresh data."""
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a")])
    calls = []

    def concurrent_writer():
        calls.append(1)
        if len(calls) == 1:
            write_fc(path, [feat("a"), feat("late", "it9")], {"fuente": "OpenAerialMap", "v": 3})

    classify.run(path, classifier=CLF, extract=stub_extractor({"a": 10}), before_commit=concurrent_writer)
    data = json.loads(path.read_text())
    assert len(calls) == 2 and data["metadata"]["v"] == 3
    a, late = (f["properties"] for f in data["features"])
    assert a["clase"] == "maquina" and late["id"] == "late" and "clase" not in late


def test_run_does_not_overwrite_feature_changed_meanwhile(tmp_path):
    """If the feature itself changed (moved / classified by another run), its new state wins."""
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a")])
    moved = feat("a", clase="bus", prob_clase=0.99, modelo="other")
    moved["geometry"]["coordinates"] = [-75.5, 6.5]

    def extract(item, feats):
        write_fc(path, [moved])
        yield from stub_extractor({"a": 10})(item, feats)

    classify.run(path, classifier=CLF, extract=extract)
    p = json.loads(path.read_text())["features"][0]["properties"]
    assert (p["clase"], p["modelo"]) == ("bus", "other")


def test_run_gives_up_on_persistent_conflict_without_clobbering(tmp_path):
    path = tmp_path / "oam.geojson"
    write_fc(path, [feat("a")])
    n = []

    def always_writes():
        n.append(1)
        write_fc(path, [feat("a")], {"fuente": "OpenAerialMap", "v": len(n)})

    with pytest.raises(RuntimeError, match="kept changing"):
        classify.run(path, classifier=CLF, extract=stub_extractor({"a": 10}), before_commit=always_writes)
    data = json.loads(path.read_text())
    assert data["metadata"]["v"] == len(n) and "clase" not in data["features"][0]["properties"]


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
