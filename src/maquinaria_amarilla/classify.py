"""Second stage: classify OpenAerialMap colour candidates as maquina / bus / camion / otro (S1).

The YOLO-cls model trained in training/ (Ultralytics, S4) is exported once to ONNX;
the pipeline only needs onnxruntime (no torch / ultralytics).

    uv run --group train python -m maquinaria_amarilla.classify export [--weights PATH]
    uv run --group train python -m maquinaria_amarilla.classify parity [--n 20]
    uv run maquinaria-amarilla classify [--force]

``classify`` reads docs/data/oam.geojson, crops 32 m x 32 m (224 px) around every
feature lacking ``clase`` (all with ``--force``), and adds ``clase``, ``prob_clase``
and ``modelo``. For ``clase == maquina`` the classifier sets ``confianza``
(>= 0.9 alta, >= 0.6 media, else baja); other classes keep the colour confidence.
Sentinel-2 detections (10 m) are never classified.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from .common import confidence_label, load_collection, write_atomic, write_collection

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "data" / "oam.geojson"
MODELS = ROOT / "models"
MODEL = MODELS / "clasificador.onnx"
RUN = "yolo11n-cls_e30_s0_vis"
WEIGHTS = ROOT / "training" / "runs" / RUN / "weights" / "best.pt"
OAM_CROPS = ROOT / "training" / "oam_crops"
IMGSZ = 224
LICENCE = ("Model weights: CC BY-NC-SA (trained on xView-free data incl. VisDrone CC BY-NC-SA 3.0, "
           "APOCE MIT, OpenAerialMap CC-BY 4.0); trained with Ultralytics (AGPL-3.0)")
CLASSIFIABLE = "OpenAerialMap"


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """Ultralytics classify preprocessing for a 224 px RGB uint8 crop.

    Resize/CenterCrop to 224 are identities here; ToTensor scales to 0-1 and the
    default mean/std are (0, 0, 0)/(1, 1, 1). Returns a (1, 3, 224, 224) float32 batch.
    """
    if rgb.shape != (IMGSZ, IMGSZ, 3):
        raise ValueError(f"expected a {IMGSZ}x{IMGSZ}x3 RGB crop, got {rgb.shape}")
    x = rgb.astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def _as_probs(out: np.ndarray) -> np.ndarray:
    """The exported Ultralytics head already applies softmax; fall back if given logits."""
    out = out.astype(np.float64)
    if out.min() >= 0 and out.max() <= 1 and abs(out.sum() - 1) < 1e-3:
        return out
    e = np.exp(out - out.max())
    return e / e.sum()


class Classifier:
    def __init__(self, session, names: list[str], modelo: str):
        self.session = session
        self.names = list(names)
        self.modelo = modelo
        self.input = session.get_inputs()[0].name

    @classmethod
    def load(cls, path: Path = MODEL) -> "Classifier":
        import onnxruntime as ort

        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return cls(sess, meta["classes"], meta["modelo"])

    def predict(self, rgb: np.ndarray) -> tuple[str, float, dict[str, float]]:
        out = self.session.run(None, {self.input: preprocess(rgb)})[0][0]
        probs = _as_probs(np.asarray(out))
        i = int(probs.argmax())
        return self.names[i], float(probs[i]), {n: float(p) for n, p in zip(self.names, probs)}


def class_confidence(clase: str, prob: float, props: dict) -> str:
    """confianza after classification: from the classifier for maquina, colour stage otherwise."""
    if clase == "maquina":
        return "alta" if prob >= 0.9 else "media" if prob >= 0.6 else "baja"
    if props.get("score") is not None:
        return confidence_label(props["score"])  # same rule oam.py used for the colour stage
    return props["confianza"]


def classify_features(features: list[dict], classifier, extract, force: bool = False) -> dict:
    """Classify eligible OAM features in place, grouped by item; returns run statistics.

    `extract(item, feats)` yields (feature, rgb_crop | Exception) and may raise for the item.
    """
    by_item: dict[str, list[dict]] = defaultdict(list)
    skipped = 0
    for f in features:
        p = f["properties"]
        if p.get("fuente") != CLASSIFIABLE:
            continue
        if "clase" in p and not force:
            skipped += 1
        else:
            by_item[p.get("item")].append(f)
    failed: list[tuple[str, str]] = []
    counts: Counter = Counter()
    changed = 0
    for item, feats in by_item.items():
        handled: set[str] = set()
        try:
            for f, crop in extract(item, feats):
                p = f["properties"]
                handled.add(p["id"])
                try:
                    if isinstance(crop, Exception):
                        raise crop
                    label, prob, _ = classifier.predict(crop)
                    conf = class_confidence(label, prob, p)
                except Exception as e:  # noqa: BLE001
                    failed.append((p["id"], f"{type(e).__name__}: {e}"))
                    continue
                changed += conf != p.get("confianza")
                p.update(clase=label, prob_clase=round(prob, 3), modelo=classifier.modelo, confianza=conf)
                counts[label] += 1
        except Exception as e:  # noqa: BLE001
            failed += [(f["properties"]["id"], f"{item}: {type(e).__name__}: {e}")
                       for f in feats if f["properties"]["id"] not in handled]
    return {"classified": sum(counts.values()), "skipped": skipped, "failed": failed,
            "confianza_changed": changed, "por_clase": dict(counts)}


KEYS = ("clase", "prob_clase", "modelo", "confianza")
COMMIT_ATTEMPTS = 5


def _fingerprint(f: dict) -> tuple:
    """What must be unchanged for a computed result to still apply to this feature."""
    p = f["properties"]
    return (tuple(f["geometry"]["coordinates"]), p.get("item"), tuple(p.get(k) for k in KEYS))


def _commit(path: Path, results: dict, snapshot: dict, before_commit=None) -> None:
    """Version-checked write: merge on the current file and replace it only if nobody wrote
    in between; otherwise redo the merge on the fresh data (bounded retries)."""
    for _ in range(COMMIT_ATTEMPTS):
        raw = path.read_bytes()
        data = json.loads(raw)
        for f in data["features"]:
            pid = f["properties"].get("id")
            if pid in results and _fingerprint(f) == snapshot[pid]:
                f["properties"].update(results[pid])
        tmp = path.with_name(path.name + ".classify.tmp")
        write_collection(tmp, data["features"], data.get("metadata", {}))
        if before_commit is not None:
            before_commit()
        if path.read_bytes() == raw:
            os.replace(tmp, path)
            return
        tmp.unlink()
    raise RuntimeError(f"{path} kept changing; classification not written (run classify again)")


def run(path: Path = SOURCE, force: bool = False, classifier=None, extract=None,
        before_commit=None) -> dict:
    """Classify `path` (oam.geojson) and write it back atomically, merging by id."""
    t0 = time.monotonic()
    path = Path(path)
    original = load_collection(path)
    features = copy.deepcopy(original)
    if classifier is None:
        classifier = Classifier.load(MODEL)
    if extract is None:
        from .crops import item_crops

        hrefs: dict[str, str] = {}

        def extract(item, feats):
            return item_crops(item, feats, hrefs)

    stats = classify_features(features, classifier, extract, force=force)
    results, snapshot = {}, {}
    for old, f in zip(original, features):
        new = {k: f["properties"].get(k) for k in KEYS}
        if "clase" in f["properties"] and new != {k: old["properties"].get(k) for k in KEYS}:
            results[f["properties"]["id"]] = new
            snapshot[f["properties"]["id"]] = _fingerprint(old)
    if results:
        # The weekly scan may rewrite the file while we classify: merge with a version check.
        _commit(path, results, snapshot, before_commit)
    for pid, msg in stats["failed"]:
        print(f"{pid}: {msg}", file=sys.stderr)
    per = ", ".join(f"{k} {v}" for k, v in sorted(stats["por_clase"].items())) or "-"
    print(f"classify: {stats['classified']} classified, {stats['skipped']} skipped, "
          f"{len(stats['failed'])} failed; por clase: {per}; confianza changed: {stats['confianza_changed']}; "
          f"{time.monotonic() - t0:.1f} s")
    return stats


# --- training-side tools (need `uv run --group train`) ----------------------

def export(weights: Path = WEIGHTS, out: Path = MODEL) -> Path:
    """Export Ultralytics best.pt to ONNX (224 px, static batch 1) + a JSON sidecar."""
    import shutil
    import tempfile

    import onnxruntime as ort
    from ultralytics import YOLO

    weights = Path(weights)
    run_name = weights.parent.parent.name if weights.parent.name == "weights" else weights.stem
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:  # keep export artefacts out of training/
        src = Path(tmp) / "best.pt"
        shutil.copy2(weights, src)
        model = YOLO(str(src))
        names = [model.names[i] for i in sorted(model.names)]
        onnx_path = Path(model.export(format="onnx", imgsz=IMGSZ, opset=17, dynamic=False,
                                      simplify=True, device="cpu"))
        tmp_out = out.with_suffix(".onnx.tmp")
        shutil.copyfile(onnx_path, tmp_out)
        tmp_out.replace(out)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    y = sess.run(None, {sess.get_inputs()[0].name: np.random.default_rng(0).random(
        (1, 3, IMGSZ, IMGSZ), dtype=np.float32)})[0][0]
    meta = {
        "classes": names,
        "imgsz": IMGSZ,
        "modelo": run_name,
        "source_run": f"training/runs/{run_name}",
        "weights": str(weights.relative_to(ROOT)) if weights.is_relative_to(ROOT) else str(weights),
        "date": date.today().isoformat(),
        "opset": 17,
        "input": "1x3x224x224 float32 RGB 0-1",
        "softmax_in_graph": bool(abs(float(y.sum()) - 1) < 1e-3 and y.min() >= 0),
        "licence": LICENCE,
    }
    write_atomic(out.with_suffix(".json"), json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"exported {out} ({out.stat().st_size / 1e6:.2f} MB); classes {names}; "
          f"softmax in graph: {meta['softmax_in_graph']}")
    return out


def parity(n: int = 20, weights: Path = WEIGHTS, model: Path = MODEL) -> dict:
    """Compare ONNX vs Ultralytics .pt predictions on n OAM crops (evenly spread)."""
    from PIL import Image
    from ultralytics import YOLO

    files = sorted(OAM_CROPS.glob("*.jpg"))
    files = [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]
    yolo = YOLO(str(weights))
    clf = Classifier.load(model)
    top1 = 0
    max_diff = 0.0
    for fpath, r in zip(files, yolo.predict([str(p) for p in files], imgsz=IMGSZ, device="cpu", verbose=False)):
        pt = {yolo.names[i]: float(v) for i, v in enumerate(r.probs.data.cpu().numpy())}
        label, prob, probs = clf.predict(np.asarray(Image.open(fpath).convert("RGB")))
        pt_label = max(pt, key=pt.get)
        diff = max(abs(pt[k] - probs[k]) for k in pt)
        top1 += pt_label == label
        max_diff = max(max_diff, diff)
        print(f"{fpath.name}: pt {pt_label} {pt[pt_label]:.4f} | onnx {label} {prob:.4f} | max|dp| {diff:.5f}")
    res = {"n": len(files), "top1_match": top1, "max_abs_prob_diff": max_diff}
    print(json.dumps(res))
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m maquinaria_amarilla.classify", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="Export best.pt to models/clasificador.onnx (+ .json).")
    e.add_argument("--weights", type=Path, default=WEIGHTS)
    p = sub.add_parser("parity", help="Check ONNX vs Ultralytics .pt on OAM crops.")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    c = sub.add_parser("classify", help="Classify docs/data/oam.geojson features.")
    c.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "export":
        export(args.weights)
    elif args.cmd == "parity":
        parity(args.n, args.weights)
    else:
        run(force=args.force)


if __name__ == "__main__":
    main()
