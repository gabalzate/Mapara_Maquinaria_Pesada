"""Second stage: classify OpenAerialMap colour candidates as maquina / bus / camion / otro (S1).

The YOLO-cls model trained in training/ (Ultralytics, S4) is exported once to ONNX;
the pipeline only needs onnxruntime (no torch / ultralytics).

    uv run --group train python -m maquinaria_amarilla.classify export [--weights PATH]
    uv run --group train python -m maquinaria_amarilla.classify parity [--n 20]
    uv run maquinaria-amarilla classify [--force]

``classify`` reads docs/data/oam.geojson (never writes it: the weekly scan owns that file),
crops 32 m x 32 m (224 px) around every OAM feature not yet classified at its current
position/item (all with ``--force``) and stores ``clase``, ``prob_clase``, ``modelo`` and
``confianza`` by feature id in docs/data/oam_clases.json, which the map merges on load.
For ``clase == maquina`` the classifier sets ``confianza`` (>= 0.9 alta, >= 0.6 media,
else baja); other classes keep the colour confidence.
Sentinel-2 detections (10 m) are never classified.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from .common import confidence_label, load_collection, write_atomic

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "data" / "oam.geojson"
CLASSES = SOURCE.with_name("oam_clases.json")  # classifier output, merged by the map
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


KEYS = ("clase", "prob_clase", "modelo", "confianza")


def is_current(entry: dict | None, f: dict) -> bool:
    """A stored classification applies only while the feature keeps its position and item."""
    return (entry is not None and entry.get("coords") == list(f["geometry"]["coordinates"])
            and entry.get("item") == f["properties"].get("item"))


def classify_features(features: list[dict], classifier, extract, force: bool = False,
                      classes: dict | None = None, results: dict | None = None) -> dict:
    """Classify eligible OAM features in place, grouped by item; returns run statistics.

    Features with a current entry in `classes` are skipped unless `force`. Each successful
    classification is also stored in `results` (if given) as a classes-file entry by id.
    `extract(item, feats)` yields (feature, rgb_crop | Exception) and may raise for the item.
    """
    classes = classes or {}
    by_item: dict[str, list[dict]] = defaultdict(list)
    skipped = 0
    for f in features:
        p = f["properties"]
        if p.get("fuente") != CLASSIFIABLE:
            continue
        if not force and is_current(classes.get(p.get("id")), f):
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
                if results is not None:
                    results[p["id"]] = {**{k: p[k] for k in KEYS},
                                        "coords": list(f["geometry"]["coordinates"]), "item": p.get("item")}
                counts[label] += 1
        except Exception as e:  # noqa: BLE001
            failed += [(f["properties"]["id"], f"{item}: {type(e).__name__}: {e}")
                       for f in feats if f["properties"]["id"] not in handled]
    return {"classified": sum(counts.values()), "skipped": skipped, "failed": failed,
            "confianza_changed": changed, "por_clase": dict(counts)}


def _read_classes(path: Path) -> dict:
    """Current classes file ({"modelo", "clases"}); empty when it does not exist yet."""
    if not path.exists():
        return {"clases": {}}
    data = json.loads(path.read_text())
    data.setdefault("clases", {})
    return data


def lock_path(path: Path) -> Path:
    """Lock file outside the published docs/ tree (one per classes file)."""
    digest = hashlib.sha1(str(Path(path).resolve()).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"maquinaria-clases-{digest}.lock"


def _merge_classes(path: Path, results: dict, modelo: str) -> None:
    """Merge `results` by id into the classes file, serialized with other runs by flock.

    Under the exclusive lock the file is re-read, so entries other runs committed meanwhile
    are kept; the new file is staged in a unique temp file, fsynced and renamed into place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path(path), "a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            data = _read_classes(path)
            data["modelo"] = modelo
            data["clases"].update(results)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as fh:
                    os.fchmod(fh.fileno(), 0o644)
                    json.dump({"modelo": data["modelo"], "clases": data["clases"]}, fh,
                              ensure_ascii=False, separators=(",", ":"), sort_keys=True)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, path)
            except BaseException:
                os.unlink(tmp)
                raise
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def run(path: Path = SOURCE, force: bool = False, classifier=None, extract=None,
        classes_path: Path | None = None) -> dict:
    """Classify the features of `path` (oam.geojson, read only) into `classes_path`
    (default: sibling oam_clases.json), merging by id with whatever is already there."""
    t0 = time.monotonic()
    path = Path(path)
    classes_path = Path(classes_path) if classes_path is not None else path.with_name(CLASSES.name)
    if classes_path.resolve() == path.resolve():
        raise ValueError(f"classes_path must differ from the source GeoJSON: {path}")
    features = load_collection(path)
    if classifier is None:
        classifier = Classifier.load(MODEL)
    if extract is None:
        from .crops import item_crops

        hrefs: dict[str, str] = {}

        def extract(item, feats):
            return item_crops(item, feats, hrefs)

    results: dict[str, dict] = {}
    stats = classify_features(features, classifier, extract, force=force,
                              classes=_read_classes(classes_path)["clases"], results=results)
    if results:
        _merge_classes(classes_path, results, classifier.modelo)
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
    c = sub.add_parser("classify", help="Classify docs/data/oam.geojson features into oam_clases.json.")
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
