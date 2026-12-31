"""Train and evaluate the YOLO classification model that filters colour candidates.

Builds an Ultralytics classification folder from the APOCE crops (MIT) and the labelled
Colombian OAM crops, trains YOLO-cls on it and evaluates on the held-out OAM test crops
(the target domain) and on the whole test split.

    uv run --group train python -m maquinaria_amarilla.train [--epochs 30] [--model yolo11n-cls.pt]
        [--seed 0] [--out training/runs]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import time
from pathlib import Path

CLASSES = ["maquina", "bus", "camion", "otro"]
SPLITS = ["train", "val", "test"]
APOCE_SPLITS = {"train": "train", "valid": "val", "test": "test"}
TRAINING = Path("training")
APOCE_DIR = TRAINING / "apoce_crops"
OAM_DIR = TRAINING / "oam_crops"
DATASET_DIR = TRAINING / "cls_dataset"
WEIGHTS_DIR = TRAINING / "weights"


# --- pure helpers ----------------------------------------------------------


def resolve_label(item_id: str, human: dict, agent: dict) -> tuple[str, str] | None:
    """Label for an OAM id: human-reviewed label wins over the agent pre-label.

    Returns ``(label, origin)`` with origin ``"human"`` or ``"agent"``, or ``None`` when
    neither source has a valid label.
    """
    for source, origin in ((human, "human"), (agent, "agent")):
        label = (source.get(item_id) or {}).get("label")
        if label in CLASSES:
            return label, origin
    return None


def split_ids(ids_by_class: dict[str, list[str]], seed: int,
              fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> dict[str, str]:
    """Deterministic per-class split of ids into train/val/test.

    Each class is sorted, shuffled with a seed derived from ``seed`` and the class name,
    and cut by ``fractions``. A class with >= 2 examples always gets at least one test
    and one train example; a single example goes to train.
    """
    _, f_val, f_test = fractions
    result: dict[str, str] = {}
    for cls in sorted(ids_by_class):
        ids = sorted(ids_by_class[cls])
        n = len(ids)
        if n == 0:
            continue
        random.Random(f"{seed}:{cls}").shuffle(ids)
        n_test = round(n * f_test)
        n_val = round(n * f_val)
        if n >= 2 and n_test == 0:
            n_test = 1
        while n_test + n_val > n - 1 and n_val > 0:  # keep at least one train example
            n_val -= 1
        while n_test + n_val > n - 1 and n_test > 0:
            n_test -= 1
        for i, item_id in enumerate(ids):
            result[item_id] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return result


def classification_metrics(y_true: list[str], y_pred: list[str], classes: list[str]) -> dict:
    """Accuracy, per-class precision/recall/F1 and confusion matrix (rows = true)."""
    idx = {c: i for i, c in enumerate(classes)}
    matrix = [[0] * len(classes) for _ in classes]
    for t, p in zip(y_true, y_pred):
        matrix[idx[t]][idx[p]] += 1
    per_class = {}
    for c, i in idx.items():
        tp = matrix[i][i]
        predicted = sum(row[i] for row in matrix)
        support = sum(matrix[i])
        precision = tp / predicted if predicted else None
        recall = tp / support if support else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall > 0
              else (0.0 if precision is not None and recall is not None else None))
        per_class[c] = {"precision": precision, "recall": recall, "f1": f1,
                        "support": support, "predicted": predicted, "tp": tp}
    n = len(y_true)
    correct = sum(matrix[i][i] for i in range(len(classes)))
    return {"n": n, "accuracy": correct / n if n else None, "per_class": per_class,
            "confusion": {"labels": list(classes), "rows": "true", "cols": "predicted",
                          "matrix": matrix}}


# --- dataset ---------------------------------------------------------------


def _read_json(path: Path) -> dict:
    """Read a JSON file that another process may be rewriting; {} if missing."""
    for attempt in range(5):
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            if attempt == 4:
                raise
            time.sleep(0.2)
    return {}


def _link(src: Path, dst: Path) -> None:
    """Hardlink, else symlink, else copy."""
    try:
        os.link(src, dst)
    except OSError:
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)


def build_dataset(apoce_dir: Path = APOCE_DIR, oam_dir: Path = OAM_DIR,
                  out_dir: Path = DATASET_DIR, seed: int = 0,
                  fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> dict:
    """Wipe and rebuild ``out_dir/{train,val,test}/{class}/`` plus ``manifest.json``."""
    apoce_dir, oam_dir, out_dir = Path(apoce_dir), Path(oam_dir), Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in SPLITS:
        for cls in CLASSES:
            (out_dir / split / cls).mkdir(parents=True)

    files: list[dict] = []

    def add(src: Path, split: str, cls: str, source: str, origin: str, name: str, **extra):
        rel = Path(split) / cls / name
        _link(src, out_dir / rel)
        files.append({"path": rel.as_posix(), "source": source, "class": cls,
                      "split": split, "origin": origin, **extra})

    # APOCE: split is the filename prefix
    for cls in CLASSES:
        cdir = apoce_dir / cls
        if not cdir.is_dir():
            continue
        for src in sorted(cdir.glob("*.jpg")):
            split = APOCE_SPLITS.get(src.name.split("_", 1)[0])
            if split:
                add(src, split, cls, "apoce", "apoce", src.name)

    # OAM: human label wins, else agent pre-label; deterministic per-class split
    human = _read_json(oam_dir / "labels.json")
    agent = _read_json(oam_dir / "prelabels.json")
    index = oam_dir / "index.csv"
    rows = list(csv.DictReader(index.open(newline="", encoding="utf-8"))) if index.exists() else []
    labelled: dict[str, tuple[str, str, Path]] = {}
    for row in rows:
        resolved = resolve_label(row["id"], human, agent)
        src = oam_dir / row["file"]
        if resolved and src.exists():
            labelled[row["id"]] = (resolved[0], resolved[1], src)
    by_class: dict[str, list[str]] = {c: [] for c in CLASSES}
    for item_id, (cls, _, _) in labelled.items():
        by_class[cls].append(item_id)
    splits = split_ids(by_class, seed, fractions)
    for item_id in sorted(labelled):
        cls, origin, src = labelled[item_id]
        add(src, splits[item_id], cls, "oam", origin, src.name, id=item_id)

    counts: dict = {}
    for e in files:
        c = counts.setdefault(e["split"], {}).setdefault(e["class"], {"apoce": 0, "oam": 0})
        c[e["source"]] += 1
    for split in SPLITS:
        for cls in CLASSES:
            c = counts.setdefault(split, {}).setdefault(cls, {"apoce": 0, "oam": 0})
            if c["apoce"] + c["oam"] == 0:
                print(f"WARNING: empty class folder {split}/{cls}")

    manifest = {"seed": seed, "fractions": list(fractions), "classes": CLASSES,
                "counts": counts, "files": files}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def print_counts(manifest: dict) -> None:
    print(f"{'split':6} {'class':8} {'apoce':>6} {'oam':>5} {'total':>6}")
    for split in SPLITS:
        for cls in CLASSES:
            c = manifest["counts"][split][cls]
            print(f"{split:6} {cls:8} {c['apoce']:6d} {c['oam']:5d} {c['apoce'] + c['oam']:6d}")


# --- training / evaluation (need the `train` dependency group) ------------


def _device():
    import torch

    return 0 if torch.cuda.is_available() else "cpu"


def _resolve_model(model: str) -> str:
    """Keep downloaded base weights under training/weights instead of the repo root."""
    path = Path(model)
    if path.exists() or path.parent != Path("."):
        return str(path)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    return str(WEIGHTS_DIR / path.name)


def train(dataset_dir: Path, model: str, epochs: int, seed: int, out: Path, name: str,
          batch: int = 64) -> Path:
    """Train YOLO-cls; return the run directory."""
    from ultralytics import YOLO

    yolo = YOLO(_resolve_model(model))
    yolo.train(data=str(Path(dataset_dir).resolve()), epochs=epochs, imgsz=224, seed=seed,
               deterministic=True, device=_device(), batch=batch, workers=4,
               project=str(Path(out).resolve()), name=name, exist_ok=True, plots=True)
    return Path(yolo.trainer.save_dir)


def _predict(yolo, paths: list[Path]) -> list[str]:
    preds = []
    for i in range(0, len(paths), 64):
        chunk = [str(p) for p in paths[i:i + 64]]
        for r in yolo.predict(chunk, imgsz=224, device=_device(), verbose=False):
            preds.append(r.names[int(r.probs.top1)])
    return preds


def evaluate(weights: Path, dataset_dir: Path = DATASET_DIR, run_dir: Path | None = None) -> dict:
    """Evaluate weights on OAM test files and on the full test split; write eval.json."""
    from ultralytics import YOLO

    dataset_dir = Path(dataset_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    test = [e for e in manifest["files"] if e["split"] == "test"]
    yolo = YOLO(str(weights))
    preds = _predict(yolo, [dataset_dir / e["path"] for e in test])
    oam = [(e, p) for e, p in zip(test, preds) if e["source"] == "oam"]
    full_m = classification_metrics([e["class"] for e in test], preds, CLASSES)
    oam_m = classification_metrics([e["class"] for e, _ in oam], [p for _, p in oam], CLASSES)
    key = oam_m["per_class"]["maquina"]
    result = {
        "weights": str(weights),
        "key_metric": {"oam_test_maquina_precision": key["precision"],
                       "oam_test_maquina_recall": key["recall"],
                       "oam_test_maquina_support": key["support"],
                       "oam_test_maquina_predicted": key["predicted"]},
        "oam_test": oam_m,
        "full_test": full_m,
        "oam_test_predictions": [{"id": e.get("id"), "true": e["class"], "pred": p,
                                  "origin": e["origin"]} for e, p in oam],
    }
    run_dir = Path(run_dir) if run_dir else Path(weights).parent.parent
    (run_dir / "eval.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for title, m in (("OAM test", oam_m), ("Full test", full_m)):
        acc = "n/a" if m["accuracy"] is None else f"{m['accuracy']:.3f}"
        print(f"\n{title}: n={m['n']} accuracy={acc}")
        print(f"{'class':8} {'prec':>6} {'rec':>6} {'f1':>6} {'supp':>5} {'pred':>5}")
        for c in CLASSES:
            pc = m["per_class"][c]
            fmt = lambda v: "   n/a" if v is None else f"{v:6.3f}"  # noqa: E731
            print(f"{c:8} {fmt(pc['precision'])} {fmt(pc['recall'])} {fmt(pc['f1'])} "
                  f"{pc['support']:5d} {pc['predicted']:5d}")
    print(f"\neval -> {run_dir / 'eval.json'}")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--model", default="yolo11n-cls.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=TRAINING / "runs")
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args(argv)

    manifest = build_dataset(seed=args.seed)
    print_counts(manifest)
    name = f"{Path(args.model).stem}_e{args.epochs}_s{args.seed}"
    t0 = time.time()
    run_dir = train(DATASET_DIR, args.model, args.epochs, args.seed, args.out, name, args.batch)
    print(f"training time: {time.time() - t0:.0f} s")
    evaluate(run_dir / "weights" / "best.pt", DATASET_DIR, run_dir)


if __name__ == "__main__":
    main()
