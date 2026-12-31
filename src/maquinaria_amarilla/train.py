"""Train and evaluate the YOLO classification model that filters colour candidates.

Builds an Ultralytics classification folder from the APOCE crops (MIT), the labelled
Colombian OAM crops and, optionally, the VisDrone crops (CC BY-NC-SA 3.0), trains YOLO-cls on
it and evaluates on the held-out OAM test crops (the target domain) and on the whole test split.

    uv run --group train python -m maquinaria_amarilla.train [--epochs 30] [--model yolo11n-cls.pt]
        [--seed 0] [--out training/runs] [--visdrone] [--cap-external 1200] [--name NAME]
        [--baseline RUN_DIR/weights/best.pt] [--no-train]

``--visdrone`` is opt-in (off by default) so the default command still rebuilds the
APOCE + OAM baseline dataset unchanged. ``--cap-external N`` caps every external source
(APOCE, VisDrone) per (source, class, split) with a seeded deterministic sample: N for
train, N // 4 for val and test; OAM crops are never capped and keep their seeded split.
Without ``--cap-external`` nothing is capped. ``--baseline`` re-evaluates another model on
the same dataset and writes ``<out>/compare.json`` plus an OAM report of the new model on
every labelled OAM crop. ``--no-train`` reuses ``<out>/<name>/weights/best.pt``.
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
VISDRONE_SPLITS = {"train": "train", "val": "val", "test": "test"}
EXTERNAL_SOURCES = ("apoce", "visdrone")
TRAINING = Path("training")
APOCE_DIR = TRAINING / "apoce_crops"
OAM_DIR = TRAINING / "oam_crops"
VISDRONE_DIR = TRAINING / "visdrone_crops"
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


def cap_sample(items: list[str], cap: int | None, seed: int, key: str) -> list[str]:
    """Deterministic seeded sample of at most ``cap`` items, returned sorted.

    The input is sorted and shuffled with a seed derived from ``seed`` and ``key`` (e.g.
    ``"visdrone:bus:train"``), so the result ignores input order and a larger cap keeps a
    superset of a smaller one. ``cap=None`` keeps everything.
    """
    ordered = sorted(items)
    if cap is None or cap >= len(ordered):
        return ordered
    random.Random(f"{seed}:{key}").shuffle(ordered)
    return sorted(ordered[:max(cap, 0)])


def external_cap(split: str, cap: int | None) -> int | None:
    """Cap for an external source in ``split``: ``cap`` for train, ``cap // 4`` (>= 1) else."""
    if cap is None:
        return None
    return cap if split == "train" else max(1, cap // 4)


def oam_key_counts(metrics: dict) -> dict:
    """The counts we care about: bus crops predicted as maquina and true maquina found."""
    labels = metrics["confusion"]["labels"]
    m = metrics["confusion"]["matrix"]
    ib, im = labels.index("bus"), labels.index("maquina")
    return {"bus_support": sum(m[ib]), "bus_pred_maquina": m[ib][im],
            "maquina_support": sum(m[im]), "maquina_found": m[im][im],
            "maquina_predicted": sum(row[im] for row in m)}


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


def _external_files(src_dir: Path, split_map: dict[str, str]) -> dict:
    """``{class: {split: [file names]}}`` for a source whose split is the filename prefix."""
    found: dict = {}
    for cls in CLASSES:
        cdir = src_dir / cls
        if not cdir.is_dir():
            continue
        for src in sorted(cdir.glob("*.jpg")):
            split = split_map.get(src.name.split("_", 1)[0])
            if split:
                found.setdefault(cls, {}).setdefault(split, []).append(src.name)
    return found


def build_dataset(apoce_dir: Path = APOCE_DIR, oam_dir: Path = OAM_DIR,
                  out_dir: Path = DATASET_DIR, seed: int = 0,
                  fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
                  visdrone_dir: Path | None = None, cap_external: int | None = None) -> dict:
    """Wipe and rebuild ``out_dir/{train,val,test}/{class}/`` plus ``manifest.json``.

    ``visdrone_dir`` adds VisDrone crops (split = filename prefix, stored as
    ``visdrone_<name>`` with the original name in ``file``). ``cap_external`` caps APOCE and
    VisDrone per (source, class, split) via :func:`cap_sample`; OAM is never capped. With
    neither option the manifest is exactly the APOCE + OAM one.
    """
    apoce_dir, oam_dir, out_dir = Path(apoce_dir), Path(oam_dir), Path(out_dir)
    extended = visdrone_dir is not None or cap_external is not None
    sources = ["apoce", "oam"] + (["visdrone"] if visdrone_dir is not None else [])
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

    # External sources (APOCE, VisDrone): split is the filename prefix; optional seeded cap
    external = [("apoce", apoce_dir, APOCE_SPLITS)]
    if visdrone_dir is not None:
        external.append(("visdrone", Path(visdrone_dir), VISDRONE_SPLITS))
    available: dict = {}
    for source, src_dir, split_map in external:
        for cls, by_split in _external_files(src_dir, split_map).items():
            for split in SPLITS:
                names = by_split.get(split, [])
                if not names:
                    continue
                available.setdefault(source, {}).setdefault(cls, {})[split] = len(names)
                kept = cap_sample(names, external_cap(split, cap_external), seed,
                                  f"{source}:{cls}:{split}")
                for name in kept:
                    if source == "apoce":
                        add(src_dir / cls / name, split, cls, source, source, name)
                    else:
                        add(src_dir / cls / name, split, cls, source, source,
                            f"{source}_{name}", file=name)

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
        c = counts.setdefault(e["split"], {}).setdefault(
            e["class"], {s: 0 for s in sources})
        c[e["source"]] += 1
    for split in SPLITS:
        for cls in CLASSES:
            c = counts.setdefault(split, {}).setdefault(cls, {s: 0 for s in sources})
            if sum(c.values()) == 0:
                print(f"WARNING: empty class folder {split}/{cls}")

    manifest = {"seed": seed, "fractions": list(fractions), "classes": CLASSES,
                "counts": counts, "files": files}
    if extended:
        manifest["external"] = {
            "sources": [s for s, _, _ in external], "cap": cap_external,
            "cap_per_split": {s: external_cap(s, cap_external) for s in SPLITS},
            "available": available, "note": "OAM is never capped"}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def print_counts(manifest: dict) -> None:
    sources = list(manifest["counts"]["train"]["maquina"])
    print(f"{'split':6} {'class':8} " + " ".join(f"{s:>8}" for s in sources) + f" {'total':>6}")
    for split in SPLITS:
        for cls in CLASSES:
            c = manifest["counts"][split][cls]
            print(f"{split:6} {cls:8} " + " ".join(f"{c[s]:8d}" for s in sources)
                  + f" {sum(c.values()):6d}")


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


def _predict_probs(yolo, paths: list[Path]) -> list[tuple[str, dict[str, float]]]:
    """Top-1 class and the probability of every class for each image."""
    out = []
    for i in range(0, len(paths), 64):
        chunk = [str(p) for p in paths[i:i + 64]]
        for r in yolo.predict(chunk, imgsz=224, device=_device(), verbose=False):
            probs = r.probs.data.tolist()
            out.append((r.names[int(r.probs.top1)],
                        {r.names[j]: round(float(v), 4) for j, v in enumerate(probs)}))
    return out


def _predict(yolo, paths: list[Path]) -> list[str]:
    return [top for top, _ in _predict_probs(yolo, paths)]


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


def _fmt(v) -> str:
    return "  n/a" if v is None else f"{v:5.3f}"


def compare(models: dict[str, Path], dataset_dir: Path = DATASET_DIR,
            out_path: Path = TRAINING / "runs" / "compare.json",
            oam_report_model: str | None = None) -> dict:
    """Evaluate several weights on the SAME OAM test and full test split of ``dataset_dir``.

    Optionally runs ``oam_report_model`` over every OAM crop in the manifest and lists its
    predictions on the human ``maquina`` and ``bus`` crops (in-sample unless split == test).
    """
    from ultralytics import YOLO

    dataset_dir = Path(dataset_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    test = [e for e in manifest["files"] if e["split"] == "test"]
    oam_all = [e for e in manifest["files"] if e["source"] == "oam"]
    result: dict = {"dataset": str(dataset_dir), "oam_test_n": sum(
        e["source"] == "oam" for e in test), "full_test_n": len(test), "models": {}}
    for name, weights in models.items():
        yolo = YOLO(str(weights))
        preds = _predict_probs(yolo, [dataset_dir / e["path"] for e in test])
        oam = [(e, p) for e, p in zip(test, preds) if e["source"] == "oam"]
        oam_m = classification_metrics([e["class"] for e, _ in oam],
                                       [p[0] for _, p in oam], CLASSES)
        full_m = classification_metrics([e["class"] for e in test], [p[0] for p in preds],
                                        CLASSES)
        entry = {"weights": str(weights), "oam_test_key": oam_key_counts(oam_m),
                 "oam_test": oam_m, "full_test": full_m,
                 "oam_test_predictions": [{"id": e.get("id"), "true": e["class"],
                                           "pred": p[0], "probs": p[1]} for e, p in oam]}
        if name == oam_report_model:
            all_preds = _predict_probs(yolo, [dataset_dir / e["path"] for e in oam_all])
            report = {"note": "in_sample=true for OAM train/val crops (seen in training); "
                              "only split=test crops are held out"}
            for cls in ("maquina", "bus"):
                report[cls] = [{"id": e["id"], "split": e["split"],
                                "in_sample": e["split"] != "test", "pred": p[0],
                                "probs": p[1]}
                               for e, p in zip(oam_all, all_preds) if e["class"] == cls]
            all_m = classification_metrics([e["class"] for e in oam_all],
                                           [p[0] for p in all_preds], CLASSES)
            report["all_oam"] = {"metrics": all_m, "key": oam_key_counts(all_m)}
            entry["oam_all_report"] = report
        result["models"][name] = entry

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")

    for split_key, title in (("oam_test", f"OAM test (n={result['oam_test_n']})"),
                             ("full_test", f"Full test (n={result['full_test_n']})")):
        print(f"\n== {title}")
        print(f"{'model':28} {'acc':>5} " + " ".join(f"{c[:4]+' P':>6} {c[:4]+' R':>6}"
                                                    for c in CLASSES))
        for name, entry in result["models"].items():
            m = entry[split_key]
            print(f"{name:28} {_fmt(m['accuracy'])} " + " ".join(
                f"{_fmt(m['per_class'][c]['precision']):>6} {_fmt(m['per_class'][c]['recall']):>6}"
                for c in CLASSES))
        for name, entry in result["models"].items():
            m = entry[split_key]
            print(f"  {name} confusion (rows=true {CLASSES}, cols=pred):")
            for c, row in zip(CLASSES, m["confusion"]["matrix"]):
                print(f"    {c:8} {row}")
            k = oam_key_counts(m)
            print(f"  {name}: bus->maquina {k['bus_pred_maquina']}/{k['bus_support']}, "
                  f"maquina found {k['maquina_found']}/{k['maquina_support']}, "
                  f"predicted maquina {k['maquina_predicted']}")
    if oam_report_model and "oam_all_report" in result["models"].get(oam_report_model, {}):
        report = result["models"][oam_report_model]["oam_all_report"]
        print(f"\n== {oam_report_model} on ALL OAM crops ({report['note']})")
        for cls in ("maquina", "bus"):
            print(f"-- human {cls} ({len(report[cls])})")
            for r in report[cls]:
                tag = "in-sample" if r["in_sample"] else "HELD-OUT"
                probs = " ".join(f"{c}={r['probs'].get(c, 0):.3f}" for c in CLASSES)
                print(f"  {r['id']:20} {r['split']:5} {tag:9} pred={r['pred']:8} {probs}")
    print(f"\ncompare -> {out_path}")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--model", default="yolo11n-cls.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=TRAINING / "runs")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--visdrone", action="store_true",
                        help=f"add VisDrone crops from {VISDRONE_DIR} (off by default)")
    parser.add_argument("--cap-external", type=int, default=None, metavar="N",
                        help="cap APOCE/VisDrone per (source, class, split): N train, N//4 "
                             "val/test (default: no cap); OAM is never capped")
    parser.add_argument("--name", default=None, help="run name (default: derived)")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="baseline weights to re-evaluate on the same dataset "
                             "-> <out>/compare.json")
    parser.add_argument("--no-train", action="store_true",
                        help="skip training; reuse <out>/<name>/weights/best.pt")
    args = parser.parse_args(argv)

    manifest = build_dataset(seed=args.seed,
                             visdrone_dir=VISDRONE_DIR if args.visdrone else None,
                             cap_external=args.cap_external)
    print_counts(manifest)
    name = args.name or (f"{Path(args.model).stem}_e{args.epochs}_s{args.seed}"
                         + ("_vis" if args.visdrone else ""))
    if args.no_train:
        run_dir = Path(args.out) / name
    else:
        t0 = time.time()
        run_dir = train(DATASET_DIR, args.model, args.epochs, args.seed, args.out, name,
                        args.batch)
        print(f"training time: {time.time() - t0:.0f} s")
    evaluate(run_dir / "weights" / "best.pt", DATASET_DIR, run_dir)
    if args.baseline:
        baseline_name = Path(args.baseline).parent.parent.name
        compare({baseline_name: Path(args.baseline), name: run_dir / "weights" / "best.pt"},
                DATASET_DIR, Path(args.out) / "compare.json", oam_report_model=name)


if __name__ == "__main__":
    main()
