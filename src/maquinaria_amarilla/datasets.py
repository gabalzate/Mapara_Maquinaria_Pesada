"""External detection datasets -> square classification crops (maquina / camion / otro).

Usage:
    ``uv run python -m maquinaria_amarilla.datasets apoce [--no-download]``
    ``uv run python -m maquinaria_amarilla.datasets visdrone [--max-otro 1500] [--no-download]``
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

from .common import ROOT

TRAINING = ROOT / "training"
CROP_SIZE = 224
SCALE = 1.2
MIN_BOX = 12
JPEG_QUALITY = 90

HF_REPO = "gatilin/rf100-vl"
APOCE_DIR = "apoce-aerial-photographs-for-object-detection-of-construction-equipment"
APOCE_SPLITS = ("train", "valid", "test")

# Order matters: the first matching keyword wins ("tower-crane" before "crane").
_RULES: tuple[tuple[str, str], ...] = (
    ("tower-crane", "otro"),
    ("concrete-mixer", "camion"),
    ("mixer-truck", "camion"),
    ("dump-truck", "camion"),
    ("truck", "camion"),
    ("concrete-pump", "maquina"),
    ("excavator", "maquina"),
    ("bulldozer", "maquina"),
    ("dozer", "maquina"),
    ("loader", "maquina"),
    ("roller", "maquina"),
    ("compactor", "maquina"),
    ("grader", "maquina"),
    ("piling", "maquina"),
    ("lifting", "maquina"),
    ("crane", "maquina"),
)
# Roboflow COCO exports add a root super-category without boxes.
_SKIP = {"construction-equipment", "background"}


def normalize(name: str) -> str:
    return re.sub(r"[\s_]+", "-", name.strip().lower())


def map_class(name: str) -> str | None:
    """Map a source class name to maquina / camion / otro, or None to skip."""
    norm = normalize(name)
    if norm in _SKIP:
        return None
    for key, target in _RULES:
        if key in norm:
            return target
    return "otro"


def _axis(center: float, side: int, size: int) -> int:
    start = round(center - side / 2)
    if side <= size:
        return min(max(start, 0), size - side)
    return (size - side) // 2


def square_box(x: float, y: float, w: float, h: float, img_w: int, img_h: int,
               scale: float = SCALE) -> tuple[int, int, int, int]:
    """Square (x0, y0, x1, y1) of side max(w, h) * scale centred on the box.

    The square is shifted to stay inside the image; on an axis where it is larger
    than the image it is centred and may extend past both borders (padded later).
    """
    side = max(1, round(max(w, h) * scale))
    x0 = _axis(x + w / 2, side, img_w)
    y0 = _axis(y + h / 2, side, img_h)
    return x0, y0, x0 + side, y0 + side


def crop_square(img: Image.Image, square: tuple[int, int, int, int],
                size: int = CROP_SIZE) -> Image.Image:
    """Crop (padding outside the image with black) and resize to size x size."""
    return img.convert("RGB").crop(square).resize((size, size), Image.Resampling.LANCZOS)


# --------------------------------------------------------------------------- download

def _hf_tree(path: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main/{path}"
    items: list[dict] = []
    while url:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        items.extend(resp.json())
        url = resp.links.get("next", {}).get("url")
    return items


def _hf_file(path: str, dest: Path, size: int | None = None) -> None:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{path}"
    with requests.get(url, timeout=120, stream=True) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                fh.write(chunk)
        tmp.replace(dest)


def download_apoce(raw: Path) -> None:
    jobs = []
    for item in _hf_tree(APOCE_DIR):
        if item["type"] == "file":
            jobs.append((item["path"], item["size"]))
    for split in APOCE_SPLITS:
        for item in _hf_tree(f"{APOCE_DIR}/{split}"):
            if item["type"] == "file":
                jobs.append((item["path"], item["size"]))
    print(f"downloading {len(jobs)} files to {raw}")

    def run(job):
        path, size = job
        _hf_file(path, raw / path[len(APOCE_DIR) + 1:], size)

    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(run, jobs), 1):
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}")


def read_licence(readme: Path) -> str:
    for line in readme.read_text().splitlines():
        if line.lower().startswith("license:"):
            return line.split(":", 1)[1].strip()
    return "unknown"


# --------------------------------------------------------------------------- crops

def build_apoce(raw: Path | None = None, out: Path | None = None,
                download: bool = True) -> dict:
    raw = raw or TRAINING / "raw" / "apoce"
    out = out or TRAINING / "apoce_crops"
    if download:
        download_apoce(raw)
    licence = read_licence(raw / "README.dataset.txt")

    counts: dict[str, Counter] = defaultdict(Counter)
    source_counts: Counter = Counter()
    mapping: dict[str, str | None] = {}
    skipped_small = 0
    for split in APOCE_SPLITS:
        coco = json.loads((raw / split / "_annotations.coco.json").read_text())
        supers = {c.get("supercategory") for c in coco["categories"]}
        cats = {}
        for c in coco["categories"]:
            target = None if c["name"] in supers and c.get("supercategory") == "none" \
                else map_class(c["name"])
            cats[c["id"]] = c["name"]
            mapping[c["name"]] = target
        images = {im["id"]: im for im in coco["images"]}
        by_image: dict[int, list] = defaultdict(list)
        for ann in coco["annotations"]:
            by_image[ann["image_id"]].append(ann)
        for image_id, anns in by_image.items():
            meta = images[image_id]
            stem = Path(meta["file_name"]).stem
            with Image.open(raw / split / meta["file_name"]) as img:
                img.load()
                for n, ann in enumerate(anns):
                    name = cats[ann["category_id"]]
                    target = mapping[name]
                    if target is None:
                        continue
                    x, y, w, h = ann["bbox"]
                    if max(w, h) < MIN_BOX:
                        skipped_small += 1
                        continue
                    sq = square_box(x, y, w, h, img.width, img.height, SCALE)
                    dest = out / target / f"{split}_{stem}_{n}.jpg"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    crop_square(img, sq).save(dest, "JPEG", quality=JPEG_QUALITY)
                    counts[target][split] += 1
                    source_counts[name] += 1

    summary = {
        "source": f"https://huggingface.co/datasets/{HF_REPO}/tree/main/{APOCE_DIR}",
        "licence": licence,
        "crop": {"scale": SCALE, "size": CROP_SIZE, "min_box_px": MIN_BOX,
                 "jpeg_quality": JPEG_QUALITY},
        "mapping": mapping,
        "source_counts": dict(sorted(source_counts.items())),
        "skipped_small": skipped_small,
        "counts": {cls: {s: counts[cls][s] for s in APOCE_SPLITS} | {"total": sum(counts[cls].values())}
                   for cls in sorted(counts)},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def print_summary(summary: dict) -> None:
    print(f"licence: {summary['licence']}\nsource: {summary['source']}")
    print("\nmapping (source -> target, boxes):")
    for name, target in sorted(summary["mapping"].items()):
        print(f"  {name:24s} -> {target or 'SKIP':8s} {summary['source_counts'].get(name, 0)}")
    print(f"\nskipped boxes < {MIN_BOX}px: {summary['skipped_small']}")
    print("\ncounts:")
    for cls, c in summary["counts"].items():
        print(f"  {cls:8s} " + " ".join(f"{k}={v}" for k, v in c.items()))


# --------------------------------------------------------------------------- VisDrone

VISDRONE_URL = ("https://huggingface.co/datasets/silveroupti/VisDrone/resolve/main/"
                "VisDrone_Dataset.zip")
VISDRONE_LICENCE = ("CC BY-NC-SA 3.0 (official VisDrone licence, AISKYEYE / Tianjin University); "
                    "the Hugging Face mirror silveroupti/VisDrone labels itself cc-by-4.0, "
                    "which it cannot grant: the original NC-SA terms apply")
VISDRONE_MIN_BOX = 24
VISDRONE_MAX_OTRO = 1500
VISDRONE_SEED = 0
# Dataset folder suffix -> output split (test-challenge has no labels).
VISDRONE_SPLITS = {"train": "train", "val": "val", "test-dev": "test"}
# Official VisDrone-DET categories (annotations/*.txt).
_VISDRONE_DET = {9: "bus", 6: "camion", 4: "otro", 5: "otro"}
# YOLO conversion used by the mirror (labels/*.txt): category - 1, ignored regions dropped.
_VISDRONE_YOLO = {cat - 1: cls for cat, cls in _VISDRONE_DET.items()}


def parse_visdrone_line(line: str, min_box: int = VISDRONE_MIN_BOX
                        ) -> tuple[str, tuple[int, int, int, int]] | None:
    """Official VisDrone-DET line -> (class, (x, y, w, h)) or None when filtered out.

    Format: ``bbox_left,bbox_top,bbox_width,bbox_height,score,object_category,truncation,occlusion``.
    Skips ignored regions (score 0), unmapped categories, truncation >= 2, occlusion >= 2
    and boxes whose longest side is under ``min_box`` px.
    """
    fields = [f for f in line.strip().split(",") if f.strip()]
    if len(fields) < 8:
        return None
    x, y, w, h, score, cat, trunc, occ = (int(f) for f in fields[:8])
    cls = _VISDRONE_DET.get(cat)
    if cls is None or score == 0 or trunc >= 2 or occ >= 2 or max(w, h) < min_box:
        return None
    return cls, (x, y, w, h)


def parse_yolo_line(line: str, img_w: int, img_h: int, min_box: int = VISDRONE_MIN_BOX
                    ) -> tuple[str, tuple[float, float, float, float]] | None:
    """Mirror YOLO line ``cls cx cy w h`` (normalised) -> (class, (x, y, w, h) in px) or None.

    The YOLO conversion carries no score/truncation/occlusion, so only the class and size
    filters can be applied.
    """
    fields = line.split()
    if len(fields) < 5:
        return None
    cls = _VISDRONE_YOLO.get(int(fields[0]))
    if cls is None:
        return None
    cx, cy, bw, bh = (float(f) for f in fields[1:5])
    w, h = bw * img_w, bh * img_h
    if max(w, h) < min_box - 1e-6:
        return None
    return cls, (cx * img_w - w / 2, cy * img_h - h / 2, w, h)


def cap_otro(records: list[dict], max_otro: int, seed: int = VISDRONE_SEED) -> list[dict]:
    """Keep every non-otro record and a deterministic sample of at most max_otro otro ones."""
    def key(r: dict):
        return r["split"], r["stem"], r["n"]

    others = [r for r in records if r["cls"] != "otro"]
    otro = sorted((r for r in records if r["cls"] == "otro"), key=key)
    if len(otro) > max_otro:
        otro = random.Random(seed).sample(otro, max_otro)
    return sorted(others + otro, key=key)


def _download_resumable(url: str, dest: Path) -> None:
    """Stream url to dest via dest.part, resuming a partial download with an HTTP Range."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    total = int(requests.head(url, allow_redirects=True, timeout=60).headers["content-length"])
    done = tmp.stat().st_size if tmp.exists() else 0
    if done < total:
        print(f"downloading {url}\n  {done / 1e9:.2f}/{total / 1e9:.2f} GB already on disk")
        headers = {"Range": f"bytes={done}-"} if done else {}
        with requests.get(url, headers=headers, timeout=120, stream=True) as resp:
            resp.raise_for_status()
            mode = "ab" if done and resp.status_code == 206 else "wb"
            with tmp.open(mode) as fh:
                for chunk in resp.iter_content(1 << 22):
                    fh.write(chunk)
    if tmp.stat().st_size != total:
        raise RuntimeError(f"incomplete download {tmp}: {tmp.stat().st_size} != {total} bytes")
    tmp.replace(dest)


def _extract(zip_path: Path, raw: Path) -> None:
    marker = raw / ".extracted"
    if marker.exists():
        return
    print(f"extracting {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist()
                   if not m.startswith("__MACOSX/") and not m.endswith(".DS_Store")]
        zf.extractall(raw, members)
    marker.write_text(zip_path.name + "\n")


def download_visdrone(raw: Path) -> None:
    zip_path = raw / "VisDrone_Dataset.zip"
    _download_resumable(VISDRONE_URL, zip_path)
    _extract(zip_path, raw)


def _visdrone_split_dirs(raw: Path) -> dict[str, Path]:
    dirs = {}
    for suffix, split in VISDRONE_SPLITS.items():
        found = sorted(raw.glob(f"**/VisDrone2019-DET-{suffix}"))
        if found:
            dirs[split] = found[0]
    return dirs


def _find_image(images: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".png", ".jpeg"):
        if (images / f"{stem}{ext}").exists():
            return images / f"{stem}{ext}"
    return None


def _visdrone_records(split: str, folder: Path) -> tuple[list[dict], str]:
    """All boxes passing the filters in one split folder, and the annotation format used."""
    records = []
    images = folder / "images"
    if (folder / "annotations").is_dir():
        fmt, labels = "visdrone-det", folder / "annotations"
    else:
        fmt, labels = "yolo", folder / "labels"
    for txt in sorted(labels.glob("*.txt")):
        img_path = _find_image(images, txt.stem)
        if img_path is None:
            continue
        lines = txt.read_text().splitlines()
        if fmt == "yolo":
            with Image.open(img_path) as img:
                size = img.size
            parsed = [parse_yolo_line(line, *size) for line in lines]
        else:
            parsed = [parse_visdrone_line(line) for line in lines]
        for n, item in enumerate(parsed):
            if item is not None:
                records.append({"split": split, "stem": txt.stem, "n": n, "cls": item[0],
                                "box": item[1], "image": str(img_path)})
    return records, fmt


def _crop_image(job: tuple[str, list[dict]], out: Path) -> int:
    image, recs = job
    with Image.open(image) as img:
        img.load()
        for r in recs:
            sq = square_box(*r["box"], img.width, img.height, SCALE)
            dest = out / r["cls"] / f"{r['split']}_{r['stem']}_{r['n']}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            crop_square(img, sq).save(dest, "JPEG", quality=JPEG_QUALITY)
    return len(recs)


def build_visdrone(raw: Path | None = None, out: Path | None = None, download: bool = True,
                   max_otro: int = VISDRONE_MAX_OTRO) -> dict:
    raw = raw or TRAINING / "raw" / "visdrone"
    out = out or TRAINING / "visdrone_crops"
    if download:
        download_visdrone(raw)
    dirs = _visdrone_split_dirs(raw)
    if not dirs:
        raise FileNotFoundError(f"no VisDrone2019-DET-* folders under {raw}")

    records: list[dict] = []
    formats = {}
    for split, folder in dirs.items():
        recs, formats[split] = _visdrone_records(split, folder)
        records.extend(recs)
    candidates = Counter(r["cls"] for r in records)
    records = cap_otro(records, max_otro)

    by_image: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_image[r["image"]].append(r)
    with ThreadPoolExecutor(8) as pool:
        done = 0
        for i, n in enumerate(pool.map(lambda job: _crop_image(job, out), by_image.items()), 1):
            done += n
            if i % 1000 == 0:
                print(f"  {i}/{len(by_image)} images, {done} crops")

    counts: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        counts[r["cls"]][r["split"]] += 1
    splits = list(VISDRONE_SPLITS.values())
    summary = {
        "source": VISDRONE_URL,
        "licence": VISDRONE_LICENCE,
        "annotation_format": formats,
        "mapping": {"bus": "bus", "truck": "camion", "car": "otro", "van": "otro",
                    "other categories": None},
        "filters": {
            "min_box_px": VISDRONE_MIN_BOX,
            "max_otro": max_otro,
            "otro_seed": VISDRONE_SEED,
            "skip_score_0": True,
            "skip_truncation_ge": 2,
            "skip_occlusion_ge": 2,
            "note": ("score/truncation/occlusion filters apply only to official VisDrone-DET "
                     "annotations; the YOLO-format mirror has no such fields (its conversion "
                     "already dropped ignored regions)"),
        },
        "crop": {"scale": SCALE, "size": CROP_SIZE, "jpeg_quality": JPEG_QUALITY},
        "candidates_before_cap": dict(sorted(candidates.items())),
        "counts": {cls: {s: counts[cls][s] for s in splits} | {"total": sum(counts[cls].values())}
                   for cls in ("bus", "camion", "otro")},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def print_visdrone_summary(summary: dict) -> None:
    print(f"licence: {summary['licence']}\nsource: {summary['source']}")
    print(f"annotation format: {summary['annotation_format']}")
    print(f"candidates before otro cap: {summary['candidates_before_cap']}")
    print("\ncounts:")
    for cls, c in summary["counts"].items():
        print(f"  {cls:8s} " + " ".join(f"{k}={v}" for k, v in c.items()))


USAGE = ("usage: python -m maquinaria_amarilla.datasets apoce [--no-download]\n"
         "       python -m maquinaria_amarilla.datasets visdrone [--max-otro N] [--no-download]")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["apoce"]:
        print_summary(build_apoce(download="--no-download" not in argv))
        return 0
    if argv[:1] == ["visdrone"]:
        max_otro = VISDRONE_MAX_OTRO
        if "--max-otro" in argv:
            i = argv.index("--max-otro")
            try:
                max_otro = int(argv[i + 1])
            except (IndexError, ValueError):
                print(USAGE)
                return 2
        start = time.monotonic()
        print_visdrone_summary(build_visdrone(download="--no-download" not in argv,
                                              max_otro=max_otro))
        print(f"\nelapsed: {time.monotonic() - start:.0f} s")
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
