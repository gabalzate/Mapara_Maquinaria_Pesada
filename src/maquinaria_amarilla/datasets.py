"""External detection datasets -> square classification crops (maquina / camion / otro).

Usage: ``uv run python -m maquinaria_amarilla.datasets apoce``
"""

from __future__ import annotations

import json
import re
import sys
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


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["apoce"]:
        print("usage: python -m maquinaria_amarilla.datasets apoce [--no-download]")
        return 2
    print_summary(build_apoce(download="--no-download" not in argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
