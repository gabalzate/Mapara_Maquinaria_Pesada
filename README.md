# Mapara Maquinaria Pesada · yellow and orange machinery in Colombia

Open pipeline that searches **open satellite and aerial imagery of Colombia**, detects
**yellow and orange heavy machinery** (excavators, bulldozers, dump trucks) and publishes every
detection, with its ID and confidence, on a static map served by **GitHub Pages**.

**Live map:** https://gabalzate.github.io/Mapara_Maquinaria_Pesada/

> Detections are automatic and unverified. A point means "visual signature compatible
> with yellow or orange machinery", never proof of illegal activity.

## Architecture

```mermaid
flowchart LR
  subgraph sources["Open sources (remote COG / STAC reads)"]
    OAM["OpenAerialMap<br/>drone orthophotos ~5 cm, CC-BY"]
    PC["Planetary Computer<br/>Sentinel-2 L2A 10 m + ESA WorldCover"]
    GB["geoBoundaries<br/>Colombia boundary"]
  end

  subgraph pipeline["Python pipeline (uv)"]
    CLI["CLI maquinaria-amarilla<br/>oam | s2 | classify"]
    OAMPY["oam.py<br/>windowed COG reads at 0.2 m"]
    DET["detect.py<br/>yellow/orange HSV + shape + contrast"]
    S2PY["s2.py<br/>60 m bare-soil pass, 10 m blocks,<br/>re-signs SAS per tile"]
    S2DET["s2_detect.py<br/>sub-pixel yellow anomaly"]
    CLS["classify.py<br/>ONNX YOLO-cls: maquina / bus / camion / otro"]
    COMMON["common.py<br/>clip to Colombia, dedupe, thumbnails,<br/>atomic writes, versioned state"]
  end

  subgraph repo["GitHub repository"]
    DATA[("docs/data/*.geojson<br/>docs/thumbs/*.jpg")]
    STATE[("data/*_processed.json")]
    MODEL[("models/clasificador.onnx")]
    SCAN[["scan.yml<br/>weekly: new OAM, classify,<br/>40 S2 tiles"]]
    PAGES[["pages.yml<br/>deploy docs/"]]
  end

  SITE["Leaflet map on GitHub Pages<br/>filters: confidence, colour, source"]

  OAM -- "COG windows over HTTP" --> OAMPY
  PC -- "S2 bands, urban mask" --> S2PY
  GB -- "country boundary" --> COMMON
  CLI --> OAMPY
  CLI --> S2PY
  CLI --> CLS
  MODEL --> CLS
  CLS -- "adds clase + prob" --> DATA
  OAMPY --> DET
  S2PY --> S2DET
  OAMPY --> COMMON
  S2PY --> COMMON
  COMMON -- "detections" --> DATA
  COMMON -- "processed items/tiles" --> STATE
  SCAN -- "runs" --> CLI
  SCAN -. "on success" .-> PAGES
  PAGES -- "publishes" --> SITE
  SITE -- "loads" --> DATA
```

Key design choices:

- **No imagery is downloaded.** Both sources are Cloud-Optimized GeoTIFFs: the pipeline
  reads only the windows and overview levels it needs over HTTP range requests and keeps
  only detections and small thumbnails. The repository stays in the tens of MB while the
  equivalent raw imagery would be hundreds of GB.
- **Incremental and crash-safe.** Each image or tile is saved as soon as it is processed
  (data first, then state, both written atomically), so an interrupted run resumes where it
  stopped. The OpenAerialMap state records the detector version: changing the detector
  (`DETECTOR_VERSION` in `detect.py`) triggers a full rescan.
- **Signed URLs are refreshed per tile.** Planetary Computer SAS tokens expire after about
  an hour, so every Sentinel-2 item is re-signed right before it is read.
- **Static publishing.** The map is plain HTML + Leaflet reading the GeoJSON files; there is
  no backend.

## Processing large imagery

Satellite and drone imagery is heavy, yet the pipeline never downloads a full image. Three
ideas make that possible: **read only what is needed, go from coarse to fine, and process in
blocks**.

### 1. Cloud-Optimized GeoTIFF (COG)

A COG is not a monolithic picture. It contains:

- **internal tiles** (e.g. 512 × 512 px), each compressed independently;
- **overviews**: the same image at 1/2, 1/4, 1/8, 1/16 resolution, stored in the same file;
- **an index** at the start saying at which byte each tile begins.

`rasterio`/GDAL therefore asks the server only for the byte ranges it needs (HTTP Range
requests), like opening a book through its index instead of reading it cover to cover.

### 2. OpenAerialMap: read at the useful resolution

A typical orthophoto is 14,633 × 16,085 px at 5 cm, about **700 MB** uncompressed. Seeing a
3 × 10 m excavator only needs ~0.2 m/px, so the pipeline:

- reads the precomputed **1/4 overview** (3,658 × 4,021 px, about **44 MB**);
- walks it in **2048 × 2048 windows**: read one, detect, keep only the points and a 24 m
  thumbnail, discard it. Only the current window is ever in memory.

### 3. Sentinel-2: coarse to fine

A tile covers 110 × 110 km: 10,980² px per band, about **1 GB** for the 4 bands used.

1. **Coarse pass at 60 m** from the overviews (~20 MB): where is bare soil (low NDVI), with
   no cloud or water and outside built-up areas. Most of Colombia is forest or crops, so most
   of the tile is discarded here.
2. **Fine pass at 10 m** only on the 512 × 512 blocks that contain candidates. If 10 % of
   the tile is bare soil, roughly 10 % of the data is read.

```mermaid
sequenceDiagram
  participant S2 as s2.py
  participant STAC as Planetary Computer STAC
  participant COG as COG in the cloud
  participant DET as s2_detect.py
  participant REPO as Repo (GeoJSON + state)
  S2->>STAC: least-cloudy scene of the tile (6 months)
  STAC-->>S2: band URLs + SAS token
  S2->>STAC: re-sign URLs (fresh token)
  S2->>COG: range request: overviews B04, B08, SCL (~20 MB of ~1 GB)
  COG-->>S2: 60 m grid
  S2->>S2: mask bare soil without cloud or city
  loop only blocks with bare soil
    S2->>COG: range request: 512² block at 10 m
    COG-->>S2: B02, B03, B04, B08 of the block
    S2->>DET: look for yellow anomalies
    DET-->>S2: candidate points
  end
  S2->>REPO: write GeoJSON (atomic)
  S2->>REPO: mark tile processed
```

### 4. What ends up on disk and in memory

| Resource | Cost | Why |
|---|---|---|
| Disk | GeoJSON + ~7 KB thumbnails (tens of MB in total) | Raw pixels are processed in memory and discarded |
| Memory | bounded by the window size (peak observed: 1.2 GB on a large orthophoto) | Never a full image in RAM |
| Time | ~3 min per Sentinel-2 tile; seconds to minutes per orthophoto | The real bottleneck is network reads |

### 5. Interruptible by design

Each image or tile is saved as soon as it finishes (atomic writes: data first, then the
processed mark). An interrupted run resumes where it stopped, which is what allows splitting
the country into weekly batches of 40 tiles within the 6-hour GitHub Actions job limit.

If more speed is ever needed: process several tiles in parallel (tiles are independent), or
run next to the data (Planetary Computer is hosted in Azure West Europe).

## How it works

The key constraint is resolution: an excavator is about 3 × 10 m.

| Source | Resolution | Licence | What it can show | Confidence |
|---|---|---|---|---|
| [OpenAerialMap](https://openaerialmap.org) (drones, HOT, municipalities) | ~5 cm – 1 m | CC-BY 4.0 | The machine itself | alta / media / baja |
| [Sentinel-2 L2A](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) via Planetary Computer | 10 m | Copernicus open data | A sub-pixel yellow anomaly in bare soil | always **baja** |
| [ESA WorldCover](https://planetarycomputer.microsoft.com/dataset/esa-worldcover) | 10 m | CC-BY 4.0 | Urban mask (excludes taxis, roofs) | — |
| [geoBoundaries](https://www.geoboundaries.org) COL ADM0 | — | CC-BY 4.0 | Country boundary | — |

Not used: Planet NICFI (free access ended April 2025), Google Maps / Esri satellite tiles
(not openly licensed for automated analysis; Esri is only a display basemap on the map).

### OpenAerialMap detector (`src/maquinaria_amarilla/detect.py`)

1. Read each COG at ~0.2 m/pixel from its overviews (no full download).
2. Keep paint-coloured pixels, one pass per colour:
   - yellow (CAT, JCB, Volvo): hue 38–56°, saturation ≥ 0.5, value ≥ 0.45; dry grass
     (low saturation) falls outside;
   - orange (Hitachi, Kubota, Doosan): hue 15–38°, saturation ≥ 0.8, value ≥ 0.8. Orange
     shares its hue with laterite soil (sat ~0.75, value ~0.78) and clay roof tiles, so
     only vivid, bright paint qualifies.
3. Group pixels into blobs; keep 4–120 m² blobs that fill ≥ 35 % of their box.
4. Reject blobs whose 3 m surrounding ring has the same colour family (sunlit canopy for
   yellow, vivid orange surfaces for orange).
5. Score = saturation + compactness + typical machine size → `alta ≥ 0.8`, `media ≥ 0.6`.

### Sentinel-2 national scan (`s2.py`, `s2_detect.py`)

For each of the ~163 MGRS tiles over Colombia, the least-cloudy scene of the last 6 months:

1. Coarse 60 m pass: bare soil (NDVI < 0.3), no cloud/shadow/water (SCL), not urban.
2. Fine 10 m pass only on those blocks: 1–4 pixel clusters with yellowness
   `(B03 − B02)/(B03 + B02) ≥ 0.4` that are brighter than their 7×7 neighbourhood.
3. Up to 25 detections per tile, capped at `baja`. In practice they land in active
   alluvial mining areas (pits, turbid rivers), useful as "activity with a compatible
   signature", not as identified machines.

### Machinery classifier (second stage, `classify.py`)

Colour and shape alone cannot tell an excavator from a yellow bus, a truck or a painted
slab: in the first full OpenAerialMap scan most candidates were buses and painted surfaces.
Every OAM candidate therefore goes through a classifier:

1. A 32 m × 32 m crop (224 px) is read around the candidate (`crops.py`).
2. A YOLO classification model (`yolo11n-cls`, exported to ONNX and run with
   `onnxruntime`, no PyTorch needed) labels it `maquina`, `bus`, `camion` or `otro`.
3. Results go to `docs/data/oam_clases.json` (by candidate id, with its coordinates and
   image), never into `oam.geojson`, so the weekly scan and the classifier never rewrite the
   same file; classifier runs serialize with a file lock. The map merges both files and shows
   only `maquina` by default; "Mostrar descartados" reveals the rest.
   For machines, `confianza` comes from the classifier probability
   (≥ 0.9 alta, ≥ 0.6 media).

Training data (`train.py`): APOCE aerial construction equipment (MIT), VisDrone buses,
trucks and cars (CC BY-NC-SA 3.0), and the 218 Colombian OAM candidates, pre-labelled by
the agent and reviewed one by one by a human (`labeler.py`). External sources are capped per
class so trucks and buses do not swamp machinery. On held-out data the classifier stopped
confusing buses with machinery (66/306 → 0/306 VisDrone test buses), but it was evaluated
with very few Colombian machines (6 in total), so it may hide real machinery.

### Known limitations

- The classifier was trained with few Colombian machines; more labelled local examples are
  the most valuable next step. Sentinel-2 detections are not classified (10 m is too coarse).
- Orange is harder than yellow: an orange machine parked on vivid orange laterite is
  rejected by the contrast rule, and orange tarps or vehicles can be false positives.
  Sentinel-2 searches yellow only (an orange sub-pixel is indistinguishable from laterite).
- OpenAerialMap coverage is sparse (wherever someone flew a drone).
- Sentinel-2 cannot resolve machines; its layer is an indicator only.
- The simplified boundary excludes the San Andrés archipelago.

## Usage

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest                                   # detector tests
uv run maquinaria-amarilla oam --max-items 10   # scan new OpenAerialMap imagery
uv run maquinaria-amarilla s2 --tiles 18NVP     # scan specific Sentinel-2 tiles
uv run maquinaria-amarilla s2 --max-tiles 20    # next 20 unscanned tiles
uv run maquinaria-amarilla classify             # classify new OAM candidates (ONNX)
python3 -m http.server -d docs                  # preview the map at localhost:8000
```

Retraining the classifier (local, GPU recommended; installs PyTorch + Ultralytics):

```bash
uv sync --group train
uv run python -m maquinaria_amarilla.crops                 # 32 m crops of OAM candidates
uv run python -m maquinaria_amarilla.labeler               # review labels at 127.0.0.1:8770
uv run python -m maquinaria_amarilla.datasets apoce        # external datasets → crops
uv run python -m maquinaria_amarilla.datasets visdrone
uv run --group train python -m maquinaria_amarilla.train --visdrone --cap-external 1200
uv run --group train python -m maquinaria_amarilla.classify export   # → models/clasificador.onnx
uv run maquinaria-amarilla classify --force                # reclassify with the new model
```

Training data and runs live in `training/` (git-ignored).

Runs are incremental: `data/oam_processed.json` and `data/s2_processed.json` record what
was scanned, so the next run only processes new imagery or newer scenes.

### Output

`docs/data/oam.geojson` and `docs/data/s2.geojson`, one point per detection, plus
`docs/data/oam_clases.json` with the classifier result per OAM candidate
(`clase`, `prob_clase`, `modelo`, `confianza`):

| Property | Example |
|---|---|
| `id` | `oam-1a876ff2-000`, `s2-18NVP-20260810-000` |
| `fuente`, `imagen`, `fecha`, `resolucion_m` | source, image title or scene, acquisition date |
| `score`, `confianza` | 0–1 heuristic score, `alta` / `media` / `baja` |
| `color` | `amarillo` or `naranja` |
| `area_m2` / `pixeles` | blob size |
| `miniatura` | crop around the detection (`docs/thumbs/`) |
| `licencia` | attribution required by the imagery licence |
| `verificado` | `false` until a human reviews it |

Link to one detection with `?id=<id>`, e.g. `https://<user>.github.io/<repo>/?id=oam-1a876ff2-000`.

## Publishing on GitHub Pages

The map is published from `main` at https://gabalzate.github.io/Mapara_Maquinaria_Pesada/.
To publish a fork:

1. Push the repository to GitHub.
2. Settings → Pages → Source: **GitHub Actions**.
3. `.github/workflows/pages.yml` deploys `docs/` on pushes to `main` that change `docs/**`,
   after each successful scan, and on demand (Actions → "Deploy map to GitHub Pages" → Run).
   The very first push of a new default branch may not trigger it; run it on demand once.
4. `.github/workflows/scan.yml` runs every Monday at 06:00 UTC (and on demand): it scans new
   OpenAerialMap imagery (40 min budget), classifies the new OAM candidates (15 min) and scans
   the next 40 Sentinel-2 tiles (245 min budget),
   then commits the data with a rebase-and-retry push. A time-budget stop is accepted only if
   progress was saved; results that cannot be pushed are kept as a run artifact for 30 days.

## Licences

- **Code:** [AGPL-3.0-or-later](LICENSE) (the training pipeline uses Ultralytics, AGPL-3.0).
- **Classifier weights** (`models/clasificador.onnx`): CC BY-NC-SA 4.0, non-commercial, because
  they were trained on VisDrone (CC BY-NC-SA 3.0); other training data: APOCE (MIT) and
  OpenAerialMap crops (CC-BY 4.0). Details in `models/clasificador.json`.
- **Detections:** inherit the attribution of their imagery: OpenAerialMap items are CC-BY 4.0
  (provider named on each point); Sentinel-2 crops "contain modified Copernicus Sentinel data".
