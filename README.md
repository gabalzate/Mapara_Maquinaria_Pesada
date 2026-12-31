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
    CLI["CLI maquinaria-amarilla<br/>oam | s2"]
    OAMPY["oam.py<br/>windowed COG reads at 0.2 m"]
    DET["detect.py<br/>yellow/orange HSV + shape + contrast"]
    S2PY["s2.py<br/>60 m bare-soil pass, 10 m blocks,<br/>re-signs SAS per tile"]
    S2DET["s2_detect.py<br/>sub-pixel yellow anomaly"]
    COMMON["common.py<br/>clip to Colombia, dedupe, thumbnails,<br/>atomic writes, versioned state"]
  end

  subgraph repo["GitHub repository"]
    DATA[("docs/data/*.geojson<br/>docs/thumbs/*.jpg")]
    STATE[("data/*_processed.json")]
    SCAN[["scan.yml<br/>weekly: new OAM + 40 S2 tiles"]]
    PAGES[["pages.yml<br/>deploy docs/"]]
  end

  SITE["Leaflet map on GitHub Pages<br/>filters: confidence, colour, source"]

  OAM -- "COG windows over HTTP" --> OAMPY
  PC -- "S2 bands, urban mask" --> S2PY
  GB -- "country boundary" --> COMMON
  CLI --> OAMPY
  CLI --> S2PY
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

### Known limitations

- Colour + shape cannot tell a yellow machine from a yellow-painted slab or court logo:
  expect false positives in `media`. A trained object detector (YOLO on labelled OAM
  crops) is the next step to raise precision.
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
python3 -m http.server -d docs                  # preview the map at localhost:8000
```

Runs are incremental: `data/oam_processed.json` and `data/s2_processed.json` record what
was scanned, so the next run only processes new imagery or newer scenes.

### Output

`docs/data/oam.geojson` and `docs/data/s2.geojson`, one point per detection:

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
   OpenAerialMap imagery (40 min budget) and the next 40 Sentinel-2 tiles (260 min budget),
   then commits the data with a rebase-and-retry push. A time-budget stop is accepted only if
   progress was saved; results that cannot be pushed are kept as a run artifact for 30 days.

## Licences

Code: MIT. Detections inherit the attribution of their imagery: OpenAerialMap items are
CC-BY 4.0 (provider named on each point); Sentinel-2 crops "contain modified Copernicus
Sentinel data".
