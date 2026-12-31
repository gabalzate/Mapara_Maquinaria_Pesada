# Feature: mapa-maquinaria

Pipeline that finds open satellite/aerial imagery of Colombia, detects yellow machinery,
and publishes the detections (id, source, date, confidence) on a static GitHub Pages map.

## Specs

- S1: "tomar imagenes satelitales e identificar en cuales se ven máquinaria amarilla" — the pipeline searches imagery itself ("Aún no tengo nada de información ni imagenes, debemos buscarlas").
- S2: Scope: "identificar la maquinaria amarilla en COlombia" — answered "Toda Colombia".
- S3: "poner esos puntos junto con su identificación en un mapa" — each point carries an id and its identification data.
- S4: "para subir a un portal público como github pages" — static site, no backend.
- S5: Imagery sources: "gratis y google ientras sean abiertas" — only free/open-licensed imagery.
- S6: Publication: "Automáticas con etiqueta de confianza" — automatic detections are published, each labeled with its confidence.
- S7: "También la maquinaria puede ser naranja.  Asi que debemos integrar eso" — detect orange machinery as well as yellow.
- S8: "Crea el repositorio llamado Mapara_Maquinaria_Pesada" — GitHub repository with that exact name, published via GitHub Pages.

## Tasks

- T1 (S4, S5) Scaffold: uv project, README with method, sources and limitations — inline — commit: bece5eb
- T2 (S1, S3) Yellow-object detector on RGB rasters + tests — inline — commit: 4faafdc
- T3 (S1, S2, S5, S6) OpenAerialMap (CC-BY, cm-scale) ingestion over Colombia → GeoJSON — inline — commit: e22cf48 (full local scan running)
- T4 (S1, S2, S5, S6) Sentinel-2 (Planetary Computer) national tile scan, low confidence, mining context → GeoJSON — inline — commit: a3972e7, c7f8bb0, e609773 (1/163 tiles scanned)
- T5 (S3, S4, S6) Leaflet map in docs/ with layers, popups, thumbnails, attribution — inline — commit: b111dc9
- T6 (S2, S4) GitHub Actions: Pages deploy + scheduled national pipeline — inline — commit: b89d82b, 2557841, d8322bf, 01c5cf9, 46485ce (native review approved: review-61502bcfbb80bbac, review-6f9fc9019450b9ae)
- T7 (S1, S3, S6, S7) Orange machinery in the OAM detector (+ colour property on map); S2 stays yellow-only — inline — commit: 1ef4c06
- T8 (S2, S7) Detector version in scan state so detector changes trigger a full OAM rescan; rescan — inline — commit: pending
- T9 (S4, S8) Create public repo gabalzate/Mapara_Maquinaria_Pesada, push as main, enable Pages (GitHub Actions) — inline — commit: n/a (repo created, main pushed at 1ef4c06)

## Log

- L1: "Oye, de que manera podemos tomar imagenes satelitales e identificar en cuales se ven máquinaria amarilla? Aún no tengo nada de información ni imagenes, debemos buscarlas, identificar la maquinaria amarilla en COlombia y poner esos puntos junto con su identificación en un mapa. Ayudame a crear eso para subir a un portal público como github pages."
- L2: Answers: imagery "gratis y google ientras sean abiertas"; scope "Toda Colombia"; publication "Automáticas con etiqueta de confianza".
- L3: Research (2026-12-30): Planet NICFI free access ended April 2025 (now paid TFO) → excluded. Google Maps satellite tiles are not open → excluded; Earth Engine optional only for open datasets. OpenAerialMap STAC (CC-BY-4.0, drone, ~5 cm) has 200+ Colombia items (e.g. Tadó, Chocó). Planetary Computer Sentinel-2 L2A reachable without account. Amazon Mining Watch (Earth Genome) publishes open mining-area GeoJSON for the Amazon basin.
- L4: Decision: Sentinel-2 at 10 m cannot resolve a ~3x10 m excavator; national S2 layer is labeled low confidence ("firma compatible"), high confidence only from sub-meter open imagery (OAM).
- L5: Detector calibration on real OAM imagery: first version flagged ~170 blobs in 3 images (sunlit vegetation). Hue max 56 + yellowish-ring context rejection → 5 detections, 1 true excavator kept; remaining false positives are yellow-painted slabs/court logos (documented limitation; next step: trained detector).
- L6: S2 tile 18NVP (Bajo Cauca): 11 low-confidence anomalies, all inside active alluvial-mining landscapes. ~3.5 min/tile, 163 tiles → weekly Actions batches of 40.
- L7: Verify (myantc4c-1-ptet) on b89d82b: S2 met, S4 met; defects D1 (job timeout), D2 (git add pathspec fails on first run), D3 (push after main moved) — all fixed in 2557841/01c5cf9; atomic writes added (e609773). Advisory follow-ups: R3-2 (behavioural test of step recovery logic), R4-003 (Pages skips deploy after failed scan even when partial data was committed).
- L8: "Listo, entiendo.  Continua.  Crea el repositorio llamado Mapara_Maquinaria_Pesada\n\nTambién la maquinaria puede ser naranja.  Asi que debemos integrar eso"
- L9: Decision: orange paint (e.g. 243,112,33: hue 22, sat .86, val .95) shares hue with laterite (200,110,50: hue 24, sat .75, val .78); separate by higher saturation/value and contrast with the surrounding ring. Not added to Sentinel-2: 1/3 orange sub-pixel over laterite is indistinguishable. Stopped the running OAM scan (old detector, 36 items).
- L10: Orange detector (hue 15-38, sat>=.8, val>=.8, vivid-orange ring rejection) — 33 tests pass; real OAM sanity: yellow results identical to v1 on the first 5 items (1/0/4/0/0), no orange in them. Assess on 1ef4c06: medium, review not due. Repo https://github.com/gabalzate/Mapara_Maquinaria_Pesada created public, Pages build_type=workflow, URL https://gabalzate.github.io/Mapara_Maquinaria_Pesada/.
- L11: GitHub incident "Run start delays for Actions runners" kept the first Pages run queued ~1h20 (first push to a new default branch did not trigger the paths-filtered push event; deployed via workflow_dispatch, run 52850457690). Data snapshot ac98cc5 deployed by push (run 52865022652); public site verified in browser: 74 detections (31 OAM / 43 S2; 0 alta, 5 media, 69 baja; 0 naranja).
- L12: Bug: Planetary Computer SAS tokens signed at search time expired during a 45-min batch (403 on last tiles). Fix 1354173 re-signs each item before reading (strip query + planetary_computer.sign); retry of 18NTJ/18NTK/18NTL succeeded (1/1/2). Failed tiles were never marked processed (state written after data), so no data loss. Data 042d12c: 39 OAM (71 items) / 62 S2 (31 tiles; commit message wrongly says 41 tiles).
