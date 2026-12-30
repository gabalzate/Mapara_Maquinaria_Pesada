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

## Tasks

- T1 (S4, S5) Scaffold: uv project, README with method, sources and limitations — inline — commit: pending
- T2 (S1, S3) Yellow-object detector on RGB rasters + tests — inline — commit: pending
- T3 (S1, S2, S5, S6) OpenAerialMap (CC-BY, cm-scale) ingestion over Colombia → GeoJSON — inline — commit: pending
- T4 (S1, S2, S5, S6) Sentinel-2 (Planetary Computer) national tile scan, low confidence, mining context → GeoJSON — inline — commit: pending
- T5 (S3, S4, S6) Leaflet map in docs/ with layers, popups, thumbnails, attribution — inline — commit: pending
- T6 (S2, S4) GitHub Actions: Pages deploy + scheduled national pipeline — inline — commit: pending

## Log

- L1: "Oye, de que manera podemos tomar imagenes satelitales e identificar en cuales se ven máquinaria amarilla? Aún no tengo nada de información ni imagenes, debemos buscarlas, identificar la maquinaria amarilla en COlombia y poner esos puntos junto con su identificación en un mapa. Ayudame a crear eso para subir a un portal público como github pages."
- L2: Answers: imagery "gratis y google ientras sean abiertas"; scope "Toda Colombia"; publication "Automáticas con etiqueta de confianza".
- L3: Research (2026-12-30): Planet NICFI free access ended April 2025 (now paid TFO) → excluded. Google Maps satellite tiles are not open → excluded; Earth Engine optional only for open datasets. OpenAerialMap STAC (CC-BY-4.0, drone, ~5 cm) has 200+ Colombia items (e.g. Tadó, Chocó). Planetary Computer Sentinel-2 L2A reachable without account. Amazon Mining Watch (Earth Genome) publishes open mining-area GeoJSON for the Amazon basin.
- L4: Decision: Sentinel-2 at 10 m cannot resolve a ~3x10 m excavator; national S2 layer is labeled low confidence ("firma compatible"), high confidence only from sub-meter open imagery (OAM).
