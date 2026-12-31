# Feature: clasificador-maquinaria

Train a YOLO classifier that decides whether a colour-detected candidate is heavy machinery
or a false positive (bus, truck, painted surface), and use it to filter the published map.

## Specs

- S1: "Modelo entrenado (YOLO)" — chosen to reduce false positives "(buses, camiones, superficies pintadas)".
- S2: Datasets: "También no comerciales (NC)" — permissive and non-commercial open datasets (APOCE, Excavators, xView, AIDCON, MOCS) may be used; the model inherits the most restrictive licence.
- S3: Labelling: "Yo pre-etiqueto, tú revisas" — the agent pre-labels Colombian candidate crops (máquina / bus / camión / otro) and the user reviews them in a page with one click per crop.
- S4: Library/licence: "la forma que sea más rápido y gratis" — Ultralytics YOLO-cls (fastest), repository relicensed from MIT to AGPL-3.0.

## Tasks

- T1 (S3) Extract high-resolution candidate crops from OAM sources into a labelling set — inline — commit: pending
- T2 (S3) Agent pre-labels the crops visually — inline — commit: pending
- T3 (S3) Local review page (one click/key per crop, exports labels JSON) — worker myaxeqcq-4-9f9o — commit: 2105cef
- T4 (S2) External datasets → classification crops (APOCE first; xView/AIDCON need user registration) — worker myaxddwi-3-zqei — commit: APOCE done (see log), xView/AIDCON pending user
- T5 (S1, S4) Train YOLO-cls on GPU, evaluate on held-out Colombian crops — inline — commit: pending
- T6 (S1) Integrate classifier in the OAM pipeline and map (class, probability, filter) — inline — commit: pending
- T7 (S2, S4) Relicense to AGPL-3.0, model licence notes, README — inline — commit: pending

## Log

- L1: Context: review of 208 OAM detections showed most yellow hits are buses, school buses, yellow trucks and painted slabs; only one orange hit (not machinery); duplicates across overlapping images. User asked: "¿Cómo quieres reducir los falsos positivos (buses, camiones, superficies pintadas)?" → "Modelo entrenado (YOLO)".
- L2: "¿Qué datasets usamos para entrenar el modelo?" → "También no comerciales (NC)". "¿Quién etiqueta nuestros recortes de Colombia (máquina / bus / camión / otro)?" → "Yo pre-etiqueto, tú revisas".
- L3: "Ultralytics YOLO es AGPL-3.0. ¿Cómo seguimos?" → "la forma que sea más rápido y gratis". Decision: Ultralytics YOLO-cls + AGPL-3.0 (one-command training vs writing a torchvision loop). Hardware: RTX 2070 8 GB, 16 cores, 13 GB RAM.
- L4: Dataset access: APOCE public on Hugging Face (gatilin/rf100-vl); xView requires registration at xviewdataset.org; AIDCON by request; MOCS link not found yet.
- L5: Design: classify crops proposed by the existing colour detector (two-stage) instead of full-image detection: one-click labels, small model, reuses the working candidate generator.
- L6: T3 done by worker (8 tests, suite 62 passed). Slice boundary: commits 4c814b8 (OAM greyscale/float/dedupe fix) and 2105cef (labeler) close the first review slice (~686 authored lines since main) before the classifier training work.
- L7: APOCE (MIT, 928 images) → 2245 crops: maquina 1186, camion 769, otro 290 (tower cranes only). Negatives for buses/painted surfaces must come from the Colombian OAM crops.
- L8: T5 baseline (a35e2ff): yolo11n-cls 30 epochs in 117 s on RTX 2070; full test acc 0.953 (mostly APOCE); OAM test maquina precision 0.333 / recall 1.0 on a single true machine — not reliable. All OAM labels in that run were agent pre-labels.
- L9: xView unavailable: Dataset Ninja Dropbox link "Temporarily Disabled"; official site api-main/api-sub.xviewdataset.org return HTTP 503 so download links render empty (href=""). User: "Seguir sin xView". Replacement: VisDrone (bus/truck/car/van; official licence CC BY-NC-SA 3.0, HF mirror silveroupti/VisDrone) via worker.
- L10: VisDrone (5380445): 8150 bus, 14145 camion, 1500 otro crops (mirror is YOLO format: only class + size filters). Human review finished: 218/218 (otro 183, bus 28, maquina 6, camion 1); 7 changes vs agent, incl. 2 otro→maquina. Retrain with VisDrone + human labels delegated.
- L11: Retrain yolo11n-cls_e30_s0_vis (VisDrone, cap 1200, human labels), 394 s. Full test acc 0.407 -> 0.769; bus->maquina 66/306 -> 0/306; APOCE maquina 123/129. OAM test: 0/6 bus->maquina for both; held-out OAM crops (26, no maquina) 0.885 -> 0.962; the single held-out OAM maquina predicted camion; 2 otro predicted maquina. In-sample: 0/28 human buses predicted maquina. OAM maquina metrics unreliable (6 total).
