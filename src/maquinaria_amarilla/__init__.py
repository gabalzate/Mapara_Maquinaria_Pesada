"""Yellow and orange machinery detection over open imagery of Colombia."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="maquinaria-amarilla",
        description="Detect yellow and orange heavy machinery in open imagery of Colombia.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    oam = sub.add_parser("oam", help="Scan new OpenAerialMap imagery (sub-metre, CC-BY).")
    oam.add_argument("--max-items", type=int, default=None, help="Stop after N new items.")
    s2 = sub.add_parser("s2", help="Scan Sentinel-2 tiles over Colombia (10 m, low confidence).")
    s2.add_argument("--tiles", nargs="*", default=None, help="MGRS tiles, e.g. 18NVP 18NWP.")
    s2.add_argument("--max-tiles", type=int, default=None, help="Stop after N tiles.")
    s2.add_argument("--months", type=int, default=6, help="Look-back window for scenes.")
    cls = sub.add_parser(
        "classify",
        help="Classify OpenAerialMap candidates (maquina/bus/camion/otro) with models/clasificador.onnx.",
        description="Write clase, prob_clase, modelo and confianza for OAM candidates to "
        "docs/data/oam_clases.json (docs/data/oam.geojson is only read); machinery confianza comes "
        "from the classifier. Sentinel-2 detections are not classified.",
    )
    cls.add_argument("--force", action="store_true", help="Reclassify candidates already classified.")
    args = parser.parse_args()

    if args.cmd == "oam":
        from . import oam as mod

        mod.run(max_items=args.max_items)
    elif args.cmd == "s2":
        from . import s2 as mod

        mod.run(tiles=args.tiles, max_tiles=args.max_tiles, months=args.months)
    elif args.cmd == "classify":
        from . import classify as mod

        mod.run(force=args.force)
