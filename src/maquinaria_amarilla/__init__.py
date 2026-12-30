"""Yellow machinery detection over open imagery of Colombia."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="maquinaria-amarilla",
        description="Detect yellow heavy machinery in open imagery of Colombia.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    oam = sub.add_parser("oam", help="Scan new OpenAerialMap imagery (sub-metre, CC-BY).")
    oam.add_argument("--max-items", type=int, default=None, help="Stop after N new items.")
    args = parser.parse_args()

    if args.cmd == "oam":
        from . import oam as mod

        mod.run(max_items=args.max_items)
