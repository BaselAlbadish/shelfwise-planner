"""Command line entry point: bench, figures."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="shelfwise")
    parser.add_argument("cmd", choices=("bench", "figures"))
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.cmd == "bench":
        from .bench import bench

        result = bench(args.root)
        for name, row in result["mean"]["policies"].items():
            print(
                f"{name:26s} profit €{row['profit']:9,.0f}   demand served {row['served']:6.1%}   "
                f"fresh food thrown away {row['thrown_away']:5.1%}"
            )
        print(json.dumps({k: v for k, v in result["mean"].items() if k != "policies"} | result["speed"], indent=2))
    else:
        from .figures import write

        logging.getLogger("matplotlib").setLevel(logging.ERROR)
        write(args.root, json.loads((args.root / "results/metrics.json").read_text()))


if __name__ == "__main__":
    main()
