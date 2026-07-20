#!/usr/bin/env python3
"""Generate AEIC dependency, failure-algebra, and runtime-component graphs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aeic.graphs import write_graph_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("graphs"), help="graph output root")
    args = parser.parse_args()

    outputs = write_graph_artifacts(args.output_dir)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
