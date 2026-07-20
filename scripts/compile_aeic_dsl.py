#!/usr/bin/env python3
"""Compile one AEIC-DSL file to JSON runtime objects."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aeic.dsl import compile_program


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="AEIC-DSL input file")
    parser.add_argument("--output", type=Path, help="JSON output path")
    args = parser.parse_args()

    compiled = compile_program(args.input.read_text(encoding="utf-8"))
    payload = json.dumps(compiled, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
