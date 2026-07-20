#!/usr/bin/env python3
"""Generate AEIC-Bench v0.1 synthetic datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aeic.bench_contracts import write_contract_files
from aeic.benchmarks import write_benchmark_suite


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks"), help="benchmark output root")
    args = parser.parse_args()

    summary = write_benchmark_suite(args.output_dir)
    write_contract_files(args.output_dir / "contracts")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
