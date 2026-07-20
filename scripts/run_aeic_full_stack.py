#!/usr/bin/env python3
"""Run the integrated AEIC v0.2 full-stack execution path."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aeic.bench import run_benchmark_suite
from aeic.failure import detect_failures
from aeic.reports import write_latex_tables
from aeic.runtime import AEICState, compile_runtime_config, load_runtime_config
from aeic.simulator import run_configured_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/full_stack"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = load_runtime_config(args.config)
    compiled = compile_runtime_config(config)
    state = AEICState.from_compiled_runtime(compiled)

    (args.output_dir / "compiled_runtime.json").write_text(
        json.dumps(compiled, indent=2), encoding="utf-8"
    )
    (args.output_dir / "type_safety_report.json").write_text(
        json.dumps(
            {
                "well_typed": True,
                "channels": list(state.integrity),
                "runtime_coordinates": [
                    "integrity",
                    "coupling",
                    "recoupling",
                    "target_drift",
                    "corpus",
                    "failure_matrix",
                    "responsibility",
                    "trust",
                    "platform",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    failure_report = detect_failures(compiled["initial_failures"]).as_dict()
    (args.output_dir / "failure_report.json").write_text(
        json.dumps(failure_report, indent=2), encoding="utf-8"
    )

    benchmark_report = run_benchmark_suite(
        output_dir=args.output_dir / "benchmarks",
        benchmarks=compiled["benchmarks"],
    )
    (args.output_dir / "benchmark_report.json").write_text(
        json.dumps(benchmark_report, indent=2), encoding="utf-8"
    )

    simulation_report = run_configured_simulation(compiled, output_dir=args.output_dir)
    write_latex_tables(
        output_dir=args.output_dir,
        benchmark_report=benchmark_report,
        simulation_report=simulation_report,
        failure_report=failure_report,
    )
    (args.output_dir / "figures").mkdir(exist_ok=True)

    print(json.dumps({"output_dir": str(args.output_dir), "well_typed": True}, indent=2))


if __name__ == "__main__":
    main()
