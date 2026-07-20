#!/usr/bin/env python3
"""Check that manuscript-imported runtime artifacts match generated reports."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aeic.bench_contracts import validate_contract_files
from aeic.reports import write_latex_tables


DEFAULT_FULL_STACK = ROOT / "outputs" / "full_stack"
SCHEMA_FILES = (
    "schemas/aeic_channel.schema.json",
    "schemas/aeic_regime.schema.json",
    "schemas/aeic_platform.schema.json",
    "schemas/aeic_failure.schema.json",
    "schemas/aeic_benchmark.schema.json",
)
RUNTIME_ARTIFACTS = (
    "outputs/full_stack/compiled_runtime.json",
    "outputs/full_stack/type_safety_report.json",
    "outputs/full_stack/failure_report.json",
    "outputs/full_stack/benchmark_report.json",
    "outputs/full_stack/simulation_report.json",
)
VERSION_MILESTONES = (
    "v0.1-runtime-calculus",
    "v0.1.1-hygiene",
    "v0.1.1-release-packaging",
    "v0.2-monolithic-runtime-alpha",
    "v0.2-runtime-witness-integrated",
    "v0.2.1-runtime-consistency-hardening",
    "v0.2.1-runtime-lock",
)


def _read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"missing runtime artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_equal(path: Path, expected_path: Path) -> None:
    actual = path.read_text(encoding="utf-8")
    expected = expected_path.read_text(encoding="utf-8")
    if actual != expected:
        raise AssertionError(f"runtime table out of sync: {path}")


def _path_present(manuscript: str, relative: str) -> bool:
    return relative in manuscript or relative.replace("_", "\\_") in manuscript


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_FULL_STACK,
        help="runtime artifact directory to validate (defaults to the canonical outputs)",
    )
    args = parser.parse_args()
    full_stack = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir

    manuscript = (ROOT / "aeic_runtime_calculus.tex").read_text(encoding="utf-8")
    validate_contract_files(ROOT / "benchmarks" / "contracts")

    for relative in SCHEMA_FILES:
        if not _path_present(manuscript, relative):
            raise AssertionError(f"schema path missing from manuscript: {relative}")

    for relative in RUNTIME_ARTIFACTS:
        if not _path_present(manuscript, relative):
            raise AssertionError(f"runtime artifact path missing from manuscript: {relative}")

    for tag in VERSION_MILESTONES:
        if tag not in manuscript:
            raise AssertionError(f"version milestone missing from manuscript: {tag}")

    required_inputs = (
        "outputs/full_stack/latex_tables/benchmark_summary.tex",
        "outputs/full_stack/latex_tables/scenario_summary.tex",
        "outputs/full_stack/latex_tables/failure_rules.tex",
    )
    for relative in required_inputs:
        if relative not in manuscript:
            raise AssertionError(f"runtime table input missing from manuscript: {relative}")

    benchmark_report = _read_json(full_stack / "benchmark_report.json")
    simulation_report = _read_json(full_stack / "simulation_report.json")
    failure_report = _read_json(full_stack / "failure_report.json")

    for name, metrics in benchmark_report.items():
        for field in ("benchmark_name", "rows", "primary_output", "runtime_target", "synthetic_status"):
            if field not in metrics:
                raise AssertionError(f"{name} benchmark report missing {field}")

    with tempfile.TemporaryDirectory() as tmp:
        generated = write_latex_tables(
            output_dir=tmp,
            benchmark_report=benchmark_report,
            simulation_report=simulation_report,
            failure_report=failure_report,
        )
        _assert_equal(
            full_stack / "latex_tables" / "benchmark_summary.tex",
            Path(generated["benchmark_summary"]),
        )
        _assert_equal(
            full_stack / "latex_tables" / "scenario_summary.tex",
            Path(generated["scenario_summary"]),
        )
        _assert_equal(
            full_stack / "latex_tables" / "failure_rules.tex",
            Path(generated["failure_rules"]),
        )

    print("manuscript/runtime sync passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
