#!/usr/bin/env python3
"""Compare reproduced AEIC full-stack JSON outputs with canonical references.

Object structure, keys, list lengths, strings, booleans, and null values must
match exactly. Numeric values may differ only within a declared floating-point
tolerance so that equivalent macOS and Linux executions do not fail merely
because of platform-level floating-point serialization.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ARTIFACTS = (
    "compiled_runtime.json",
    "type_safety_report.json",
    "failure_report.json",
    "benchmark_report.json",
    "simulation_report.json",
)


def compare(actual: Any, expected: Any, *, path: str, tolerance: float) -> None:
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        if actual != expected:
            raise AssertionError(f"{path}: {actual!r} != {expected!r}")
        return

    if isinstance(expected, (int, float)):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            raise AssertionError(f"{path}: numeric type mismatch")
        if not math.isclose(
            float(actual),
            float(expected),
            rel_tol=tolerance,
            abs_tol=tolerance,
        ):
            raise AssertionError(
                f"{path}: {actual!r} != {expected!r} within {tolerance:g}"
            )
        return

    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError(f"{path}: list shape mismatch")
        for index, (actual_item, expected_item) in enumerate(
            zip(actual, expected, strict=True)
        ):
            compare(
                actual_item,
                expected_item,
                path=f"{path}[{index}]",
                tolerance=tolerance,
            )
        return

    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            missing = sorted(set(expected) - set(actual))
            extra = sorted(set(actual) - set(expected))
            raise AssertionError(f"{path}: key mismatch; missing={missing}, extra={extra}")
        for key in expected:
            compare(
                actual[key],
                expected[key],
                path=f"{path}.{key}",
                tolerance=tolerance,
            )
        return

    raise TypeError(f"{path}: unsupported reference type {type(expected).__name__}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reproduced", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("outputs/full_stack"),
    )
    parser.add_argument("--tolerance", type=float, default=1e-12)
    args = parser.parse_args()

    if args.tolerance < 0:
        raise SystemExit("tolerance must be nonnegative")

    for artifact in ARTIFACTS:
        actual_path = args.reproduced / artifact
        expected_path = args.reference / artifact
        actual = json.loads(actual_path.read_text(encoding="utf-8"))
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
        compare(actual, expected, path=artifact, tolerance=args.tolerance)

    print(
        "FULL-STACK OUTPUT VERIFICATION: PASS "
        f"(artifacts={len(ARTIFACTS)}, tolerance={args.tolerance:g})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
