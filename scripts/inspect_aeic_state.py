#!/usr/bin/env python3
"""Inspect compiled AEIC runtime state and full-stack reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/full_stack")
    compiled = _load(root / "compiled_runtime.json")
    simulation = _load(root / "simulation_report.json")
    failure = _load(root / "failure_report.json")

    channels = [channel["channel"] for channel in compiled["channels"]]
    closure = failure.get("closure", [])
    dominant = "platform" if "LegacyInstitutionBypass" in closure else "runtime"
    print("Runtime State Summary")
    print(f"- channels: {', '.join(channels)}")
    print(f"- active failures: {', '.join(failure.get('initial', []))}")
    print(f"- failure closure: {', '.join(closure)}")
    print(f"- aggregate integrity: {simulation['final_integrity']:.4f}")
    print(f"- max R_AEIC: {simulation['max_R_AEIC']:.4f}")
    print(f"- dominant pathway: {dominant}")
    print(
        "- collapse type vector: "
        f"signal={simulation['final_integrity'] < 0.25}, "
        f"propagation={simulation['max_R_AEIC'] > 1.0}, "
        f"platform={'LegacyInstitutionBypass' in closure}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
