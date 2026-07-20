"""Config-driven AEIC simulation runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .simulation import run_scenario


def run_configured_simulation(
    compiled_runtime: dict[str, Any],
    *,
    output_dir: str | Path | None = None,
) -> dict[str, float | str | None]:
    config = compiled_runtime.get("simulation", {})
    scenario = str(config.get("scenario", "baseline"))
    horizon = float(config.get("horizon", 8.0))
    dt = float(config.get("dt", 0.5))
    frame = run_scenario(scenario, horizon=horizon, dt=dt)
    collapse_rows = frame.loc[frame["I_acad"] < 0.25, "t"]
    report: dict[str, float | str | None] = {
        "scenario": scenario,
        "horizon": horizon,
        "dt": dt,
        "final_integrity": float(frame["I_acad"].iloc[-1]),
        "max_R_AEIC": float(frame["ACR"].max()),
        "collapse_time": None if collapse_rows.empty else float(collapse_rows.iloc[0]),
    }
    if output_dir is not None:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        frame.to_csv(root / "simulation_timeseries.csv", index=False)
        (root / "simulation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
