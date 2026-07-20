#!/usr/bin/env python3
"""Run AEIC numerical scenarios and write reproducible outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aeic.simulation import (
    SCENARIOS,
    REGIME_ARCHETYPES,
    all_regime_archetypes_frame,
    all_scenarios_frame,
    sample_academic_futures,
    summarize_archetype_frame,
    summarize_frame,
    summarize_worlds,
)


def latex_escape(value: str) -> str:
    return value.replace("_", "\\_")


def write_summary_table(summary: dict, path: Path) -> None:
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Scenario & $t_c$ & min $\\mathcal{D}_{red}$ & final $\\mathcal{D}_{red}$ & final $R_K$ & final $H_E$ & max $\\mathcal{R}_{AC}$ \\\\",
        "\\midrule",
    ]
    for name, metrics in summary.items():
        collapse = metrics["collapse_time"]
        collapse_text = "--" if collapse is None else f"{collapse:.1f}"
        lines.append(
            f"{latex_escape(name)} & "
            f"{collapse_text} & "
            f"{metrics['min_integrity']:.3f} & "
            f"{metrics['final_integrity']:.3f} & "
            f"{metrics['final_corpus_reliability']:.3f} & "
            f"{metrics['final_expertise']:.3f} & "
            f"{metrics['max_acr']:.2f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_archetype_summary_table(summary: dict, path: Path) -> None:
    lines = [
        "\\begin{tabular}{lrrrrl}",
        "\\toprule",
        "Archetype & $t_c$ & $t_{\\mathcal{R}>1}$ & final $\\mathcal{D}_{red}$ & final $R_K$ & dominant failure \\\\",
        "\\midrule",
    ]
    for code in REGIME_ARCHETYPES:
        metrics = summary[code]
        collapse = metrics["collapse_time"]
        acr = metrics["acr_cross_time"]
        collapse_text = "--" if collapse is None else f"{collapse:.1f}"
        acr_text = "--" if acr is None else f"{acr:.1f}"
        lines.append(
            f"{latex_escape(metrics['archetype'])} & "
            f"{collapse_text} & "
            f"{acr_text} & "
            f"{metrics['final_integrity']:.3f} & "
            f"{metrics['final_corpus_reliability']:.3f} & "
            f"{latex_escape(metrics['dominant_failure'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_archetype_parameter_table(path: Path) -> None:
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Archetype & $A$ & $R$ & $\\eta_{adapt}$ & $V$ & $p_{dep}$ & $q_{ineq}$ \\\\",
        "\\midrule",
    ]
    for profile in REGIME_ARCHETYPES.values():
        lines.append(
            f"{latex_escape(profile.label)} & "
            f"{profile.ai_pressure:.2f} & "
            f"{profile.recoupling:.2f} & "
            f"{profile.target_adaptation:.2f} & "
            f"{profile.validation:.2f} & "
            f"{profile.platform_dependency:.2f} & "
            f"{profile.inequality:.2f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=float, default=40.0)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--worlds", type=int, default=400)
    parser.add_argument("--seed", type=int, default=11)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame = all_scenarios_frame(horizon=args.horizon, dt=args.dt)
    csv_path = args.output_dir / "aeic_scenarios.csv"
    json_path = args.output_dir / "aeic_summary.json"
    tex_path = args.output_dir / "aeic_summary_table.tex"
    worlds_path = args.output_dir / "aeic_worlds.csv"
    worlds_json_path = args.output_dir / "aeic_world_summary.json"
    archetype_path = args.output_dir / "aeic_archetype_scenarios.csv"
    archetype_summary_path = args.output_dir / "aeic_archetype_summary.csv"
    archetype_json_path = args.output_dir / "aeic_archetype_summary.json"
    archetype_tex_path = args.output_dir / "aeic_archetype_summary_table.tex"
    archetype_params_tex_path = args.output_dir / "aeic_archetype_parameter_table.tex"
    frame.to_csv(csv_path, index=False)

    summary = {}
    for name in SCENARIOS:
        scenario_frame = frame.loc[frame["scenario"] == name].reset_index(drop=True)
        summary[name] = summarize_frame(scenario_frame, threshold=args.threshold)

    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    write_summary_table(summary, tex_path)

    worlds = sample_academic_futures(
        n=args.worlds,
        seed=args.seed,
        horizon=args.horizon,
        dt=max(args.dt, 0.2),
        threshold=args.threshold,
    )
    worlds.to_csv(worlds_path, index=False)
    worlds_summary = summarize_worlds(worlds, threshold=args.threshold)
    worlds_json_path.write_text(
        json.dumps(worlds_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    archetype_frame = all_regime_archetypes_frame(
        horizon=34.0,
        dt=max(args.dt, 0.2),
    )
    archetype_frame.to_csv(archetype_path, index=False)
    archetype_summary = {}
    for code in REGIME_ARCHETYPES:
        regime_frame = archetype_frame.loc[archetype_frame["code"] == code].reset_index(drop=True)
        archetype_summary[code] = summarize_archetype_frame(regime_frame, threshold=args.threshold)
    archetype_json_path.write_text(
        json.dumps(archetype_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    archetype_summary_frame = pd.DataFrame(archetype_summary.values())
    archetype_summary_frame.to_csv(archetype_summary_path, index=False)
    write_archetype_summary_table(archetype_summary, archetype_tex_path)
    write_archetype_parameter_table(archetype_params_tex_path)

    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"wrote {tex_path}")
    print(f"wrote {worlds_path}")
    print(f"wrote {worlds_json_path}")
    print(f"wrote {archetype_path}")
    print(f"wrote {archetype_summary_path}")
    print(f"wrote {archetype_json_path}")
    print(f"wrote {archetype_tex_path}")
    print(f"wrote {archetype_params_tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
