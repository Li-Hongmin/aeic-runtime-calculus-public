#!/usr/bin/env python3
"""Create AEIC manuscript figures from simulation outputs.

Python-only plotting backend. The script exports SVG as the primary editable
format, plus PDF/PNG/TIFF for manuscript integration and QA.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aeic.simulation import (
    SCENARIOS,
    coupled_proxy_mutual_information,
    effective_coupling,
    goodhart_coupling_step,
    normalized_information,
    platform_capture_index,
    required_recoupling,
    run_scenario,
    summarize_frame,
    target_tracking_error,
)


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42


PALETTE = {
    "controlled": "#0F4D92",
    "baseline": "#767676",
    "artifact_flood": "#B64342",
    "education_collapse": "#9A4D8E",
    "certified": "#2E8B57",
    "threshold": "#272727",
}

LABELS = {
    "controlled": "Controlled",
    "baseline": "Baseline",
    "artifact_flood": "Artifact flood",
    "education_collapse": "Education collapse",
    "certified": "Certified",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/aeic_scenarios.csv"))
    parser.add_argument("--summary", type=Path, default=Path("results/aeic_summary.json"))
    parser.add_argument("--worlds", type=Path, default=Path("results/aeic_worlds.csv"))
    parser.add_argument("--archetypes", type=Path, default=Path("results/aeic_archetype_scenarios.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--heatmap-output", type=Path, default=Path("results/aeic_heatmap.csv"))
    parser.add_argument("--heatmap-grid", type=int, default=18)
    parser.add_argument("--horizon", type=float, default=40.0)
    parser.add_argument("--dt", type=float, default=0.2)
    return parser.parse_args()


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.linewidth": 0.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.13,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("white")
    for suffix, kwargs in {
        "svg": {},
        "pdf": {},
        "png": {"dpi": 350},
        "tiff": {"dpi": 600},
    }.items():
        fig.savefig(
            output_dir / f"{stem}.{suffix}",
            bbox_inches="tight",
            facecolor="white",
            transparent=False,
            **kwargs,
        )


def plot_trajectories(frame: pd.DataFrame, summary: dict[str, dict], output_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.4), constrained_layout=True)
    axes = axes.ravel()
    scenario_order = ["controlled", "baseline", "artifact_flood", "education_collapse", "certified"]

    # a: aggregate integrity
    ax = axes[0]
    for scenario in scenario_order:
        sub = frame[frame["scenario"] == scenario]
        ax.plot(sub["t"], sub["I_acad"], lw=1.6, color=PALETTE[scenario], label=LABELS[scenario])
    ax.axhline(0.25, ls="--", lw=0.8, color=PALETTE["threshold"])
    ax.set_ylabel(r"$\mathcal{I}_{acad}$")
    ax.set_xlabel("Time")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(ncol=1, fontsize=5.8, loc="upper right")
    add_panel_label(ax, "a")

    # b: education/expertise/review for selected regimes
    ax = axes[1]
    for scenario, style in [("controlled", "-"), ("artifact_flood", "--"), ("education_collapse", ":")]:
        sub = frame[frame["scenario"] == scenario]
        color = PALETTE[scenario]
        ax.plot(sub["t"], sub["S_edu"], style, lw=1.4, color=color, label=f"{LABELS[scenario]}: education")
        ax.plot(sub["t"], sub["H_E"], style, lw=0.9, color=color, alpha=0.55, label=f"{LABELS[scenario]}: expertise")
    ax.set_ylabel("Signal / expertise")
    ax.set_xlabel("Time")
    ax.set_ylim(-0.02, 1.15)
    ax.legend(fontsize=4.8, ncol=1, loc="upper right")
    add_panel_label(ax, "b")

    # c: corpus and AI reliability
    ax = axes[2]
    for scenario in ["controlled", "baseline", "artifact_flood", "certified"]:
        sub = frame[frame["scenario"] == scenario]
        ax.plot(sub["t"], sub["R_K"], lw=1.4, color=PALETTE[scenario], label=f"{LABELS[scenario]} $R_K$")
        ax.plot(sub["t"], sub["q_A"], lw=0.8, color=PALETTE[scenario], alpha=0.45)
    ax.set_ylabel("Corpus / AI reliability")
    ax.set_xlabel("Time")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=5.0, ncol=1, loc="lower left")
    add_panel_label(ax, "c")

    # d: trust
    ax = axes[3]
    for scenario in scenario_order:
        sub = frame[frame["scenario"] == scenario]
        ax.plot(sub["t"], sub["T"], lw=1.5, color=PALETTE[scenario])
    ax.set_ylabel("Trust $T(t)$")
    ax.set_xlabel("Time")
    ax.set_ylim(-0.02, 1.05)
    add_panel_label(ax, "d")

    # e: ACR threshold
    ax = axes[4]
    for scenario in scenario_order:
        sub = frame[frame["scenario"] == scenario]
        ax.plot(sub["t"], sub["ACR"], lw=1.5, color=PALETTE[scenario])
    ax.axhline(1.0, ls="--", lw=0.9, color=PALETTE["threshold"])
    ax.set_ylabel(r"$\mathcal{R}_{AC}$")
    ax.set_xlabel("Time")
    add_panel_label(ax, "e")

    # f: collapse-time bars
    ax = axes[5]
    collapse = []
    labels = []
    colors = []
    for scenario in scenario_order:
        value = summary[scenario]["collapse_time"]
        collapse.append(40.0 if value is None else float(value))
        labels.append(LABELS[scenario])
        colors.append(PALETTE[scenario])
    ax.bar(np.arange(len(collapse)), collapse, color=colors, width=0.68)
    ax.set_ylabel(r"Collapse time $t_c$")
    ax.set_xticks(np.arange(len(collapse)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(0, 42)
    ax.axhline(40, color=PALETTE["threshold"], lw=0.7, alpha=0.5)
    add_panel_label(ax, "f")

    save_figure(fig, output_dir, "aeic_trajectories")
    plt.close(fig)


def build_heatmap(grid: int, horizon: float, dt: float) -> pd.DataFrame:
    governance_values = np.linspace(0.0, 0.95, grid)
    growth_values = np.linspace(0.04, 0.24, grid)
    rows: list[dict[str, float]] = []
    baseline = SCENARIOS["baseline"]
    for governance in governance_values:
        for growth in growth_values:
            scenario = replace(
                baseline,
                name="sensitivity",
                governance=float(governance),
                g_artifact=float(growth),
                propagation=0.80 + 0.70 * (1.0 - float(governance)) + 0.70 * float(growth),
            )
            frame = run_scenario("baseline", horizon=horizon, dt=dt, override=scenario)
            summary = summarize_frame(frame)
            collapse_time = summary["collapse_time"]
            rows.append(
                {
                    "governance": float(governance),
                    "g_artifact": float(growth),
                    "collapse_time": horizon if collapse_time is None else float(collapse_time),
                    "max_acr": float(summary["max_acr"]),
                    "final_integrity": float(summary["final_integrity"]),
                }
            )
    return pd.DataFrame(rows)


def _pivot_grid(frame: pd.DataFrame, value: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pivot = frame.pivot(index="g_artifact", columns="governance", values=value).sort_index()
    x = pivot.columns.to_numpy(dtype=float)
    y = pivot.index.to_numpy(dtype=float)
    z = pivot.to_numpy(dtype=float)
    return x, y, z


def plot_heatmap(heatmap: pd.DataFrame, output_dir: Path, horizon: float) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), constrained_layout=True)

    x, y, z = _pivot_grid(heatmap, "collapse_time")
    im = axes[0].imshow(
        z,
        origin="lower",
        aspect="auto",
        extent=[x.min(), x.max(), y.min(), y.max()],
        cmap="viridis",
        vmin=0,
        vmax=horizon,
    )
    axes[0].set_xlabel("Governance strength")
    axes[0].set_ylabel("Artifact growth $g_{artifact}$")
    axes[0].set_title("Collapse time")
    fig.colorbar(im, ax=axes[0], label=r"$t_c$")
    add_panel_label(axes[0], "a")

    x, y, z = _pivot_grid(heatmap, "max_acr")
    im = axes[1].imshow(
        z,
        origin="lower",
        aspect="auto",
        extent=[x.min(), x.max(), y.min(), y.max()],
        cmap="magma",
    )
    axes[1].contour(x, y, z, levels=[1.0], colors="white", linewidths=1.0)
    axes[1].set_xlabel("Governance strength")
    axes[1].set_ylabel("Artifact growth $g_{artifact}$")
    axes[1].set_title(r"Max $\mathcal{R}_{AC}$")
    fig.colorbar(im, ax=axes[1], label=r"$\max\mathcal{R}_{AC}$")
    add_panel_label(axes[1], "b")

    save_figure(fig, output_dir, "aeic_collapse_heatmap")
    plt.close(fig)


def plot_coupling_phase_diagram(output_dir: Path) -> None:
    apply_style()
    a_values = np.geomspace(1.0, 200.0, 120)
    rho_values = np.linspace(0.0, 0.999, 120)
    z = np.zeros((len(rho_values), len(a_values)))
    for i, rho in enumerate(rho_values):
        for j, a in enumerate(a_values):
            z[i, j] = normalized_information(coupled_proxy_mutual_information(s=1.0, a=float(a), rho=float(rho)))

    fig, ax = plt.subplots(figsize=(4.4, 3.0), constrained_layout=True)
    im = ax.imshow(
        z,
        origin="lower",
        aspect="auto",
        extent=[np.log10(a_values.min()), np.log10(a_values.max()), rho_values.min(), rho_values.max()],
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel(r"$\log_{10}$ AI artifact capability $a_k$")
    ax.set_ylabel(r"Coupling coefficient $\rho_k$")
    ax.set_title("Coupling phase diagram")
    fig.colorbar(im, ax=ax, label=r"$\tilde I_k$")
    save_figure(fig, output_dir, "aeic_coupling_phase_diagram")
    plt.close(fig)


def plot_recoupling_budget_frontier(output_dir: Path) -> None:
    apply_style()
    powers = np.array([6, 10, 16, 25, 40, 64, 100, 160], dtype=float)
    required = np.array([max(0.0, required_recoupling(artifact_power=float(a))) for a in powers])
    budgets = np.linspace(0.0, required.sum() * 1.1, 120)
    protected = [int(np.sum(np.cumsum(np.sort(required)) <= b)) for b in budgets]

    fig, ax = plt.subplots(figsize=(4.4, 3.0), constrained_layout=True)
    ax.step(budgets, protected, where="post", color="#0F4D92", lw=1.8)
    ax.axhline(len(powers), color="#272727", lw=0.8, ls="--")
    ax.set_xlabel(r"Recoupling budget $B_{rec}$")
    ax.set_ylabel("Protected channels")
    ax.set_title("Recoupling budget frontier")
    ax.set_ylim(-0.2, len(powers) + 0.6)
    save_figure(fig, output_dir, "aeic_recoupling_budget_frontier")
    plt.close(fig)


def plot_target_lag_dynamics(output_dir: Path) -> None:
    apply_style()
    times = np.linspace(0.0, 30.0, 200)
    lambdas = [0.10, 0.25, 0.60]
    v = 0.25

    fig, ax = plt.subplots(figsize=(4.4, 3.0), constrained_layout=True)
    for lam in lambdas:
        values = [
            target_tracking_error(initial_error=0.0, required_speed=v, adaptation_rate=lam, horizon=float(t))
            for t in times
        ]
        ax.plot(times, values, lw=1.5, label=rf"$\lambda={lam}$")
        ax.axhline(v / lam, lw=0.6, color="0.5", alpha=0.35)
    accelerating = 0.02 * times**2
    ax.plot(times, accelerating, lw=1.3, color="#B64342", ls="--", label="accelerating target")
    ax.axhline(1.0, lw=0.8, color="#272727", ls=":", label="validity tolerance")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"Target error $\Delta_k(t)$")
    ax.set_title("Target-lag dynamics")
    ax.legend(fontsize=6)
    save_figure(fig, output_dir, "aeic_target_lag_dynamics")
    plt.close(fig)


def plot_goodhart_coupling_erosion(output_dir: Path) -> None:
    apply_style()
    steps = 160
    dt = 0.05
    rho = 0.85
    recoupling = 0.10
    rows = []
    for step in range(steps):
        t = step * dt
        info = normalized_information(coupled_proxy_mutual_information(s=1.0, a=20.0 + 4.0 * t, rho=rho))
        raw_g = 0.6 * (1.0 + 0.25 * t) / (info + 0.03)
        eff_g = raw_g / (1.0 + raw_g / 4.0)
        rows.append((t, rho, info, raw_g, eff_g))
        rho = goodhart_coupling_step(
            rho=rho,
            goodhart_pressure=raw_g,
            recoupling=recoupling,
            goodhart_max=4.0,
            alpha=0.18,
            beta=0.12,
            dt=dt,
        )
    arr = np.array(rows)

    fig, ax = plt.subplots(figsize=(4.4, 3.0), constrained_layout=True)
    ax.plot(arr[:, 0], arr[:, 1], lw=1.6, label=r"$\rho_k$")
    ax.plot(arr[:, 0], arr[:, 2], lw=1.6, label=r"$\tilde I_k$")
    ax.plot(arr[:, 0], arr[:, 4] / 4.0, lw=1.2, label=r"$G_k^{eff}/G_{max}$")
    ax.set_xlabel("Time")
    ax.set_ylabel("Normalized value")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Goodhart coupling erosion")
    ax.legend(fontsize=6)
    save_figure(fig, output_dir, "aeic_goodhart_coupling_erosion")
    plt.close(fig)


def plot_platform_capture_loop(output_dir: Path) -> None:
    apply_style()
    times = np.linspace(0.0, 30.0, 220)
    dependency = 1.0 / (1.0 + np.exp(-0.22 * (times - 12.0)))
    control = 1.0 / (1.0 + np.exp(-0.20 * (times - 10.0)))
    pci = np.array([
        platform_capture_index(
            generation_control=float(c),
            verification_control=float(c * 0.92),
            ranking_control=float(min(1.0, c * 1.08)),
            credential_control=float(c * 0.85),
            dependency=float(d),
        )
        for c, d in zip(control, dependency)
    ])
    legacy_trust = np.clip(0.92 - 0.62 * pci, 0.0, 1.0)
    lr = np.clip(0.10 + 0.78 * pci, 0.0, 1.0)

    fig, ax = plt.subplots(figsize=(4.4, 3.0), constrained_layout=True)
    ax.plot(times, pci, lw=1.6, label="PCI")
    ax.plot(times, dependency, lw=1.3, label="platform dependency")
    ax.plot(times, legacy_trust, lw=1.3, label="legacy trust")
    ax.plot(times, lr, lw=1.3, label=r"$\mathcal{L}_R$")
    ax.set_xlabel("Time")
    ax.set_ylabel("Normalized value")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Platform capture loop")
    ax.legend(fontsize=6)
    save_figure(fig, output_dir, "aeic_platform_capture_loop")
    plt.close(fig)


def plot_partial_collapse_attractors(output_dir: Path) -> None:
    apply_style()
    states = [
        ("S", [1, 0, 0, 0]),
        ("T", [0, 1, 0, 0]),
        ("P", [0, 0, 1, 0]),
        ("L", [0, 0, 0, 1]),
        ("S+T", [1, 1, 0, 0]),
        ("S+P", [1, 0, 1, 0]),
        ("P+L", [0, 0, 1, 1]),
        ("total", [1, 1, 1, 1]),
    ]
    data = np.array([state for _, state in states], dtype=float)

    fig, ax = plt.subplots(figsize=(4.8, 2.8), constrained_layout=True)
    im = ax.imshow(data, aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(states)))
    ax.set_yticklabels([name for name, _ in states])
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["signal", "target", "propagation", "legitimacy"], rotation=25, ha="right")
    ax.set_title("Partial collapse attractors")
    fig.colorbar(im, ax=ax, ticks=[0, 1], label="active")
    save_figure(fig, output_dir, "aeic_partial_collapse_attractors")
    plt.close(fig)


def plot_worlds(worlds: pd.DataFrame, output_dir: Path, horizon: float) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)

    collapsed = worlds["collapse_time"].notna()
    scatter = axes[0].scatter(
        worlds["g_artifact"],
        worlds["recoupling_capacity"],
        c=worlds["final_integrity"],
        s=13,
        cmap="viridis",
        vmin=0,
        vmax=1,
        linewidths=0,
        alpha=0.88,
    )
    axes[0].set_xlabel("AI artifact growth")
    axes[0].set_ylabel("Recoupling capacity")
    axes[0].set_title("Academic futures")
    fig.colorbar(scatter, ax=axes[0], label=r"final $\mathcal{I}$")
    add_panel_label(axes[0], "a")

    bins = np.linspace(0, horizon, 14)
    collapse_times = worlds.loc[collapsed, "collapse_time"].astype(float)
    axes[1].hist(collapse_times, bins=bins, color="#B64342", alpha=0.82)
    axes[1].set_xlabel(r"Collapse time $t_c$")
    axes[1].set_ylabel("Worlds")
    axes[1].set_title("Time-to-collapse")
    add_panel_label(axes[1], "b")

    counts = worlds["dominant_pathway"].value_counts().sort_values(ascending=True)
    axes[2].barh(counts.index, counts.values, color="#4B728F")
    axes[2].set_xlabel("Worlds")
    axes[2].set_title("Dominant pathway")
    add_panel_label(axes[2], "c")

    save_figure(fig, output_dir, "aeic_worlds")
    plt.close(fig)


ARCHETYPE_PALETTE = {
    "HIGH_GROWTH": "#2166AC",
    "COORD_SCALE": "#B2182B",
    "VALIDATION": "#4393C3",
    "AUTON_SCI": "#5AAE61",
    "CONTROL": "#9970AB",
    "ACCESS": "#E08214",
    "PLATFORM": "#3B3B3B",
}
ARCHETYPE_SHORT_LABELS = {
    "HIGH_GROWTH": "High-growth",
    "COORD_SCALE": "Coord-scale",
    "VALIDATION": "Validation",
    "AUTON_SCI": "Autonomous",
    "CONTROL": "Control",
    "ACCESS": "Access",
    "PLATFORM": "Platform",
}


def plot_regime_archetypes(archetypes: pd.DataFrame, output_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    axes = axes.ravel()
    order = ["HIGH_GROWTH", "COORD_SCALE", "VALIDATION", "AUTON_SCI", "CONTROL", "ACCESS", "PLATFORM"]

    ax = axes[0]
    for code in order:
        sub = archetypes[archetypes["code"] == code]
        label = str(sub["archetype"].iloc[0])
        ax.plot(sub["normalized_time"], sub["I_acad"], lw=1.45, color=ARCHETYPE_PALETTE[code], label=label)
    ax.axhline(0.25, ls="--", lw=0.8, color="#272727")
    ax.set_ylabel(r"$\mathcal{I}_{acad}^{(c)}$")
    ax.set_xlabel("Normalized model time")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(
        fontsize=4.8,
        ncol=1,
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.9,
    )
    add_panel_label(ax, "a")

    ax = axes[1]
    for code in order:
        sub = archetypes[archetypes["code"] == code]
        ax.plot(sub["normalized_time"], sub["S_edu"], lw=1.25, color=ARCHETYPE_PALETTE[code])
    ax.set_ylabel("Education signal")
    ax.set_xlabel("Normalized model time")
    ax.set_ylim(-0.02, 1.05)
    add_panel_label(ax, "b")

    ax = axes[2]
    for code in order:
        sub = archetypes[archetypes["code"] == code]
        ax.plot(sub["normalized_time"], sub["ACR"], lw=1.25, color=ARCHETYPE_PALETTE[code])
    ax.axhline(1.0, ls="--", lw=0.8, color="#272727")
    ax.set_ylabel(r"$\mathcal{R}_{AC}^{(c)}$")
    ax.set_xlabel("Normalized model time")
    add_panel_label(ax, "c")

    ax = axes[3]
    final = archetypes.sort_values("normalized_time").groupby("code").tail(1).set_index("code").loc[order]
    scatter = ax.scatter(
        final["A_policy"],
        final["R_policy"] + final["T_policy"] + final["V_policy"],
        c=final["I_acad"],
        s=42 + 120 * final["Platform_policy"],
        cmap="viridis",
        vmin=0,
        vmax=1,
        edgecolor="white",
        linewidth=0.6,
    )
    for code, row in final.iterrows():
        ax.text(
            row["A_policy"] + 0.012,
            row["R_policy"] + row["T_policy"] + row["V_policy"],
            ARCHETYPE_SHORT_LABELS[code],
            fontsize=6,
        )
    ax.set_xlabel("AI artifact pressure")
    ax.set_ylabel("Recoupling + target + validation")
    ax.set_title("Regime coordinates")
    fig.colorbar(scatter, ax=ax, label=r"final $\mathcal{I}$")
    add_panel_label(ax, "d")

    save_figure(fig, output_dir, "aeic_regime_archetypes")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.input)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    plot_trajectories(frame, summary, args.output_dir)
    worlds_path = args.worlds if args.worlds.exists() else args.input.parent / "aeic_worlds.csv"
    if worlds_path.exists():
        plot_worlds(pd.read_csv(worlds_path), args.output_dir, args.horizon)
    archetypes_path = args.archetypes if args.archetypes.exists() else args.input.parent / "aeic_archetype_scenarios.csv"
    if archetypes_path.exists():
        plot_regime_archetypes(pd.read_csv(archetypes_path), args.output_dir)

    heatmap = build_heatmap(args.heatmap_grid, args.horizon, args.dt)
    args.heatmap_output.parent.mkdir(parents=True, exist_ok=True)
    heatmap.to_csv(args.heatmap_output, index=False)
    plot_heatmap(heatmap, args.output_dir, args.horizon)
    plot_coupling_phase_diagram(args.output_dir)
    plot_recoupling_budget_frontier(args.output_dir)
    plot_target_lag_dynamics(args.output_dir)
    plot_goodhart_coupling_erosion(args.output_dir)
    plot_platform_capture_loop(args.output_dir)
    plot_partial_collapse_attractors(args.output_dir)

    print(f"wrote figures to {args.output_dir}")
    print(f"wrote {args.heatmap_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
