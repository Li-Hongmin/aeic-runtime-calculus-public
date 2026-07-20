"""Report writers for AEIC full-stack runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _latex_escape(value: str) -> str:
    return value.replace("_", "\\_")


LATEX_PRIMARY_OUTPUTS = {
    "rho_edu, I_tilde_edu": r"$\hat\rho_{edu},\hat{\tilde I}_{edu}$",
    "rho_Q": r"$\hat\rho_Q$",
    "CVI, I(CV;Ability)": r"$CVI,\ I(CV;Ability)$",
    "PCI": r"$PCI$",
    "R_K": r"$R_K$",
    "R_AEIC": r"$\hat R_{AEIC}$",
}


def write_latex_tables(
    *,
    output_dir: str | Path,
    benchmark_report: dict[str, dict[str, Any]],
    simulation_report: dict[str, Any],
    failure_report: dict[str, Any],
) -> dict[str, str]:
    root = Path(output_dir) / "latex_tables"
    root.mkdir(parents=True, exist_ok=True)

    benchmark_lines = [
        "\\begin{tabular}{lll}",
        "Benchmark & Rows & Primary output \\\\",
        "\\hline",
    ]
    for name, metrics in benchmark_report.items():
        rows = metrics.get("rows", "")
        primary_raw = str(metrics.get("primary_output", next(iter(metrics))))
        primary_output = LATEX_PRIMARY_OUTPUTS.get(primary_raw, _latex_escape(primary_raw))
        benchmark_lines.append(
            f"{_latex_escape(name)} & {rows} & {primary_output} \\\\"
        )
    benchmark_lines.append("\\end{tabular}")
    benchmark_path = root / "benchmark_summary.tex"
    benchmark_path.write_text("\n".join(benchmark_lines) + "\n", encoding="utf-8")

    scenario_path = root / "scenario_summary.tex"
    scenario_path.write_text(
        "\n".join(
            [
                "\\begin{tabular}{ll}",
                "Metric & Value \\\\",
                "\\hline",
                f"Scenario & {_latex_escape(str(simulation_report['scenario']))} \\\\",
                f"Final integrity & {simulation_report['final_integrity']:.4f} \\\\",
                f"Max R\\_AEIC & {simulation_report['max_R_AEIC']:.4f} \\\\",
                "\\end{tabular}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    failure_lines = ["\\begin{tabular}{lll}", "Left & Right & Result \\\\", "\\hline"]
    for rule in failure_report.get("fired_rules", []):
        left, right, result = rule
        failure_lines.append(f"{_latex_escape(left)} & {_latex_escape(right)} & {_latex_escape(result)} \\\\")
    failure_lines.append("\\end{tabular}")
    failure_path = root / "failure_rules.tex"
    failure_path.write_text("\n".join(failure_lines) + "\n", encoding="utf-8")

    return {
        "benchmark_summary": str(benchmark_path),
        "scenario_summary": str(scenario_path),
        "failure_rules": str(failure_path),
    }
