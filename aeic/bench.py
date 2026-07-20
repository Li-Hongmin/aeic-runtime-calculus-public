"""AEIC-Bench runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .bench_contracts import contract_for, validate_contract_files
from .benchmarks import BENCHMARK_GENERATORS, validate_benchmark_frame


def _round(value: float) -> float:
    return float(np.round(value, 6))


def _with_contract(name: str, metrics: dict[str, float | bool | int | str]) -> dict[str, float | bool | int | str]:
    contract = contract_for(name)
    return {
        "benchmark_name": name,
        **metrics,
        "primary_output": contract["primary_output"],
        "runtime_target": contract["runtime_target"],
        "synthetic_status": bool(contract["synthetic_status"]),
    }


def summarize_benchmark(name: str, frame) -> dict[str, float | bool | int | str]:
    if name == "education_coupling":
        return _with_contract(
            name,
            {
                "rows": int(len(frame)),
                "rho_edu": _round(float(frame["rho_edu"].iloc[0])),
                "I_tilde_edu": _round(float(frame["I_tilde_edu"].iloc[0])),
            },
        )
    if name == "verification_queue":
        return _with_contract(
            name,
            {
                "rows": int(len(frame)),
                "max_rho_Q": _round(float(frame["rho_Q"].max())),
                "queue_instability_seen": bool(frame["QueueInstability"].any()),
            },
        )
    if name == "career_proxy":
        return _with_contract(
            name,
            {
                "rows": int(len(frame)),
                "mean_CVI": _round(float(frame["CVI"].mean())),
                "I_CV_Ability": _round(float(frame["I_CV_Ability"].iloc[0])),
            },
        )
    if name == "platform_capture":
        return _with_contract(
            name,
            {
                "rows": int(len(frame)),
                "max_PCI": _round(float(frame["PCI"].max())),
                "mean_PCI": _round(float(frame["PCI"].mean())),
            },
        )
    if name == "corpus_hygiene":
        return _with_contract(
            name,
            {
                "rows": int(len(frame)),
                "min_R_K": _round(float(frame["R_K"].min())),
                "final_R_K": _round(float(frame["R_K"].iloc[-1])),
            },
        )
    if name == "failure_propagation":
        return _with_contract(
            name,
            {
                "rows": int(len(frame)),
                "max_R_AEIC": _round(float(frame["R_AEIC"].max())),
                "unstable_seen": bool((frame["R_AEIC"] > 1.0).any()),
            },
        )
    raise ValueError(f"unknown AEIC-Bench benchmark: {name}")


def run_benchmark_suite(
    *,
    output_dir: str | Path,
    benchmarks: list[str] | None = None,
) -> dict[str, dict[str, float | bool | int | str]]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    validate_contract_files()
    selected = benchmarks or list(BENCHMARK_GENERATORS)
    report: dict[str, dict[str, float | bool | int | str]] = {}
    for name in selected:
        frame = BENCHMARK_GENERATORS[name]()
        validate_benchmark_frame(name, frame)
        frame.to_csv(root / f"{name}.csv", index=False)
        report[name] = summarize_benchmark(name, frame)
    (root / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
