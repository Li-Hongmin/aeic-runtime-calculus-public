"""AEIC integrated runtime objects."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dsl import AEICProgram, compile_benchmark, compile_channel, compile_platform, compile_regime
from .bench_contracts import contract_for
from .simulation import platform_capture_index


class RuntimeConfigError(ValueError):
    """Raised when an AEIC runtime config is malformed."""


def load_runtime_config(path: str | Path) -> dict[str, Any]:
    """Load a v0.2 runtime config.

    The v0.2 files use JSON syntax with a `.yaml` extension. JSON is a YAML
    subset, which keeps the config dependency-free while preserving the user
    facing file convention.
    """
    config_path = Path(path)
    return json.loads(config_path.read_text(encoding="utf-8"))


def _require(config: dict[str, Any], field: str) -> Any:
    if field not in config:
        raise RuntimeConfigError(f"runtime config missing {field!r}")
    return config[field]


def _compile_channel_dict(raw: dict[str, Any]) -> dict[str, Any]:
    name = _require(raw, "channel")
    fields = {key: value for key, value in raw.items() if key != "channel"}
    return compile_channel(AEICProgram(kind="channel", name=name, fields=fields))


def _compile_regime_dict(raw: dict[str, Any]) -> dict[str, Any]:
    name = _require(raw, "regime")
    fields = {key: value for key, value in raw.items() if key != "regime"}
    return compile_regime(AEICProgram(kind="regime", name=name, fields=fields))


def _compile_platform_dict(raw: dict[str, Any]) -> dict[str, Any]:
    name = _require(raw, "platform")
    fields = {key: value for key, value in raw.items() if key != "platform"}
    compiled = compile_platform(AEICProgram(kind="platform", name=name, fields=fields))
    dependency = float(raw.get("dependency", 0.0))
    compiled["dependency"] = dependency
    compiled["PCI"] = platform_capture_index(
        generation_control=float(raw["generation_control"]),
        verification_control=float(raw["verification_control"]),
        ranking_control=float(raw["ranking_control"]),
        credential_control=float(raw["credentialing_control"]),
        dependency=dependency,
    )
    return compiled


def compile_runtime_config(config: dict[str, Any]) -> dict[str, Any]:
    """Compile one integrated AEIC runtime config."""
    channels = [_compile_channel_dict(raw) for raw in _require(config, "channels")]
    benchmarks = list(_require(config, "benchmarks"))
    benchmark_contracts = [
        compile_benchmark(
            AEICProgram(
                kind="benchmark",
                name=name,
                fields={
                    "inputs": contract_for(name)["input_columns"],
                    "outputs": contract_for(name)["output_metrics"],
                    "primary_output": contract_for(name)["primary_output"],
                    "runtime_target": contract_for(name)["runtime_target"],
                    "synthetic_status": contract_for(name)["synthetic_status"],
                },
            )
        )
        for name in benchmarks
    ]
    return {
        "name": _require(config, "name"),
        "channels": channels,
        "regime": _compile_regime_dict(_require(config, "regime")),
        "platform": _compile_platform_dict(_require(config, "platform")),
        "benchmarks": benchmarks,
        "benchmark_contracts": benchmark_contracts,
        "initial_failures": list(config.get("initial_failures", [])),
        "simulation": dict(config.get("simulation", {})),
    }


@dataclass(frozen=True)
class AEICState:
    integrity: dict[str, float]
    coupling: dict[str, str]
    recoupling: dict[str, str]
    target_drift: dict[str, float]
    corpus: dict[str, float]
    failure_matrix: list[list[float]]
    responsibility: dict[str, float]
    trust: float
    platform: dict[str, float]

    @classmethod
    def from_compiled_runtime(cls, compiled: dict[str, Any]) -> "AEICState":
        channels = compiled["channels"]
        integrity = {channel["channel"]: 1.0 for channel in channels}
        coupling = {
            channel["channel"]: channel["runtime_objects"]["coupling"]
            for channel in channels
        }
        recoupling = {
            channel["channel"]: channel["runtime_objects"]["recoupling"]
            for channel in channels
        }
        target_drift = {channel["channel"]: 0.0 for channel in channels}
        platform = {
            "dependency": float(compiled["platform"].get("dependency", 0.0)),
            "PCI": float(compiled["platform"].get("PCI", 0.0)),
        }
        return cls(
            integrity=integrity,
            coupling=coupling,
            recoupling=recoupling,
            target_drift=target_drift,
            corpus={"K_T": 1.0, "K_F": 0.0, "K_U": 0.0, "K_O": 0.0},
            failure_matrix=[[0.0]],
            responsibility={"formal": 1.0, "causal": 1.0, "mismatch": 0.0},
            trust=1.0,
            platform=platform,
        )
