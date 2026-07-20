"""AEIC-Bench contract metadata and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


BENCHMARK_CONTRACTS: dict[str, dict[str, Any]] = {
    "education_coupling": {
        "input_columns": [
            "WrittenScore",
            "OralReconstruction",
            "ErrorDetection",
            "Transfer",
            "AIUsage",
        ],
        "output_metrics": ["rho_edu", "I_tilde_edu", "written_oral_gap"],
        "primary_output": "rho_edu, I_tilde_edu",
        "runtime_target": "education channel coupling",
        "synthetic_status": True,
    },
    "verification_queue": {
        "input_columns": ["ArrivalRate", "ServiceRate", "ReviewDelay", "CorrectionDelay"],
        "output_metrics": ["rho_Q", "QueueInstability"],
        "primary_output": "rho_Q",
        "runtime_target": "verification queue saturation",
        "synthetic_status": True,
    },
    "career_proxy": {
        "input_columns": [
            "CVLength",
            "Publications",
            "Citations",
            "LiveProblemSolving",
            "LaterDiscovery",
        ],
        "output_metrics": ["CVI", "I_CV_Ability"],
        "primary_output": "CVI, I(CV;Ability)",
        "runtime_target": "career proxy coupling",
        "synthetic_status": True,
    },
    "platform_capture": {
        "input_columns": [
            "GenerationControl",
            "VerificationControl",
            "RankingControl",
            "CredentialingControl",
            "Dependency",
        ],
        "output_metrics": ["PCI"],
        "primary_output": "PCI",
        "runtime_target": "platform capture index",
        "synthetic_status": True,
    },
    "corpus_hygiene": {
        "input_columns": ["K_T", "K_F", "K_U_labeled", "K_U_unlabeled", "K_O"],
        "output_metrics": ["R_K"],
        "primary_output": "R_K",
        "runtime_target": "four-stock corpus reliability",
        "synthetic_status": True,
    },
    "failure_propagation": {
        "input_columns": ["z_edu", "z_corpus", "z_review", "z_career"],
        "output_metrics": ["R_AEIC"],
        "primary_output": "R_AEIC",
        "runtime_target": "multiplex failure propagation",
        "synthetic_status": True,
    },
}


def write_contract_files(output_dir: str | Path = "benchmarks/contracts") -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name, contract in BENCHMARK_CONTRACTS.items():
        payload = {"benchmark": name, **contract}
        (root / f"{name}.contract.yaml").write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )


def load_contract_files(root: str | Path = "benchmarks/contracts") -> dict[str, dict[str, Any]]:
    contracts: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(root).glob("*.contract.yaml")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        name = str(payload["benchmark"])
        contracts[name] = payload
    return contracts


def validate_contract_files(root: str | Path = "benchmarks/contracts") -> None:
    contracts = load_contract_files(root)
    missing = set(BENCHMARK_CONTRACTS).difference(contracts)
    if missing:
        raise ValueError(f"missing benchmark contract files: {sorted(missing)}")
    for name, expected in BENCHMARK_CONTRACTS.items():
        actual = contracts[name]
        for field in ("input_columns", "output_metrics", "primary_output", "runtime_target", "synthetic_status"):
            if field not in actual:
                raise ValueError(f"{name} contract missing {field}")
            if actual[field] != expected[field]:
                raise ValueError(f"{name} contract field mismatch: {field}")


def contract_for(name: str) -> dict[str, Any]:
    try:
        return BENCHMARK_CONTRACTS[name]
    except KeyError as exc:
        raise ValueError(f"unknown AEIC-Bench contract: {name}") from exc
