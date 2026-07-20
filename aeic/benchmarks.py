"""Synthetic AEIC-Bench datasets.

The benchmark suite is deliberately synthetic in v0.1. Its role is to make the
runtime calculus executable and to test calibration contracts before real data
are introduced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .simulation import (
    failure_spectral_radius,
    normalized_information,
    platform_capture_index,
    uncertainty_adjusted_reliability,
)


BENCHMARK_REQUIRED_COLUMNS: dict[str, set[str]] = {
    "education_coupling": {
        "WrittenScore",
        "OralReconstruction",
        "ErrorDetection",
        "Transfer",
        "AIUsage",
        "RequiredAgency",
        "rho_edu",
        "I_tilde_edu",
    },
    "verification_queue": {
        "ArrivalRate",
        "ServiceRate",
        "ReviewDelay",
        "CorrectionDelay",
        "rho_Q",
        "QueueInstability",
    },
    "career_proxy": {
        "CVLength",
        "Publications",
        "Citations",
        "LiveProblemSolving",
        "LaterDiscovery",
        "CVI",
        "I_CV_Ability",
    },
    "platform_capture": {
        "GenerationControl",
        "VerificationControl",
        "RankingControl",
        "CredentialingControl",
        "Dependency",
        "PCI",
    },
    "corpus_hygiene": {
        "K_T",
        "K_F",
        "K_U_labeled",
        "K_U_unlabeled",
        "K_O",
        "R_K",
    },
    "failure_propagation": {
        "z_edu",
        "z_corpus",
        "z_review",
        "z_career",
        "R_AEIC",
        "DominantFailure",
    },
}


def _corr_information(x: np.ndarray, y: np.ndarray) -> float:
    corr = float(np.corrcoef(x, y)[0, 1])
    corr = float(np.clip(corr, -0.999, 0.999))
    information = -0.5 * np.log1p(-(corr * corr))
    return normalized_information(float(information), tau=0.5)


def education_coupling_dataset(n: int = 160, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ability = rng.beta(4.0, 3.0, size=n)
    ai_usage = rng.beta(3.0, 2.5, size=n)
    written = 58 + 26 * ability + 15 * ai_usage + rng.normal(0, 4.0, size=n)
    oral = 55 + 30 * ability - 5 * ai_usage + rng.normal(0, 4.5, size=n)
    error_detection = np.clip(0.25 + 0.65 * ability - 0.12 * ai_usage + rng.normal(0, 0.08, size=n), 0, 1)
    transfer = np.clip(0.20 + 0.70 * ability - 0.08 * ai_usage + rng.normal(0, 0.08, size=n), 0, 1)
    required_agency = (oral / 100.0 + error_detection + transfer) / 3.0
    rho = float(np.corrcoef(written, required_agency)[0, 1])
    i_tilde = _corr_information(written, required_agency)
    return pd.DataFrame(
        {
            "WrittenScore": np.clip(written, 0, 100),
            "OralReconstruction": np.clip(oral, 0, 100),
            "ErrorDetection": error_detection,
            "Transfer": transfer,
            "AIUsage": ai_usage,
            "RequiredAgency": required_agency,
            "rho_edu": rho,
            "I_tilde_edu": i_tilde,
        }
    )


def verification_queue_dataset(n: int = 80, seed: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    arrival = 40 * np.exp(0.018 * t) + rng.normal(0, 1.2, size=n)
    service = 55 + 0.08 * t + rng.normal(0, 0.8, size=n)
    rho_q = arrival / service
    review_delay = 2.0 / np.maximum(1.0 - np.minimum(rho_q, 0.98), 0.02)
    correction_delay = 1.2 + 0.75 * review_delay
    return pd.DataFrame(
        {
            "ArrivalRate": arrival,
            "ServiceRate": service,
            "ReviewDelay": review_delay,
            "CorrectionDelay": correction_delay,
            "rho_Q": rho_q,
            "QueueInstability": rho_q >= 1.0,
        }
    )


def career_proxy_dataset(n: int = 140, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ability = rng.normal(0.0, 1.0, size=n)
    ai_surface = rng.gamma(2.3, 1.1, size=n)
    publications = np.maximum(0, np.round(8 + 3.5 * ability + 5.0 * ai_surface + rng.normal(0, 3.0, size=n)))
    citations = np.maximum(0, 25 + 10 * publications + 20 * ai_surface + rng.normal(0, 25, size=n))
    cv_length = 2.0 + 0.12 * publications + 0.002 * citations + 0.7 * ai_surface
    live_problem = np.clip(62 + 15 * ability + rng.normal(0, 6.0, size=n), 0, 100)
    later_discovery = np.clip(0.45 + 0.22 * ability + rng.normal(0, 0.12, size=n), 0, 1)
    cvi = cv_length / np.maximum(live_problem, 1.0)
    i_cv = _corr_information(cv_length, live_problem)
    return pd.DataFrame(
        {
            "CVLength": cv_length,
            "Publications": publications,
            "Citations": citations,
            "LiveProblemSolving": live_problem,
            "LaterDiscovery": later_discovery,
            "CVI": cvi,
            "I_CV_Ability": i_cv,
        }
    )


def platform_capture_dataset(n: int = 96, seed: int = 14) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    generation = np.linspace(0.25, 0.95, n)
    verification = np.clip(0.15 + 0.72 * generation + rng.normal(0, 0.03, size=n), 0, 1)
    ranking = np.clip(0.20 + 0.65 * generation + rng.normal(0, 0.035, size=n), 0, 1)
    credentialing = np.clip(0.10 + 0.58 * generation + rng.normal(0, 0.04, size=n), 0, 1)
    dependency = np.clip(0.25 + 0.70 * generation + rng.normal(0, 0.03, size=n), 0, 1)
    pci = [
        platform_capture_index(
            generation_control=g,
            verification_control=v,
            ranking_control=r,
            credential_control=c,
            dependency=d,
        )
        for g, v, r, c, d in zip(generation, verification, ranking, credentialing, dependency, strict=True)
    ]
    return pd.DataFrame(
        {
            "GenerationControl": generation,
            "VerificationControl": verification,
            "RankingControl": ranking,
            "CredentialingControl": credentialing,
            "Dependency": dependency,
            "PCI": pci,
        }
    )


def corpus_hygiene_dataset(n: int = 100, seed: int = 15) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    reliable = 100 + 1.6 * t
    false = 8 + 0.25 * (t ** 1.25)
    uncertain_labeled = 12 + 0.45 * t
    uncertain_unlabeled = 6 + 0.18 * (t ** 1.32)
    obsolete = 4 + 0.20 * t + rng.normal(0, 0.3, size=n)
    reliability = [
        uncertainty_adjusted_reliability(
            reliable=max(kt, 0),
            false=max(kf, 0),
            uncertain_labeled=max(kul, 0),
            uncertain_unlabeled=max(kuu, 0),
            obsolete=max(ko, 0),
        )
        for kt, kf, kul, kuu, ko in zip(
            reliable, false, uncertain_labeled, uncertain_unlabeled, obsolete, strict=True
        )
    ]
    return pd.DataFrame(
        {
            "K_T": reliable,
            "K_F": false,
            "K_U_labeled": uncertain_labeled,
            "K_U_unlabeled": uncertain_unlabeled,
            "K_O": obsolete,
            "R_K": reliability,
        }
    )


def failure_propagation_dataset(n: int = 70, seed: int = 16) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for step in range(n):
        stress = step / max(n - 1, 1)
        matrix = np.array(
            [
                [0.05, 0.18 + 0.28 * stress, 0.00, 0.00],
                [0.22 + 0.20 * stress, 0.04, 0.30 + 0.10 * stress, 0.00],
                [0.00, 0.35 + 0.18 * stress, 0.03, 0.18 + 0.15 * stress],
                [0.12 + 0.10 * stress, 0.00, 0.24 + 0.20 * stress, 0.02],
            ]
        )
        z = np.clip(rng.beta(2.0 + 2.0 * stress, 4.0, size=4), 0, 1)
        radius = failure_spectral_radius(matrix)
        labels = ("education", "corpus", "review", "career")
        rows.append(
            {
                "z_edu": z[0],
                "z_corpus": z[1],
                "z_review": z[2],
                "z_career": z[3],
                "R_AEIC": radius,
                "DominantFailure": labels[int(np.argmax(z))],
            }
        )
    return pd.DataFrame(rows)


BENCHMARK_GENERATORS: dict[str, Callable[[], pd.DataFrame]] = {
    "education_coupling": education_coupling_dataset,
    "verification_queue": verification_queue_dataset,
    "career_proxy": career_proxy_dataset,
    "platform_capture": platform_capture_dataset,
    "corpus_hygiene": corpus_hygiene_dataset,
    "failure_propagation": failure_propagation_dataset,
}


def validate_benchmark_frame(name: str, frame: pd.DataFrame) -> None:
    required = BENCHMARK_REQUIRED_COLUMNS[name]
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{name} benchmark frame is empty")


def write_benchmark_suite(output_dir: str | Path) -> dict[str, dict[str, float | int | str]]:
    """Write all v0.1 synthetic benchmark datasets and a summary manifest."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, float | int | str]] = {}
    for name, generator in BENCHMARK_GENERATORS.items():
        frame = generator()
        validate_benchmark_frame(name, frame)
        path = root / name / "synthetic.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        numeric = frame.select_dtypes(include=[np.number])
        summary[name] = {
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "path": str(path),
            "mean_first_numeric": float(numeric.iloc[:, 0].mean()) if not numeric.empty else 0.0,
        }
    (root / "aeic_bench_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
