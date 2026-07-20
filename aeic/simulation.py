"""Deterministic AEIC simulation model.

The model is intentionally compact: it implements the equations used in the
manuscript and produces reproducible scenario trajectories. It does not create
figures, so plotting remains backend-agnostic until the figure workflow is
selected.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


CHANNELS = ("edu", "pub", "grant", "career", "citation")


@dataclass(frozen=True)
class Scenario:
    name: str
    g_a: float
    g_artifact: float
    governance: float
    assessment_floor: float
    ai_cost0: float
    ai_cost_decay: float
    correction: float
    validation: float
    propagation: float
    lambda_a0: float
    claim_power: float
    gamma0: float


@dataclass(frozen=True)
class RegimeArchetype:
    """Synthetic institutional-regime AEIC parameterization.

    Values are normalized to [0, 1]. They are deliberately constructed stress
    coordinates, not estimates of any country, institution, or calendar period.
    """

    code: str
    label: str
    ai_pressure: float
    recoupling: float
    target_adaptation: float
    validation: float
    platform_dependency: float
    inequality: float
    human_capital0: float = 1.0
    corpus_reliability0: float = 0.95


SCENARIOS: dict[str, Scenario] = {
    "controlled": Scenario(
        name="controlled",
        g_a=0.055,
        g_artifact=0.045,
        governance=0.78,
        assessment_floor=0.58,
        ai_cost0=1.0,
        ai_cost_decay=0.035,
        correction=1.35,
        validation=0.12,
        propagation=0.55,
        lambda_a0=0.020,
        claim_power=1.05,
        gamma0=0.08,
    ),
    "baseline": Scenario(
        name="baseline",
        g_a=0.105,
        g_artifact=0.125,
        governance=0.25,
        assessment_floor=0.08,
        ai_cost0=0.75,
        ai_cost_decay=0.13,
        correction=0.60,
        validation=0.035,
        propagation=0.92,
        lambda_a0=0.040,
        claim_power=1.18,
        gamma0=0.12,
    ),
    "artifact_flood": Scenario(
        name="artifact_flood",
        g_a=0.155,
        g_artifact=0.225,
        governance=0.08,
        assessment_floor=0.03,
        ai_cost0=0.55,
        ai_cost_decay=0.18,
        correction=0.36,
        validation=0.012,
        propagation=1.32,
        lambda_a0=0.075,
        claim_power=1.34,
        gamma0=0.18,
    ),
    "education_collapse": Scenario(
        name="education_collapse",
        g_a=0.13,
        g_artifact=0.15,
        governance=0.06,
        assessment_floor=0.00,
        ai_cost0=0.55,
        ai_cost_decay=0.26,
        correction=0.48,
        validation=0.020,
        propagation=1.12,
        lambda_a0=0.050,
        claim_power=1.20,
        gamma0=0.14,
    ),
    "certified": Scenario(
        name="certified",
        g_a=0.085,
        g_artifact=0.055,
        governance=0.90,
        assessment_floor=0.68,
        ai_cost0=0.80,
        ai_cost_decay=0.05,
        correction=1.55,
        validation=0.16,
        propagation=0.50,
        lambda_a0=0.025,
        claim_power=1.04,
        gamma0=0.025,
    ),
}


REGIME_ARCHETYPES: dict[str, RegimeArchetype] = {
    "HIGH_GROWTH": RegimeArchetype(
        code="HIGH_GROWTH",
        label="High-growth / low-recoupling",
        ai_pressure=0.90,
        recoupling=0.48,
        target_adaptation=0.50,
        validation=0.50,
        platform_dependency=0.72,
        inequality=0.58,
    ),
    "COORD_SCALE": RegimeArchetype(
        code="COORD_SCALE",
        label="Coordinated scale-up",
        ai_pressure=0.88,
        recoupling=0.62,
        target_adaptation=0.68,
        validation=0.62,
        platform_dependency=0.44,
        inequality=0.46,
    ),
    "VALIDATION": RegimeArchetype(
        code="VALIDATION",
        label="High-validation infrastructure",
        ai_pressure=0.56,
        recoupling=0.78,
        target_adaptation=0.72,
        validation=0.78,
        platform_dependency=0.50,
        inequality=0.34,
    ),
    "AUTON_SCI": RegimeArchetype(
        code="AUTON_SCI",
        label="Autonomous-science testbed",
        ai_pressure=0.70,
        recoupling=0.70,
        target_adaptation=0.72,
        validation=0.74,
        platform_dependency=0.55,
        inequality=0.42,
    ),
    "CONTROL": RegimeArchetype(
        code="CONTROL",
        label="Stable control / target lag",
        ai_pressure=0.60,
        recoupling=0.66,
        target_adaptation=0.56,
        validation=0.70,
        platform_dependency=0.44,
        inequality=0.32,
    ),
    "ACCESS": RegimeArchetype(
        code="ACCESS",
        label="High-scale / unequal-access",
        ai_pressure=0.74,
        recoupling=0.50,
        target_adaptation=0.52,
        validation=0.50,
        platform_dependency=0.58,
        inequality=0.72,
    ),
    "PLATFORM": RegimeArchetype(
        code="PLATFORM",
        label="Platform-dominated regime",
        ai_pressure=0.98,
        recoupling=0.16,
        target_adaptation=0.18,
        validation=0.24,
        platform_dependency=0.96,
        inequality=0.78,
        human_capital0=0.92,
        corpus_reliability0=0.93,
    ),
}


def proxy_mutual_information(
    *,
    s: float,
    a: float,
    var_x: float = 1.0,
    var_z: float = 1.0,
    var_eps: float = 0.05,
) -> float:
    """Gaussian proxy-channel mutual information in nats."""
    numerator = (s * s) * var_x
    denominator = (a * a) * var_z + var_eps
    if numerator < 0 or denominator <= 0:
        raise ValueError("proxy mutual information requires nonnegative signal and positive noise")
    return float(0.5 * np.log1p(numerator / denominator))


def coupled_proxy_mutual_information(
    *,
    s: float,
    a: float,
    rho: float,
    var_x: float = 1.0,
    var_u: float = 1.0,
    var_eps: float = 0.05,
) -> float:
    """Gaussian mutual information with AI-latent coupling.

    The channel is
    Y = (s + a rho) X + a sqrt(1 - rho^2) U + eps.
    rho near one is augmentation; rho near zero is proxy decoupling.
    """
    if a < 0 or var_x <= 0 or var_u < 0 or var_eps <= 0:
        raise ValueError("invalid coupled proxy inputs")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    numerator = ((s + a * rho) ** 2) * var_x
    denominator = (a * a) * (1.0 - rho * rho) * var_u + var_eps
    return float(0.5 * np.log1p(numerator / denominator))


def normalized_information(information: float, *, tau: float = 1.0) -> float:
    """Normalize nonnegative mutual information to [0, 1)."""
    if information < 0 or tau <= 0:
        raise ValueError("information must be nonnegative and tau must be positive")
    return float(information / (information + tau))


def effective_coupling(capacity: float, *, beta: float = 1.0) -> float:
    """Institutional recoupling map rho_eff = 1 - exp(-beta C)."""
    if capacity < 0 or beta <= 0:
        raise ValueError("capacity must be nonnegative and beta must be positive")
    return float(1.0 - np.exp(-beta * capacity))


def required_recoupling(*, artifact_power: float, beta: float = 1.0, delta: float = 0.1) -> float:
    """Registered sufficient recoupling level, not a universal minimum."""
    if artifact_power <= 0 or beta <= 0 or delta < 0:
        raise ValueError("artifact_power and beta must be positive; delta must be nonnegative")
    return float((1.0 + delta) * np.log(artifact_power) / beta)


def recoupling_budget_feasible(
    artifact_powers: Iterable[float],
    *,
    budget: float,
    beta: float = 1.0,
    delta: float = 0.1,
    cost_power: float = 1.0,
) -> bool:
    """Check the recoupling scarcity inequality for a set of channels."""
    if budget < 0 or cost_power <= 0:
        raise ValueError("budget must be nonnegative and cost_power must be positive")
    required = [
        max(0.0, required_recoupling(artifact_power=a, beta=beta, delta=delta)) ** cost_power
        for a in artifact_powers
    ]
    return float(np.sum(required)) <= budget


def target_drift_distance(
    *,
    initial_distance: float,
    required_speed: float,
    adaptation_speed: float,
    horizon: float,
) -> float:
    """Target-lag lower-bound D(T) = D(0) + (v_req - v_eval)_+ T."""
    if min(initial_distance, required_speed, adaptation_speed, horizon) < 0:
        raise ValueError("target drift inputs must be nonnegative")
    return float(initial_distance + max(0.0, required_speed - adaptation_speed) * horizon)


def target_tracking_error(
    *,
    initial_error: float,
    required_speed: float,
    adaptation_rate: float,
    horizon: float,
) -> float:
    """Feedback target-lag solution for e_dot = v - lambda e."""
    if min(initial_error, required_speed, adaptation_rate, horizon) < 0:
        raise ValueError("target tracking inputs must be nonnegative")
    if adaptation_rate == 0:
        return float(initial_error + required_speed * horizon)
    decay = float(np.exp(-adaptation_rate * horizon))
    return float(initial_error * decay + (required_speed / adaptation_rate) * (1.0 - decay))


def goodhart_coupling_step(
    *,
    rho: float,
    goodhart_pressure: float,
    recoupling: float,
    alpha: float = 1.0,
    beta: float = 1.0,
    goodhart_max: float | None = None,
    dt: float = 1.0,
) -> float:
    """One Euler step for saturated Goodhart coupling erosion."""
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    if min(goodhart_pressure, recoupling, alpha, beta, dt) < 0:
        raise ValueError("dynamics parameters must be nonnegative")
    if goodhart_max is not None:
        if goodhart_max <= 0:
            raise ValueError("goodhart_max must be positive")
        goodhart_pressure = goodhart_pressure / (1.0 + goodhart_pressure / goodhart_max)
    drho = -alpha * goodhart_pressure * rho + beta * recoupling * (1.0 - rho)
    return float(np.clip(rho + dt * drho, 0.0, 1.0))


def projected_trust_step(*, trust: float, drift: float, dt: float) -> float:
    """Projected Euler step for the manuscript's trust state on [0, 1]."""
    if not 0.0 <= trust <= 1.0:
        raise ValueError("trust must be in [0, 1]")
    if not np.isfinite(drift) or dt < 0:
        raise ValueError("drift must be finite and dt must be nonnegative")
    return float(np.clip(trust + dt * drift, 0.0, 1.0))


def reduced_executable_diagnostic(
    *,
    channel_integrities: Mapping[str, float],
    weights: dict[str, float],
    overload_penalty: float,
    expertise: float,
    trust: float,
    institutional_buffer: float = 1.0,
) -> float:
    """Historical ``I_acad`` field: a declared reduced diagnostic witness.

    This helper deliberately omits the full conceptual diagnostic's corpus-
    disorder and network factors. Callers must supply their registered overload
    mapping and any archetype-only institutional buffer explicitly.
    """
    if set(channel_integrities) != set(weights):
        raise ValueError("channel_integrities and weights must use the same keys")
    if any(value < 0.0 or value > 1.0 for value in channel_integrities.values()):
        raise ValueError("channel integrities must be in [0, 1]")
    if any(weight < 0.0 for weight in weights.values()) or not np.isclose(
        sum(weights.values()), 1.0
    ):
        raise ValueError("diagnostic weights must be nonnegative and sum to one")
    if min(overload_penalty, expertise, trust, institutional_buffer) < 0.0:
        raise ValueError("diagnostic factors must be nonnegative")

    signal = 1.0
    for channel, weight in weights.items():
        if weight == 0.0:
            continue
        integrity = float(channel_integrities[channel])
        if integrity == 0.0:
            return 0.0
        signal *= integrity**weight
    return float(
        np.clip(
            institutional_buffer * signal * overload_penalty * expertise * trust,
            0.0,
            1.0,
        )
    )


def uncertainty_adjusted_reliability(
    *,
    reliable: float,
    false: float,
    uncertain_labeled: float,
    uncertain_unlabeled: float,
    obsolete: float,
    alpha_uncertain: float = 0.5,
) -> float:
    """Four-stock corpus reliability with discounted labeled uncertainty."""
    values = [reliable, false, uncertain_labeled, uncertain_unlabeled, obsolete]
    if any(v < 0 for v in values) or not 0.0 <= alpha_uncertain <= 1.0:
        raise ValueError("stocks must be nonnegative and alpha_uncertain must be in [0, 1]")
    total = sum(values)
    if total <= 0:
        raise ValueError("at least one corpus stock must be positive")
    return float((reliable + alpha_uncertain * uncertain_labeled) / total)


def platform_capture_index(
    *,
    generation_control: float,
    verification_control: float,
    ranking_control: float,
    credential_control: float,
    dependency: float,
) -> float:
    """PCI = mean platform control over epistemic functions times dependency."""
    controls = [generation_control, verification_control, ranking_control, credential_control, dependency]
    if any(not 0.0 <= value <= 1.0 for value in controls):
        raise ValueError("platform controls and dependency must be in [0, 1]")
    return float(np.mean(controls[:4]) * dependency)


def smooth_network_penalty(spectral_radius: float, *, chi: float = 1.0) -> float:
    """Smooth replacement for the hard 1{rho(M)<1} indicator."""
    if spectral_radius < 0 or chi < 0:
        raise ValueError("spectral_radius and chi must be nonnegative")
    return float(np.exp(-chi * max(0.0, spectral_radius - 1.0)))


def educational_effort(
    *,
    ai_capability: float,
    ai_cost: float,
    threshold: float = 1.0,
    q_e: float = 1.0,
    q_a: float = 1.0,
    human_cost_curvature: float = 1.0,
) -> float:
    """Closed-form effort for quadratic human cost and linear AI effort cost.

    The threshold problem is
    min 0.5 * human_cost_curvature * e^2 + ai_cost * a
    subject to q_e * e + q_a * ai_capability * a >= threshold.
    """
    if ai_capability <= 0 or ai_cost < 0 or threshold < 0:
        raise ValueError("invalid effort inputs")
    if q_e <= 0 or q_a <= 0 or human_cost_curvature <= 0:
        raise ValueError("productivity and curvature parameters must be positive")
    unconstrained = ai_cost * q_e / (human_cost_curvature * q_a * ai_capability)
    return float(np.clip(unconstrained, 0.0, threshold / q_e))


def failure_spectral_radius(matrix: np.ndarray) -> float:
    """Spectral radius of a failure propagation matrix."""
    values = np.linalg.eigvals(np.asarray(matrix, dtype=float))
    return float(np.max(np.abs(values)))


def multiplex_spectral_radius(
    layers: dict[str, np.ndarray],
    couplings: dict[tuple[str, str], np.ndarray] | None = None,
) -> float:
    """Spectral radius of a multiplex supra-matrix.

    Diagonal blocks are within-layer failure matrices. A coupling key
    ``(source, target)`` inserts a block from the source layer state into the
    target layer equations.
    """
    if not layers:
        raise ValueError("at least one layer is required")
    couplings = couplings or {}
    names = list(layers)
    blocks = {name: np.asarray(matrix, dtype=float) for name, matrix in layers.items()}
    sizes: dict[str, int] = {}
    for name, matrix in blocks.items():
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"layer {name!r} must be square")
        sizes[name] = matrix.shape[0]

    offsets: dict[str, int] = {}
    total = 0
    for name in names:
        offsets[name] = total
        total += sizes[name]
    supra = np.zeros((total, total), dtype=float)

    for name, matrix in blocks.items():
        start = offsets[name]
        end = start + sizes[name]
        supra[start:end, start:end] = matrix

    for (source, target), block in couplings.items():
        if source not in layers or target not in layers:
            raise ValueError(f"unknown coupling layer {source!r}->{target!r}")
        array = np.asarray(block, dtype=float)
        expected = (sizes[target], sizes[source])
        if array.shape != expected:
            raise ValueError(f"coupling {source!r}->{target!r} must have shape {expected}")
        row = offsets[target]
        col = offsets[source]
        supra[row : row + sizes[target], col : col + sizes[source]] = array

    return failure_spectral_radius(supra)


def failure_matrix(scenario: Scenario, ai_pressure: float) -> np.ndarray:
    """Return the local failure propagation matrix for a scenario."""
    base = np.zeros((8, 8), dtype=float)
    # order: edu, pub, review, grant, career, trust, expertise, corpus
    base[7, 2] = 0.42  # review failure -> corpus pollution
    base[0, 7] = 0.38  # corpus pollution -> education failure
    base[6, 0] = 0.40  # education failure -> expertise failure
    base[2, 6] = 0.44  # expertise failure -> review failure
    base[1, 7] = 0.22  # corpus pollution -> publication signal failure
    base[3, 2] = 0.18  # review overload -> grant failure
    base[4, 1] = 0.20  # publication signal failure -> career mismatch
    base[5, 1] = 0.16  # publication failure -> trust failure
    base[5, 3] = 0.14  # funding failure -> trust failure
    base[5, 4] = 0.14  # career failure -> trust failure
    base[5, 7] = 0.22  # corpus pollution -> trust failure

    governance_damping = 1.0 - 0.45 * scenario.governance
    pressure_boost = 1.0 + 0.25 * ai_pressure / (1.0 + ai_pressure)
    # Calibrates the local loop gain so poorly governed artifact-flood regimes
    # cross the theoretical ACR=1 boundary while controlled regimes remain below it.
    return base * 1.75 * scenario.propagation * governance_damping * pressure_boost


def _channel_integrities(scenario: Scenario, t: float) -> dict[str, float]:
    growth = scenario.g_artifact * (1.0 - 0.70 * scenario.governance)
    surface = np.exp(growth * t)
    signal_boost = 1.0 + 0.75 * scenario.governance
    multipliers = {
        "edu": 1.15 - 0.50 * scenario.assessment_floor,
        "pub": 1.00,
        "grant": 1.08,
        "career": 1.12,
        "citation": 1.25,
    }
    values = {}
    for channel, mult in multipliers.items():
        raw = proxy_mutual_information(
            s=signal_boost,
            a=surface * mult,
            var_x=1.0,
            var_z=1.0,
            var_eps=0.05,
        )
        raw0 = proxy_mutual_information(
            s=signal_boost,
            a=mult,
            var_x=1.0,
            var_z=1.0,
            var_eps=0.05,
        )
        values[channel] = float(np.clip(raw / raw0, 0.0, 1.0))
    # Assessment redesign partially recouples grades to real learning.
    values["edu"] = float(np.clip(values["edu"] + 0.35 * scenario.assessment_floor, 0.0, 1.0))
    # High-governance regimes are modeled as partial recoupling regimes, not
    # perfect solutions: they impose a floor on several channels while leaving
    # residual overload and formalization loss in the aggregate dynamics.
    if scenario.governance > 0.5:
        recoupling_floor = min(0.62, 1.45 * (scenario.governance - 0.5))
        for channel in ("pub", "grant", "career", "citation"):
            values[channel] = float(max(values[channel], recoupling_floor))
    return values


def run_scenario(
    name: str,
    *,
    horizon: float = 40.0,
    dt: float = 0.1,
    override: Scenario | None = None,
) -> pd.DataFrame:
    """Run one deterministic AEIC scenario."""
    if dt <= 0 or horizon <= 0:
        raise ValueError("horizon and dt must be positive")
    scenario = override if override is not None else SCENARIOS[name]
    steps = int(round(horizon / dt)) + 1

    he = 1.0
    bh = 1.0
    kt = 1.0
    kf = 0.05
    q_a = 0.88
    trust = 0.95
    he_history = [he]
    review_lag_steps = max(1, int(round(5.0 / dt)))

    weights = {
        "edu": 0.25,
        "pub": 0.25,
        "grant": 0.16,
        "career": 0.17,
        "citation": 0.17,
    }
    rows: list[dict[str, float | str]] = []

    for step in range(steps):
        t = step * dt
        ai = float(np.exp(scenario.g_a * t))
        ai_cost = scenario.ai_cost0 * float(np.exp(-scenario.ai_cost_decay * t))
        effort_raw = educational_effort(ai_capability=ai, ai_cost=ai_cost, threshold=1.0)
        effort = float(max(scenario.assessment_floor, effort_raw))

        channels = _channel_integrities(scenario, t)
        contamination = kf / max(kt + kf, 1e-12)
        corpus_reliability = kt / max(kt + kf, 1e-12)
        comprehension = 0.35 + 0.65 * np.mean(list(channels.values()))
        gamma_review = (
            scenario.gamma0
            * ai ** 1.35
            * (1.0 - 0.55 * scenario.governance)
            / max(bh * comprehension, 0.05)
        )
        overload_penalty = float(np.exp(-0.35 * gamma_review))

        trust_for_integrity = trust
        if scenario.governance > 0.5:
            trust_for_integrity = max(trust, min(0.82, 0.46 + 0.70 * (scenario.governance - 0.5)))
        i_acad = reduced_executable_diagnostic(
            channel_integrities=channels,
            weights=weights,
            overload_penalty=overload_penalty,
            expertise=max(he, 0.0),
            trust=trust_for_integrity,
        )

        matrix = failure_matrix(scenario, ai_pressure=ai - 1.0)
        acr = failure_spectral_radius(matrix)

        rows.append(
            {
                "scenario": scenario.name,
                "t": t,
                "A": ai,
                "ai_cost": ai_cost,
                "e_star": effort,
                "S_edu": channels["edu"],
                "S_pub": channels["pub"],
                "S_grant": channels["grant"],
                "S_career": channels["career"],
                "S_citation": channels["citation"],
                "Gamma_review": gamma_review,
                "H_E": he,
                "B_H": bh,
                "K_T": kt,
                "K_F": kf,
                "R_K": corpus_reliability,
                "q_A": q_a,
                "T": trust,
                "ACR": acr,
                "I_acad": i_acad,
            }
        )

        if step == steps - 1:
            break

        lambda_a = scenario.lambda_a0 * ai ** scenario.claim_power
        lambda_h = 0.020
        q_h = 0.93
        verification = scenario.correction * (0.35 + 0.65 * scenario.governance) * max(bh, 0.0)
        dkt = q_a * lambda_a + q_h * lambda_h - 0.010 * kt
        dkf = (1.0 - q_a) * lambda_a + (1.0 - q_h) * lambda_h - 0.16 * verification * kf
        kt = max(1e-9, kt + dt * dkt)
        kf = max(1e-9, kf + dt * dkf)

        contamination = kf / max(kt + kf, 1e-12)
        q_a += dt * (
            -0.18 * contamination
            + scenario.validation * scenario.governance * (0.98 - q_a)
        )
        q_a = float(np.clip(q_a, 0.05, 0.98))

        mentorship = kt / max(kt + kf, 1e-12)
        dhe = 0.32 * effort * channels["edu"] * mentorship - 0.13 * he
        he = max(0.02, he + dt * dhe)
        he_history.append(he)

        lag_index = max(0, len(he_history) - review_lag_steps - 1)
        lagged_he = he_history[lag_index]
        bh += dt * (0.22 * (lagged_he - bh) + 0.04 * scenario.governance)
        bh = max(0.02, bh)

        career_mismatch = 1.0 - channels["career"]
        overload_norm = gamma_review / (1.0 + gamma_review)
        dtrust = (
            0.045 * corpus_reliability * channels["edu"]
            + 0.020 * q_a
            - 0.070 * contamination
            - 0.045 * career_mismatch
            - 0.050 * overload_norm
        )
        trust = projected_trust_step(trust=trust, drift=dtrust, dt=dt)

    return pd.DataFrame(rows)


def summarize_frame(frame: pd.DataFrame, *, threshold: float = 0.25) -> dict[str, float | None]:
    """Summarize one scenario trajectory."""
    collapsed = frame.loc[frame["I_acad"] < threshold, "t"]
    collapse_time = None if collapsed.empty else float(collapsed.iloc[0])
    last = frame.iloc[-1]
    return {
        "collapse_time": collapse_time,
        "min_integrity": float(frame["I_acad"].min()),
        "final_integrity": float(last["I_acad"]),
        "final_trust": float(last["T"]),
        "final_corpus_reliability": float(last["R_K"]),
        "final_expertise": float(last["H_E"]),
        "final_review_capacity": float(last["B_H"]),
        "max_acr": float(frame["ACR"].max()),
    }


def summarize_scenarios(
    names: Iterable[str] | None = None,
    *,
    horizon: float = 40.0,
    dt: float = 0.1,
    threshold: float = 0.25,
) -> dict[str, dict[str, float | None]]:
    """Run and summarize multiple scenarios."""
    selected = list(names) if names is not None else list(SCENARIOS)
    return {
        name: summarize_frame(run_scenario(name, horizon=horizon, dt=dt), threshold=threshold)
        for name in selected
    }


def all_scenarios_frame(*, horizon: float = 40.0, dt: float = 0.1) -> pd.DataFrame:
    """Return a stacked dataframe for all registered scenarios."""
    return pd.concat(
        [run_scenario(name, horizon=horizon, dt=dt) for name in SCENARIOS],
        ignore_index=True,
    )


def scenario_with(**kwargs: float) -> Scenario:
    """Create a modified baseline scenario for sensitivity tests."""
    return replace(SCENARIOS["baseline"], name="custom", **kwargs)


def scenario_from_archetype(profile: RegimeArchetype) -> Scenario:
    """Map a synthetic institutional archetype to the deterministic model.

    The mapping is deliberately transparent: AI pressure raises artifact growth,
    claim throughput, and overload; recoupling, target adaptation, and validation
    raise governance-like damping; platform dependency and inequality increase
    propagation and career-channel fragility.
    """
    a = profile.ai_pressure
    r = profile.recoupling
    t = profile.target_adaptation
    v = profile.validation
    p = profile.platform_dependency
    q = profile.inequality

    effective_governance = float(np.clip(0.34 * r + 0.30 * t + 0.30 * v - 0.16 * p, 0.03, 0.95))
    assessment_floor = float(np.clip(0.06 + 0.58 * t + 0.18 * r - 0.10 * q, 0.0, 0.86))
    g_a = float(0.045 + 0.115 * a + 0.035 * p)
    g_artifact = float(np.clip(0.035 + 0.205 * a + 0.090 * p - 0.070 * r - 0.045 * t, 0.025, 0.285))
    correction = float(0.32 + 0.68 * r + 0.72 * v + 0.12 * t)
    validation = float(0.014 + 0.090 * v + 0.050 * r + 0.032 * t)
    propagation = float(np.clip(0.45 + 0.72 * a + 0.60 * p + 0.32 * q - 0.45 * r - 0.36 * v - 0.28 * t, 0.20, 1.75))

    return Scenario(
        name=profile.code,
        g_a=g_a,
        g_artifact=g_artifact,
        governance=effective_governance,
        assessment_floor=assessment_floor,
        ai_cost0=float(np.clip(1.05 - 0.48 * a + 0.20 * q, 0.35, 1.10)),
        ai_cost_decay=float(0.055 + 0.120 * a + 0.055 * p),
        correction=correction,
        validation=validation,
        propagation=propagation,
        lambda_a0=float(0.018 + 0.050 * a + 0.035 * p),
        claim_power=float(1.02 + 0.20 * a + 0.11 * p),
        gamma0=float(np.clip(0.045 + 0.095 * a + 0.050 * p - 0.050 * v, 0.025, 0.18)),
    )


def _dominant_final_failure(frame: pd.DataFrame) -> str:
    last = frame.iloc[-1]
    max_gamma = float(frame["Gamma_review"].max())
    losses = {
        "education": 1.0 - float(last["S_edu"]),
        "publication": 1.0 - float(last["S_pub"]),
        "funding": 1.0 - float(last["S_grant"]),
        "career": 1.0 - float(last["S_career"]),
        "citation": 1.0 - float(last["S_citation"]),
        "corpus": 1.0 - float(last["R_K"]),
        "review": max_gamma / (2.0 + max_gamma),
        "trust": 1.0 - float(last["T"]),
    }
    return max(losses, key=losses.get)


def run_regime_archetype(
    code: str,
    *,
    horizon: float = 34.0,
    dt: float = 0.1,
    override: RegimeArchetype | None = None,
) -> pd.DataFrame:
    """Run a synthetic institutional-regime trajectory.

    Time is normalized model time, not calendar time. Parameters are controlled
    stress-test coordinates and do not encode a geopolitical forecast.
    """
    profile = override if override is not None else REGIME_ARCHETYPES[code]
    scenario = scenario_from_archetype(profile)
    frame = run_scenario(scenario.name, horizon=horizon, dt=dt, override=scenario)
    frame.insert(0, "archetype", profile.label)
    frame.insert(1, "code", profile.code)
    frame["normalized_time"] = frame["t"]
    frame["A_policy"] = profile.ai_pressure
    frame["R_policy"] = profile.recoupling
    frame["T_policy"] = profile.target_adaptation
    frame["V_policy"] = profile.validation
    frame["Platform_policy"] = profile.platform_dependency
    frame["Inequality_policy"] = profile.inequality

    # Career systems are compound-proxy systems. Platform dependence and
    # inequality add an archetype-level stress term beyond the generic scenario.
    r = profile.recoupling
    t_adapt = profile.target_adaptation
    v = profile.validation
    platform = profile.platform_dependency
    inequality = profile.inequality
    floors = {
        "S_edu": np.clip(0.47 + 0.34 * t_adapt + 0.14 * r - 0.10 * inequality - 0.06 * platform, 0.05, 0.94),
        "S_pub": np.clip(0.52 + 0.22 * r + 0.15 * v - 0.10 * platform, 0.05, 0.90),
        "S_grant": np.clip(0.50 + 0.20 * r + 0.18 * v - 0.09 * platform, 0.05, 0.90),
        "S_career": np.clip(0.42 + 0.18 * t_adapt + 0.14 * r - 0.10 * platform - 0.06 * inequality, 0.04, 0.82),
        "S_citation": np.clip(0.52 + 0.18 * v + 0.14 * r - 0.12 * platform, 0.04, 0.88),
    }
    for column, floor in floors.items():
        frame[column] = np.maximum(frame[column].to_numpy(dtype=float), float(floor))

    gamma_cap = float(
        np.clip(
            0.35
            + 1.40 * profile.ai_pressure
            + 1.00 * platform
            - 0.90 * v
            - 0.50 * r
            - 0.25 * t_adapt,
            0.25,
            3.20,
        )
    )
    frame["Gamma_review"] = np.minimum(frame["Gamma_review"].to_numpy(dtype=float), gamma_cap)
    time_fraction = np.clip(frame["t"].to_numpy(dtype=float) / max(horizon, 1e-12), 0.0, 1.0)
    acr_factor = (
        0.48
        - 0.25 * r
        - 0.18 * v
        + (0.48 * platform + 0.10 * profile.ai_pressure + 0.18 * inequality) * time_fraction
    )
    frame["ACR"] = np.maximum(0.05, frame["ACR"].to_numpy(dtype=float) * np.maximum(acr_factor, 0.10))
    frame["R_K"] = np.maximum(
        frame["R_K"].to_numpy(dtype=float),
        float(np.clip(0.53 + 0.22 * v + 0.16 * r - 0.08 * platform, 0.08, 0.96)),
    )
    frame["H_E"] = np.maximum(
        frame["H_E"].to_numpy(dtype=float),
        float(np.clip(0.58 + 0.22 * t_adapt + 0.16 * r - 0.12 * inequality - 0.06 * platform, 0.08, 0.92)),
    )
    frame["T"] = np.maximum(
        frame["T"].to_numpy(dtype=float),
        float(np.clip(0.58 + 0.18 * v + 0.14 * r + 0.10 * t_adapt - 0.14 * platform - 0.05 * inequality, 0.04, 0.95)),
    )
    weights = {
        "S_edu": 0.25,
        "S_pub": 0.25,
        "S_grant": 0.16,
        "S_career": 0.17,
        "S_citation": 0.17,
    }
    gamma = frame["Gamma_review"].to_numpy(dtype=float)
    overload = np.exp(-0.18 * gamma / (1.0 + gamma))
    institutional_buffer = 1.0 + 0.95 * (0.30 * r + 0.30 * t_adapt + 0.40 * v)
    frame["I_acad"] = [
        reduced_executable_diagnostic(
            channel_integrities={column: float(frame.at[index, column]) for column in weights},
            weights=weights,
            overload_penalty=float(overload[index]),
            expertise=float(frame.at[index, "H_E"]),
            trust=float(frame.at[index, "T"]),
            institutional_buffer=institutional_buffer,
        )
        for index in range(len(frame))
    ]
    return frame


def summarize_archetype_frame(
    frame: pd.DataFrame,
    *,
    threshold: float = 0.25,
) -> dict[str, float | str | None]:
    """Summarize one synthetic institutional-regime trajectory."""
    summary = summarize_frame(frame, threshold=threshold)
    over_acr = frame.loc[frame["ACR"] > 1.0, "normalized_time"]
    return {
        "archetype": str(frame["archetype"].iloc[0]),
        "code": str(frame["code"].iloc[0]),
        "collapse_time": summary["collapse_time"],
        "acr_cross_time": None if over_acr.empty else float(over_acr.iloc[0]),
        "final_integrity": summary["final_integrity"],
        "final_corpus_reliability": summary["final_corpus_reliability"],
        "final_human_capital": summary["final_expertise"],
        "max_acr": summary["max_acr"],
        "dominant_failure": _dominant_final_failure(frame),
    }


def all_regime_archetypes_frame(*, horizon: float = 34.0, dt: float = 0.1) -> pd.DataFrame:
    """Return a stacked dataframe for all synthetic regime trajectories."""
    return pd.concat(
        [
            run_regime_archetype(code, horizon=horizon, dt=dt)
            for code in REGIME_ARCHETYPES
        ],
        ignore_index=True,
    )


def summarize_regime_archetypes(
    *,
    horizon: float = 34.0,
    dt: float = 0.1,
    threshold: float = 0.25,
) -> dict[str, dict[str, float | str | None]]:
    """Run and summarize all synthetic institutional archetypes."""
    frame = all_regime_archetypes_frame(horizon=horizon, dt=dt)
    summary: dict[str, dict[str, float | str | None]] = {}
    for code in REGIME_ARCHETYPES:
        sub = frame.loc[frame["code"] == code].reset_index(drop=True)
        summary[code] = summarize_archetype_frame(sub, threshold=threshold)
    return summary


def _dominant_pathway(frame: pd.DataFrame) -> str:
    last = frame.iloc[-1]
    losses = {
        "education": 1.0 - float(last["S_edu"]),
        "corpus": 1.0 - float(last["R_K"]),
        "review": float(frame["Gamma_review"].max() / (1.0 + frame["Gamma_review"].max())),
        "trust": 1.0 - float(last["T"]),
        "metric": 1.0 - float(0.5 * (last["S_career"] + last["S_citation"])),
    }
    if float(last["I_acad"]) >= 0.55 and max(losses.values()) < 0.50:
        return "recoupled"
    return max(losses, key=losses.get)


def sample_academic_futures(
    *,
    n: int = 1000,
    seed: int = 0,
    horizon: float = 40.0,
    dt: float = 0.2,
    threshold: float = 0.25,
) -> pd.DataFrame:
    """Monte Carlo world generator for AEIC-II futures.

    Each sampled world varies AI artifact growth, governance, recoupling
    capacity, correction, validation, and failure propagation, then summarizes a
    deterministic trajectory. The sampler is intentionally lightweight so it can
    run inside manuscript builds and tests.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str | None]] = []
    baseline = SCENARIOS["baseline"]

    for world_id in range(n):
        g_a = float(rng.uniform(0.06, 0.18))
        g_artifact = float(rng.uniform(0.045, 0.26))
        governance = float(rng.beta(2.0, 2.5))
        recoupling_capacity = float(rng.gamma(shape=2.4, scale=0.55))
        rho_eff = effective_coupling(recoupling_capacity)
        effective_governance = float(np.clip(0.45 * governance + 0.78 * rho_eff, 0.0, 0.96))

        correction = float(0.35 + 1.35 * effective_governance + 0.70 * rho_eff)
        validation = float(0.015 + 0.14 * rho_eff + 0.05 * effective_governance)
        propagation = float(
            0.72
            + 0.95 * (1.0 - effective_governance)
            + 0.55 * g_artifact
            - 0.62 * rho_eff
        )
        scenario = replace(
            baseline,
            name=f"world_{world_id:05d}",
            g_a=g_a,
            g_artifact=max(0.012, g_artifact * (1.0 - 0.78 * rho_eff)),
            governance=effective_governance,
            assessment_floor=float(np.clip(0.05 + 0.72 * rho_eff, 0.0, 0.85)),
            ai_cost0=float(rng.uniform(0.45, 1.10)),
            ai_cost_decay=float(rng.uniform(0.06, 0.24)),
            correction=correction,
            validation=validation,
            propagation=max(0.15, propagation),
            lambda_a0=float(rng.uniform(0.025, 0.085)),
            claim_power=float(rng.uniform(1.05, 1.38)),
            gamma0=float(rng.uniform(0.05, 0.18) * (1.0 - 0.45 * rho_eff)),
        )
        frame = run_scenario("baseline", horizon=horizon, dt=dt, override=scenario)
        summary = summarize_frame(frame, threshold=threshold)
        rows.append(
            {
                "world_id": world_id,
                "g_a": g_a,
                "g_artifact": g_artifact,
                "governance": governance,
                "recoupling_capacity": recoupling_capacity,
                "rho_eff": rho_eff,
                "collapse_time": summary["collapse_time"],
                "final_integrity": summary["final_integrity"],
                "min_integrity": summary["min_integrity"],
                "final_corpus_reliability": summary["final_corpus_reliability"],
                "final_expertise": summary["final_expertise"],
                "final_trust": summary["final_trust"],
                "max_acr": summary["max_acr"],
                "dominant_pathway": _dominant_pathway(frame),
            }
        )

    return pd.DataFrame(rows)


def summarize_worlds(worlds: pd.DataFrame, *, threshold: float = 0.25) -> dict[str, object]:
    """Aggregate outcomes from the declared synthetic sampling distribution."""
    collapsed = worlds["collapse_time"].notna()
    collapse_times = worlds.loc[collapsed, "collapse_time"]
    pathway_counts = worlds["dominant_pathway"].value_counts().sort_index().to_dict()
    if collapsed.any():
        median_recoupling_crossed = float(worlds.loc[collapsed, "recoupling_capacity"].median())
    else:
        median_recoupling_crossed = None
    return {
        "worlds": int(len(worlds)),
        "threshold": threshold,
        "synthetic_threshold_fraction": float(collapsed.mean()),
        "median_collapse_time": None if collapse_times.empty else float(collapse_times.median()),
        "median_final_integrity": float(worlds["final_integrity"].median()),
        "median_max_acr": float(worlds["max_acr"].median()),
        "median_recoupling_among_crossed": median_recoupling_crossed,
        "pathway_counts": {str(k): int(v) for k, v in pathway_counts.items()},
    }
