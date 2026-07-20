import math

import numpy as np

from aeic.simulation import (
    REGIME_ARCHETYPES,
    coupled_proxy_mutual_information,
    educational_effort,
    effective_coupling,
    failure_spectral_radius,
    goodhart_coupling_step,
    multiplex_spectral_radius,
    platform_capture_index,
    projected_trust_step,
    proxy_mutual_information,
    recoupling_budget_feasible,
    reduced_executable_diagnostic,
    required_recoupling,
    run_regime_archetype,
    run_scenario,
    sample_academic_futures,
    smooth_network_penalty,
    summarize_regime_archetypes,
    summarize_scenarios,
    target_drift_distance,
    uncertainty_adjusted_reliability,
)


def test_proxy_mutual_information_declines_with_ai_surface_power():
    values = [
        proxy_mutual_information(s=1.0, a=a, var_x=1.0, var_z=1.0, var_eps=0.05)
        for a in (1.0, 10.0, 100.0)
    ]

    assert values[0] > values[1] > values[2] >= 0.0


def test_coupled_proxy_phase_transition_separates_augmentation_and_decoupling():
    decoupled = [
        coupled_proxy_mutual_information(s=1.0, a=a, rho=0.0, var_eps=0.05)
        for a in (1.0, 10.0, 100.0)
    ]
    augmented = [
        coupled_proxy_mutual_information(s=1.0, a=a, rho=1.0, var_eps=0.05)
        for a in (1.0, 10.0, 100.0)
    ]

    assert decoupled[0] > decoupled[1] > decoupled[2] >= 0.0
    assert augmented[2] > augmented[1] > augmented[0]


def test_logarithmic_recoupling_prevents_proxy_information_from_vanishing():
    low = coupled_proxy_mutual_information(s=1.0, a=100.0, rho=0.0, var_eps=0.05)
    rho_eff = effective_coupling(np.log(100.0), beta=1.0)
    recoupled = coupled_proxy_mutual_information(s=1.0, a=100.0, rho=rho_eff, var_eps=0.05)

    assert 0.0 < rho_eff < 1.0
    assert recoupled > low * 100.0


def test_educational_effort_declines_when_ai_gets_cheaper_and_stronger():
    early = educational_effort(ai_capability=1.0, ai_cost=1.0, threshold=1.0)
    late = educational_effort(ai_capability=100.0, ai_cost=0.01, threshold=1.0)

    assert early > late
    assert late < 1e-3


def test_failure_spectral_radius_matches_known_matrix():
    matrix = np.array([[0.0, 2.0], [1.0, 0.0]])

    assert math.isclose(failure_spectral_radius(matrix), math.sqrt(2.0), rel_tol=1e-12)


def test_multiplex_coupling_can_make_stable_layers_unstable():
    layers = {
        "edu": np.array([[0.0, 0.45], [0.45, 0.0]]),
        "corpus": np.array([[0.0, 0.45], [0.45, 0.0]]),
    }
    couplings = {
        ("edu", "corpus"): np.eye(2) * 0.65,
        ("corpus", "edu"): np.eye(2) * 0.65,
    }

    assert failure_spectral_radius(layers["edu"]) < 1.0
    assert failure_spectral_radius(layers["corpus"]) < 1.0
    assert multiplex_spectral_radius(layers, couplings) > 1.0


def test_run_scenario_has_required_columns_and_bounded_integrity():
    frame = run_scenario("baseline", horizon=8.0, dt=0.25)
    required = {
        "scenario",
        "t",
        "A",
        "S_edu",
        "S_pub",
        "S_grant",
        "S_career",
        "S_citation",
        "H_E",
        "B_H",
        "K_T",
        "K_F",
        "R_K",
        "q_A",
        "T",
        "ACR",
        "I_acad",
    }

    assert required.issubset(frame.columns)
    assert np.isfinite(frame["I_acad"]).all()
    assert (frame["I_acad"] >= 0.0).all()
    assert frame["T"].between(0.0, 1.0).all()
    assert frame["I_acad"].iloc[0] > frame["I_acad"].iloc[-1]


def test_artifact_flood_has_earlier_collapse_than_controlled():
    summary = summarize_scenarios(["controlled", "artifact_flood"], horizon=35.0, dt=0.25)
    controlled = summary["controlled"]["collapse_time"]
    flood = summary["artifact_flood"]["collapse_time"]

    assert flood is not None
    assert controlled is None or flood < controlled


def test_bad_and_controlled_scenarios_separate_by_collapse_reproduction_number():
    controlled = run_scenario("controlled", horizon=35.0, dt=0.25)
    flood = run_scenario("artifact_flood", horizon=35.0, dt=0.25)

    assert controlled["ACR"].max() < 1.0
    assert flood["ACR"].max() > 1.0


def test_academic_futures_sampler_is_seeded_and_classifies_pathways():
    first = sample_academic_futures(n=12, seed=7, horizon=8.0, dt=0.5)
    second = sample_academic_futures(n=12, seed=7, horizon=8.0, dt=0.5)

    required = {
        "world_id",
        "g_artifact",
        "governance",
        "recoupling_capacity",
        "max_acr",
        "collapse_time",
        "final_integrity",
        "dominant_pathway",
    }
    assert required.issubset(first.columns)
    assert len(first) == 12
    assert first.equals(second)
    assert first["dominant_pathway"].isin(
        {"education", "corpus", "review", "trust", "metric", "recoupled"}
    ).all()


def test_regime_archetype_simulation_uses_normalized_time():
    frame = run_regime_archetype("PLATFORM", horizon=8.0, dt=0.5)
    required = {
        "archetype",
        "code",
        "normalized_time",
        "A_policy",
        "R_policy",
        "T_policy",
        "V_policy",
        "Platform_policy",
        "I_acad",
        "ACR",
    }

    assert required.issubset(frame.columns)
    assert frame["code"].nunique() == 1
    assert frame["code"].iloc[0] == "PLATFORM"
    assert frame["normalized_time"].iloc[0] == 0.0
    assert np.isfinite(frame["I_acad"]).all()


def test_regime_archetypes_include_expected_profiles_and_platform_pressure():
    summary = summarize_regime_archetypes(horizon=8.0, dt=0.5)

    assert set(summary) == set(REGIME_ARCHETYPES)
    assert summary["PLATFORM"]["final_integrity"] < summary["VALIDATION"]["final_integrity"]


def test_recoupling_budget_boundary_and_target_lag():
    artifact_powers = [10.0, 20.0, 30.0]
    required = sum(required_recoupling(artifact_power=a) for a in artifact_powers)

    assert recoupling_budget_feasible(artifact_powers, budget=required + 1e-6)
    assert not recoupling_budget_feasible(artifact_powers, budget=required * 0.5)
    assert math.isclose(target_drift_distance(
        initial_distance=0.1,
        required_speed=0.4,
        adaptation_speed=0.1,
        horizon=10.0,
    ), 3.1)


def test_goodhart_feedback_erodes_coupling_without_recoupling():
    eroded = goodhart_coupling_step(rho=0.8, goodhart_pressure=1.5, recoupling=0.0, dt=0.2)
    repaired = goodhart_coupling_step(rho=0.8, goodhart_pressure=0.0, recoupling=1.5, dt=0.2)

    assert eroded < 0.8
    assert repaired > 0.8


def test_projected_trust_step_preserves_positive_invariance():
    assert projected_trust_step(trust=0.2, drift=-10.0, dt=1.0) == 0.0
    assert projected_trust_step(trust=0.8, drift=10.0, dt=1.0) == 1.0
    assert math.isclose(
        projected_trust_step(trust=0.4, drift=0.1, dt=0.5),
        0.45,
    )


def test_reduced_diagnostic_is_explicit_and_bounded():
    channels = {"edu": 0.8, "pub": 0.6}
    weights = {"edu": 0.4, "pub": 0.6}
    value = reduced_executable_diagnostic(
        channel_integrities=channels,
        weights=weights,
        overload_penalty=0.9,
        expertise=0.7,
        trust=0.8,
    )

    expected = (0.8**0.4) * (0.6**0.6) * 0.9 * 0.7 * 0.8
    assert math.isclose(value, expected, rel_tol=1e-12)
    assert reduced_executable_diagnostic(
        channel_integrities=channels,
        weights=weights,
        overload_penalty=1.0,
        expertise=2.0,
        trust=1.0,
        institutional_buffer=2.0,
    ) == 1.0
    assert reduced_executable_diagnostic(
        channel_integrities={"edu": 0.0, "pub": 0.8},
        weights={"edu": 0.5, "pub": 0.5},
        overload_penalty=1.0,
        expertise=1.0,
        trust=1.0,
    ) == 0.0
    assert math.isclose(
        reduced_executable_diagnostic(
            channel_integrities={"unused": 0.0, "pub": 0.8},
            weights={"unused": 0.0, "pub": 1.0},
            overload_penalty=1.0,
            expertise=1.0,
            trust=1.0,
        ),
        0.8,
    )


def test_uncertainty_labeling_and_platform_capture_metrics():
    labeled = uncertainty_adjusted_reliability(
        reliable=10,
        false=2,
        uncertain_labeled=6,
        uncertain_unlabeled=0,
        obsolete=1,
        alpha_uncertain=0.5,
    )
    unlabeled = uncertainty_adjusted_reliability(
        reliable=10,
        false=2,
        uncertain_labeled=0,
        uncertain_unlabeled=6,
        obsolete=1,
        alpha_uncertain=0.5,
    )
    pci = platform_capture_index(
        generation_control=1.0,
        verification_control=0.8,
        ranking_control=0.9,
        credential_control=0.7,
        dependency=0.75,
    )

    assert labeled > unlabeled
    assert 0.0 < pci < 1.0
    assert smooth_network_penalty(0.8) == 1.0
    assert smooth_network_penalty(1.5) < 1.0
