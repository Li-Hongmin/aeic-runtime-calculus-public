import json
import subprocess
import sys

from aeic.failure import FAILURE_CARRIER, FAILURE_RULES, failure_closure
from aeic.runtime import AEICState, compile_runtime_config, load_runtime_config


def test_failure_algebra_closure_composes_known_rules():
    closure = failure_closure({"FM-1", "FM-2", "FM-7", "FM-10"})

    assert "FM-5" in closure
    assert "LegacyInstitutionBypass" in closure
    assert ("FM-1", "FM-2", "FM-5") in FAILURE_RULES


def test_failure_algebra_closes_after_derived_fm1_plus():
    closure = failure_closure({"FM-6", "FM-1"})

    assert "FM-1+" in closure
    assert closure <= FAILURE_CARRIER
    assert failure_closure(closure) == closure


def test_runtime_config_loads_and_compiles_monolithic_stack():
    config = load_runtime_config("configs/aeic_full_runtime.yaml")
    compiled = compile_runtime_config(config)

    assert compiled["name"] == "AEIC Full Runtime"
    assert len(compiled["channels"]) >= 3
    assert {"Education", "Publication", "Career"}.issubset(
        {channel["channel"] for channel in compiled["channels"]}
    )
    assert set(compiled["benchmarks"]) == {
        "education_coupling",
        "verification_queue",
        "career_proxy",
        "platform_capture",
        "corpus_hygiene",
        "failure_propagation",
    }


def test_aeic_state_can_be_built_from_compiled_runtime():
    compiled = compile_runtime_config(load_runtime_config("configs/aeic_full_runtime.yaml"))
    state = AEICState.from_compiled_runtime(compiled)

    assert "Education" in state.integrity
    assert "Publication" in state.coupling
    assert state.trust == 1.0
    assert state.platform["dependency"] >= 0.0


def test_full_stack_runner_writes_runtime_reports(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_aeic_full_stack.py",
            "configs/aeic_full_runtime.yaml",
            "--output-dir",
            str(tmp_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    expected = {
        "compiled_runtime.json",
        "type_safety_report.json",
        "failure_report.json",
        "benchmark_report.json",
        "simulation_report.json",
        "latex_tables/benchmark_summary.tex",
        "latex_tables/scenario_summary.tex",
        "latex_tables/failure_rules.tex",
    }
    for relative in expected:
        assert (tmp_path / relative).exists(), relative

    failure_report = json.loads((tmp_path / "failure_report.json").read_text())
    assert "closure" in failure_report
    assert "FM-5" in failure_report["closure"]

    type_report = json.loads((tmp_path / "type_safety_report.json").read_text())
    assert type_report["well_typed"] is True

    benchmark_table = (tmp_path / "latex_tables/benchmark_summary.tex").read_text()
    assert "Rows & Primary output" in benchmark_table
    assert "\\hat\\rho_{edu}" in benchmark_table
