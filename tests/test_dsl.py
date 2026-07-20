import json
import subprocess
import sys

import pytest

from aeic.dsl import DSLTypeError, compile_program, parse_aeic_dsl, type_check_program


EDUCATION_CHANNEL = """
channel: Education
artifact:
  - Grade
  - Assignment
target:
  - Framing
  - Verification
  - Reconstruction
  - Responsibility
coupling: rho_edu
recoupling: C_edu
verifier:
  - OralDefense
  - ProcessTrace
failures:
  - TargetCollapse
  - AgencyAtrophy
"""


def test_channel_dsl_compiles_to_runtime_objects():
    compiled = compile_program(EDUCATION_CHANNEL)

    assert compiled["channel"] == "Education"
    assert compiled["artifact"] == ["Grade", "Assignment"]
    assert compiled["target"] == ["Framing", "Verification", "Reconstruction", "Responsibility"]
    assert compiled["runtime_objects"] == {
        "compiler": "ArtifactCompiler_edu",
        "coupling": "rho_edu",
        "recoupling": "C_edu",
        "integrity": "I_tilde_edu",
        "verification_kernel": "K_edu",
    }
    assert compiled["failure_modes"] == ["FM-2", "FM-agency-atrophy"]


def test_dsl_type_safety_rejects_unbound_failure_modes():
    program = parse_aeic_dsl(
        """
channel: Education
artifact:
  - Grade
target:
  - Framing
coupling: rho_edu
recoupling: C_edu
failures:
  - UnknownCollapse
"""
    )

    with pytest.raises(DSLTypeError, match="unknown failure modes"):
        type_check_program(program)


def test_regime_operator_binding_compiles():
    compiled = compile_program(
        """
regime: CertifiedWorkflow
effects:
  - increases C_publication
  - decreases Gamma_review
"""
    )

    assert compiled["operator"] == "r_certifiedworkflow"
    assert compiled["effects"] == ["increases C_publication", "decreases Gamma_review"]


def test_platform_and_benchmark_blocks_compile():
    platform = compile_program(
        """
platform: AI-NativePlatform
generation_control: 0.90
verification_control: 0.72
ranking_control: 0.84
credentialing_control: 0.68
"""
    )
    benchmark = compile_program(
        """
benchmark: EducationCoupling
inputs:
  - WrittenScore
  - OralReconstruction
outputs:
  - rho_edu
  - I_tilde_edu
primary_output: rho_edu, I_tilde_edu
runtime_target: education channel coupling
synthetic_status: true
"""
    )

    assert platform["controls"]["generation"] == 0.90
    assert platform["index"] == "PCI"
    assert benchmark["inputs"] == ["WrittenScore", "OralReconstruction"]
    assert benchmark["outputs"] == ["rho_edu", "I_tilde_edu"]
    assert benchmark["primary_output"] == "rho_edu, I_tilde_edu"


def test_compile_aeic_dsl_script_writes_json(tmp_path):
    source = tmp_path / "education.aeic"
    output = tmp_path / "education.json"
    source.write_text(EDUCATION_CHANNEL, encoding="utf-8")

    completed = subprocess.run(
        [sys.executable, "scripts/compile_aeic_dsl.py", str(source), "--output", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["channel"] == "Education"
    assert payload["failure_modes"] == ["FM-2", "FM-agency-atrophy"]
