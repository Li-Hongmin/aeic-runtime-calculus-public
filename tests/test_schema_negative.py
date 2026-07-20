import pytest

from aeic.dsl import AEICProgram, DSLTypeError, type_check_program


def test_channel_missing_artifact_fails_type_check():
    program = AEICProgram(
        kind="channel",
        name="Education",
        fields={
            "target": ["Framing"],
            "coupling": "rho_edu",
            "recoupling": "C_edu",
            "failures": ["TargetCollapse"],
        },
    )

    with pytest.raises(DSLTypeError, match="artifact"):
        type_check_program(program)


def test_channel_missing_target_fails_type_check():
    program = AEICProgram(
        kind="channel",
        name="Education",
        fields={
            "artifact": ["Grade"],
            "coupling": "rho_edu",
            "recoupling": "C_edu",
            "failures": ["TargetCollapse"],
        },
    )

    with pytest.raises(DSLTypeError, match="target"):
        type_check_program(program)


def test_channel_unknown_failure_mode_fails_type_check():
    program = AEICProgram(
        kind="channel",
        name="Education",
        fields={
            "artifact": ["Grade"],
            "target": ["Framing"],
            "coupling": "rho_edu",
            "recoupling": "C_edu",
            "failures": ["UnknownFailure"],
        },
    )

    with pytest.raises(DSLTypeError, match="unknown failure modes"):
        type_check_program(program)


def test_platform_without_ranking_control_fails_type_check():
    program = AEICProgram(
        kind="platform",
        name="AI-NativePlatform",
        fields={
            "generation_control": 0.8,
            "verification_control": 0.6,
            "credentialing_control": 0.5,
        },
    )

    with pytest.raises(DSLTypeError, match="ranking_control"):
        type_check_program(program)


def test_benchmark_without_primary_output_fails_type_check():
    program = AEICProgram(
        kind="benchmark",
        name="education_coupling",
        fields={
            "inputs": ["written_score"],
            "outputs": ["report"],
            "runtime_target": "education channel coupling",
            "synthetic_status": True,
        },
    )

    with pytest.raises(DSLTypeError, match="primary_output"):
        type_check_program(program)
