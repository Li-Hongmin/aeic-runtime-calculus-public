import pytest

from aeic.type_safety import (
    RuntimeTypeError,
    validate_failure_detector_binding,
    validate_regime_operator_binding,
    validate_responsibility_allocator_binding,
    validate_verification_kernel_binding,
)


def test_failure_detector_rejects_undefined_coordinate():
    with pytest.raises(RuntimeTypeError, match="undefined state coordinate"):
        validate_failure_detector_binding({"id": "FM-X", "state_variable": "unknown"})


def test_verification_kernel_rejects_platform_input():
    with pytest.raises(RuntimeTypeError, match="verification kernel input"):
        validate_verification_kernel_binding({"kernel": "K_pub", "input_type": "platform"})


def test_regime_operator_rejects_nonexistent_state_coordinate():
    with pytest.raises(RuntimeTypeError, match="undefined state coordinate"):
        validate_regime_operator_binding({"operator": "r_bad", "modifies": ["ghost"]})


def test_responsibility_allocator_requires_provenance_input():
    with pytest.raises(RuntimeTypeError, match="provenance"):
        validate_responsibility_allocator_binding({"allocator": "R", "inputs": ["artifact"]})
