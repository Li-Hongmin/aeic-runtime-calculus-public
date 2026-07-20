"""Runtime type-safety checks for AEIC v0.2 lock validation."""

from __future__ import annotations

from typing import Any


RUNTIME_COORDINATES = {
    "integrity",
    "coupling",
    "recoupling",
    "target_drift",
    "corpus",
    "failure_matrix",
    "responsibility",
    "trust",
    "platform",
}

VERIFICATION_KERNEL_INPUT_TYPES = {"artifact", "claim", "channel"}


class RuntimeTypeError(ValueError):
    """Raised when a runtime binding is not well typed."""


def _require_mapping(value: dict[str, Any], key: str) -> Any:
    if key not in value:
        raise RuntimeTypeError(f"missing required runtime binding field: {key}")
    return value[key]


def _validate_coordinate(coordinate: str) -> None:
    if coordinate not in RUNTIME_COORDINATES:
        raise RuntimeTypeError(f"undefined state coordinate: {coordinate}")


def validate_failure_detector_binding(detector: dict[str, Any]) -> None:
    """Check that a failure detector reads a known runtime coordinate."""
    coordinate = str(_require_mapping(detector, "state_variable"))
    _validate_coordinate(coordinate)


def validate_verification_kernel_binding(kernel: dict[str, Any]) -> None:
    """Check that a verification kernel is not bound to a platform object."""
    input_type = str(_require_mapping(kernel, "input_type"))
    if input_type not in VERIFICATION_KERNEL_INPUT_TYPES:
        raise RuntimeTypeError(f"invalid verification kernel input: {input_type}")


def validate_regime_operator_binding(operator: dict[str, Any]) -> None:
    """Check that a regime operator only modifies known runtime coordinates."""
    modifies = _require_mapping(operator, "modifies")
    if not isinstance(modifies, list) or not modifies:
        raise RuntimeTypeError("regime operator modifies must be a nonempty list")
    for coordinate in modifies:
        _validate_coordinate(str(coordinate))


def validate_responsibility_allocator_binding(allocator: dict[str, Any]) -> None:
    """Check that responsibility allocation has provenance as an input."""
    inputs = _require_mapping(allocator, "inputs")
    if not isinstance(inputs, list) or "provenance" not in inputs:
        raise RuntimeTypeError("responsibility allocator requires provenance input")
