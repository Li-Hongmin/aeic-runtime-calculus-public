"""Executable AEIC failure algebra."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


PRIMITIVE_FAILURES = frozenset(f"FM-{index}" for index in range(1, 11))
DERIVED_FAILURES = frozenset({"FM-1+", "LegacyInstitutionBypass"})
FAILURE_CARRIER = PRIMITIVE_FAILURES | DERIVED_FAILURES


FAILURE_RULES: tuple[tuple[str, str, str], ...] = (
    ("FM-1", "FM-2", "FM-5"),
    ("FM-3", "FM-4", "FM-9"),
    ("FM-6", "FM-1", "FM-1+"),
    ("FM-7", "FM-10", "LegacyInstitutionBypass"),
    ("FM-4", "FM-2", "FM-6"),
    ("FM-5", "FM-3", "FM-9"),
)

if any(value not in FAILURE_CARRIER for rule in FAILURE_RULES for value in rule):
    raise RuntimeError("failure rule escapes the declared failure carrier")


@dataclass(frozen=True)
class FailureReport:
    initial: tuple[str, ...]
    closure: tuple[str, ...]
    fired_rules: tuple[tuple[str, str, str], ...]

    def as_dict(self) -> dict[str, list[str] | list[list[str]]]:
        return {
            "initial": list(self.initial),
            "closure": list(self.closure),
            "fired_rules": [list(rule) for rule in self.fired_rules],
        }


def failure_closure(initial_failures: Iterable[str]) -> set[str]:
    """Compute closure in the primitive-plus-derived failure carrier."""
    closure = set(initial_failures)
    unknown = closure - FAILURE_CARRIER
    if unknown:
        raise ValueError(f"unknown failure values: {sorted(unknown)}")
    changed = True
    while changed:
        changed = False
        for left, right, result in FAILURE_RULES:
            if left in closure and right in closure and result not in closure:
                closure.add(result)
                changed = True
    return closure


def detect_failures(initial_failures: Iterable[str]) -> FailureReport:
    """Return closure and the rules that fired."""
    initial = tuple(sorted(set(initial_failures)))
    unknown = set(initial) - FAILURE_CARRIER
    if unknown:
        raise ValueError(f"unknown failure values: {sorted(unknown)}")
    closure = set(initial)
    fired: list[tuple[str, str, str]] = []
    changed = True
    while changed:
        changed = False
        for rule in FAILURE_RULES:
            left, right, result = rule
            if left in closure and right in closure and result not in closure:
                closure.add(result)
                fired.append(rule)
                changed = True
    return FailureReport(initial=initial, closure=tuple(sorted(closure)), fired_rules=tuple(fired))
