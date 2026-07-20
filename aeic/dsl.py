"""Minimal AEIC-DSL parser and compiler.

The parser intentionally accepts a small YAML-like subset so the runtime
calculus can be exercised without adding a third-party YAML dependency. It is
not a general YAML parser; it supports scalar fields and list fields of the
form used by the AEIC v0.1 examples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


CHANNEL_SLUGS = {
    "Education": "edu",
    "Publication": "pub",
    "Grant": "grant",
    "Career": "career",
    "Citation": "citation",
    "Platform": "platform",
    "Corpus": "corpus",
}

FAILURE_MODE_MAP = {
    "ProxyDecoupling": "FM-1",
    "TargetCollapse": "FM-2",
    "TargetDrift": "FM-2",
    "VerificationOverload": "FM-3",
    "CorpusAutotoxicity": "FM-4",
    "CareerProxyCorruption": "FM-5",
    "GoodhartCouplingErosion": "FM-6",
    "PlatformCapture": "FM-7",
    "AcademicAutoimmunity": "FM-8",
    "LegitimacyCollapse": "FM-9",
    "ResponsibilityMismatch": "FM-10",
    "AgencyAtrophy": "FM-agency-atrophy",
}

CHANNEL_REQUIRED_FIELDS = ("artifact", "target", "coupling", "recoupling", "failures")
REGIME_REQUIRED_FIELDS = ("effects",)
BENCHMARK_REQUIRED_FIELDS = (
    "inputs",
    "outputs",
    "primary_output",
    "runtime_target",
    "synthetic_status",
)
PLATFORM_REQUIRED_FIELDS = (
    "generation_control",
    "verification_control",
    "ranking_control",
    "credentialing_control",
)


class DSLParseError(ValueError):
    """Raised when AEIC-DSL syntax is malformed."""


class DSLTypeError(ValueError):
    """Raised when a parsed AEIC-DSL program is not well typed."""


@dataclass(frozen=True)
class AEICProgram:
    """Parsed AEIC-DSL block."""

    kind: str
    name: str
    fields: dict[str, Any]


def _slug(name: str) -> str:
    if name in CHANNEL_SLUGS:
        return CHANNEL_SLUGS[name]
    return "".join(ch.lower() for ch in name if ch.isalnum() or ch == "_")


def _parse_scalar(value: str) -> str | float:
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        return value


def parse_aeic_dsl(text: str) -> AEICProgram:
    """Parse one AEIC-DSL block.

    Supported root forms are ``channel: NAME``, ``regime: NAME``,
    ``platform: NAME`` and ``benchmark: NAME``.
    """
    root_kind: str | None = None
    root_name: str | None = None
    fields: dict[str, Any] = {}
    current_list_key: str | None = None

    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue

        if line.startswith("  - "):
            if current_list_key is None:
                raise DSLParseError(f"list item without active field: {raw!r}")
            fields[current_list_key].append(_parse_scalar(line[4:]))
            continue

        if line.startswith(" "):
            raise DSLParseError(f"unsupported indentation: {raw!r}")

        if ":" not in line:
            raise DSLParseError(f"expected key-value field: {raw!r}")
        key, value = [part.strip() for part in line.split(":", 1)]
        if not key:
            raise DSLParseError(f"empty key in line: {raw!r}")

        if root_kind is None:
            if key not in {"channel", "regime", "platform", "benchmark"}:
                raise DSLParseError("first nonempty field must declare channel, regime, platform, or benchmark")
            if not value:
                raise DSLParseError(f"{key} requires a name")
            root_kind = key
            root_name = value
            current_list_key = None
            continue

        if value:
            fields[key] = _parse_scalar(value)
            current_list_key = None
        else:
            fields[key] = []
            current_list_key = key

    if root_kind is None or root_name is None:
        raise DSLParseError("empty AEIC-DSL program")
    return AEICProgram(kind=root_kind, name=root_name, fields=fields)


def type_check_program(program: AEICProgram) -> None:
    """Check the minimal v0.1 type contract for an AEIC-DSL block."""
    if program.kind == "channel":
        required = CHANNEL_REQUIRED_FIELDS
        list_fields = ("artifact", "target", "failures")
        scalar_fields = ("coupling", "recoupling")
    elif program.kind == "regime":
        required = REGIME_REQUIRED_FIELDS
        list_fields = ("effects",)
        scalar_fields = ()
    elif program.kind == "benchmark":
        required = BENCHMARK_REQUIRED_FIELDS
        list_fields = ("inputs", "outputs")
        scalar_fields = ()
    elif program.kind == "platform":
        required = PLATFORM_REQUIRED_FIELDS
        list_fields = ()
        scalar_fields = PLATFORM_REQUIRED_FIELDS
    else:
        raise DSLTypeError(f"unknown AEIC-DSL block kind: {program.kind!r}")

    missing = [field for field in required if field not in program.fields]
    if missing:
        raise DSLTypeError(f"{program.kind} {program.name!r} missing required fields: {missing}")

    for field in list_fields:
        if field in program.fields and not isinstance(program.fields[field], list):
            raise DSLTypeError(f"{field!r} must be a list")
        if field in program.fields and len(program.fields[field]) == 0:
            raise DSLTypeError(f"{field!r} must not be empty")

    for field in scalar_fields:
        if field in program.fields and isinstance(program.fields[field], list):
            raise DSLTypeError(f"{field!r} must be a scalar")

    if program.kind == "channel":
        unknown = [failure for failure in program.fields["failures"] if failure not in FAILURE_MODE_MAP]
        if unknown:
            raise DSLTypeError(f"unknown failure modes: {unknown}")


def compile_channel(program: AEICProgram) -> dict[str, Any]:
    """Compile a well-typed channel block to runtime objects."""
    if program.kind != "channel":
        raise DSLTypeError("compile_channel requires a channel program")
    type_check_program(program)
    slug = _slug(program.name)
    failure_modes = [FAILURE_MODE_MAP[failure] for failure in program.fields["failures"]]
    compiler = program.fields.get("compiler", f"ArtifactCompiler_{slug}")
    verifier = program.fields.get("verifier", [])
    if isinstance(verifier, str):
        verifier = [verifier]

    return {
        "channel": program.name,
        "artifact": list(program.fields["artifact"]),
        "target": list(program.fields["target"]),
        "runtime_objects": {
            "compiler": compiler,
            "coupling": program.fields["coupling"],
            "recoupling": program.fields["recoupling"],
            "integrity": f"I_tilde_{slug}",
            "verification_kernel": f"K_{slug}",
        },
        "verifier": verifier,
        "failure_modes": failure_modes,
        "source_failures": list(program.fields["failures"]),
    }


def compile_regime(program: AEICProgram) -> dict[str, Any]:
    """Compile a regime block to an operator binding."""
    if program.kind != "regime":
        raise DSLTypeError("compile_regime requires a regime program")
    type_check_program(program)
    return {
        "regime": program.name,
        "operator": f"r_{_slug(program.name)}",
        "effects": list(program.fields["effects"]),
    }


def compile_benchmark(program: AEICProgram) -> dict[str, Any]:
    """Compile a benchmark block to an executable benchmark contract."""
    if program.kind != "benchmark":
        raise DSLTypeError("compile_benchmark requires a benchmark program")
    type_check_program(program)
    return {
        "benchmark": program.name,
        "inputs": list(program.fields["inputs"]),
        "outputs": list(program.fields["outputs"]),
        "primary_output": program.fields["primary_output"],
        "runtime_target": program.fields["runtime_target"],
        "synthetic_status": bool(program.fields["synthetic_status"]),
    }


def compile_platform(program: AEICProgram) -> dict[str, Any]:
    """Compile a platform block to PCI-relevant runtime bindings."""
    if program.kind != "platform":
        raise DSLTypeError("compile_platform requires a platform program")
    type_check_program(program)
    return {
        "platform": program.name,
        "controls": {
            "generation": program.fields["generation_control"],
            "verification": program.fields["verification_control"],
            "ranking": program.fields["ranking_control"],
            "credentialing": program.fields["credentialing_control"],
        },
        "index": "PCI",
    }


def compile_program(program_or_text: AEICProgram | str) -> dict[str, Any]:
    """Compile one AEIC-DSL block to its runtime representation."""
    program = parse_aeic_dsl(program_or_text) if isinstance(program_or_text, str) else program_or_text
    if program.kind == "channel":
        return compile_channel(program)
    if program.kind == "regime":
        return compile_regime(program)
    if program.kind == "benchmark":
        return compile_benchmark(program)
    if program.kind == "platform":
        return compile_platform(program)
    raise DSLTypeError(f"unknown AEIC-DSL kind: {program.kind!r}")
