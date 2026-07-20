"""Graph emitters for AEIC v0.1 stabilization artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


CONCEPT_DEPENDENCY_EDGES = (
    ("CheapArtifactGeneration", "ProxyDecoupling"),
    ("ProxyDecoupling", "ObservabilityCollapse"),
    ("ObservabilityCollapse", "SignalCollapse"),
    ("ProxyDecoupling", "GoodhartField"),
    ("GoodhartField", "CouplingErosion"),
    ("CouplingErosion", "SignalCollapse"),
    ("EducationTargetCollapse", "ExpertiseDecline"),
    ("ExpertiseDecline", "VerificationQueueInstability"),
    ("VerificationQueueInstability", "CorpusAutotoxicity"),
    ("CorpusAutotoxicity", "EducationTargetCollapse"),
    ("PlatformCapture", "PlatformGoodhartField"),
    ("PlatformGoodhartField", "ResponsibilityMismatch"),
    ("ResponsibilityMismatch", "LegitimacyCollapse"),
)

FAILURE_ALGEBRA_EDGES = (
    ("FM-1 ProxyDecoupling", "FM-5 CareerProxyCorruption"),
    ("FM-2 TargetDrift", "FM-5 CareerProxyCorruption"),
    ("FM-3 VerificationOverload", "FM-9 LegitimacyCollapse"),
    ("FM-4 CorpusAutotoxicity", "FM-9 LegitimacyCollapse"),
    ("FM-7 PlatformCapture", "LegacyInstitutionBypass"),
    ("FM-10 ResponsibilityMismatch", "LegacyInstitutionBypass"),
    ("FM-6 GoodhartErosion", "FM-1+ ProxyDecoupling"),
)

RUNTIME_COMPONENT_EDGES = (
    ("AEIC-DSL", "Compile"),
    ("Compile", "Channels"),
    ("Compile", "Compilers"),
    ("Compile", "Kernels"),
    ("Compile", "FailureDetectors"),
    ("Channels", "RuntimeStep"),
    ("Compilers", "RuntimeStep"),
    ("Kernels", "RuntimeStep"),
    ("Memory", "RuntimeStep"),
    ("Operators", "RuntimeStep"),
    ("RuntimeStep", "FailureDetection"),
    ("FailureDetection", "Benchmarks"),
    ("RuntimeStep", "WorldSimulation"),
)

MOTHER_MAP_EDGES = (
    ("AEIC Runtime Calculus", "Theory Core"),
    ("Theory Core", "Proxy Transition"),
    ("Theory Core", "Recoupling Scarcity"),
    ("Theory Core", "Observability Collapse"),
    ("Theory Core", "Rate-Distortion Certification"),
    ("Theory Core", "Multiplex Collapse"),
    ("AEIC Runtime Calculus", "Runtime Stack"),
    ("Runtime Stack", "DSL"),
    ("Runtime Stack", "Compiler"),
    ("Runtime Stack", "Step Function"),
    ("Runtime Stack", "Failure Algebra"),
    ("AEIC Runtime Calculus", "Benchmarks"),
    ("Benchmarks", "Education Coupling"),
    ("Benchmarks", "Verification Queue"),
    ("Benchmarks", "Career Proxy"),
    ("Benchmarks", "Platform Capture"),
    ("AEIC Runtime Calculus", "Simulators"),
    ("Simulators", "Scenario Simulator"),
    ("Simulators", "Academic Futures Simulator"),
    ("Simulators", "World Academic Futures Simulator"),
    ("AEIC Runtime Calculus", "Derivative Manuscripts"),
    ("Derivative Manuscripts", "Full Runtime Calculus"),
    ("Derivative Manuscripts", "Mathematical Core"),
    ("Derivative Manuscripts", "Empirical Calibration"),
)


GRAPH_SPECS = {
    "concept_dependency_graph": CONCEPT_DEPENDENCY_EDGES,
    "failure_algebra_graph": FAILURE_ALGEBRA_EDGES,
    "runtime_component_graph": RUNTIME_COMPONENT_EDGES,
    "aeic_mother_map": MOTHER_MAP_EDGES,
}


def write_dot(edges: tuple[tuple[str, str], ...], path: str | Path, *, graph_name: str) -> None:
    lines = [f"digraph {graph_name} {{", "  rankdir=LR;"]
    for source, target in edges:
        lines.append(f'  "{source}" -> "{target}";')
    lines.append("}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _draw_png(edges: tuple[tuple[str, str], ...], path: str | Path, *, title: str) -> None:
    nodes = sorted({node for edge in edges for node in edge})
    theta = np.linspace(0.0, 2.0 * np.pi, len(nodes), endpoint=False)
    positions = {
        node: np.array([np.cos(angle), np.sin(angle)])
        for node, angle in zip(nodes, theta, strict=True)
    }

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_title(title, fontsize=14)
    ax.axis("off")
    for source, target in edges:
        start = positions[source]
        end = positions[target]
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#52606d", "shrinkA": 18, "shrinkB": 18},
        )
    for node, pos in positions.items():
        ax.scatter([pos[0]], [pos[1]], s=620, color="#e9f0f7", edgecolor="#1f3a5f", zorder=3)
        ax.text(pos[0], pos[1], node, ha="center", va="center", fontsize=8, wrap=True, zorder=4)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.25, 1.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_graph_artifacts(output_dir: str | Path) -> dict[str, dict[str, str]]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, dict[str, str]] = {}
    for name, edges in GRAPH_SPECS.items():
        dot_path = root / f"{name}.dot"
        png_path = root / f"{name}.png"
        write_dot(edges, dot_path, graph_name=name)
        _draw_png(edges, png_path, title=name.replace("_", " ").title())
        outputs[name] = {"dot": str(dot_path), "png": str(png_path)}
    return outputs
