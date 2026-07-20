import subprocess
import sys


def test_plotting_script_writes_expected_exports(tmp_path):
    output_dir = tmp_path / "results"
    figure_dir = tmp_path / "figures"

    run_cmd = [
        sys.executable,
        "scripts/run_aeic_simulation.py",
        "--horizon",
        "8",
        "--dt",
        "0.5",
        "--output-dir",
        str(output_dir),
    ]
    plot_cmd = [
        sys.executable,
        "scripts/plot_aeic_figures.py",
        "--input",
        str(output_dir / "aeic_scenarios.csv"),
        "--summary",
        str(output_dir / "aeic_summary.json"),
        "--worlds",
        str(output_dir / "aeic_worlds.csv"),
        "--archetypes",
        str(output_dir / "aeic_archetype_scenarios.csv"),
        "--output-dir",
        str(figure_dir),
        "--heatmap-output",
        str(output_dir / "aeic_heatmap.csv"),
        "--heatmap-grid",
        "4",
    ]

    run_completed = subprocess.run(run_cmd, check=False, capture_output=True, text=True)
    assert run_completed.returncode == 0, run_completed.stderr

    plot_completed = subprocess.run(plot_cmd, check=False, capture_output=True, text=True)
    assert plot_completed.returncode == 0, plot_completed.stderr

    for stem in ("aeic_trajectories", "aeic_collapse_heatmap"):
        for suffix in ("svg", "pdf", "png", "tiff"):
            path = figure_dir / f"{stem}.{suffix}"
            assert path.exists(), path
            assert path.stat().st_size > 1000, path

    for suffix in ("svg", "pdf", "png", "tiff"):
        path = figure_dir / f"aeic_worlds.{suffix}"
        assert path.exists(), path
        assert path.stat().st_size > 1000, path

    for suffix in ("svg", "pdf", "png", "tiff"):
        path = figure_dir / f"aeic_regime_archetypes.{suffix}"
        assert path.exists(), path
        assert path.stat().st_size > 1000, path

    svg_text = (figure_dir / "aeic_trajectories.svg").read_text()
    assert "<text" in svg_text
    assert (output_dir / "aeic_heatmap.csv").exists()
