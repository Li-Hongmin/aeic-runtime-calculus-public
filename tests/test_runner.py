import json
import subprocess
import sys

import pandas as pd


def test_runner_writes_csv_and_summary_json(tmp_path):
    output_dir = tmp_path / "results"
    cmd = [
        sys.executable,
        "scripts/run_aeic_simulation.py",
        "--horizon",
        "6",
        "--dt",
        "0.5",
        "--output-dir",
        str(output_dir),
    ]

    completed = subprocess.run(cmd, check=False, capture_output=True, text=True)

    assert completed.returncode == 0, completed.stderr
    csv_path = output_dir / "aeic_scenarios.csv"
    json_path = output_dir / "aeic_summary.json"
    tex_path = output_dir / "aeic_summary_table.tex"
    worlds_path = output_dir / "aeic_worlds.csv"
    worlds_json_path = output_dir / "aeic_world_summary.json"
    archetype_path = output_dir / "aeic_archetype_scenarios.csv"
    archetype_summary_path = output_dir / "aeic_archetype_summary.csv"
    archetype_json_path = output_dir / "aeic_archetype_summary.json"
    archetype_tex_path = output_dir / "aeic_archetype_summary_table.tex"
    assert csv_path.exists()
    assert json_path.exists()
    assert tex_path.exists()
    assert worlds_path.exists()
    assert worlds_json_path.exists()
    assert archetype_path.exists()
    assert archetype_summary_path.exists()
    assert archetype_json_path.exists()
    assert archetype_tex_path.exists()

    frame = pd.read_csv(csv_path)
    worlds = pd.read_csv(worlds_path)
    archetypes = pd.read_csv(archetype_path)
    summary = json.loads(json_path.read_text())
    worlds_summary = json.loads(worlds_json_path.read_text())
    archetype_summary = json.loads(archetype_json_path.read_text())
    table_text = tex_path.read_text()
    assert set(frame["scenario"].unique()) == {
        "controlled",
        "baseline",
        "artifact_flood",
        "education_collapse",
        "certified",
    }
    assert "artifact_flood" in summary
    assert "collapse_time" in summary["artifact_flood"]
    assert "artifact\\_flood" in table_text
    assert "synthetic_threshold_fraction" in worlds_summary
    assert {"world_id", "dominant_pathway", "recoupling_capacity"}.issubset(worlds.columns)
    assert {"HIGH_GROWTH", "COORD_SCALE", "VALIDATION", "AUTON_SCI", "CONTROL", "ACCESS", "PLATFORM"}.issubset(set(archetypes["code"]))
    assert "PLATFORM" in archetype_summary
    assert "High-growth / low-recoupling" in archetype_tex_path.read_text()
