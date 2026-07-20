import subprocess
import sys

from aeic.graphs import GRAPH_SPECS, write_graph_artifacts


def test_write_graph_artifacts_creates_dot_and_png(tmp_path):
    outputs = write_graph_artifacts(tmp_path)

    assert set(outputs) == set(GRAPH_SPECS)
    for paths in outputs.values():
        dot = tmp_path / paths["dot"].split("/")[-1]
        png = tmp_path / paths["png"].split("/")[-1]
        assert dot.exists()
        assert png.exists()
        assert "digraph" in dot.read_text(encoding="utf-8")
        assert png.stat().st_size > 1000


def test_generate_aeic_graphs_script_writes_expected_graphs(tmp_path):
    completed = subprocess.run(
        [sys.executable, "scripts/generate_aeic_graphs.py", "--output-dir", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    for name in GRAPH_SPECS:
        assert (tmp_path / f"{name}.dot").exists()
        assert (tmp_path / f"{name}.png").exists()
