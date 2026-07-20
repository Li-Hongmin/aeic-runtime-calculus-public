import json
import subprocess
import sys

import pandas as pd

from aeic.benchmarks import BENCHMARK_GENERATORS, BENCHMARK_REQUIRED_COLUMNS, validate_benchmark_frame


def test_each_benchmark_generator_satisfies_column_contract():
    for name, generator in BENCHMARK_GENERATORS.items():
        frame = generator()
        validate_benchmark_frame(name, frame)
        assert BENCHMARK_REQUIRED_COLUMNS[name].issubset(frame.columns)
        assert len(frame) > 10


def test_generate_aeic_benchmarks_script_writes_all_datasets(tmp_path):
    completed = subprocess.run(
        [sys.executable, "scripts/generate_aeic_benchmarks.py", "--output-dir", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    summary_path = tmp_path / "aeic_bench_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert set(summary) == set(BENCHMARK_GENERATORS)
    for name in BENCHMARK_GENERATORS:
        csv_path = tmp_path / name / "synthetic.csv"
        assert csv_path.exists()
        frame = pd.read_csv(csv_path)
        assert BENCHMARK_REQUIRED_COLUMNS[name].issubset(frame.columns)
