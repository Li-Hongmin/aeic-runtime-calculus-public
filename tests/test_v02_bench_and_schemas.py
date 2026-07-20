import json
import subprocess
import sys

from aeic.bench import run_benchmark_suite


SCHEMA_FILES = (
    "schemas/aeic_channel.schema.json",
    "schemas/aeic_regime.schema.json",
    "schemas/aeic_platform.schema.json",
    "schemas/aeic_failure.schema.json",
    "schemas/aeic_benchmark.schema.json",
)


def test_schema_files_define_required_runtime_objects():
    for path in SCHEMA_FILES:
        with open(path, encoding="utf-8") as handle:
            schema = json.load(handle)
        assert schema["type"] == "object"
        assert "required" in schema
        assert schema["required"], path


def test_schema_contract_paths_are_declared_in_manuscript():
    manuscript = open("aeic_runtime_calculus.tex", encoding="utf-8").read()

    for path in SCHEMA_FILES:
        assert path in manuscript or path.replace("_", "\\_") in manuscript


def test_benchmark_runner_returns_all_six_reports(tmp_path):
    report = run_benchmark_suite(output_dir=tmp_path)

    assert set(report) == {
        "education_coupling",
        "verification_queue",
        "career_proxy",
        "platform_capture",
        "corpus_hygiene",
        "failure_propagation",
    }
    assert report["verification_queue"]["queue_instability_seen"] is True
    assert (tmp_path / "benchmark_report.json").exists()


def test_run_aeic_bench_script_writes_report(tmp_path):
    completed = subprocess.run(
        [sys.executable, "scripts/run_aeic_bench.py", "--output-dir", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    report_path = tmp_path / "benchmark_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text())
    assert "career_proxy" in report
    assert "mean_CVI" in report["career_proxy"]
