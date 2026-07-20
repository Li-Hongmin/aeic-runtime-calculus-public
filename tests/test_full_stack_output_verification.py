import json
import subprocess
import sys


def test_full_stack_comparator_accepts_reproduced_outputs(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "scripts/run_aeic_full_stack.py",
            "configs/aeic_full_runtime.yaml",
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
    )

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/verify_full_stack_outputs.py",
            str(tmp_path),
            "--reference",
            "outputs/full_stack",
            "--tolerance",
            "1e-12",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "FULL-STACK OUTPUT VERIFICATION: PASS" in completed.stdout


def test_full_stack_comparator_rejects_material_numeric_drift(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "scripts/run_aeic_full_stack.py",
            "configs/aeic_full_runtime.yaml",
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
    )
    report_path = tmp_path / "simulation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["final_integrity"] += 1e-4
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/verify_full_stack_outputs.py",
            str(tmp_path),
            "--reference",
            "outputs/full_stack",
            "--tolerance",
            "1e-12",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "simulation_report.json.final_integrity" in completed.stderr
