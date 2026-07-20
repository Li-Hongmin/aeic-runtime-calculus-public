import subprocess
import sys


def test_manuscript_runtime_sync_checker_passes_after_full_stack_run(tmp_path):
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
            "scripts/check_manuscript_runtime_sync.py",
            "--output-dir",
            str(tmp_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "manuscript/runtime sync passed" in completed.stdout
