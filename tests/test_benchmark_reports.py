from aeic.bench import run_benchmark_suite


def test_benchmark_report_entries_have_runtime_contract_fields(tmp_path):
    report = run_benchmark_suite(output_dir=tmp_path)

    for name, metrics in report.items():
        assert metrics["benchmark_name"] == name
        assert isinstance(metrics["rows"], int)
        assert metrics["primary_output"]
        assert metrics["runtime_target"]
        assert metrics["synthetic_status"] is True
