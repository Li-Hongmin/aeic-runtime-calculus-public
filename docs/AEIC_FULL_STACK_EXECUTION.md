# AEIC Full-Stack Execution

v0.2 keeps AEIC monolithic. The goal is not to split the project into papers,
but to make the integrated runtime stack executable.

## Canonical Command

```sh
uv run --frozen python scripts/run_aeic_full_stack.py \
  configs/aeic_full_runtime.yaml \
  --output-dir outputs/full_stack
```

## Execution Chain

```text
runtime config
  -> compiled runtime JSON
  -> type-safety report
  -> failure algebra closure
  -> AEIC-Bench report
  -> configured simulation report
  -> LaTeX tables
```

## Expected Outputs

- `compiled_runtime.json`
- `type_safety_report.json`
- `failure_report.json`
- `benchmark_report.json`
- `simulation_report.json`
- `simulation_timeseries.csv`
- `benchmarks/*.csv`
- `latex_tables/benchmark_summary.tex`
- `latex_tables/scenario_summary.tex`
- `latex_tables/failure_rules.tex`

## Boundary

Full-stack execution does not add concepts. It binds existing components into a
single executable path:

```text
DSL -> Compile -> Runtime -> Failure Algebra -> Benchmarks -> Simulator -> Reports
```

Successful execution establishes reproducibility of the declared software
pipeline under the locked environment. It does not establish external
calibration, empirical validity, or a diagnosis of any real institution.
