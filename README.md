# AEIC Runtime Calculus

Public reproducibility companion for *Academic Collapse Does Not Happen All at
Once* by Hongmin Li.

AEIC is a conditional formal and executable framework for studying how
artifact production, verification capacity, education, expertise reproduction,
corpus maintenance, allocation, platform authority, and trust can interact.
The executable layer is a software and mechanism witness. It is not empirical
validation of the framework and does not diagnose any real institution.

## Reproduce the integrated runtime

Install [uv](https://docs.astral.sh/uv/), clone this repository, and run:

```sh
uv sync --frozen --group dev
uv run --frozen python scripts/run_aeic_full_stack.py \
  configs/aeic_full_runtime.yaml \
  --output-dir outputs/full_stack
```

The command executes one declared pipeline:

| Stage | Canonical artifact |
|---|---|
| Runtime configuration | `configs/aeic_full_runtime.yaml` |
| Compiled runtime | `outputs/full_stack/compiled_runtime.json` |
| Type-safety witness | `outputs/full_stack/type_safety_report.json` |
| Failure-algebra closure | `outputs/full_stack/failure_report.json` |
| Synthetic benchmark report | `outputs/full_stack/benchmark_report.json` |
| Configured simulation report | `outputs/full_stack/simulation_report.json` |

Reproducing these artifacts establishes deterministic execution of the
declared software pipeline under the locked environment. It does not establish
the empirical validity of AEIC or authorize a claim about a real university,
country, platform, population, or date.

## Verify the public snapshot

```sh
uv run --frozen pytest -q
uv run --frozen python scripts/check_manuscript_runtime_sync.py
```

The repository includes reference outputs so regenerated JSON structures and
discrete values can be compared exactly, while floating-point values are
compared within `1e-12` across supported operating systems. All benchmark
datasets and simulated worlds are synthetic.

## Repository map

- `aeic/`: runtime, DSL, type-safety, failure algebra, benchmarks, reports,
  and simulators.
- `configs/`: canonical full-runtime configuration.
- `schemas/`: typed JSON contracts.
- `benchmarks/`: six synthetic benchmark fixtures and their contracts.
- `outputs/full_stack/`: canonical integrated-runtime artifacts.
- `results/`: named-scenario, synthetic-world, and archetype outputs.
- `scripts/`: executable entry points for compilation, benchmarks,
  simulation, graphs, and reporting.
- `tests/`: public runtime and reproducibility tests.
- `aeic_runtime_calculus.tex`: article-era formal/runtime source baseline.
- `aeic_runtime_calculus.pdf`: compiled reference PDF for that baseline.

## Public snapshot boundary

This repository is a clean public snapshot derived from the private
prepublication workspace at source commit `43aaaf5`. It intentionally excludes
retail/KDP account records, private audit caches, prompt or conversation logs,
superseded cinematic/comic experiments, draft figures, and the private
repository's historical Git objects.

## Citation

Use `CITATION.cff` or cite the exact archived release/commit used in an
analysis. The monograph, software, and synthetic outputs have distinct
evidentiary roles; citing the software does not turn a synthetic result into an
empirical finding.

## License status

This repository is publicly readable, but no open-source or content-reuse
license has yet been selected. Default copyright therefore applies. Contact the
author before redistribution or reuse beyond what applicable law permits.
