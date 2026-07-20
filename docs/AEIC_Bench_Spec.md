# AEIC-Bench v0.2.1 Specification

AEIC-Bench is a synthetic benchmark suite for testing runtime-calculus
contracts before empirical calibration.

## Benchmarks

| Benchmark | Inputs | Outputs | Contract |
|---|---|---|
| Education Coupling | WrittenScore, OralReconstruction, ErrorDetection, Transfer, AIUsage | rho_edu, I_tilde_edu | `benchmarks/contracts/education_coupling.contract.yaml` |
| Verification Queue | ArrivalRate, ServiceRate, ReviewDelay, CorrectionDelay | rho_Q, QueueInstability | `benchmarks/contracts/verification_queue.contract.yaml` |
| Career Proxy | CVLength, Publications, Citations, LiveProblemSolving, LaterDiscovery | CVI, I(CV;Ability) | `benchmarks/contracts/career_proxy.contract.yaml` |
| Platform Capture | GenerationControl, VerificationControl, RankingControl, CredentialingControl, Dependency | PCI | `benchmarks/contracts/platform_capture.contract.yaml` |
| Corpus Hygiene | K_T, K_F, K_U_labeled, K_U_unlabeled, K_O | R_K | `benchmarks/contracts/corpus_hygiene.contract.yaml` |
| Failure Propagation | z_edu, z_corpus, z_review, z_career | R_AEIC | `benchmarks/contracts/failure_propagation.contract.yaml` |

## Current Data Status

All v0.2.1 datasets are synthetic. They are used to validate parser, metric,
calibration, report, and plotting contracts. They are not empirical claims.

Each benchmark report entry must include:

- `benchmark_name`
- `rows`
- `primary_output`
- `runtime_target`
- `synthetic_status`

## Generation

```sh
python3 scripts/generate_aeic_benchmarks.py --output-dir benchmarks
```

## Full-Stack Report

```sh
uv run --frozen python scripts/run_aeic_full_stack.py \
  configs/aeic_full_runtime.yaml \
  --output-dir outputs/full_stack
```
