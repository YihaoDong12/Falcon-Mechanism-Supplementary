# Reproducibility archive

This archive separates three evidence levels: the original manuscript-run event, the completed periodic-L6 extension, and a separate independently audited seed-20260888 cold start.

## Original manuscript-run event

The root `model/` and `data/` directories contain the analytical mechanism, optimization contract, biological target, selected event vector, paired trajectories, bounds, and within-run histories reported in the updated manuscript.

- Runtime: `12.00 h`
- Candidate evaluations: `4,669,502`
- Candidates passing every sampled-phase check: `1,149,359` (`24.61%`)
- Rejected candidates: `3,520,143`
- Main CMA-ES / backtracking feasibility: `34.84% / 16.90%`
- Split-probe / internal-SQP feasibility: `84.99% / 98.64%`
- Accepted SQP call-level reduction: `114.84 mm` accumulated across distinct regional starts
- Lowest archived candidate: evaluation `1,074,004`, SQP refinement round `18`
- Tip / Wrist / coupled RMSE: `45.43 / 45.56 / 45.49 mm`
- Maximum independent replay difference: `6.82e-13`

The evidence is event-level. The original launcher recorded a failed status without an exit code and did not complete run-level finalization. Therefore, the archive does not claim an original-run final checkpoint or final-checkpoint hash.

### Root contents

- `model/fourbar3d_python.py`: analytical three-dimensional closed-loop mechanism.
- `model/fourbar_optimization.py`: optimization problem, bounds, feasibility checks, and paired objective.
- `data/optimization_input.json`: frozen 54-independent-variable input contract.
- `data/target_source_workbook.xlsx`: source workbook and initialization record.
- `data/target_initialized_equal_arc_76_mm.csv`: initialized 76-phase cross-view design reference.
- `data/final_variables_and_bounds.csv`: verified event variables and bounds.
- `data/inverse_rotated_strict_trajectories.csv`: design-reference and generated wrist/wingtip trajectories.
- `data/cma_generations.csv`: archived generation-level candidate and incumbent statistics.
- `data/partition_splits.csv`: archived sensitivity-partition history.
- `data/slsqp_calls.csv`: archived SQP call history.
- `data/sha256_manifest.json`: hashes for the frozen root exports.

The contract's historical `same_time` wording denotes retained wrist-tip index pairing on one normalized phase coordinate. It is not evidence of hardware synchronization, a common camera exposure instant, or metric stereo reconstruction.

## Periodic-L6 extension

`l6_extension/` contains the enlarged design-space model, input, selected candidate, phasewise replay, five-link screen, video-generation code, and independent replay audit. Joint reoptimization reduced Tip / Wrist / coupled RMSE to `39.04 / 39.60 / 39.32 mm`, a coupled reduction of `6.17 mm` (`13.56%`). The improvement belongs to the enlarged design space and is not an isolated causal effect of L6.

## Historical independent cold start

`cold_start_12h_seed20260888/` is retained for provenance. Its terminal Tip / Wrist / coupled RMSE was `46.55 / 47.76 / 47.16 mm`, with a terminal formal score of `47.824 mm`. This run is supplementary evidence and is not substituted for the manuscript event.

## Evidence boundary

Checkpoint replay is deterministic and hash-verifiable, whereas a fresh parallel stochastic search may diverge with hardware, operating system, numerical libraries, or process scheduling. The archive supports the reported sampled-phase kinematic results; it does not establish global optimality, between-sample collision freedom, structural adequacy, actuator performance, aerodynamics, or free flight.
