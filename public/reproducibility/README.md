# Reproducibility archive

This archive separates three evidence levels: the normalized-phase base candidate selected at evaluation 1,074,004, the completed periodic-L6 extension, and a separate independently audited 12-hour no-anchor cold start.

## Contents

- `model/fourbar3d_python.py`: analytical three-dimensional closed-loop mechanism.
- `model/fourbar_optimization.py`: optimization problem, bounds, feasibility checks, and paired objective.
- `data/optimization_input.json`: frozen 54-independent-variable input contract.
- `data/target_source_workbook.xlsx`: source workbook and initialization record.
- `data/target_initialized_equal_arc_76_mm.csv`: initialized 76-phase effective pseudo-three-dimensional design reference.
- `data/final_variables_and_bounds.csv`: selected event variables and bounds.
- `data/inverse_rotated_strict_trajectories.csv`: design-reference and generated wrist/wingtip trajectories.
- `data/cma_generations.csv`: CMA-ES generation history.
- `data/partition_splits.csv`: sensitivity-partition decisions.
- `data/slsqp_calls.csv`: accepted SQP call history (legacy filename retained from the run record).
- `data/sha256_manifest.json`: hashes for the frozen optimization inputs.

Independent event replay reproduced the reported metrics to a maximum absolute difference of `6.82e-13`. The launcher did not complete checkpoint-level finalization; the archive therefore supports the selected event and does not claim a finalized terminal checkpoint or a universal global optimum.

The frozen contract's historical `same_time` wording denotes retained wrist–tip index pairing on one normalized equal-arc phase coordinate; it must not be read as evidence of hardware synchronization, a common camera exposure instant, or metric stereo reconstruction. The archived contract, numerical target coordinates, and published source hashes remain unchanged so that the optimization task remains auditable.

## Complete independent 12-hour cold start

The directory `cold_start_12h_seed20260888/` contains the exact frozen model, optimizer, formal input contract, target source files, a no-checkpoint launcher, terminal and lowest-recorded parameters, independent replay evidence, the Chinese Markdown/PDF report, machine-readable QA, and a complete SHA-256 manifest.

- Formal seed: `20260888`
- Budget: `720` minutes with `8` workers
- Search: all `54` independent variables, no anchor, no transferred design coordinates
- Terminal Tip/Wrist/combined RMSE: `46.55424091900677 / 47.75784588717270 / 47.15988332962595 mm`
- Terminal formal score: `47.82403217015845 mm`
- Lowest valid recorded formal score: `47.80263765778889 mm`
- Original-report Tip/Wrist/combined RMSE: `45.42783052714538 / 45.55794661256254 / 45.49293508862744 mm`
- Original-report formal score: `45.812605455199936 mm`

The independent seed reproduces the original report's approximately `45-48 mm` metric regime. Stochastic evaluations and parameter vectors are not expected to be identical. This run is supplementary evidence rather than an equal-budget optimizer baseline. Tip and Wrist are not simultaneously below `25 mm`, so the target threshold is not claimed.
