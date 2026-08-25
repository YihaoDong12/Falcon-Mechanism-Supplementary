$ErrorActionPreference = "Stop"
$Package = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:FOURBAR_PYTHON) { $env:FOURBAR_PYTHON } else { "C:\Python314\python.exe" }
$Output = Join-Path $Package "reproduction_runs\seed20260888_12h"
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$Args = @(
  (Join-Path $Package "model\formal_initialized_equal_arc_v3\fourbar_optimization.py"),
  "--task", "optimize", "--output-dir", $Output,
  "--input-contract", (Join-Path $Package "input\fourbar_initialized_equal_arc_optimization_input_v2.json"),
  "--target-initialized-csv", (Join-Path $Package "input\Length_normalized_target_initialized_equal_arc_76_mm.csv"),
  "--target-initialization-metadata", (Join-Path $Package "input\Length_normalized_target_initialized_equal_arc_76_metadata.json"),
  "--minutes", "720", "--seed", "20260888", "--max-rounds", "10000", "--max-evaluations", "100000000",
  "--workers", "8", "--parallel-backend", "process", "--popsize", "192", "--generations-per-region", "10", "--regions-per-round", "12",
  "--sigma0", "0.040", "--max-depth", "16", "--split-every-rounds", "1", "--splits-per-event", "12", "--exploration", "0.55",
  "--sqp-maxiter", "600", "--sqp-ftol", "1e-7", "--sqp-trigger-rmse-mm", "140", "--sqp-interval-rounds", "1", "--sqp-active-dimensions", "54",
  "--sqp-fd-step", "0.0005", "--sqp-trust-radius", "0.035", "--refinement-method", "slsqp",
  "--cma-elite-fraction", "0.35", "--cma-covariance-learning-rate", "0.18", "--cma-variance-floor", "1e-8",
  "--cma-sigma-min", "0.00025", "--cma-sigma-max", "0.18", "--cma-sigma-no-valid-factor", "0.65", "--cma-sigma-expand-factor", "1.12", "--cma-sigma-default-factor", "1.00",
  "--cma-low-valid-fraction", "0.12", "--cma-high-valid-fraction", "0.45", "--cma-use-evolution-paths",
  "--cma-restart-mode", "outer_round_baseline", "--cma-stagnation-generations", "12", "--cma-restart-sigma-factor", "2.0", "--cma-outer-stagnation-rounds", "3",
  "--cma-outer-min-improvement-mm", "0.15", "--cma-outer-min-improvement-fraction", "0.0015", "--cma-boundary-trigger-fraction", "0.03", "--cma-boundary-stagnation-rounds", "2",
  "--cma-boundary-restart-center-blend", "0.40", "--cma-restart-growth-factor", "1.35", "--cma-restart-factor-max", "4.0",
  "--cma-local-block-fraction", "0.18", "--cma-global-injection-fraction", "0.15", "--cma-boundary-injection-fraction", "0.08",
  "--initial-pool-size", "1024", "--initial-pool-max-proposals", "24000", "--initial-pool-min-distance", "0.006",
  "--minimum-samples-before-split", "240", "--minimum-leaf-evaluations", "160", "--sensitivity-min-region-width", "0.018",
  "--sensitivity-probe-step", "0.020", "--sensitivity-probe-width-fraction", "0.35", "--split-guard-fraction", "0.06",
  "--objective-mode", "initialized_equal_arc_bottleneck_p64_with_stutter", "--target-rmse-mm", "25",
  "--target-pose-mode", "shared_rotation_translation6", "--single-stage", "--search-scope", "all",
  "--periodic-length-mode", "l3_l8_periodic3_l5_fixed_l32_derived", "--b-curve-mode", "fourier_z3_c0", "--static-bound-mode", "broad_all54_20260802",
  "--prefix", "cold_no_anchor_pm0p25_strict_12h_seed20260888"
)
& $Python @Args
exit $LASTEXITCODE
