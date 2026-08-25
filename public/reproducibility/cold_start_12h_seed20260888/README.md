# Original 55/54 model cold-start reproduction package

This package contains the frozen model and optimizer, the exact formal input contract, all target inputs, a 720-minute seed-20260888 launcher with no checkpoint argument, terminal and lowest-recorded parameters, and independent replay evidence.

Run `powershell -ExecutionPolicy Bypass -File .\run_cold_start_12h.ps1`. Set `FOURBAR_PYTHON` to override the default Python executable. Different seeds or hardware may follow different paths; compare the final metric regime rather than demanding identical evaluations.

## Verified independent run

- Seed: `20260888`
- Duration: `720` minutes
- Workers: `8`
- Search scope: `all`
- Start checkpoint: empty
- Transferred design coordinates: `0`
- Terminal Tip/Wrist/combined RMSE: `46.55424091900677 / 47.75784588717270 / 47.15988332962595 mm`
- Terminal formal score: `47.82403217015845 mm`
- Lowest valid recorded formal score: `47.80263765778889 mm`
- Original-report Tip/Wrist/combined RMSE: `45.42783052714538 / 45.55794661256254 / 45.49293508862744 mm`
- Original-report formal score: `45.812605455199936 mm`

The independent run reproduces the same approximately `45-48 mm` result regime, but it does not reproduce an identical stochastic path or parameter vector. Neither run has Tip and Wrist simultaneously below `25 mm`.
