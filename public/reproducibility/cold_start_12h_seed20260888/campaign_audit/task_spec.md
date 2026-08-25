# Additional strict no-anchor cold-start run

- Purpose: independently test the manuscript main-line 54-dimensional optimization with a seed not used by the paper record.
- Seed: `20260888`.
- Budget: 720 minutes, matching the manuscript run.
- Cold-start rule: no checkpoint, historical design, population, covariance, partition tree, or optimizer state may enter the run.
- Only intentional optimizer difference from the manuscript replication package: random seed.
- Model SHA256: `04B37250D57CBB7CA38A437D5D3898D17544556F1F059B40A5C8CEAB97491990`.
- Optimizer SHA256: `CB66F6F50F0AA958E07C983955A36CB7979262692FF88163C813049BEA256F18`.
- Input contract SHA256: `F2850EADA9582F301F0510FCBCEF0704C3A2699E068BC4F61CDF9AA0ACBDD989`.
- Design: 55 stored coordinates, 54 independent variables, derived `B_Z_C3c`.
- Contract: strict coupled 6D equal-arc same-index correspondence; periodic `L3` and `L8`; shared pose with all rotation bounds `[-0.25, 0.25]` rad.
- Primary agreement test: recover a replayable feasible basin with balanced Tip/Wrist error and the same residual-limitation interpretation; numerical RMSE is compared with seed variability and equal budget, not required to be bit-identical.
