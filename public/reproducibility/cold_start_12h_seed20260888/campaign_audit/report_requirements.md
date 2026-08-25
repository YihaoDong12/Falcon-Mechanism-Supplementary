# Final report requirements

After a normal optimizer exit, independently recompute the final design from the frozen model, target, and final vector. Report Tip, Wrist, combined RMSE, p64 bottleneck score, stutter penalty, raw periodic C1 seam ratios, shared pose, evaluation count, constraint status, and all input/output SHA256 hashes.

Compare the result with archived C1 (58.52224562289808 mm combined) as a statistical replication only. Do not claim deterministic equality because the seed differs. Clearly state whether both Tip and Wrist are strictly below 25 mm.

The report and complete hash manifest belong in `02_outputs`. Never inspect a live checkpoint while the optimizer is running. After normal exit, first confirm the launcher, optimizer, and workers have all stopped and take two separated stable file snapshots before opening the final checkpoint.
