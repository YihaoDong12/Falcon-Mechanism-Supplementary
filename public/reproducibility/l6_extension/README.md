# Periodic-L6 extension

This package supports the periodic-L6 extension reported in the updated manuscript. It is separate from the selected, deterministically replayed 54-variable base candidate at evaluation 1,074,004.

## Contents

- `model/`: analytical and optimization code with support for the periodic L6 law.
- `input/optimization_input.json`: frozen extension input contract.
- `results/best_event.json`: lowest-observed completed L6 candidate.
- `results/phasewise_replay.csv`: phase-resolved design-reference and generated trajectories.
- `results/formal_best_history.csv`: formal incumbent history.
- `results/link_screening_comparison.csv`: equal-budget comparison of the five tested links.
- `results/independent_replay_audit.json`: independent replay checks.
- `results/l6_mechanism_replay.npz`: compact 76-phase node, endpoint, target, link, and L6 arrays used by the three-view replay.
- `code/build_l6_videos.py`: Python source for the time-resolved evidence video and the synchronized orthographic mechanism video.
- `figures/`: editable SVG end frames for both videos.

From the website repository root, rebuild both MP4 files and posters with:

```powershell
py public/reproducibility/l6_extension/code/build_l6_videos.py
```

The three-view video applies one explicitly labelled display-only adjustment:
O-P-Q remains collinear with `OP=PQ`, while `QO` is compacted to 30 mm
(`QP=OP=15 mm`) and S/T are reconstructed along the corresponding W-O/W-P
rays. This adjustment changes only the rendered O/P/S/T positions. It does not
modify the archived replay arrays, optimization model, L6 law, wrist/wingtip
paths, target paths, or reported metrics. Rebuild only this video with
`--only mechanism`.

The completed extension run exited with code 0 and reached wingtip, wrist, and coupled RMSE values of 39.04, 39.60, and 39.32 mm. Its separate audit objective was 39.69 mm, including a 0.306 mm stutter penalty. The optimized L6 law spanned 246.32–247.17 mm, a 0.85 mm peak-to-peak stroke. L5 and L7 finished within 0.10 and 0.08 mm of L6 in the single equal-budget screen, so no statistical ranking is claimed without repeated seeds. Because all coordinates were reoptimized after introducing periodic L6, the reported gain belongs to the enlarged design space and is not an isolated causal effect of L6.
