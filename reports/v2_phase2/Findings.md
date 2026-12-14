# Phase 2 findings · sampling robustness

The comparison covers four selected objects, three placements and three seeds. Twelve measurements came from frozen V1 seed 4540; 24 new fits used seeds 4541 and 4542. Each used the original full distance-modulated MoE at K=32. The endpoint is overall MAE on the same 8,192 formal queries per mesh.

## Paired differences in overall MAE

Each cell subtracts the comparator MAE from curvature-weighted FPS MAE. Positive values indicate deterioration. Standard deviations are sample SDs across the three paired differences.

| Mesh | Comparator | 4540 · historical | 4541 · new | 4542 · new | Mean ± SD |
|---|---|---|---|---|---|
| Tube | FPS | +0.00477 | -0.00259 | +0.00149 | +0.00122 ± 0.00369 |
| Tube | Random | +0.00407 | +0.00134 | +0.00258 | +0.00266 ± 0.00137 |
| Servo plate | FPS | +0.00011 | -0.00008 | +0.00014 | +0.00005 ± 0.00012 |
| Servo plate | Random | +0.00032 | -0.00023 | -0.00064 | -0.00019 ± 0.00048 |
| Chair | FPS | -0.00045 | +0.00078 | -0.00107 | -0.00025 ± 0.00095 |
| Chair | Random | -0.00338 | -0.00107 | +0.00155 | -0.00097 ± 0.00247 |
| Vessel | FPS | -0.00297 | -0.00204 | +0.00074 | -0.00142 ± 0.00193 |
| Vessel | Random | -0.00549 | -0.00211 | -0.00151 | -0.00303 ± 0.00215 |

![Paired differences across seeds](paired_differences.png)

## Tube · direction versus magnitude

The tube was chosen after its historical deterioration was observed. Relative to ordinary FPS, curvature weighting increased MAE at seed 4540 by 0.00477 (+39.9%). Among the two new seeds, the deterioration direction recurred in 1/2. For 4541 the difference was -0.00259 (-17.2%), and for 4542 it was +0.00149 (+12.5%). Percent differences use that seed's FPS MAE as denominator.

At seed 4540, Phase 1 found 19/32 curvature-weighted anchors and 8/32 FPS anchors in the upper dispersion decile. Opposing normals occurred frequently in those neighborhoods, while the spatial correlation between coverage change and surface-error change was −0.066. Those measurements characterize the historical fit pair. The new seeds vary the entire placement-and-training pipeline, so their MAEs cannot identify a geometric cause. [Original diagnostic panels](../v2_phase1/tube_comparison.png)

## Method levels and ordering

| Mesh | Random MAE ± SD | FPS MAE ± SD | Curvature FPS MAE ± SD |
|---|---|---|---|
| Tube | 0.01156 ± 0.00098 | 0.01300 ± 0.00180 | 0.01422 ± 0.00224 |
| Servo plate | 0.01096 ± 0.00065 | 0.01073 ± 0.00023 | 0.01078 ± 0.00017 |
| Chair | 0.01745 ± 0.00262 | 0.01673 ± 0.00101 | 0.01649 ± 0.00018 |
| Vessel | 0.01475 ± 0.00173 | 0.01314 ± 0.00159 | 0.01172 ± 0.00042 |

| Mesh | 4540 · lowest to highest | 4541 | 4542 |
|---|---|---|---|
| Tube | FPS < Random < Curvature FPS | Random < Curvature FPS < FPS | Random < FPS < Curvature FPS |
| Servo plate | Random < FPS < Curvature FPS | Curvature FPS < FPS < Random | FPS < Curvature FPS < Random |
| Chair | Curvature FPS < FPS < Random | FPS < Curvature FPS < Random | Random < Curvature FPS < FPS |
| Vessel | Curvature FPS < FPS < Random | Curvature FPS < FPS < Random | FPS < Curvature FPS < Random |

Curvature FPS and ordinary FPS exchanged rank across seeds on every object. Relative to random sampling, curvature FPS had higher MAE on the tube in all three seeds and lower MAE on the vessel in all three. On the servo plate the absolute curvature–FPS difference stayed below 0.00015 in every seed, despite its sign changing. On the chair all three methods took first place once. The winner count and the practical size of a difference therefore convey different information.

![Individual method MAEs by seed](method_rankings.png)

## Verification and interpretation

All 24 new runs reached 10,000 steps and all 36 records passed checkpoint, validation-schedule and query checks. 36/36 had a reconstructed zero surface. New fits accumulated 18.52 training-loop minutes. Training runtime includes optimizer updates, checkpointing and validation within the measured training loop; preprocessing and reconstruction are separate recorded stages.

Per-mesh data identities, original study caches, fixed holdout seed 120315, and holdout byte hashes were checked. Validation MAE, overall and near-surface holdout MAE were reproduced from the best weights. Chamfer was independently recomputed from exported surfaces with the V1 streams 4551 and 4552. Anchor indices were regenerated. Within each seed and mesh the reconstructed trainable initialization and saved final minibatch RNG state matched across all three placements; both FPS variants had the same first anchor.

The historical outcome informed the tube choice. The other objects provide geometric contrast and existing study roles. Three seeds and four selected objects support descriptive comparisons within this set. Changes across seeds include placement, optimization initialization and minibatch order.

The [individual records](matched_results.csv) retain checkpoint paths, provenance, runtime, metrics, coverage and reconstruction status. The [per-method means and sample SDs](method_summary.csv), [individual paired contrasts](paired_differences.csv), [paired summaries](paired_summary.csv), and [within-seed ranks](rankings.csv) use unrounded measurements. The [protocol](Protocol.md) and [reproduction guide](../../REPRODUCIBILITY.md) give the frozen settings and reproduction commands.
