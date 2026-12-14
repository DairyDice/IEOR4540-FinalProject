# Frozen Global PE-MoE (M2) across expert counts

This sweep uses the original prespecified Clip and Chair meshes. Six independent seed-4540 fits at K = 16, 64 and 128 supplement the two K = 32 fits from the [M2 panel](../architecture/full/README.md). The PE-MLP reference is the same seed-4540 fit on each mesh for every K. The previous [Local PE sweep](../local_pe_k/README.md) studied M0. The [multi-seed study](../m2_seeds/README.md) used K = 32 only.

## Findings

Increasing K from 32 to 64 raised the Chair lead from 7.00% to 8.43% (+1.43 percentage points), with 512 additional parameters. At 128 the lead fell to 5.76%. On Clip the lowest error occurred at K = 16. Both larger budgets lost ground against the fixed baseline. At K = 128 neither object improved on K = 32 in overall MAE.

![Overall error and gain relative to PE-MLP](accuracy.png)

| Mesh | K | Parameters | PE-MLP MAE | M2 MAE | Reduction | M2 near MAE | M2 Chamfer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clip | 16 | 3932 | 0.005815 | 0.005377 | +7.53% | 0.004954 | 0.021887 |
| Clip | 32 | 4188 | 0.005815 | 0.005818 | -0.05% | 0.005101 | 0.022117 |
| Clip | 64 | 4700 | 0.005815 | 0.005869 | -0.93% | 0.005443 | 0.022134 |
| Clip | 128 | 5724 | 0.005815 | 0.005950 | -2.31% | 0.005344 | 0.022510 |
| Chair | 16 | 3932 | 0.006549 | 0.006407 | +2.16% | 0.005422 | 0.019050 |
| Chair | 32 | 4188 | 0.006549 | 0.006090 | +7.00% | 0.004854 | 0.019105 |
| Chair | 64 | 4700 | 0.006549 | 0.005997 | +8.43% | 0.005015 | 0.019143 |
| Chair | 128 | 5724 | 0.006549 | 0.006172 | +5.76% | 0.004807 | 0.019058 |

The lowest observed Chamfer was at K = 16 for both meshes. Chair had its lowest near-surface MAE at K = 128. The observed minima are descriptive. Keep K = 32 as the prespecified main comparison with three-seed coverage.

For Chair at K = 128, recomputing Chamfer on the exported PLY gave 0.0190581055 versus the original 0.0190575422. Rebuilding the surface from the selected checkpoint reproduced the original value exactly. Face indices and float32 vertex coordinates matched the PLY exactly. Export rounding can change area-weighted sample draws. The comparison uses the original pre-export value and verified.csv also records the PLY value.

## Protocol

The frozen architecture uses four bands on global query coordinates, raw local offsets, normals, tangent distances and distance-modulated attention. FPS sets are nested, using the first K indices from the same 128-anchor sequence. Every fit uses four CPU threads, Adam at 0.001, batches of 256 and the same minibatch stream for 10,000 updates. Select the minimum validation MAE and evaluate on the same 8,192 formal queries per mesh. Near means absolute reference SDF ≤ 0.03. Off is its complement. Chamfer uses the original 65³ grid and 4,096 points on each surface.

The primary endpoint is overall test MAE. Relative reduction equals 100 × (1 − M2 MAE / PE-MLP MAE). A positive value favors M2. Gain change is the difference in percentage points from K = 32. The same convention applies to the secondary metrics. K changes coverage and adds 16 trainable key parameters per expert. It can also change the correction initialization. M2 has 3,676 + 16K parameters, while PE-MLP has 4,265. Only K = 16 and 32 fit below this baseline parameter budget.

## Reproduction

Use the original project environment with Clip and Chair data caches and completed K = 32 M2 checkpoints. From the repository root run

```sh
python scripts/m2_k.py
python scripts/m2_k_results.py verify
python scripts/m2_k_plot.py
```

The training script reuses completed fits under `runs/m2_k/`. Verification checks the frozen architecture digest, data hashes, FPS prefixes, parameter counts, validation histories, final batch-generator states, selected model predictions and saved surface Chamfer. The plot and [comparison table](comparison.csv) can be regenerated from [verified.csv](verified.csv) using `python scripts/m2_k_results.py summarize` and the plot command. Each point describes a separate fit on that object. Comparisons across K are descriptive and do not establish multi-seed stability.
