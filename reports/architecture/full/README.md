# Frozen M2 on the 12 original meshes

The [Tube and Vessel screen](../README.md) selected M2. [Gear and Bench](../gear_bench/README.md) were the first checks. This extension applies M2 to the remaining eight objects with no model selection or hyperparameter changes. The full panel includes the screening pair. The ten outside that pair and the eight newly fitted objects are reported separately. Reference scores for these objects had been seen previously.

## Protocol

Fit separate weights on each object. M2 applies all four sinusoidal bands to the absolute query and retains raw local offsets, normals, tangent planes and distance-modulated attention. K = 32, FPS, 4,188 trainable parameters, seed 4540, 10,000 Adam steps at 0.001 with batches of 256. Pick the lowest validation MAE checkpoint. PE-MLP has 4,265 parameters and no anchors. M0 is the original 4,188-parameter Local PE model.

The primary comparison is mean overall test MAE with equal weight per mesh. Also count strict per-object wins and report near-surface MAE (absolute target SDF ≤ 0.03), complementary off-surface MAE and symmetric Chamfer distance. Each formal test stream has 8,192 points. PE-MLP and M0 off-surface errors are reconstructed from their aggregate errors and near counts. Surface extraction uses a 65³ grid with 4,096 points sampled per surface. All errors are lower-is-better. Changes in the full comparison and summary tables are 100 × (M2 / reference − 1). Summary changes use the ratio of group means. Negative changes favor M2. The raw evaluation file instead labels positive reductions explicitly.

Use [comparison.csv](comparison.csv) for all objects, [summary.csv](summary.csv) for groups and [validation.csv](validation.csv) and [holdout.csv](holdout.csv) for the eight new objects.

## Reproduction

From the project environment, run the following commands.

```sh
python scripts/m2_panel.py
python scripts/m2_results.py
```

The first command requires the original study and holdout caches, M0 panel checkpoints for the six new objects with local M0 weights and K=64 Local PE sweep checkpoints for Clip and Chair. For these last two the K=32 Local PE scores come from the archive. The K=64 runs only supply the first 32 FPS indices and final batch-generator states for verification. Each M2 network is independently initialized and trained at K=32. The model source digest is pinned to the original screening code. The second command uses saved CSVs and the pinned V1 reference revision to regenerate the full comparison, group summaries and plot.

## Results at seed 4540

| Objects | PE-MLP overall MAE | M2 overall MAE | M2 change | M2 wins |
|---|---:|---:|---:|---:|
| All | 0.005818 | 0.005636 | −3.11% | 9/12 |
| New eight | 0.005827 | 0.005650 | −3.04% | 5/8 |
| Outside architecture selection | 0.005828 | 0.005661 | −2.86% | 7/10 |
| ShapeNet | 0.004811 | 0.004411 | −8.30% | 6/6 |
| Thingi10K | 0.006824 | 0.006861 | +0.54% | 3/6 |

M2 reduced overall MAE relative to M0 on all 12 meshes (25.27% lower mean). Against PE-MLP the strongest gains were on Bottle and Lamp. Together they accounted for 62.5% of the net summed error reduction. As a descriptive sensitivity check, excluding those two leaves a 1.26% mean reduction. Clip, Bracket and Knob had higher overall errors with M2.

| Metric | PE-MLP | M2 | M2 change | M2 wins |
|---|---:|---:|---:|---:|
| Near-surface MAE | 0.004928 | 0.004886 | −0.85% | 6/12 |
| Off-surface MAE | 0.006471 | 0.006191 | −4.34% | 10/12 |
| Chamfer | 0.019713 | 0.019925 | +1.08% | 4/12 |

![M2 relative to PE-MLP](comparison.png)

These results support a modest mean SDF prediction gain in this panel. They do not establish better surface reconstruction or robustness across random seeds. Each object was fitted independently and this experiment does not measure transfer of trained weights to unseen objects.
