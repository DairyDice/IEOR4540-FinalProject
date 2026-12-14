# Matched parameter architecture study

Screen M0 through M4 on Tube and Vessel, using the equally weighted mean of the two overall validation MAE ratios to M0. Select a single minimum before computing holdout metrics for the four new variants. Report all variants on both previously inspected holdouts for transparency. The primary target is lower overall MAE than the archived PE-MLP on both meshes. Evaluate near-surface MAE, off-surface MAE and Chamfer separately. This is an exploratory comparison at seed 4540, K=32, FPS and 10,000 updates. Each MoE has 4,188 trainable parameters. The fixed baseline has 4,265.

| Model | Bands applied to x | Bands applied to x − p | Query widths | Correction hidden widths |
|---|---|---|---|---|
| M0 | — | 1, 2, 4, 8 | 48 → 16 | 38 → 38 |
| M1 | 1, 2 | 4, 8 | 48 → 16 | 38 → 38 |
| M2 | 1, 2, 4, 8 | — | 48 → 16 | 38 → 38 |
| M3 | — | 1, 2, 4, 8 | 24 → 8 | 46 → 46 |
| M4 | 1, 2 | 4, 8 | 24 → 8 | 46 → 46 |

Each band uses sine and cosine of π times the frequency multiplier times the coordinate. Every expert also gets raw x − p and the normal. Tangent distances and learned squared-distance modulation are unchanged. Attention uses the square root of the key dimension for normalization. Same-width variants have identical starting parameters. Reallocation changes the shapes and initialization of the weights. Compute cost is not controlled by parameter count.

Use archived M0 best weights and PE-MLP results. For every new run verify the study and test hashes, FPS anchor indices, final batch RNG state and validation schedule against M0. Select checkpoints by validation MAE. Near means absolute target SDF ≤ 0.03. Off means its complement. For PE-MLP, recover off-surface MAE from the archived overall and near MAEs and counts. Chamfer uses the original 65³ grid and 4,096 samples per surface.

## Reproduction

With the panel caches and original Tube and Vessel M0 checkpoints in place, run in the project environment from the repository root.

```sh
python scripts/architecture.py
python scripts/architecture_eval.py
python scripts/architecture_plot.py
```

See [validation](validation.csv), [selection](selection.csv) and [holdout](holdout.csv). Repeating the first command reloads completed checkpoints. The plot can be regenerated directly from holdout.csv.

## Findings

M2 had the lowest overall validation MAE on both meshes. Its mean relative reduction against M0 was 15.17%. M2 preserved attention, width, initialization, raw offsets, normals and tangent planes while moving every sinusoidal band to the absolute query coordinates.

| Mesh | M0 test MAE | M2 test MAE | PE-MLP test MAE | M2 reduction vs M0 | M2 reduction vs PE-MLP |
|---|---:|---:|---:|---:|---:|
| Tube | 0.005942 | 0.004855 | 0.004897 | 18.29% | 0.85% |
| Vessel | 0.006918 | 0.006170 | 0.006634 | 10.82% | 6.99% |

![Matched holdout comparisons](comparison.png)

Relative to PE-MLP, M2 reduced off-surface MAE on both objects but increased near-surface MAE on both. Chamfer improved on Tube and worsened on Vessel. M0 retained lower Chamfer than M2 on both objects. Reallocation alone increased overall error on both. These results motivate further evaluation of global coordinate features. The small Tube margin, prior inspection of the holdouts and a single training seed limit conclusions about robustness.
