# Local PE across the original 12 meshes

This retrospective extension uses the original mesh list, one fit per model and mesh at seed 4540, and the previously inspected formal test stream. Overall MAE is primary. Near-surface MAE uses absolute target SDF at most 0.03. Chamfer is the mean of both directional mean nearest-neighbor distances between 4,096 samples per surface on the reference mesh and the predicted zero level set extracted at resolution 65. Lower values are better.

Both distance-modulated MoEs use 32 FPS anchors. The original uses raw offsets (4,226 parameters). Local PE uses four frequency bands on the offset and a narrower correction network (4,188). The global PE-MLP has 4,265 parameters and uses no anchors. All use 10,000 updates, batch size 256, learning rate 0.001, the same validation schedule and best validation MAE selection. The changed widths and initialization limit attribution to encoding alone.

[Per-mesh results](comparison.csv) include the two original references for every object. [Group means](summary.csv) use only matched meshes for each metric, with equal weight per object. Percentage reductions are 100 × (1 − Local PE mean / reference mean). Negative values indicate higher error. Wins count strict improvements. The rows marked archived reuse the Clip and Chair results from the original [Phase 1](../v2_phase1/new_fits.csv). Verified rows use saved weights and recomputed errors, including the Tube follow-up at seed 4540. All 12 rows are complete. The five new ShapeNet meshes were restored from local category ZIPs using the exact inventory members and checked against both original and processed hashes.

## Results at seed 4540

| Mean error | Original MoE | Local PE-MoE | PE-MLP | Local wins vs original | Local wins vs PE-MLP |
|---|---:|---:|---:|---:|---:|
| Overall MAE | 0.013530 | 0.007542 | 0.005818 | 12/12 | 1/12 |
| Near-surface MAE | 0.011635 | 0.005497 | 0.004928 | 12/12 | 3/12 |
| Chamfer | 0.030955 | 0.020281 | 0.019713 | 11/12 | 3/12 |

Local PE lowered mean overall MAE relative to the original MoE by 44.16% on Thingi10K and 44.40% on ShapeNet. Lamp was the only mesh where Local PE beat the global PE-MLP on overall MAE. It also had slightly higher Chamfer than the original MoE (0.015656 versus 0.015497). The mean Chamfer gap to PE-MLP was 2.88% across the panel. Small differences in surface scores should be interpreted cautiously given one training seed and finite surface sampling.

![Matched errors](comparison.png)

## Reproduction

From the repository root in the project environment, restore missing public meshes with `python scripts/fetch_thingi.py`. For authorized ShapeNet access follow [selective replay](../../DATASETS.md). Study caches with matching fingerprints may also be reused. Run the following to train missing models and regenerate the tables and figure.

```sh
python scripts/local_pe_panel.py --run
```

Without `--run`, the script regenerates reports from the locally available checkpoints and the two archived rows. If existing report rows would be lost, the local subset is written under `runs/local_pe_panel/partial/`. The verifier checks data identity, regional sample counts, FPS coverage, checkpoint history, validation and formal errors and saved surface Chamfer. Phase 2 cache hashes are checked where available. Other regenerated caches are recorded by hash for future comparison. Original references come from the pinned V1 CSVs. No model or mesh is included in these reports.
