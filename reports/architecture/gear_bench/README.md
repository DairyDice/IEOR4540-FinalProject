# M2 on Gear and Bench

Gear (Thingi10K 34785) and Bench (ShapeNet) were outside the Tube and Vessel architecture selection pair. The [original selection](../selection.csv) fixes M2 in advance. Use the same code and optimizer, seed 4540, K = 32, FPS anchors, 10,000 updates and best validation MAE checkpoint. Each mesh gets its own fitted weights. This tests the architecture choice on additional objects. The reference scores were already known, so the comparison is exploratory.

M2 encodes the absolute query coordinates at all four frequencies. It keeps the raw local displacement, normal, tangent plane and attention. Both M0 and M2 use 4,188 parameters. The archived PE-MLP uses 4,265. Lower is better for all errors. Near means |target SDF| ≤ 0.03. Off is the complement. Overall holdout MAE is primary.

Run `python scripts/architecture_check.py` in the project environment with the Gear and Bench panel caches and M0 checkpoints. The command trains missing M2 fits and writes [validation results](validation.csv) and [test comparisons](holdout.csv) separately from the original screen. The test stream uses 8,192 queries per mesh. PE-MLP scores come from the frozen formal archive. Its off-surface MAE is derived from the overall and near MAEs and point counts.

## Results

| Mesh | M0 MAE | PE-MLP MAE | M2 MAE | Reduction vs PE-MLP | Reduction vs M0 |
|---|---:|---:|---:|---:|---:|
| Gear | 0.007694 | 0.006394 | 0.006205 | 2.95% | 19.35% |
| Bench | 0.008181 | 0.005274 | 0.005209 | 1.23% | 36.33% |

M2 had lower overall, near-surface and off-surface MAE than PE-MLP on each mesh. Chamfer was higher by 4.12% on Gear and 0.17% on Bench. Both primary margins are small and require replication across seeds. No evidence of a consistent surface reconstruction advantage follows from the overall MAE gains.
