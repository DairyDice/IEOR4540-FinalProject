# Filtered FPS follow-up

The tube is the development object because Phase 2 showed that the original weighted FPS lost to random sampling across all three seeds. The goal is to test whether removing likely cross-sheet neighbors improves that weighted sampler on the tube. The ShapeNet chair is the predetermined second object, conditional on the tube result.

Use the original 16-neighbor Euclidean neighborhood, including the center. Exclude a neighbor from the mean normal if the dot product is below −0.95, the separation exceeds 10⁻⁶, and the displacement projected onto the center normal exceeds 70% of the separation in absolute value. These thresholds come from the archived tube geometry diagnostic. Compute dispersion over the retained normals and retain the original percentile normalization, weight bounds and FPS initialization. The filter affects the weights. All candidates remain eligible as anchors. The geometry test can also affect real edges with strongly opposing nearby normals.

At K=32, compare one new method against random, ordinary FPS and the original weighted FPS. Reuse the three Phase 2 seeds (4540–4542), matching trainable initialization, batches, candidate pool, model, validation selection and fixed holdout. Use the original study and holdout files verified against the Phase 2 hashes. Report per-seed paired differences in overall SDF MAE (primary), near-surface MAE and Chamfer. Report the three-seed mean for each metric. This is a retrospective comparison on an inspected test set with three paired seeds.

Expand to the three chair fits if at least two tube seeds improve overall MAE versus the original weighted method, mean overall MAE also improves, and mean near-surface MAE and Chamfer rise by at most 5% each relative to that method. A missing surface fails the gate. The 5% cutoff is a practical limit for this follow-up. Report comparisons against random and ordinary FPS regardless of the gate outcome. Use the same rule and thresholds on chair. The scope ends after this decision and any resulting chair fits.

From the repository root, run `python scripts/filtered_fps_study.py thingi-36069`. The outputs and paired CSVs go under `runs/filtered_fps/`. Use `python scripts/filtered_fps_study.py shapenet-chair` if the tube gate is met, with the archived chair caches in place.

## Tube results

| Seed | Filtered FPS MAE | Original weighted FPS MAE | Filtered minus original |
|---|---:|---:|---:|
| 4540 | 0.01290 | 0.01675 | −0.00385 |
| 4541 | 0.01695 | 0.01249 | +0.00446 |
| 4542 | 0.01199 | 0.01343 | −0.00144 |

Across the three seeds, the new sampler lowered mean overall MAE by 1.9%, mean near-surface MAE by 5.0%, and mean Chamfer by 1.9% relative to the original weighted method. Its three metric means were higher than those of both ordinary FPS and random sampling. The tube met the expansion criterion, with two improvements and one deterioration. The number of selected anchors whose original neighborhoods had a flagged neighbor fell from 12 to 6, 17 to 4, and 10 to 6 across the three seeds. The filter changed the anchor placements as intended. The paired results show how prediction accuracy varied across seeds.

## Chair results and comparison

| Seed | Filtered FPS MAE | Original weighted FPS MAE | Filtered minus original |
|---|---:|---:|---:|
| 4540 | 0.01681 | 0.01669 | +0.000115 |
| 4541 | 0.01640 | 0.01637 | +0.000039 |
| 4542 | 0.01641 | 0.01640 | +0.000018 |

| Mesh | Method | Mean overall MAE | Mean near-surface MAE | Mean Chamfer |
|---|---|---:|---:|---:|
| Tube | Random | 0.01156 | 0.00905 | 0.02831 |
| Tube | FPS | 0.01300 | 0.01099 | 0.02948 |
| Tube | Original weighted FPS | 0.01422 | 0.01288 | 0.03294 |
| Tube | Filtered weighted FPS | 0.01395 | 0.01224 | 0.03230 |
| Chair | Random | 0.01745 | 0.01063 | 0.03146 |
| Chair | FPS | 0.01673 | 0.01033 | 0.02789 |
| Chair | Original weighted FPS | 0.01649 | 0.01116 | 0.02822 |
| Chair | Filtered weighted FPS | 0.01654 | 0.01116 | 0.02839 |

On chair, filtered FPS had slightly higher overall MAE than original weighted FPS in all three seeds, for a 0.35% increase in the mean. It lowered overall MAE relative to ordinary FPS by 1.1% in the mean while raising mean near-surface MAE by 8.0% and Chamfer by 1.8%. Over these two selected objects, the filter reduced the original method's average tube error and did not show an overall MAE improvement against the original method on chair. Keep it as a targeted ablation. The original sampling table across 12 meshes remains the main comparison.

All six new checkpoints reached 10,000 steps and produced zero isosurfaces. Verification recomputed validation and holdout errors and Chamfer, regenerated the anchor indices, and matched the archived data, initialization and final minibatch RNG fingerprints for each seed. The full-precision fit and paired tables are stored under `runs/filtered_fps/`.
