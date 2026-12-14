# Phase 4 • Frozen M2 versus PE-MLP across seeds

Repeat the [12-mesh panel](../architecture/full/README.md) at seeds 4541 and 4542, without retuning. The original seed 4540 is the reference. The primary endpoint is the percentage reduction in equally weighted mean overall test MAE, 100 × (1 − mean M2 / mean PE-MLP). Report the sign and size separately for each seed, both new seeds pooled, and all three pooled. Assess whether both repeats preserve the direction of the initial gain. Also report mesh-level paired wins, near and off-surface errors and Chamfer. No selection among seeds or changes to M2 based on the results.

## Pairing and interpretation

Each mesh is fitted separately. Training uses 65,536 fixed queries, 8,192 validation queries, batch size 256, Adam at 0.001, four CPU threads per fit and 10,000 steps. Select the checkpoint with minimum validation MAE. Seed changes affect model initialization and minibatch sequence. Within each mesh and seed both models use the same batch indices. Seed also changes the FPS starting point for M2. The formal 8,192-query holdout (seed 120315), reconstruction resolution (65³) and Chamfer surface sampling (seed base 4540) remain fixed. The comparison tests the whole training procedure including anchor choice. It cannot isolate initialization effects.

M2 uses the frozen [architecture](../../scripts/architecture.py) with four global bands, raw local offsets and normals, tangent planes and distance modulation at K=32 (4,188 parameters). PE-MLP uses the original factory and initialization sequence (4,265 parameters). The 4540 baseline comes from the original panel. A positive gain denotes lower M2 error. Seed and pooled summaries use ratios of mean errors. Win counts compare unrounded errors. Per-mesh SD uses the three seeds with sample denominator 2. The 36 pairs reuse the same 12 meshes. Do not treat them as 36 independent objects. Three seeds provide a descriptive check only.

## Reproduction

In the repository environment with the study caches, holdouts and original M2 checkpoints, run the two training commands in separate processes. They can also run sequentially.

```sh
python scripts/m2_seeds.py 4541
python scripts/m2_seeds.py 4542
python scripts/m2_seed_results.py verify
python scripts/m2_seed_plot.py
```

The verifier checks cache hashes, seeds, model size, FPS indices, minibatch RNG state, validation schedule, saved best weights, holdout errors and Chamfer measured again on the saved surfaces. To rebuild the summaries from CSVs alone, run `python scripts/m2_seed_results.py summarize` followed by the plot command. The most relevant files are [per-seed group statistics](summary.csv), [per-mesh means and sample SDs](by_mesh.csv), [all paired errors](pairs.csv) and [verified repeat runs](verified.csv).

## Findings

| Seeds | Mean PE-MLP MAE | Mean M2 MAE | Reduction | M2 wins |
|---|---:|---:|---:|---:|
| 4540 (original) | 0.005818 | 0.005636 | 3.11% | 9/12 |
| 4541 | 0.005977 | 0.005624 | 5.90% | 9/12 |
| 4542 | 0.005867 | 0.005470 | 6.76% | 10/12 |
| Two repeats | 0.005922 | 0.005547 | 6.33% | 19/24 |
| All three | 0.005887 | 0.005577 | 5.27% | 28/36 |

Both new seeds reproduced the direction of the original advantage. Its size varied. M2 had lower MAE in all three runs on eight meshes, two runs on Clip and Bench and no runs on Knob or Bracket. The pooled reduction was 8.87% on ShapeNet and 2.80% on Thingi10K. Thingi10K alone switched direction across seeds. Excluding the two architecture screening objects (Tube and Vessel) gave a 4.82% reduction. A separate sensitivity check excluding Lamp and Bottle gave 3.68%.

Near-surface MAE fell 1.44% (21/36 wins) and off-surface MAE fell 7.28% (31/36). Mean Chamfer increased 0.36% with 18/36 wins. These results support a directional gain for SDF accuracy on this panel. Surface reconstruction did not show a consistent advantage.

![Per-object stability](stability.png)
