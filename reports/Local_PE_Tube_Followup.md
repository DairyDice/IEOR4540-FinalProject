# Local positional encoding on the tube

Phase 1 found lower overall MAE with local positional encoding on the clip and the chair at one seed each. This follow-up extends the existing model to the tube with the three Phase 2 seeds. The control is the archived full distance-modulated MoE with raw offsets and ordinary FPS. The encoded model has 4,188 trainable parameters. The raw-offset model has 4,226. The correction MLP widths and initializations differ. The attention initialization, anchors and minibatch streams are matched.

Use K=32, FPS, training seeds 4540 through 4542, the fixed original training and validation caches, and the original formal holdout. All fits use the Phase 2 optimizer, 10,000-step budget, validation schedule and reconstruction settings. The primary endpoint is paired overall test MAE. Also report near-surface MAE and Chamfer at the original settings. Report whether the overall MAE improves across seeds and whether that comes with any deterioration in surface metrics. This is a retrospective comparison on a previously inspected holdout. The archived global PE-MLP at seed 4540 is a descriptive reference for that seed only.

From the repository root, run `python scripts/local_pe_study.py` with the original tube analysis bundle installed. New runs, fitted artifacts and paired results are saved under `runs/local_pe_tube/`.

## Matched tube results

| Seed | Raw-offset MAE | Local PE MAE | Raw-offset near MAE | Local PE near MAE | Raw-offset Chamfer | Local PE Chamfer |
|---|---:|---:|---:|---:|---:|---:|
| 4540 | 0.01197 | 0.00594 | 0.00990 | 0.00497 | 0.02719 | 0.01632 |
| 4541 | 0.01508 | 0.00661 | 0.01374 | 0.00531 | 0.03574 | 0.01645 |
| 4542 | 0.01194 | 0.00638 | 0.00934 | 0.00513 | 0.02552 | 0.01649 |
| Mean | 0.01300 | 0.00631 | 0.01099 | 0.00513 | 0.02948 | 0.01642 |

All three seeds improved on all three metrics. Relative to the raw-offset model, Local PE lowered the three-seed mean overall MAE by 51.5%, near-surface MAE by 53.3% and Chamfer by 44.3%. At seed 4540 the global PE-MLP reference had overall MAE 0.00490, near-surface MAE 0.00415 and Chamfer 0.01696. At that seed, Local PE narrowed the field-error gap to global PE-MLP and had slightly lower Chamfer. Comparisons to global PE-MLP across seeds would require the two corresponding runs.

All three runs reached 10,000 steps and produced extractable zero isosurfaces. The verifier recomputed both SDF errors and Chamfer, verified that anchors and initial attention weights matched the archived raw-offset models, and checked the final minibatch RNG fingerprints. The original clip and chair Phase 1 runs each used one seed. The tube adds a third object and three-seed evidence for this object.
