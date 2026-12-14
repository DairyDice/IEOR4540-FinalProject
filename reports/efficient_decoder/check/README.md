# Frozen decoder on Gear and Bench

These meshes were excluded from Tube/Vessel decoder development. They had already been used for M2 comparisons. Each model is fit from scratch per mesh, so the check measures transfer of the design across shapes. It does not measure zero-shot prediction or seed stability.

Run `python scripts/decoder_check.py` from the repository root with the pinned caches and previously fitted M2 and PE-MLP timing checkpoints. The runner checks the SHA-256 digests of the decoder and shared training code, then reuses the [pilot protocol](../README.md) without tuning. Each fit uses seed 4540, K = 32, FPS, 256 features and 10,000 Adam steps, selecting weights by validation MAE. The test seed is 120315.

The main comparator is the PE-MLP refit timed alongside M2 and the decoder. Archived PE-MLP scores are a separate sensitivity check. The [per-mesh measurements](models.csv) include full holdout MAE, near-surface MAE, Chamfer, cache errors, setup cost and median CPU times. [Timing blocks](timings.csv) use 11 interleaved repeats per workload, excluding cache construction. The 8,192 queries use chunks of 256. Group comparisons use ratios of equal-weight means.

| Model | Gear MAE | Bench MAE | Mean MAE | Mean near MAE | Mean Chamfer | 1 point ms | 128 points ms | 8192 points ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PE-MLP refit | .006347 | .005438 | .005893 | .005184 | .021100 | .0310 | .0814 | 5.42 |
| M2 | .006205 | .005209 | .005707 | .004673 | .021243 | .1020 | .9207 | 47.19 |
| Frozen decoder | .006060 | .004863 | .005462 | .004322 | .020580 | .0962 | .2588 | 13.94 |

The decoder reduced MAE against the timed PE-MLP by 4.51% on Gear and 10.59% on Bench. Mean MAE fell 7.31% against the refit, 6.38% against the [archived PE-MLP](../../architecture/full/comparison.csv) and 4.30% against M2. Near MAE and Chamfer improved against both timed baselines on each mesh. Cached inference on 8,192 points achieved 3.38× M2 throughput and took 2.57× the PE-MLP time. The 13 KiB cache cost about 0.176 ms to build. Maximum discrepancy from explicit random feature evaluation on either holdout was below 1e-6. These are two additional fits at a single seed.
