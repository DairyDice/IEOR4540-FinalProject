# Global PE with separable MoE

This pilot revisits the two M2 development meshes at K = 32, FPS, seed 4540. Six new fits use the pinned study data, 10,000 Adam steps, batch 256, learning rate 0.001 and validation-best checkpoints. The test split uses seed 120315. These two shapes cannot establish the 12-mesh, three-seed effect.

The new correction is a dot product of a rank-16 query basis and a shared context network over anchor position and normal. The basis takes xyz and four global sine/cosine bands through a 27–48–16 network. The raw xyz gating network, distance modulation and tangent plane remain. The exact and FAVOR+ versions train independently from matching initial weights. The original efficient control has fewer parameters, so its comparison includes the added basis capacity. M2 uses a joint nonlinear correction, and the difference from exact PE also includes how parameters are allocated.

For FAVOR+, 256 positive random features reduce all anchors to a 256 × 20 moment and 256 log masses. Rebuild after any weight or anchor change. For fixed rank and feature count, cache construction scales linearly in K and cached query work is independent of K. Exact PE caches keys and values but still performs K comparisons. Dot MACs include linear layers and dot products, excluding cache setup, elementwise arithmetic, nonlinearities and memory traffic.

[Models](models.csv) contains holdout scores, cache construction medians over 30 calls after five warmups, full holdout maximum absolute differences from explicit evaluation, and median query times. [Raw timings](timings.csv) use 11 interleaved blocks per mesh and workload on four CPU threads with FP32 inference. Inputs are resident validation points, with chunks of 256 for 8,192 points. Times exclude setup. PE-MLP uses the refit from the M2 timing study. The archived PE-MLP MAEs were 0.004897 and 0.006634 on Tube and Vessel respectively.

Run from the repository root with the existing study caches, M2 and restored PE-MLP checkpoints.

```sh
python scripts/efficient_pe.py
python scripts/efficient_pe_eval.py
```

## Results

Equal-weight means of holdout MAE and per-mesh median times in milliseconds on Apple M1.

| Model | Tube MAE | Vessel MAE | Parameters | 1 point | 128 points | 8,192 points |
|---|---:|---:|---:|---:|---:|---:|
| PE-MLP refit | 0.005012 | 0.006428 | 4265 | 0.0305 | 0.0802 | 5.46 |
| M2 | 0.004855 | 0.006170 | 4188 | 0.1012 | 0.9078 | 47.20 |
| Global PE + FAVOR+ | 0.005229 | 0.006987 | 4185 | 0.0783 | 0.2321 | 13.18 |
| Global PE + exact separable | 0.006761 | 0.008227 | 4185 | 0.0659 | 0.1629 | 8.47 |
| Original FAVOR+ | 0.010376 | 0.011730 | 3033 | 0.0664 | 0.2079 | 10.52 |

Global PE + FAVOR+ cut mean MAE by 44.7% relative to the original efficient control. Mean MAE remained 10.8% above M2 and 6.8% above the timed PE-MLP. Near-surface MAE also increased against both. Chamfer improved against M2 on Tube and deteriorated on Vessel. At 8,192 points, cached inference was 3.58× as fast as M2 and took 2.41× the time of PE-MLP. The 21 KiB cache takes about 0.17 ms to build, exceeding the single-point savings.

The independently trained exact variant had higher MAE on both shapes, so switching to exact softmax did not recover the gap. At K = 32 its cached keys and values were faster than 256 random features, though query work still scales with K. Keep M2 as the accuracy model. A follow-up could test a nonlinear query decoder after aggregation at a matched parameter budget.
