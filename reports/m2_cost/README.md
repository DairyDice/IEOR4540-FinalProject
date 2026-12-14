# CPU inference cost of M2 versus PE-MLP

## Measurement design

Use the frozen Global PE-MoE at K = 32 and the ordinary global PE-MLP. Both take preloaded FP32 coordinates and return predicted SDF values. The primary timing panel covers all 12 meshes at the three Phase 4 seeds. An additional check restricts measurement to the 24 pairs whose two original weight files are present. The separate K sweep uses Clip and Chair at seed 4540.

The original PE-MLP checkpoints for seed 4540 were unavailable. The [rerun audit](restore.csv) records the new weights and deviations from the historical errors. Training used the current project environment and pinned study caches without retuning. The cause of numerical differences between runs has not been isolated. No original accuracy records have been overwritten. PE-MLP uses the same dense forward graph for every fit.

Use PyTorch eager CPU inference under eval and inference_mode, four intra-op threads and one inter-op thread. Shuffle the order of cases. For each case and workload warm up both models, then randomize their order within each of eleven blocks. Time the same coordinates for both. At one query use 40 warmups and 32 calls per block, at 128 use 12 and 12, at 8,192 use 2 and 1. The latter is a complete validation-set pass in 32 chunks of 256 with concatenation. Loading, training, FPS, grid generation, surface extraction, metrics and disk writes are excluded. These are forward-only measurements and do not estimate energy use.

Use the median of the eleven block means per model and case. Report medians over paired cases, including the median and interquartile range of the per-case latency ratios. Ratios of separate medians can differ slightly. Throughput equals the number of queries divided by the median time. CPU results depend on software, threading and load.

## Accounting

Count one multiply-accumulate (MAC) per term of a dense dot product using observed linear layer shapes, plus query-key dot products, tangent projections and weighted mixing. This subtotal excludes bias, distance construction, trigonometric functions, activations, softmax, memory traffic and dispatch overhead. Do not interpret it as exact FLOPs or measured time. Model bytes include FP32 parameters and registered buffers, excluding transient activations, object and allocator overhead. M2 shares the correction weights across anchors but invokes the correction for every query-anchor pair.

## Findings

On the Apple M1 using PyTorch 2.7.1 the archived [Phase 4](../m2_seeds/README.md) reduction in mean test MAE was 5.27%. The actual timed weights yielded 5.25% (PE-MLP 0.005886, M2 0.005577). For the 24 original pairs at seeds 4541 and 4542, the reduction was 6.33%. Repeating the timing analysis on those 24 pairs gave ratios of 3.25×, 11.30× and 8.66×. The difference in the 4540 rerun barely affected the latency comparison.

| Queries per call | PE-MLP ms | M2 ms | Median paired ratio | Middle 50% of ratios |
|---|---:|---:|---:|---:|
| 1 | 0.0311 | 0.1013 | 3.25× | 3.25–3.27× |
| 128 | 0.0811 | 0.9209 | 11.31× | 11.25–11.44× |
| 8,192 in chunks of 256 | 5.55 | 48.07 | 8.66× | 8.59–8.84× |

![CPU latency comparison](cost.png)

At K = 32, M2 uses 4,188 parameters versus 4,265. Model tensor storage is 17,536 versus 17,076 bytes including buffers. PE-MLP uses 27×52 + 52×52 + 52 = 4,160 dot-product MACs per query. M2 uses 912 + K × (2,622 + 16 + 3 + 1) = 85,456 at K = 32, or 20.54× the baseline. The shared correction accounts for 83,904 of these MACs. The [K sweep](../m2_k/README.md) shows no consistent accuracy benefit from increasing K. On the same two objects, median M2 latency for 128 queries rose from 0.62 ms at 16 experts to 2.73 ms at 128. PE-MLP does not use K. Its separate retimings reflect system variability.

## Reproduction

Use the project environment, pinned caches and current M2 and Phase 4 run directories. Run sequentially with other heavy workloads paused. Actual timing values vary across runs.

```sh
python scripts/m2_cost_restore.py
python scripts/m2_cost.py
python scripts/m2_cost_results.py
```

The last command alone regenerates the [timing summary](summary.csv), [paired timings](paired.csv), [model cost table](costs.csv), [accuracy check](accuracy_check.csv) and plot from the [raw blocks](blocks.csv) and [model records](models.csv). See the [timing environment](environment.json).
