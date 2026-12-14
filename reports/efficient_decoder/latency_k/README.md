# Cached inference versus expert count

With fixed width and 256 random features, the Efficient MoE cached query has no K-sized operation. As K grew 32-fold, the measured time for 8,192 queries ranged from 16.74 to 18.63 ms with no sustained increase. The maximum was 11.3% above the minimum. Full M2 took 24.0× as long at K = 512 as at K = 16.

![Latency versus expert count](latency.png)

| K | M2, 8192 points (ms) | Cached decoder, 8192 points (ms) | Speedup | One cache build (ms) |
|---:|---:|---:|---:|---:|
| 16 | 36.30 | 16.77 | 2.16× | 0.167 |
| 32 | 61.27 | 17.90 | 3.42× | 0.185 |
| 64 | 103.98 | 17.82 | 5.84× | 0.230 |
| 128 | 189.96 | 18.63 | 10.20× | 0.292 |
| 256 | 383.53 | 18.07 | 21.23× | 0.433 |
| 512 | 870.99 | 16.74 | 52.04× | 0.635 |

For one point the cached range was 0.0939–0.0950 ms, and for 128 points it was 0.3545–0.3617 ms. At K = 16 single-point times were nearly equal. Building the cache processes all K anchors. Its O(K) work produces a 256 × 12 moment and 256 log masses, totaling 13 KiB in FP32 at every K. Rebuild after changing weights or anchors. At K = 512 a cold single query takes about 0.729 ms including preparation, versus 0.281 ms for M2. Reuse matters.

## Scope and reproduction

This is a compute-only benchmark. It uses random weights for both architectures at every K. Within each model the same K-independent weights are reused, and keys and FPS anchors use prefixes of the K = 512 tensors. Parameter counts grow with K. No accuracy at larger K can be inferred. See the [trained K = 32 comparison](../seeds/README.md) for the separate 36-pair study.

Clip and Chair use their fixed validation inputs on CPU with four threads, FP32 and inference mode. The benchmark warms each workload, then randomizes model and K order in 11 blocks per mesh. Times average the two per-mesh medians of block means. The 8,192 inputs are processed in chunks of 256. Setup is excluded from queries and measured in 11 randomized blocks of 20 builds after 10 warmups. On the first 32 inputs per case the maximum absolute cached versus explicit random-feature difference was 2.98e-7.

Run from the repository root with the existing study and verification caches.

```sh
python scripts/decoder_latency.py
python scripts/decoder_latency_plot.py
```

[Protocol](protocol.json) · [Summary](summary.csv) · [Per mesh](per_mesh.csv) · [Timing blocks](blocks.csv) · [Parameter counts and cache checks](checks.csv)
