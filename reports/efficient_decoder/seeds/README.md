# Three-seed validation of the frozen nonlinear Efficient MoE

## Results

Mean test MAE was 4.76% lower than the timed PE-MLP and 0.52% higher than M2. The decoder beat PE-MLP in 30/36 fits, M2 in 17/36, and both in 16/36. The archived PE-MLP comparison gave a 4.78% reduction. For seeds 4541 and 4542 alone the decoder gained 5.22% over PE-MLP and lost 1.18% to M2.

| Seed | PE-MLP | M2 | Decoder | Gain vs PE-MLP | Gain vs M2 | 8192-point speedup vs M2 |
|---|---:|---:|---:|---:|---:|---:|
| 4540 | .005813 | .005636 | .005592 | 3.81% | 0.79% | 3.39× |
| 4541 | .005977 | .005624 | .005530 | 7.47% | 1.66% | 3.43× |
| 4542 | .005867 | .005470 | .005695 | 2.93% | −4.10% | 3.38× |
| Pooled | .005886 | .005577 | .005606 | 4.76% | −0.52% | 3.40× |

![Test MAE reduction by shape and seed](mae.png)

Averaging seeds per mesh, the decoder beat PE-MLP on 11/12 shapes and M2 on 4/12. Omitting any one shape kept the decoder ahead of PE-MLP by 3.83–6.08% and behind M2 by 0.14–1.31%. Excluding both development shapes gave a 4.65% gain over PE-MLP and a 0.20% loss to M2. These observations do not establish statistical equivalence.

| Metric | PE-MLP | M2 | Decoder |
|---|---:|---:|---:|
| Near-surface MAE | .004910 | .004825 | .004877 |
| Chamfer | .019617 | .019714 | .019688 |
| 1 point (ms) | .0320 | .1053 | .0992 |
| 128 points (ms) | .0837 | .9514 | .2667 |
| 8192 points (ms) | 5.69 | 49.33 | 14.51 |

The cached decoder achieved 3.23–3.81× M2 throughput across all 36 large batches. Its mean latency was 2.55× PE-MLP latency. For single queries the advantage over M2 was only 1.06× before setup. Maximum absolute discrepancy from explicit random-feature evaluation was 1.02e-6 or less. Keep M2 for lowest mean MAE and report the decoder as the faster batched MoE option.

## Design

Each of twelve shapes has three matched runs for each architecture. Seed 4540 comes from the [single-seed panel](../full/README.md). Seeds 4541 and 4542 add 24 decoder fits using the same split and training budget. Each mesh is trained independently. Seeds vary initialization, training batches, FPS selection and the decoder's random feature draw. Validation selects weights. Holdout seed 120315 and Chamfer sampling seed 4540 are fixed.

The decoder has 4,261 parameters, M2 has 4,188, and PE-MLP has 4,265. The decoder and M2 share K = 32 FPS anchors within each pair. The decoder uses 256 random features, an eight-dimensional context and a 35–39–39–1 nonlinear decoder after aggregation. All fits use 10,000 Adam steps, batch 256 and learning rate 0.001. Model and shared training digests must match the [frozen configuration](../../../scripts/decoder_check.py).

Primary comparisons use timed weights throughout. For seed 4540 the original PE-MLP checkpoints were missing, so we use the existing refits. The archived comparison substitutes the original PE-MLP scores for 4540 only. Both new seeds use the existing paired PE-MLP and M2 checkpoints. Test MAE and near-surface MAE (absolute target SDF at most 0.03) are remeasured. Decoder Chamfer is checked against the saved surface. Other Chamfer values come from saved evaluations.

Positive gain is 100 times one minus decoder mean error divided by baseline mean error. Each mesh and seed carries equal weight. A win requires strictly lower error within the matched pair. The two repeat seeds are reported separately from the pooled panel. The post-freeze subset excludes Tube and Vessel, which informed design. The same twelve objects recur across seeds, so the 36 comparisons are not 36 independent shapes.

## Reproduction

Run from the repository root with the original pinned caches, seed-4540 decoder checkpoints and paired baseline weights. Finish training before benchmarking.

```sh
python scripts/decoder_seeds.py 4541
python scripts/decoder_seeds.py 4542
python scripts/decoder_seed_results.py
python scripts/decoder_seed_plot.py
```

- [Verified decoder fits](verified.csv) record validation-selected steps and batch generator digests.
- [All models](models.csv) and [raw timings](timings.csv) contain checkpoint paths and interleaved CPU timing blocks.
- [Matched results](pairs.csv), [group summaries](summary.csv) and [per-shape results](by_mesh.csv) compare the same cases.
- [Leave-one-out results](leave_one_out.csv) exclude all three runs of the named shape to check sensitivity to individual objects.

Timing uses four CPU threads, FP32, resident validation points and eleven interleaved blocks. Reported times average per-fit medians. Workloads of 8,192 points use chunks of 256. The decoder reuses the 13 KiB cache. Cache setup is measured separately.
