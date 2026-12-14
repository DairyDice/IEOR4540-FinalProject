# Frozen nonlinear decoder on twelve meshes

The main outcome is equal-weight mean test MAE at seed 4540. Lower values favor the model. A gain is 100 times one minus the ratio of means, and a joint win requires strictly lower error than both timed baselines on the same mesh. The [per-mesh table](comparison.csv) includes the original PE-MLP archive as a sensitivity check. The main PE-MLP comparison uses the [same refits used for CPU timing](../../m2_cost/restore.csv), since the original seed-4540 PE-MLP checkpoints were unavailable.

The first two meshes informed decoder design. Gear and Bench were the first frozen check. The remaining eight were trained without further tuning. The [summary](summary.csv) separates the additional eight, the ten post-freeze meshes and all twelve. All are per-mesh fits. This experiment measures how consistently the architecture works when retrained, with one seed per object.

## Reproduction

Run from the repository root with the existing pinned study and holdout files, four earlier decoder checkpoints, and the M2 and PE-MLP timing checkpoints.

```sh
python scripts/decoder_panel.py
python scripts/decoder_plot.py
```

Use `python scripts/decoder_panel.py --evaluate-only` to skip training when all checkpoints are present. The frozen decoder and shared training code are checked against [the original digests](../../../scripts/decoder_check.py). FPS uses K = 32, with 256 random features. Each new model ran 10,000 Adam steps at 0.001 with batches of 256. The checkpoint with lowest validation MAE is scored on holdout seed 120315. The three parameter counts are 4,261 (decoder), 4,188 (M2) and 4,265 (PE-MLP).

[Measurements](models.csv) include recomputed holdout MAE and near-surface MAE (absolute target SDF at most 0.03). Chamfer comes from the original evaluation of each checkpoint. [Timings](timings.csv) use four CPU threads, FP32, 11 interleaved blocks per workload and resident validation inputs. Group times average per-mesh medians. Cache setup is separate. The largest workload splits 8,192 points into chunks of 256.

## Findings

| Group | PE-MLP refit | M2 | Decoder | Lower MAE than both |
|---|---:|---:|---:|---:|
| Additional eight | .005817 | .005650 | .005608 | 4/8 |
| All ten after freezing | .005832 | .005661 | .005579 | 6/10 |
| All twelve | .005813 | .005636 | .005592 | 7/12 |

At seed 4540, the decoder reduced all-mesh mean MAE by 3.81% against the refit (9 wins) and 0.79% against M2 (7 wins). Against the archived PE-MLP the reduction was 3.88%. Plate accounted for most of the net MAE difference from M2. With Plate omitted as a sensitivity check, the all-mesh advantage over M2 falls to about 0.06%. Independent seeds are needed to test stability.

![Changes by mesh](mae.png)

Mean near-surface MAE was 0.90% higher than M2 and 0.79% lower than the PE-MLP refit. Mean Chamfer was 0.80% lower than M2 and 0.68% higher than the refit. No model led all metrics.

For 8,192 points, decoder latency averaged 14.42 ms versus 48.17 ms for M2 and 5.53 ms for PE-MLP. At one point, the corresponding times were 0.101, 0.106 and 0.033 ms. Reusing the 13 KiB cache matters given its mean 0.164 ms setup time. The maximum cached versus explicit random feature prediction discrepancy across all holdouts was below 1e-6.
