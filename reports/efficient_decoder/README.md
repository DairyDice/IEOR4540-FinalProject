# Nonlinear decoding after FAVOR+ aggregation

Tube and Vessel are development shapes. Each new fit used K = 32 FPS anchors, 256 random features, seed 4540, 10,000 Adam steps at 0.001, batches of 256 and the validation-best checkpoint. The pinned test split used seed 120315. The two shapes have equal weight.

| Model | Parameters | Tube MAE | Vessel MAE | Mean MAE | Near MAE | Chamfer | 1 point ms | 128 ms | 8192 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PE-MLP refit | 4265 | .005012 | .006428 | .005720 | .004770 | .015336 | .0301 | .0804 | 5.42 |
| M2 | 4188 | .004855 | .006170 | .005513 | .004981 | .016037 | .1005 | .9241 | 47.56 |
| Global PE + FAVOR+ | 4185 | .005229 | .006987 | .006108 | .005482 | .015944 | .0775 | .2316 | 13.24 |
| Nonlinear decoder | 4261 | .005171 | .006144 | .005657 | .005090 | .015941 | .0943 | .2577 | 13.96 |

The decoder reduced mean MAE by 7.38% against the previous efficient variant and 1.10% against the timed PE-MLP refit. Against the latter, error rose 3.16% on Tube and fell 4.41% on Vessel. Against archived PE-MLP scores (Tube .004897, Vessel .006634), mean MAE fell 1.87% with the same win/loss pattern. Both near-surface MAE and Chamfer were worse on both shapes against the timed PE-MLP. The small overall advantage depends on the metric and needs independent replication.

The 3–24–16 routing network retains distance modulation. The shared 6–16–8 context network encodes anchor position and normal. The 35–39–39–1 SiLU decoder combines the aggregated context and four-band absolute PE including xyz, then adds the weighted tangent plane. This is an extension of the separable baseline. A nonlinear correction after averaging generally differs from averaging per-expert corrections. Widths also changed to match the budget, limiting attribution to the decoder alone.

With fixed feature count, cache construction is O(K) and each cached query is O(1) in K. The 256 × 12 moment and 256 log masses occupy 13 KiB. Building them took about 0.174 ms (median of 30 calls per mesh after five warmups). Rebuild whenever weights or anchors change. Maximum absolute discrepancy from explicit random feature attention was below 5e-7 over both holdouts. Dot MACs cover linear layers, feature projection, aggregation and tangent dot product, excluding nonlinear and elementwise costs. The decoder used 11,576 per point against 13,236 for its predecessor, yet took 5.47% longer at 8,192 points.

Timing uses FP32 on Apple M1, four CPU threads, resident validation queries and 11 interleaved blocks. Values average per-mesh medians excluding setup. The largest workload uses chunks of 256. At that size the decoder was 3.41× as fast as M2 but took 2.58× as long as PE-MLP. Single-point savings over M2 were small even before setup.

From the repository root with the pinned caches, M2, refit PE-MLP and prior FAVOR+ checkpoints available, run

```sh
python scripts/efficient_decoder.py
python scripts/efficient_pe_eval.py --decoder
```

See [per-model measurements](models.csv) and [timing blocks](timings.csv).
