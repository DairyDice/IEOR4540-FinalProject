# Phase 1 findings

The nine prespecified follow-up fits finished at 10,000 steps. All eight fits designated for evaluation yielded reconstructed surfaces. Both exact-separable controls use validation only. Each comparison uses the same mesh-specific V1 splits and seed 4540. The evaluation queries were already inspected in V1, so these results describe the two preselected objects under the frozen settings. Full-precision validation, evaluation, near-surface and Chamfer results are in the [matched measurements](matched_results.csv).

## Local coordinate representation

| Model | Trainable parameters | Clip validation / evaluation MAE | Chair validation / evaluation MAE |
|---|---:|---:|---:|
| Plain regular MLP | 4,217 | 0.03198 / 0.03226 | 0.02494 / 0.02507 |
| PE regular MLP | 4,265 | 0.00575 / 0.00582 | 0.00662 / 0.00655 |
| Full modulated MoE | 4,226 | 0.01516 / 0.01504 | 0.01754 / 0.01715 |
| Full MoE with PE on the correction offset | 4,188 | 0.00868 / 0.00881 | 0.00831 / 0.00821 |

Local PE reduced the full MoE's evaluation MAE by 41% on the clip and 52% on the chair. The regular PE baseline retained the lowest overall MAE on both. On the chair, the local-PE MoE had slightly lower near-surface MAE than the PE baseline (0.00531 versus 0.00559) and essentially equal Chamfer (0.01924 versus 0.01926). The baseline advantage therefore depends partly on which metric is being compared. These are parameter-matched representation comparisons with adjusted hidden widths.

## Exact attention and random feature dimension

| Trained K=32 model | Clip validation / evaluation MAE | Chair validation / evaluation MAE |
|---|---:|---:|
| Full modulated, exact softmax | 0.01516 / 0.01504 | 0.01754 / 0.01715 |
| Context-separable, exact softmax | 0.01378 / — | 0.01453 / — |
| Context-separable FAVOR+, 128 features | 0.01509 / 0.01502 | 0.01980 / 0.01987 |
| Context-separable FAVOR+, 256 features | 0.01754 / 0.01759 | 0.01569 / 0.01589 |
| Context-separable FAVOR+, 512 features | 0.01600 / 0.01594 | 0.01751 / 0.01757 |

The 3,033-parameter exact-separable control reached lower validation MAE than the 4,226-parameter full model on both objects. This comparison includes architecture, capacity and optimization effects. With separable values and matched trainable initialization, the exact-softmax control also attained lower validation MAE than each separately trained FAVOR+ width. The most accurate tested feature width varied by object. No common monotone accuracy gain emerged from increasing the dimension with this projection seed. V1's fixed-weight kernel substitutions measure sensitivity of an already trained predictor to changing its kernel. They answer a different question from these retraining comparisons.

## Independent CPU timings

Apple M1, FP32, four intra-operation threads, one inter-operation thread, warmed and preloaded inputs. Each reported latency is the median of nine block means. Each block contains twelve calls. All project training and screening had ended. Latency includes ordinary host scheduling variability. Batch timings measure the entire batch in milliseconds. The [complete timing table](benchmark.csv) provides medians, quartiles, cache build times, tensor dimensions and storage for every configuration. [Raw timing blocks](benchmark_blocks.csv) and [environment](benchmark_environment.json) are included.

| Mesh / model | K | Features | Batch 1 ms | Batch 128 ms | Cache build ms | Aggregate bytes | Model tensor bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clip PE baseline | — | — | 0.099 | 0.209 | — | 0 | 17,076 |
| Chair PE baseline | — | — | 0.048 | 0.102 | — | 0 | 17,076 |
| Clip full | 128 | — | 0.265 | 5.171 | — | 0 | 26,120 |
| Clip cached | 128 | 256 | 0.095 | 0.237 | 0.318 | 21,504 | 41,828 |
| Chair full | 128 | — | 0.193 | 4.605 | — | 0 | 26,120 |
| Chair cached | 128 | 256 | 0.094 | 0.244 | 0.327 | 21,504 | 41,828 |
| Chair cached | 32 | 128 | 0.094 | 0.210 | 0.193 | 10,752 | 23,140 |
| Chair cached | 32 | 256 | 0.094 | 0.237 | 0.204 | 21,504 | 33,380 |
| Chair cached | 32 | 512 | 0.097 | 0.312 | 0.248 | 43,008 | 53,860 |

At K=128 the full-to-cached speed ratio for 128 queries was 21.8 on the clip and 18.9 on the chair. The aggregate holds an m-by-20 moment matrix and m log masses, occupying exactly 4 × 21 × m bytes. With fixed feature and value dimensions, building it requires O(K) work. A cached query accesses these aggregates with an operation count independent of K. Total resident model tensors include learned keys, points, normals and random features; the retained model storage grows with K. The aggregate bytes are additional to model tensor storage. These figures exclude allocator overhead and temporary construction workspace.

Untrained scaling cases reached K=1024. At that size the full and cached batch-128 medians were 24.846 and 0.257 ms, and cached construction took 1.217 ms. The retained 256-feature aggregate still occupied 21,504 bytes, alongside 120,676 bytes of model tensors. Timings at individual K can fluctuate. These synthetic configurations supply no accuracy estimates.

## Tube sampling counterexample

![Matched FPS and curvature-weighted FPS surface diagnostics and cross sections](tube_comparison.png)

Orange rings mark all 32 anchors in a common orthographic projection. The dispersion column uses the training procedure's 16 Euclidean neighbors. The two middle columns show distance to the nearest anchor and absolute predicted SDF on true surface points. The right column shows absolute prediction error on the same y=0 slice, with the reference zero contour in cyan and the predicted contour dashed white. The rows share color limits; the two error columns clip at their respective pooled 99th percentiles. [Diagnostic measurements and anchor IDs](tube_diagnostics.json)

Curvature weighting placed 19 of 32 anchors in the top dispersion decile, compared with 8 for FPS. Among points in that decile, 80.8% had a nearly antiparallel neighbor with separation predominantly along the surface normal, compared with 20.3% elsewhere. The median normal displacement of these pairs was 0.0326. Close facing surfaces can therefore contribute to this proxy. The measurement does not identify the connectivity of every neighbor pair.

Mean coverage distance barely changed (0.10955 to 0.10964), while maximum distance rose from 0.21770 to 0.23827 and mean absolute prediction on true surface points rose from 0.00800 to 0.01527. Across the 8,192 surface points, the Spearman correlation between paired changes in coverage distance and absolute error was −0.066. Error also increased on average in regions where coverage improved. This single fit pair supports a change in placement and a degradation in prediction; local nearest-anchor distance alone explains little of the spatial pattern.

## Review before Phase 2

The follow-up supports a role for representation, shows useful cached inference at high K, and leaves feature-width ranking and the tube sampling effect dependent on the tested settings. For the reserved 24 fits, choose and record the four objects and two additional seed values before running them. Mark the tube as selected in response to its V1 outcome. Analyze paired differences within each mesh and seed, holding each original query split fixed. Changing the existing training seed jointly changes anchor placement, initialization and minibatch order, matching the proposed whole-pipeline robustness question.
