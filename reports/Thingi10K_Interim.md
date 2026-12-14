# V1 results on six Thingi10K meshes

December 3, 2026 · IEOR 4540 Project 2

## Evidence and scope

We completed all 37 prespecified Thingi10K fits in the team's 74-fit design. Each mesh has 65,536 training points, 8,192 validation points and 8,192 independently drawn formal-test points. Labels are negative inside, and the longest bounding-box edge is 1.6. One seed and six purposefully selected objects limit inference to this sample.

## Main comparison

| Model | Parameters | Mean SDF MAE | Mean near MAE | Mean Chamfer |
|---|---|---|---|---|
| PE-MLP | 4265 | 0.00682 | 0.00588 | 0.02141 |
| Ordinary MoE | 4225 | 0.01927 | 0.01645 | 0.04276 |
| Distance-modulated MoE | 4226 | 0.01603 | 0.01434 | 0.03691 |

Means weight each mesh equally. Near MAE uses |SDF| ≤ 0.03. Chamfer averages the two unsquared surface distances using 4,096 area samples per surface at 65³ reconstruction resolution. 37/37 runs yielded a zero surface. Per-mesh SDF MAE follows.

| File ID | Geometry | PE-MLP | Ordinary MoE | Distance-modulated MoE |
|---|---|---|---|---|
| 34785 | gear assembly component | 0.00639 | 0.02047 | 0.01583 |
| 39573 | broad plate | 0.00486 | 0.01117 | 0.01047 |
| 40443 | thin clip | 0.00582 | 0.01998 | 0.01504 |
| 45009 | knob | 0.00858 | 0.02293 | 0.01692 |
| 36069 | tube | 0.00490 | 0.01331 | 0.01197 |
| 39572 | bracket | 0.01041 | 0.02777 | 0.02593 |

## Expert placement at K = 32

| Placement | Mean SDF MAE | Mean near MAE | Mean Chamfer | Mean pool distance | Mean maximum pool distance |
|---|---|---|---|---|---|
| random | 0.01779 | 0.01531 | 0.04006 | 0.17246 | 0.41506 |
| fps | 0.01603 | 0.01434 | 0.03691 | 0.15564 | 0.29298 |
| curvature | 0.01612 | 0.01465 | 0.03852 | 0.16071 | 0.33544 |

Curvature-weighted FPS reduced overall MAE on 4/6 meshes relative to ordinary FPS and 4/6 relative to random sampling. All comparisons retrained the same distance-modulated model with the same query splits and optimizer stream.

## Expert budget and query latency on the clip

The thin filament clip was designated before model fitting. Each pair shares the same K, anchors, training budget and test points. Timing is CPU inference with preloaded inputs. Batch timings are milliseconds for the whole batch.

| K | Model | SDF MAE | Near MAE | Chamfer | One query ms | 128 queries ms | Cache build ms |
|---|---|---|---|---|---|---|---|
| 16 | modulated | 0.01635 | 0.01334 | 0.03139 | 0.10196 | 0.61400 | — |
| 16 | efficient | 0.01765 | 0.01299 | 0.03613 | 0.08494 | 0.21740 | 0.1781 |
| 32 | modulated | 0.01504 | 0.01100 | 0.02906 | 0.10823 | 0.86258 | — |
| 32 | efficient | 0.01759 | 0.01378 | 0.03622 | 0.10221 | 0.24940 | 0.2271 |
| 64 | modulated | 0.01487 | 0.01158 | 0.02956 | 0.13015 | 1.55912 | — |
| 64 | efficient | 0.02029 | 0.01281 | 0.04142 | 0.08558 | 0.23958 | 0.2440 |
| 128 | modulated | 0.01104 | 0.00821 | 0.02523 | 0.16983 | 4.29381 | — |
| 128 | efficient | 0.01804 | 0.01210 | 0.03571 | 0.08508 | 0.21960 | 0.2511 |

![Clip budget comparison](clip_budget.png)

## What changes when the correction is factorized

At K=32 the best validation MAEs were 0.01516 for the full model, 0.01378 for an exact-softmax context-separable control and 0.01754 for the separately trained FAVOR+ model. The separable model has 3033 parameters and the full model has 4226. The first contrast includes capacity and optimization effects. The two separable models share initialization, architecture and minibatches; training through different kernels changes the resulting weights.

At fixed trained FAVOR+ weights, changing only to exact softmax changed predictions by mean absolute 0.08669 on 128 clip test queries. Cached versus explicit evaluation with the same features differed by at most 4.8e-07 across these checks at four K values. These measurements distinguish numerical cache accuracy from kernel approximation and task-level prediction error.

## Convergence and geometry checks

![Training minibatch and fixed validation MAE](convergence.png)

At 500, 2,000, 5,000 and 10,000 steps the full modulated model reached validation MAE 0.04820, 0.03311, 0.02162 and 0.01516. At 10,000 steps the PE baseline reached 0.00580 and ordinary MoE 0.02005. We froze a common 10,000-step ceiling and selected weights by validation. The PE baseline has four frequency bands; the experts use raw normalized local coordinates with a learned residual. Capacity is close for the three main models. Their representations differ, so the baseline advantage cannot be attributed to attention alone.

The modulated model's effective expert count per query decreased from 23.3 to 4.87 out of 32. Its effective usage averaged across queries was 19.48 at 10,000 steps. Mean absolute residual and tangent contributions were 0.100 and 0.234 after attention weighting. This documents early diffuse weighting and subsequent specialization; it does not establish that individual experts are duplicates.

The six meshes passed independent self-intersection and nonmanifold checks, plus 512 sign comparisons per mesh. Icosphere refinement reduced the maximum measured smooth-sphere discrepancy from 0.01416 (level 2) to 0.00358 (3) and 0.00089 (4), within the radial face-gap bound at every level.

## Local compute

| Six-mesh stage | Accumulated minutes |
|---|---|
| Optimization updates | 23.61 |
| Validation | 1.31 |
| 65³ grid and reconstruction | 0.96 |
| Other evaluation and rendering | 0.50 |
| Cache loading and formal holdout preparation | 0.11 |

Original 500-step warm starts have combined timing for three promoted fits. Training-loop total including measured checkpoint overhead and inherited time was 25.3 minutes. Cold study preprocessing on the three additions took 4.6–10.7 seconds per mesh. Existing core caches were reused.

Observed or component-reconstructed end-to-end time for 37 fits was 27.1 minutes, with full invocation measurements on 27 fits.
