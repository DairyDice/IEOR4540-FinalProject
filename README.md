# Mixture-of-Experts Signed Distance Fields

**IEOR 4540 · Data Mining · Fall 2026 · Project 2**

How much geometric accuracy does an efficient mixture retain when it aggregates expert information before answering a query? We fit a separate signed distance field (SDF) to each of six Thingi10K and six ShapeNetCore meshes. The paper accompanies the course submission. This repository contains the implementation, experiment settings and evidence behind the tables and figures.

## Check the saved results

From the extracted project root, run the following with Python 3.12. Both commands use only the standard library and work offline without Git, datasets or model weights.

```sh
python3 scripts/audit_project2.py
python3 scripts/verify_release.py
```

The first command checks experiment counts, paired results and timing summaries from saved CSVs. The second verifies checksums and source identities against the frozen milestones. For setup, unit tests and training prerequisites see [Reproducibility](REPRODUCIBILITY.md) and [Datasets](DATASETS.md).

## Main comparison

Mean results across 36 equally weighted mesh–seed pairs per model. Both mixtures use 32 FPS anchors. Latency measures a batch of 8,192 queries on an Apple M1 CPU with four threads and excludes cache construction. Smaller values are better.

| Model | Parameters | Test MAE | Near-surface MAE | Chamfer distance | Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| PE-MLP | 4,265 | 0.005886 | 0.004910 | **0.019617** | **5.69 ms** |
| Full M2 | 4,188 | **0.005577** | **0.004825** | 0.019714 | 49.33 ms |
| Cached decoder | 4,261 | 0.005606 | 0.004877 | 0.019688 | 14.51 ms |

M2 reduced test MAE by 5.25% relative to PE-MLP. The cached decoder achieved 3.40 times M2 throughput for this workload with 0.52% higher MAE. The main comparison uses refitted seed-4540 PE-MLP weights for both accuracy and timing. The original study retains its archived baseline. See [matched pairs](reports/efficient_decoder/seeds/pairs.csv), [group means](reports/efficient_decoder/seeds/summary.csv) and [timing blocks](reports/efficient_decoder/seeds/timings.csv).

![Decoder improvement in test MAE by object and seed](reports/efficient_decoder/seeds/mae.png)

## Methods and evidence

The original MoE corrects signed distances to anchor tangent planes and combines the estimates with attention. Distance modulation penalizes distant anchors. The separable model factors the correction into query and context vectors and uses FAVOR+ to cache weighted sums. M2 keeps full expert evaluation and adds Fourier features of global coordinates to the correction network. The cached nonlinear decoder instead applies a neural network after context aggregation. With fixed widths its cache takes linear work in the number of anchors to build, and the cost per cached query is independent of that count.

| Report topic | Evidence |
| --- | --- |
| Original models, sampling and expert counts | [V1 results](reports/Full_Option_B_Results.md) · [74 fits](reports/formal/) · [Settings](configs/protocol.json) |
| Encoding, separability and kernel approximation | [Phase 1 protocol](reports/v2_phase1/Protocol.md) · [Findings](reports/v2_phase1/Findings.md) · [Exact controls](reports/final/exact_controls.csv) |
| Sampling robustness | [Phase 2 protocol](reports/v2_phase2/Protocol.md) · [Paired differences](reports/v2_phase2/paired_differences.csv) · [Findings](reports/v2_phase2/Findings.md) |
| Architecture selection and accuracy versus K | [Development screen](reports/architecture/README.md) · [12-mesh panel](reports/architecture/full/README.md) · [M2 sweep](reports/m2_k/README.md) |
| Efficient architecture and timing | [Decoder](reports/efficient_decoder/README.md) · [Three seeds](reports/efficient_decoder/seeds/README.md) · [Latency versus K](reports/efficient_decoder/latency_k/README.md) |

The initial study comprised 74 + 9 + 24 = 107 distinct fits, including one validation-only follow-up. The later architecture and timing studies are separate. Tube and Vessel were development objects. Three seeds on each selected mesh describe repeated fits to the same geometry. Some holdouts were inspected during development. The large-K decoder scaling experiment used random weights and measures latency only.

## Project layout and attribution

- [sdf/](sdf/) implements data handling, models, training and evaluation. [configs/](configs/) pins selection and experiment settings.
- [scripts/](scripts/) contains importers, experiment drivers, audits and plotting tools. [tests/](tests/) covers model math, sampling, import and result checks.
- [reports/](reports/) contains scientific records. [provenance/](provenance/) preserves source snapshots and the original milestone identifiers.

The first team member prepared the meshes, built the original SDF pipeline and ran the original study and follow-ups. The second extended coordinate encoding, developed M2 and the cached decoder, and ran the additional comparisons and benchmarks. Both interpreted the results and revised the report. The submitted paper gives individual credits and references, including the course problem, NeRF positional encoding, Performer attention, Marching Cubes and both datasets.
