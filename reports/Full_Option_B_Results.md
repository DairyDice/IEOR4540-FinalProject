# Formal results across ShapeNetCore and Thingi10K

The verified tables cover 74/74 planned fits, including 37/37 ShapeNetCore and 37/37 Thingi10K fits. Values are from independently seeded formal test queries after validation-based checkpoint selection. Each fit used seed 4540 and the shared 10,000-step CPU protocol. Results describe these selected objects and this seed.

## Original ShapeNet assets

The first original OBJ meeting all checks in each preselected category takes priority. Only after exhausting the original category may an exact opposite-winding copy of the same triangle be removed. The first source winding is retained and all geometry and SDF checks are repeated. Coordinates, face interiors and boundaries are preserved. The candidate ledgers include exclusions in source-ID order.

| Category | Original model ID | Raw candidates screened | Input faces | Exact copies removed | Study faces | Ray sign agreement |
|---|---|---|---|---|---|---|
| chair | 117c0e0aafc0c3f81015cdff13e6d9f3 | 60 | 112 | 0 | 112 | 512/512 |
| bottle | 10f709cecfbb8d59c2536abb1e8e5eab | 498 | 4312 | 2156 | 2156 | 512/512 |
| vessel | 933382c8b6cc6e24f0cdce9bd16b6c9a | 1100 | 2174 | 0 | 2174 | 512/512 |
| lamp | 11913615a1b732d435836c728d324152 | 2318 | 1056 | 528 | 528 | 512/512 |
| bench | b6b10e519fed3c9ea9d99888ae8a3eb5 | 1813 | 856 | 428 | 428 | 512/512 |
| table | 104c5225ef0a288ff932326d9778e21b | 8436 | 472 | 236 | 236 | 512/512 |

Each registered input passed the single-body, watertight, consistent-winding, nondegeneracy and unique-face screens. PyMeshLab detected zero nonmanifold vertices and intersecting faces. All 128 outward-normal probe pairs had the expected signs. The original model IDs, hashes, processed hashes and source revision are in [the inventory](shapenet/inventory.json). The data were accessed for this educational project. [ShapeNetCore terms and citation](https://huggingface.co/datasets/ShapeNet/ShapeNetCore)

## Main model and sampling comparisons

Each object has equal weight within its dataset. Near-surface queries have |SDF| ≤ 0.03. Chamfer is the symmetric unsquared distance on reconstructed surfaces, averaged over available reconstructions. Coverage counts identify missing zero surfaces.

| Dataset | Model | Placement | Meshes | MAE | Near MAE | Chamfer | Surfaces recovered |
|---|---|---|---|---|---|---|---|
| Thingi10K | pe | none | 6 | 0.00682 | 0.00588 | 0.02141 | 6 |
| Thingi10K | ordinary | fps | 6 | 0.01927 | 0.01645 | 0.04276 | 6 |
| Thingi10K | modulated | fps | 6 | 0.01603 | 0.01434 | 0.03691 | 6 |
| Thingi10K | modulated | random | 6 | 0.01779 | 0.01531 | 0.04006 | 6 |
| Thingi10K | modulated | curvature | 6 | 0.01612 | 0.01465 | 0.03852 | 6 |
| ShapeNetCore | pe | none | 6 | 0.00481 | 0.00397 | 0.01802 | 6 |
| ShapeNetCore | ordinary | fps | 6 | 0.01177 | 0.00956 | 0.02659 | 6 |
| ShapeNetCore | modulated | fps | 6 | 0.01103 | 0.00893 | 0.02500 | 6 |
| ShapeNetCore | modulated | random | 6 | 0.01206 | 0.00961 | 0.02647 | 6 |
| ShapeNetCore | modulated | curvature | 6 | 0.01010 | 0.00822 | 0.02347 | 6 |

| Mesh | PE MAE | Ordinary MAE | Modulated random | Modulated FPS | Modulated curvature |
|---|---|---|---|---|---|
| thingi-34785 | 0.00639 | 0.02047 | 0.01579 | 0.01583 | 0.01495 |
| thingi-39573 | 0.00486 | 0.01117 | 0.01026 | 0.01047 | 0.01058 |
| thingi-40443 | 0.00582 | 0.01998 | 0.01952 | 0.01504 | 0.01434 |
| shapenet-chair | 0.00655 | 0.01802 | 0.02008 | 0.01715 | 0.01669 |
| shapenet-table | 0.00514 | 0.01363 | 0.01004 | 0.01037 | 0.00984 |
| shapenet-vessel | 0.00663 | 0.01235 | 0.01673 | 0.01421 | 0.01125 |
| thingi-45009 | 0.00858 | 0.02293 | 0.02139 | 0.01692 | 0.01685 |
| thingi-36069 | 0.00490 | 0.01331 | 0.01268 | 0.01197 | 0.01675 |
| thingi-39572 | 0.01041 | 0.02777 | 0.02708 | 0.02593 | 0.02327 |
| shapenet-lamp | 0.00220 | 0.00232 | 0.00259 | 0.00225 | 0.00217 |
| shapenet-bottle | 0.00307 | 0.00711 | 0.00668 | 0.00805 | 0.00684 |
| shapenet-bench | 0.00527 | 0.01717 | 0.01624 | 0.01417 | 0.01381 |

PE-MLP had lower overall test MAE than both main MoE models on 12/12 completed meshes. Curvature-weighted FPS improved on FPS on 10/12 objects and on random placement on 9/12. All three placement fits share the distance-modulated architecture and the same query splits.

## Accuracy and query cost at matched expert counts

The clip and chair were designated before comparative model evaluation. Each row compares the full distance-modulated MoE and its context-separable FAVOR+ variant at the same K. Inference latency is local CPU time for a batch of 128 queries. Some ShapeNet measurements coincided with dataset screening, so small latency differences warrant caution.

| Mesh | K | Full MAE | Efficient MAE | Full ms | Efficient ms | Fixed-weight kernel difference | Cache max difference |
|---|---|---|---|---|---|---|---|
| thingi-40443 | 16 | 0.01635 | 0.01765 | 0.61400 | 0.21740 | 0.11973 | 4.2e-07 |
| thingi-40443 | 32 | 0.01504 | 0.01759 | 0.86258 | 0.24940 | 0.08669 | 4.8e-07 |
| thingi-40443 | 64 | 0.01487 | 0.02029 | 1.55912 | 0.23958 | 0.08154 | 3.6e-07 |
| thingi-40443 | 128 | 0.01104 | 0.01804 | 4.29381 | 0.21960 | 0.09230 | 3.9e-07 |
| shapenet-chair | 16 | 0.02066 | 0.01691 | 0.55756 | 0.22162 | 0.26579 | 4.8e-07 |
| shapenet-chair | 32 | 0.01715 | 0.01589 | 0.81012 | 0.22017 | 0.22390 | 3.1e-07 |
| shapenet-chair | 64 | 0.01429 | 0.01571 | 1.65446 | 0.25458 | 0.10776 | 4.8e-07 |
| shapenet-chair | 128 | 0.01248 | 0.01727 | 9.41717 | 0.48065 | 0.11851 | 6.6e-07 |

The full-versus-efficient MAE includes changes in correction factorization, kernel and optimization. The fixed-weight kernel column changes only the attention computation on 128 queries. Cache differences compare explicit and cached evaluation of the same features. The matched exact-softmax separable training control and validation curves are documented in the [Thingi10K analysis](Thingi10K_Interim.md).

## Measured computation

The stage totals below sum recorded timings. Preprocessing includes cache access and holdout setup within each invocation. Optimization and validation are separately instrumented. Historic promoted clip checkpoints carry some additional inherited time. Dataset screening and remote access are outside these totals.

| Dataset | Optimization min | Validation min | Reconstruction min | Other evaluation min | Preprocessing min |
|---|---|---|---|---|---|
| Thingi10K | 23.61 | 1.31 | 0.96 | 0.50 | 0.11 |
| ShapeNetCore | 30.93 | 1.74 | 1.17 | 0.42 | 1.01 |

Fit invocation totals were 27.11 minutes for Thingi10K and 35.82 minutes for ShapeNetCore, or 62.93 minutes combined. Direct wall timers were available for 64/74 fits. The remaining totals use recorded component timings. Screening, downloads, diagnostics and report preparation are additional. All formal work ran on the local CPU.
