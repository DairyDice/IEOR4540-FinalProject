# Phase 3 • Local positional encoding across expert counts

## Design

Use the two original sweep meshes, Thingi10K Clip (40443) and ShapeNet Chair. Fit one network per mesh and budget. Compare the full distance-modulated MoE with raw offsets, the original Local PE correction (unscaled offsets with four bands π × 1, 2, 4, 8), and the efficient FAVOR+ variant. The global PE-MLP has no experts. Its single fit per mesh is shown as a horizontal line.

Six new Local PE fits at K = 16, 64 and 128 extend the two K = 32 fits from [V2 Phase 1](../v2_phase1/new_fits.csv). The other 18 reference rows come from the frozen [V1 archive](../formal/). All use training seed 4540, 10,000 Adam steps, batch size 256, learning rate 0.001 and minimum validation MAE checkpoint selection. Each new fit uses the original mesh-specific study cache, the original 8,192 formal queries (seed 120315) and the same reconstruction settings (65³ grid, 4,096 samples per surface). Near-surface MAE uses absolute target SDF ≤ 0.03. Lower is better on all metrics.

The primary comparison is overall test MAE at matched K. Also compare the smaller Local PE fits against the K = 128 raw-offset model. Cross-K runs use nested FPS sets and matched minibatch streams. Increasing K changes both coverage and the number of learned key parameters. Random draws for the correction can also differ with K. Encoding and correction width change together. These single-seed results on previously examined meshes are descriptive. They cannot establish a universal effect, an isolated mechanism or an inference speedup.

## Findings

Local PE reduced all three errors relative to the raw-offset MoE at every matched K on both meshes. At K = 16, Local PE used 3,932 parameters and had 19.63% lower overall MAE on Clip and 28.52% lower on Chair than the 5,762-parameter raw-offset MoE at K = 128. The global PE-MLP retained the lowest overall MAE on both meshes.

| Mesh | K | Original MAE | Local PE MAE | FAVOR+ MAE | PE-MLP MAE | Local PE near MAE | Local PE Chamfer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clip | 16 | 0.016353 | 0.008872 | 0.017655 | 0.005815 | 0.005909 | 0.022512 |
| Clip | 32 | 0.015036 | 0.008809 | 0.017593 | 0.005815 | 0.005976 | 0.023302 |
| Clip | 64 | 0.014867 | 0.007995 | 0.020292 | 0.005815 | 0.005684 | 0.023139 |
| Clip | 128 | 0.011039 | 0.006855 | 0.018041 | 0.005815 | 0.005408 | 0.022808 |
| Chair | 16 | 0.020659 | 0.008921 | 0.016913 | 0.006549 | 0.005750 | 0.019677 |
| Chair | 32 | 0.017148 | 0.008213 | 0.015885 | 0.006549 | 0.005315 | 0.019245 |
| Chair | 64 | 0.014287 | 0.008350 | 0.015712 | 0.006549 | 0.005394 | 0.019295 |
| Chair | 128 | 0.012481 | 0.007930 | 0.017267 | 0.006549 | 0.005498 | 0.019342 |

K = 128 yielded the lowest Local PE overall MAE on each mesh. Chair's overall error rose slightly from 32 to 64. The minimum Local PE Chamfer occurred at K = 16 on Clip and K = 32 on Chair. These are descriptive minima across the observed budgets.

![Test errors by expert count](errors.png)

## Reproduction

From the repository root, use the project environment with the Clip and Chair study and formal query caches. The script checks cache hashes, anchor prefixes, coverage, validation schedule, saved weights, test errors and reconstructed surface Chamfer for the six new fits. Existing reference metrics are read from CSVs.

```sh
python scripts/local_pe_k.py run
python scripts/local_pe_k.py verify
python scripts/local_pe_k.py summarize
```

The first command trains missing models in `runs/local_pe_k/` and verifies them. The second rechecks the completed checkpoints. The third regenerates the comparisons and figure using only [fits.csv](fits.csv). See [verified.csv](verified.csv) for the six new checkpoint records and [comparison.csv](comparison.csv) for relative reductions, computed as 100 × (1 − Local PE error / reference error). A positive reduction means lower error. The K = 0 entry denotes the global PE-MLP.
