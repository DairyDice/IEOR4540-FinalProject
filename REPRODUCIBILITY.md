# Reproducing the results

Run commands from the top-level project directory. Start with a pristine copy. Some research scripts write tables or figures under `reports/`, so use a separate working copy for reruns.

## 1. Inspect the saved evidence

```sh
python3 scripts/audit_project2.py
python3 scripts/verify_release.py
```

Both commands work offline with standard Python 3.12. Leave Python assertions enabled. The first checks counts and matched comparisons, recomputes group statistics and verifies the timing aggregation. The final line should read `Paired and timing summaries verified.` The second checks all distributed files listed in [SHA256SUMS.txt](SHA256SUMS.txt), four source identities and the archived reference tables. Neither command evaluates weights.

[Milestone records](provenance/milestones.json) preserve original revision IDs. V1 (5572ef2) has 74 fits, Phase 1 (339a6b5) has 9 new fits, and Phase 2 (4057013) has 36 matched observations including 12 V1 fits. The later study uses the core from c2cb3d8. The first three versions of `sdf/` are stored under `provenance/`. Their digests use the original trainer's sorted Python filenames and file bytes. The release reads frozen table bytes after checking the corresponding digest, replacing two historical `git show` calls. No original Git objects or research accounts are required for these checks.

## 2. Test the implementation offline after installation

Use Python 3.12 on macOS or Linux. The trainer uses POSIX file locking. The original CPU environment used Python 3.12.2 and PyTorch 2.7.1. The following commands include dependencies for the geometry and offline importer tests.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.7.1' -r requirements.txt
python -m pip install -r requirements-geometry.txt 'huggingface_hub==0.36.0'
python -m unittest discover -s tests -v
python -m sdf.manifest
```

The suite has 26 tests, including synthetic geometry and local importer fixtures. An invalid single-triangle fixture can trigger a Trimesh volume warning before rejection. The manifest prints the 74 planned V1 configurations without fitting. Core package versions used for the original CPU runs included NumPy 2.4.6, SciPy 1.15.3, Trimesh 5.2.2, Rtree 1.4.1, scikit-image 0.26.0 and Matplotlib 3.10.0.

To regenerate Phase 2 statistics and figures from the four packaged per-mesh tables, run `python scripts/phase2_results.py` in a working copy. This overwrites summaries, plots and the findings document. Figure bytes can vary with fonts and library versions.

## 3. Work with original trained models

Raw data, query caches, checkpoints, per-run logs and surfaces are external. A dataset account alone cannot supply the original checkpoints. The CSV fields `artifact` and related path columns refer to local run directories. For checkpoint-level checks, restore the matching directories under `runs/`, prepared study and holdout files under `data/cache/` and the selected [meshes](DATASETS.md). Keep filenames, configuration records, source hashes, anchor indices and surfaces intact. Only load weights from a trusted source.

With those prerequisites in place, the following commands check archived models.

```sh
python scripts/verify_wave.py thingi-40443 --archived-v1
python scripts/phase1.py verify
python scripts/phase2.py verify thingi-39573
python scripts/evaluate_exact_controls.py --output runs/exact_separable_holdout
```

Phase 2 verification rewrites the per-mesh CSV. The last command needs the two exact-separable checkpoints for Clip and Chair plus their matching caches. The initial exact controls were validation-only. Their later holdout results are in [exact_controls.csv](reports/final/exact_controls.csv).

## 4. Run new fits only if needed

Training needs the Git executable for optional revision logging, even in a directory without Git history. Restore inputs using [Datasets](DATASETS.md). For a new fit with the current implementation, the following example runs the original three core configurations on Clip.

```sh
python scripts/study_wave.py thingi-40443 core
```

The `sampling` wave adds random and weighted FPS. The `sweep` wave applies to Clip and Chair only. Training uses Adam, 10,000 steps and validation-selected checkpoints. Historical paths and timings can differ on a fresh run. The original Clip study also reused pilot optimization state. Preserve the supplied CSVs when comparing a new run to the archive.

To reconstruct the historical implementation for a stage, use a fresh extraction for that stage. Before fitting, move its top-level `sdf` directory aside and copy the complete corresponding source directory into its place. For example, in a disposable copy for V1:

```sh
mv sdf sdf_submission
cp -R provenance/v1/sdf sdf
python -m sdf.manifest
```

Use `provenance/phase1/sdf` or `provenance/phase2/sdf` in separate fresh copies for those stages. Keep the submission core for later models. Source replacement intentionally changes the release checksum. Historical verification uses the archived identities and actual saved artifacts. Fresh fits can reproduce the procedure without matching every archived checksum or timing. Stage commands such as `python scripts/phase1.py run` and `python scripts/phase2.py run thingi-39573` require their V1 reference runs and caches. Phase 1 also uses the Clip exact control. The frozen comparison checks are strict about paths and identifiers.

## 5. Follow the later comparisons

Follow each study's prerequisites before launching its scripts. The links below point to local protocols, measured results and commands.

1. [Local encoding](reports/local_pe_panel/README.md), [architecture screen](reports/architecture/README.md) and [M2 panel](reports/architecture/full/README.md).
2. [M2 expert counts](reports/m2_k/README.md), [paired baseline runs](reports/m2_seeds/README.md) and [cost](reports/m2_cost/README.md).
3. [Efficient encoding](reports/efficient_pe/README.md), [nonlinear decoder](reports/efficient_decoder/README.md), [decoder panel](reports/efficient_decoder/full/README.md) and [three-seed evaluation](reports/efficient_decoder/seeds/README.md).
4. [Latency scaling](reports/efficient_decoder/latency_k/README.md) uses random weights. Trained-model timing uses separate measurements. Compare within a single machine and workload.
