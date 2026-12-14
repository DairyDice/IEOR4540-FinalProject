# Data access and preprocessing

The offline checks in the [README](README.md) need no downloads. Full mesh fitting requires local data. This distribution contains mesh identifiers, selection records, checksums and performance measurements. It excludes meshes, sampled queries, learned weights, reconstructed surfaces and account credentials.

## Thingi10K

We used Gear, Plate, Clip, Knob, Tube and Bracket. The [selection record](configs/selection.json) lists the dataset revision, creators, object-specific licenses, hashes and exclusions. The [mesh registry](configs/meshes.json) supplies local filenames. Preserve each object's attribution and license when using it.

```sh
python scripts/fetch_thingi.py
```

This retrieves the six selected STL files and verifies their SHA-256 digests. Add `--metadata` to fetch the source audit tables as well. We screened for reported self-intersections and coplanar intersections, then checked the selected geometry locally. See the [mesh audit](reports/mesh_audit.json) and [Thingi10K dataset](https://huggingface.co/datasets/Thingi10K/Thingi10K).

## ShapeNetCore v2

We used Chair, Table, Vessel, Lamp, Bottle and Bench. See the [inventory](reports/shapenet/inventory.json), [candidate ledgers](reports/shapenet/) and [per-mesh exclusions and face counts](reports/Full_Option_B_Results.md). The [official ShapeNetCore page](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) is the access request and terms page. Actual downloads require approval. Use only your own authorized account. Keep local credentials and all restricted assets outside the submission.

After [installing the project dependencies](REPRODUCIBILITY.md), sign in interactively, then run the selective importer.

```sh
hf auth login
hf auth whoami
python scripts/shapenet_replay.py
```

Use `--category chair` on the last command to restore only Chair. The importer uses the pinned repository revision and reads the six specified OBJ members from the official category archives. It checks the original and processed digests, repeats the geometry checks and registers the local paths in `data/meshes.local.json`.

The selection procedure favored valid originals in sorted ID order. Where an entire category failed, the only fallback was to keep the first triangle in an exact opposite-winding pair and discard its coincident reverse. Table, Lamp, Bottle and Bench required this step. We rejected ambiguous groups and used no approximate vertex welding, hole filling or remeshing. Checks covered closed manifold geometry, winding, intersections, degeneracy, orientation and signed-distance consistency.

## Coordinates and evaluation

We centered the bounding box and scaled its longest side to 1.6 in a cube of side 2. Distances are negative inside. Each mesh has 65,536 training points, 8,192 validation points and 8,192 separate formal test points. Half of each split is uniform in the volume and half comes from Gaussian perturbations of surface points (standard deviation 0.025). Anchor selection uses a separate 8,192-point surface pool. Clip and Chair were designated for the expert-count study.

The formal holdout seed is 120315. The primary outcome is mean absolute error over all test queries. Near-surface MAE uses absolute true distance at most 0.03. Reconstruction uses a 65³ grid. Chamfer distance averages both directions of unsquared nearest-neighbor distance with 4,096 samples per surface.

## Dataset credits

- Q. Zhou and A. Jacobson. *Thingi10K: A Dataset of 10,000 3D-Printing Models*. 2016. Individual object credits appear in the selection record.
- A. X. Chang et al. *ShapeNet: An Information-Rich 3D Model Repository*. 2015. ShapeNetCore v2.
