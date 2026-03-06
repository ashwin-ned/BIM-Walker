# databim - Phase 1

Phase 1 is a standalone IFC walkthrough generator.

Input:
- IFC file

Output:
- RGB frames
- metric depth
- camera poses
- BIM point cloud (`.ply`)
- run metadata

This phase does not run DAAAM yet.

## Phase 1 Pipeline
1. Load IFC (Bonsai path first, IFC geometry fallback otherwise).
2. Build scene geometry and bounds in Blender.
3. Generate camera trajectory (`auto`: semantic -> occupancy -> ellipse fallback).
4. Smooth trajectory and enforce global `+Z` up orientation.
5. Render RGB + depth + poses.
6. Optionally run output cleanup (`--output-cleanup true`) to remove low-value frames and reindex outputs.
7. Save summary, logs, and trajectory visualization.

## Requirements
- `mamba` env `databim`
- Blender (headless)
- Python deps in env: `ifcopenshell`, `numpy`, `Pillow`
- Optional Bonsai addon for direct IFC load (`bpy.ops.bim.load_project`)

## Quick Start
```bash
source /mnt/data/home/anedung/miniforge3/etc/profile.d/conda.sh
conda activate databim
cd /mnt/data/home/anedung/projects/databim
```

Render one IFC with fixed frame count:
```bash
python scripts/render_ifc.py \
  --ifc data/BasicHouse.ifc \
  --out artifacts/step1/basichouse \
  --frames 500 \
  --importer ifcgeom \
  --color-mode class \
  --output-cleanup true \
  --blender /usr/bin/blender
```

Render with automatic frame count:
```bash
python scripts/render_ifc.py \
  --ifc data/BasicHouse.ifc \
  --out artifacts/step1/basichouse_auto \
  --auto-frame-spacing-m 0.35 \
  --min-clearance-m 0.8 \
  --output-cleanup true \
  --blender /usr/bin/blender
```

Cleanup only on an existing output:
```bash
python scripts/postprocess_cleanup.py --out artifacts/step1/basichouse_auto
```

## Main CLI
Script: `scripts/render_ifc.py`

Core options:
- `--ifc`: input IFC path
- `--out`: output directory
- `--frames`: fixed frame count; omit for auto-estimation
- `--auto-frame-spacing-m`: spacing target used by auto frame estimation
- `--min-clearance-m`: clearance target during trajectory generation
- `--trajectory-algorithm auto|semantic|occupancy|ellipse`: planner selection
- `--export-pointcloud true|false`: export a colored scene point cloud (default `true`)
- `--pointcloud-max-points`: cap point count in exported cloud
- `--pointcloud-voxel-m`: voxel downsample size in meters (`0` disables)
- `--output-cleanup true|false`: run post-cleanup (default `false`)
- `--importer auto|bonsai|ifcgeom`: import strategy
- `--color-mode class|object|none`: semantic coloring mode
- `--ifcgeom-up-axis y|z`: fallback geometry up-axis normalization
- `--blender`: explicit Blender binary path

## Output Layout
Each run in `--out` writes:
- `rgb/*.png`
- `depth_exr/*.exr`
- `depth_png16/*.png`
- `pose/poses.txt`
- `pointcloud/scene.ply`
- `camera_info.json`
- `frames.json`
- `trajectory_topdown.svg` (top-down path, red-blue gradient encodes camera height)
- `render_summary.json`
- `run_blender_log.json`
- `frame_filter_report.json` (only when cleanup is enabled)

## Rendered Examples
The repository includes sample outputs in `examples/` copied from `artifacts/step1/basichouse_auto`:
- Frame `000016`
- Frame `000135`
- `trajectory_topdown.svg`

Depth examples are additionally visualized with an Inferno colormap:
- `examples/depth_inferno_000016.png`
- `examples/depth_inferno_000135.png`

### Frame 000016
RGB:

![RGB 000016](examples/rgb_000016.png)

Depth (Inferno colormap):

![Depth Inferno 000016](examples/depth_inferno_000016.png)

### Frame 000135
RGB:

![RGB 000135](examples/rgb_000135.png)

Depth (Inferno colormap):

![Depth Inferno 000135](examples/depth_inferno_000135.png)

### Trajectory
Top-down trajectory (`red -> blue` color gradient indicates camera elevation high -> low):

![Trajectory Topdown](examples/trajectory_topdown.svg)

## How Phase 1 Works Internally
1. Import:
`auto` tries Bonsai IFC import first. If unavailable, pipeline falls back to IFC -> OBJ via `ifcopenshell` geometry export.
2. Trajectory:
`auto` first tries IFC semantics (`IfcSpace`/`IfcDoor` style waypoints), then occupancy-grid free-space coverage, and finally ellipse fallback.
All planners are post-processed with smoothing and clearance checks.
3. Camera:
Uses stable look-at orientation with global world up fixed to `+Z` to prevent upside-down roll flips.
4. Rendering:
Renders RGB PNG, depth EXR, normalized depth PNG16, and writes poses/intrinsics metadata.
5. Point Cloud:
Samples IFC mesh surfaces and exports a colored point cloud as `pointcloud/scene.ply`.
6. Cleanup (optional):
Runs post-generation quality filtering and reindexes kept frames sequentially.

## Troubleshooting
1. Blender not found:
Pass `--blender /absolute/path/to/blender`.
2. Bonsai missing:
Use `--importer ifcgeom`.
3. Too many close-wall frames:
Increase `--min-clearance-m` and enable `--output-cleanup true`.
4. Inverted or unstable views:
Try the other axis convention with `--ifcgeom-up-axis y|z`.
5. Force a specific planner:
Use `--trajectory-algorithm semantic|occupancy|ellipse` (or leave default `auto`).

## Phase 2 TODO (DAAAM Integration)
1. Define stable dataset adapter from Phase 1 outputs to DAAAM expected inputs.
2. Add `run_phase2_daaam.py` orchestration over all generated buildings.
3. Pin and validate DAAAM fork/version + config bundle for reproducibility.
4. Export DAAAM/Hydra graph outputs into `artifacts/phase2/...`.
5. Add IFC graph export and IFC<->DAAAM alignment mapping.
6. Add end-to-end validation command (`phase1 + phase2`) with report.
7. Add split manifests (train/val/test) and packaging format for benchmark release.
8. Add failure recovery (resume from last successful building/frame range).
9. Add deterministic run metadata: git SHAs, env package snapshot, hardware fingerprint.
10. Add CI smoke test: one IFC, short run, phase2 graph artifacts verified.
