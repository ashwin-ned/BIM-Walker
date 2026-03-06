#!/usr/bin/env python3
"""Step 1 CLI: render RGB, depth, and camera poses from IFC with Blender."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render IFC to RGB/DEPTH/POSE dataset")
    p.add_argument("--ifc", required=True, help="Path to IFC file")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--frames", type=int, default=None, help="Number of frames; omit for automatic estimation")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--fov-deg", type=float, default=75.0)
    p.add_argument("--near", type=float, default=0.05)
    p.add_argument("--far", type=float, default=100.0)
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--auto-frame-spacing-m",
        type=float,
        default=0.35,
        help="Target camera spacing in meters when --frames is omitted",
    )
    p.add_argument(
        "--min-clearance-m",
        type=float,
        default=0.8,
        help="Minimum camera-to-geometry clearance target in meters",
    )
    p.add_argument(
        "--trajectory-algorithm",
        default="auto",
        choices=["auto", "semantic", "occupancy", "ellipse"],
        help="Trajectory planner: semantic (IfcSpace/IfcDoor), occupancy (geometry grid), ellipse (legacy), or auto",
    )
    p.add_argument("--blender", default="blender", help="Blender binary path")
    p.add_argument(
        "--importer",
        default="auto",
        choices=["auto", "bonsai", "ifcgeom"],
        help="Import strategy: bonsai only, ifcgeom fallback only, or auto (default)",
    )
    p.add_argument(
        "--color-mode",
        default="class",
        choices=["none", "object", "class"],
        help="RGB material coloring strategy",
    )
    p.add_argument(
        "--ifcgeom-up-axis",
        default="y",
        choices=["y", "z"],
        help="Up axis of IFC->OBJ fallback geometry before Blender normalization",
    )
    p.add_argument(
        "--output-cleanup",
        default="false",
        choices=["true", "false"],
        help="Run post-generation cleanup/reindex pass (default: false)",
    )
    p.add_argument(
        "--export-pointcloud",
        default="true",
        choices=["true", "false"],
        help="Export a colored BIM point cloud (.ply) from IFC geometry (default: true)",
    )
    p.add_argument(
        "--pointcloud-max-points",
        type=int,
        default=250000,
        help="Maximum number of points in exported point cloud",
    )
    p.add_argument(
        "--pointcloud-voxel-m",
        type=float,
        default=0.03,
        help="Optional voxel downsample size in meters (0 disables)",
    )
    return p.parse_args()


def resolve_blender_binary(blender_arg: str, root: Path) -> str | None:
    user_path = Path(blender_arg).expanduser()
    if user_path.is_absolute() or "/" in blender_arg:
        if user_path.exists():
            return str(user_path)
        return None

    on_path = shutil.which(blender_arg)
    if on_path:
        return on_path

    for candidate in sorted((root / "tools").glob("blender-*/blender")):
        if candidate.exists():
            return str(candidate)

    return None


def build_blender_cmd(
    blender_bin: str,
    script_path: Path,
    out_dir: Path,
    args: argparse.Namespace,
    *,
    ifc_path: Path | None = None,
    mesh_path: Path | None = None,
    labels_path: Path | None = None,
    mesh_up_axis: str = "z",
) -> list[str]:
    cmd = [
        blender_bin,
        "--background",
        "--python-exit-code",
        "2",
        "--python",
        str(script_path),
        "--",
        "--out",
        str(out_dir),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--fov-deg",
        str(args.fov_deg),
        "--near",
        str(args.near),
        "--far",
        str(args.far),
        "--fps",
        str(args.fps),
        "--seed",
        str(args.seed),
        "--color-mode",
        str(args.color_mode),
        "--auto-frame-spacing-m",
        str(args.auto_frame_spacing_m),
        "--min-clearance-m",
        str(args.min_clearance_m),
        "--trajectory-algorithm",
        str(args.trajectory_algorithm),
        "--export-pointcloud",
        str(args.export_pointcloud),
        "--pointcloud-max-points",
        str(args.pointcloud_max_points),
        "--pointcloud-voxel-m",
        str(args.pointcloud_voxel_m),
    ]

    if args.frames is not None:
        if int(args.frames) < 1:
            raise ValueError("--frames must be >= 1 when provided")
        cmd.extend(["--frames", str(int(args.frames))])

    if ifc_path is not None:
        cmd.extend(["--ifc", str(ifc_path)])
    if mesh_path is not None:
        cmd.extend(["--mesh", str(mesh_path)])
        cmd.extend(["--mesh-up-axis", mesh_up_axis])
    if labels_path is not None:
        cmd.extend(["--labels", str(labels_path)])

    return cmd


def run_command(cmd: list[str]) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
    except FileNotFoundError:
        return {
            "command": cmd,
            "returncode": 2,
            "stdout": "",
            "stderr": f"Blender binary not found: {cmd[0]}",
        }

    return {
        "command": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def convert_ifc_to_obj(ifc_path: Path, obj_path: Path) -> dict[str, Any]:
    try:
        import ifcopenshell
        import ifcopenshell.geom
    except Exception as exc:
        raise RuntimeError(
            "ifcopenshell with geom support is required for --importer ifcgeom/auto fallback: "
            f"{exc}"
        ) from exc

    model = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()

    # Stable world-space geometry export for Blender OBJ import.
    if hasattr(settings, "USE_WORLD_COORDS"):
        settings.set(settings.USE_WORLD_COORDS, True)
    if hasattr(settings, "DISABLE_TRIANGULATION"):
        settings.set(settings.DISABLE_TRIANGULATION, False)

    iterator = ifcopenshell.geom.iterator(settings, model, max(1, os.cpu_count() or 1))
    if not iterator.initialize():
        raise RuntimeError(f"IFC geometry iterator failed to initialize: {ifc_path}")

    obj_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path = obj_path.with_suffix(".labels.json")

    guid_to_label: dict[str, dict[str, str]] = {}
    try:
        for entity in model.by_type("IfcRoot"):
            guid = getattr(entity, "GlobalId", None)
            if not guid:
                continue
            guid_to_label[str(guid)] = {
                "ifc_class": str(entity.is_a()),
                "name": str(getattr(entity, "Name", "") or ""),
            }
    except Exception:
        guid_to_label = {}

    vertex_offset = 1
    shape_count = 0
    triangle_count = 0
    vertex_count = 0

    with obj_path.open("w", encoding="utf-8") as f:
        f.write("# databim IFC geometry export\n")

        while True:
            shape = iterator.get()
            if shape is not None:
                geom = shape.geometry
                verts = list(geom.verts)
                faces = list(geom.faces)

                if len(verts) >= 3 and len(faces) >= 3:
                    guid = getattr(shape, "guid", None) or f"shape_{shape_count:06d}"
                    f.write(f"o {guid}\n")

                    for i in range(0, len(verts), 3):
                        f.write(f"v {verts[i]} {verts[i + 1]} {verts[i + 2]}\n")
                    local_vertex_count = len(verts) // 3
                    vertex_count += local_vertex_count

                    for i in range(0, len(faces), 3):
                        a = vertex_offset + int(faces[i])
                        b = vertex_offset + int(faces[i + 1])
                        c = vertex_offset + int(faces[i + 2])
                        f.write(f"f {a} {b} {c}\n")
                        triangle_count += 1

                    vertex_offset += local_vertex_count
                    shape_count += 1

            if not iterator.next():
                break

    if shape_count == 0 or triangle_count == 0:
        raise RuntimeError(f"No IFC geometry exported from: {ifc_path}")

    labels_path.write_text(json.dumps(guid_to_label, indent=2), encoding="utf-8")

    return {
        "obj_path": str(obj_path),
        "labels_path": str(labels_path),
        "shapes": shape_count,
        "vertices": vertex_count,
        "triangles": triangle_count,
    }


def write_attempt_log(out_dir: Path, attempts: list[dict[str, Any]]) -> None:
    payload: dict[str, Any] = {"attempts": attempts}
    if attempts:
        payload["command"] = attempts[-1].get("command")
        payload["returncode"] = attempts[-1].get("returncode")
        payload["stdout"] = attempts[-1].get("stdout", "")
        payload["stderr"] = attempts[-1].get("stderr", "")
    (out_dir / "run_blender_log.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_array_metrics(rgb_path: Path, depth_png_path: Path, near_m: float, far_m: float) -> dict[str, float]:
    import numpy as np
    from PIL import Image

    rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.float32)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    rgb_std = float(gray.std())

    hist, _ = np.histogram(gray, bins=32, range=(0.0, 255.0), density=False)
    p = hist.astype(np.float64)
    p = p / max(1.0, float(p.sum()))
    p = p[p > 1e-12]
    hist_entropy = float(-(p * np.log2(p)).sum())

    lap = (
        -4.0 * gray
        + np.roll(gray, 1, axis=0)
        + np.roll(gray, -1, axis=0)
        + np.roll(gray, 1, axis=1)
        + np.roll(gray, -1, axis=1)
    )
    lap_var = float(lap.var())

    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_mean = float(0.5 * (gx.mean() + gy.mean()))

    depth_u16 = np.asarray(Image.open(depth_png_path), dtype=np.uint16).astype(np.float32)
    depth_m = near_m + (depth_u16 / 65535.0) * (far_m - near_m)
    depth_p05 = float(np.percentile(depth_m, 5))
    depth_p95 = float(np.percentile(depth_m, 95))
    depth_span_m = depth_p95 - depth_p05

    return {
        "rgb_std": rgb_std,
        "hist_entropy": hist_entropy,
        "lap_var": lap_var,
        "edge_mean": edge_mean,
        "depth_p05_m": depth_p05,
        "depth_p95_m": depth_p95,
        "depth_span_m": depth_span_m,
    }


def _indexed_files(folder: Path, suffix: str) -> dict[int, Path]:
    out: dict[int, Path] = {}
    if not folder.exists():
        return out
    for p in folder.glob(f"*{suffix}"):
        if not p.is_file():
            continue
        stem = p.stem
        if stem.isdigit():
            out[int(stem)] = p
    return out


def _reindex_modality(folder: Path, suffix: str, keep_indices: list[int]) -> None:
    files = _indexed_files(folder, suffix)
    keep_set = set(keep_indices)
    mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(keep_indices)}

    for old_idx, src in files.items():
        if old_idx not in keep_set:
            src.unlink()
            continue
        new_idx = mapping[old_idx]
        tmp = folder / f"__keep_{new_idx:06d}{suffix}"
        if tmp.exists():
            tmp.unlink()
        src.rename(tmp)

    for tmp in folder.glob(f"__keep_*{suffix}"):
        new_idx = int(tmp.stem.replace("__keep_", ""))
        dst = folder / f"{new_idx:06d}{suffix}"
        if dst.exists():
            dst.unlink()
        tmp.rename(dst)


def _update_pose_and_frames(out_dir: Path, keep_indices: list[int]) -> None:
    pose_path = out_dir / "pose" / "poses.txt"
    if pose_path.exists():
        lines = pose_path.read_text(encoding="utf-8").splitlines()
        kept_lines = [lines[i] for i in keep_indices if i < len(lines)]
        pose_path.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")

    camera_info_path = out_dir / "camera_info.json"
    fps = 10.0
    if camera_info_path.exists():
        try:
            camera_info = json.loads(camera_info_path.read_text(encoding="utf-8"))
            fps = float(camera_info.get("fps", 10.0))
        except Exception:
            fps = 10.0
    if fps <= 0:
        fps = 10.0

    frames_path = out_dir / "frames.json"
    if frames_path.exists():
        try:
            records = json.loads(frames_path.read_text(encoding="utf-8"))
        except Exception:
            records = []
        new_records: list[dict[str, Any]] = []
        for new_idx, old_idx in enumerate(keep_indices):
            rec: dict[str, Any] = {}
            if isinstance(records, list) and old_idx < len(records) and isinstance(records[old_idx], dict):
                rec = dict(records[old_idx])
            rec["frame_id"] = new_idx
            rec["timestamp_s"] = float(new_idx / fps)
            new_records.append(rec)
        frames_path.write_text(json.dumps(new_records, indent=2), encoding="utf-8")


def filter_bad_frames(out_dir: Path) -> dict[str, Any] | None:
    summary_path = out_dir / "render_summary.json"
    camera_info_path = out_dir / "camera_info.json"
    rgb_dir = out_dir / "rgb"
    depth_png_dir = out_dir / "depth_png16"
    depth_exr_dir = out_dir / "depth_exr"

    if not (summary_path.exists() and camera_info_path.exists()):
        return None

    # Conservative default thresholds to remove only obviously bad frames.
    close_threshold_m = 0.45
    max_close_ratio = 0.88
    min_depth_span_m = 0.24
    min_edge_mean = 1.15
    min_rgb_std = 8.0
    min_hist_entropy = 2.2
    min_lap_var = 2.5
    min_keep_ratio = 0.60
    min_keep_floor = 12

    camera_info = json.loads(camera_info_path.read_text(encoding="utf-8"))
    near_m = float(camera_info.get("near_m", 0.05))
    far_m = float(camera_info.get("far_m", 100.0))
    close_threshold_m = max(near_m + 1e-3, close_threshold_m)

    rgb_files = _indexed_files(rgb_dir, ".png")
    depth_png_files = _indexed_files(depth_png_dir, ".png")
    depth_exr_files = _indexed_files(depth_exr_dir, ".exr")
    indices = sorted(set(rgb_files) & set(depth_png_files) & set(depth_exr_files))

    if not indices:
        return None

    metrics: list[dict[str, Any]] = []
    for idx in indices:
        m = _load_array_metrics(rgb_files[idx], depth_png_files[idx], near_m, far_m)
        close_ratio = 0.0
        try:
            import numpy as np
            from PIL import Image

            depth_u16 = np.asarray(Image.open(depth_png_files[idx]), dtype=np.uint16).astype(np.float32)
            depth_m = near_m + (depth_u16 / 65535.0) * (far_m - near_m)
            close_ratio = float((depth_m < close_threshold_m).mean())
        except Exception:
            close_ratio = 0.0

        score = (
            m["depth_span_m"]
            + 0.02 * m["rgb_std"]
            + 0.15 * m["edge_mean"]
            + 0.12 * m["hist_entropy"]
            + 0.01 * m["lap_var"]
            - 1.2 * close_ratio
        )
        m.update(
            {
                "index": idx,
                "close_ratio": close_ratio,
                "quality_score": float(score),
            }
        )
        metrics.append(m)

    keep_set: set[int] = set()
    filtered_details: list[dict[str, Any]] = []
    for m in metrics:
        reasons: list[str] = []
        if m["close_ratio"] > max_close_ratio:
            reasons.append("too_close_surface_ratio")
        if (
            m["depth_span_m"] < min_depth_span_m
            and m["edge_mean"] < min_edge_mean
            and m["rgb_std"] < min_rgb_std
        ):
            reasons.append("low_depth_and_texture")
        if (
            m["hist_entropy"] < min_hist_entropy
            and m["lap_var"] < min_lap_var
            and m["edge_mean"] < min_edge_mean * 0.95
        ):
            reasons.append("low_edge_content")

        keep = len(reasons) == 0
        if keep:
            keep_set.add(int(m["index"]))
        filtered_details.append(
            {
                "index": int(m["index"]),
                "keep_initial": keep,
                "reasons": reasons,
                "metrics": {
                    "close_ratio": m["close_ratio"],
                    "depth_span_m": m["depth_span_m"],
                    "rgb_std": m["rgb_std"],
                    "hist_entropy": m["hist_entropy"],
                    "lap_var": m["lap_var"],
                    "edge_mean": m["edge_mean"],
                    "quality_score": m["quality_score"],
                },
            }
        )

    min_keep = min(len(indices), max(min_keep_floor, int(round(min_keep_ratio * len(indices)))))
    if len(keep_set) < min_keep:
        ranked = sorted(metrics, key=lambda x: float(x["quality_score"]), reverse=True)
        for m in ranked:
            keep_set.add(int(m["index"]))
            if len(keep_set) >= min_keep:
                break

    keep_indices = sorted(keep_set)
    removed_indices = [idx for idx in indices if idx not in keep_set]

    _reindex_modality(rgb_dir, ".png", keep_indices)
    _reindex_modality(depth_png_dir, ".png", keep_indices)
    _reindex_modality(depth_exr_dir, ".exr", keep_indices)
    _update_pose_and_frames(out_dir, keep_indices)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    original_frames = int(summary.get("frames", len(indices)))
    summary["frames_before_filter"] = original_frames
    summary["frames"] = len(keep_indices)
    summary["frame_filter"] = {
        "enabled": True,
        "close_threshold_m": close_threshold_m,
        "max_close_ratio": max_close_ratio,
        "min_rgb_std": min_rgb_std,
        "min_edge_mean": min_edge_mean,
        "min_depth_span_m": min_depth_span_m,
        "min_hist_entropy": min_hist_entropy,
        "min_lap_var": min_lap_var,
        "min_keep_frames": min_keep,
        "removed_frames": len(removed_indices),
        "kept_frames": len(keep_indices),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = {
        "total_frames": len(indices),
        "kept_indices_original": keep_indices,
        "removed_indices_original": removed_indices,
        "thresholds": {
            "close_threshold_m": close_threshold_m,
            "max_close_ratio": max_close_ratio,
            "min_rgb_std": min_rgb_std,
            "min_edge_mean": min_edge_mean,
            "min_depth_span_m": min_depth_span_m,
            "min_hist_entropy": min_hist_entropy,
            "min_lap_var": min_lap_var,
            "min_keep_frames": min_keep,
        },
        "details": filtered_details,
    }
    (out_dir / "frame_filter_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    args = parse_args()
    cleanup_enabled = str(args.output_cleanup).lower() == "true"

    root = Path(__file__).resolve().parents[1]
    ifc_path = Path(args.ifc).resolve()
    out_dir = Path(args.out).resolve()
    script_path = root / "blender" / "render_ifc.py"

    if not ifc_path.exists():
        print(f"ERROR: IFC file not found: {ifc_path}", file=sys.stderr)
        return 2
    if not script_path.exists():
        print(f"ERROR: Blender script missing: {script_path}", file=sys.stderr)
        return 2

    blender_bin = resolve_blender_binary(args.blender, root)
    if blender_bin is None:
        print(
            "ERROR: Blender binary not found.\n"
            "Pass an explicit binary path, for example:\n"
            "  --blender /path/to/blender\n"
            "or install Blender so `blender` is on PATH.",
            file=sys.stderr,
        )
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "render_summary.json"
    fallback_obj = out_dir / "_ifcgeom_scene.obj"

    attempts: list[dict[str, Any]] = []

    if args.importer in {"auto", "bonsai"}:
        cmd = build_blender_cmd(blender_bin, script_path, out_dir, args, ifc_path=ifc_path)
        attempt = run_command(cmd)
        attempt["mode"] = "bonsai"
        attempts.append(attempt)

        if attempt["returncode"] == 0 and summary_path.exists():
            if cleanup_enabled:
                report = filter_bad_frames(out_dir)
                if report is not None:
                    attempt["frame_filter"] = {
                        "kept_frames": len(report["kept_indices_original"]),
                        "removed_frames": len(report["removed_indices_original"]),
                    }
            write_attempt_log(out_dir, attempts)
            print(summary_path.read_text(encoding="utf-8"))
            return 0

        if args.importer == "bonsai":
            write_attempt_log(out_dir, attempts)
            print(f"ERROR: Blender render failed. See {out_dir / 'run_blender_log.json'}", file=sys.stderr)
            return int(attempt["returncode"])

    if args.importer in {"auto", "ifcgeom"}:
        try:
            export_meta = convert_ifc_to_obj(ifc_path, fallback_obj)
        except Exception as exc:
            attempts.append(
                {
                    "mode": "ifcgeom_export",
                    "command": ["ifcopenshell.geom.iterator", str(ifc_path), str(fallback_obj)],
                    "returncode": 2,
                    "stdout": "",
                    "stderr": str(exc),
                }
            )
            write_attempt_log(out_dir, attempts)
            print(f"ERROR: IFC->OBJ fallback export failed. See {out_dir / 'run_blender_log.json'}", file=sys.stderr)
            return 2

        labels_path = Path(export_meta["labels_path"])
        cmd = build_blender_cmd(
            blender_bin,
            script_path,
            out_dir,
            args,
            mesh_path=fallback_obj,
            labels_path=labels_path,
            mesh_up_axis=args.ifcgeom_up_axis,
        )
        attempt = run_command(cmd)
        attempt["mode"] = "ifcgeom"
        attempt["ifcgeom_export"] = export_meta
        attempts.append(attempt)
        write_attempt_log(out_dir, attempts)

        if attempt["returncode"] != 0:
            print(f"ERROR: Blender render failed. See {out_dir / 'run_blender_log.json'}", file=sys.stderr)
            return int(attempt["returncode"])

        if not summary_path.exists():
            print("ERROR: render_summary.json missing after render", file=sys.stderr)
            return 1

        if cleanup_enabled:
            report = filter_bad_frames(out_dir)
            if report is not None:
                attempt["frame_filter"] = {
                    "kept_frames": len(report["kept_indices_original"]),
                    "removed_frames": len(report["removed_indices_original"]),
                }
                write_attempt_log(out_dir, attempts)

        print(summary_path.read_text(encoding="utf-8"))
        return 0

    write_attempt_log(out_dir, attempts)
    print("ERROR: No importer strategy executed", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
