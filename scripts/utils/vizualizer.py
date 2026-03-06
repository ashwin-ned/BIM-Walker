#!/usr/bin/env python3
"""Create trajectory GIFs (RGB + inferno depth) for IFC outputs in artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import numpy as np
except Exception as exc:  # pragma: no cover - import guard
    raise SystemExit(f"Missing dependency 'numpy': {exc}") from exc

try:
    from PIL import Image
except Exception as exc:  # pragma: no cover - import guard
    raise SystemExit(f"Missing dependency 'Pillow': {exc}") from exc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Create RGB and inferno-depth trajectory GIFs for each run in artifacts."
    )
    p.add_argument(
        "--artifacts",
        type=Path,
        default=Path("artifacts"),
        help="Root artifacts directory to scan recursively.",
    )
    p.add_argument("--fps", type=float, default=10.0, help="GIF frame rate.")
    p.add_argument(
        "--max-side",
        type=int,
        default=768,
        help="Resize frames so the longest image side is <= this value (0 disables resizing).",
    )
    p.add_argument(
        "--invert-depth",
        action="store_true",
        help="Invert depth before coloring (near -> bright).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing GIF files if already present.",
    )
    p.add_argument(
        "--rgb-name",
        default="trajectory_rgb.gif",
        help="Output filename for RGB GIF inside each run directory.",
    )
    p.add_argument(
        "--depth-name",
        default="trajectory_depth_inferno.gif",
        help="Output filename for inferno depth GIF inside each run directory.",
    )
    return p.parse_args()


def discover_run_dirs(artifacts_root: Path) -> list[Path]:
    runs: set[Path] = set()
    for rgb_dir in artifacts_root.rglob("rgb"):
        if not rgb_dir.is_dir():
            continue
        run_dir = rgb_dir.parent
        if (run_dir / "depth_png16").is_dir():
            runs.add(run_dir)
    return sorted(runs, key=lambda p: str(p))


def indexed_png_files(frame_dir: Path) -> dict[int, Path]:
    indexed: dict[int, Path] = {}
    for path in sorted(frame_dir.glob("*.png")):
        try:
            idx = int(path.stem)
        except ValueError:
            continue
        indexed[idx] = path
    return indexed


def _resample_filter() -> int:
    if hasattr(Image, "Resampling"):
        return Image.Resampling.BILINEAR
    return Image.BILINEAR


def resize_if_needed(img: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return img
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = float(max_side) / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return img.resize(new_size, resample=_resample_filter())


def build_inferno_lut() -> np.ndarray:
    """Return a uint8 (256, 3) inferno lookup table."""
    try:
        try:
            from matplotlib import colormaps

            cmap = colormaps["inferno"]
        except Exception:
            from matplotlib import cm

            cmap = cm.get_cmap("inferno")

        values = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        lut = (cmap(values)[:, :3] * 255.0).astype(np.uint8)
        return lut
    except Exception:
        # Fallback approximation in environments without matplotlib.
        anchors = np.array(
            [
                [0.0, 0.0, 0.0, 4.0],
                [0.13, 31.0, 12.0, 72.0],
                [0.25, 85.0, 15.0, 109.0],
                [0.38, 136.0, 34.0, 106.0],
                [0.50, 186.0, 54.0, 85.0],
                [0.63, 227.0, 89.0, 51.0],
                [0.75, 249.0, 140.0, 10.0],
                [0.88, 249.0, 201.0, 50.0],
                [1.0, 252.0, 255.0, 164.0],
            ],
            dtype=np.float32,
        )
        xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        lut = np.zeros((256, 3), dtype=np.uint8)
        for c in range(3):
            lut[:, c] = np.interp(xs, anchors[:, 0], anchors[:, c + 1]).astype(np.uint8)
        return lut


def load_rgb_frame(path: Path, max_side: int) -> Image.Image:
    with Image.open(path) as img:
        frame = img.convert("RGB")
    return resize_if_needed(frame, max_side)


def load_depth_inferno_frame(
    path: Path, max_side: int, inferno_lut: np.ndarray, invert_depth: bool
) -> Image.Image:
    with Image.open(path) as img:
        depth_u16 = np.asarray(img, dtype=np.uint16)

    # Apply logarithmic scaling for better contrast
    depth_safe = np.maximum(depth_u16.astype(np.float32), 1.0)
    depth_log = np.log1p(depth_safe) / np.log1p(65535.0)

    if invert_depth:
        depth_log = 1.0 - depth_log

    idx = np.clip(np.rint(depth_log * 255.0), 0, 255).astype(np.uint8)
    rgb = inferno_lut[idx]
    frame = Image.fromarray(rgb, mode="RGB")
    return resize_if_needed(frame, max_side)


def write_gif(frames: list[Image.Image], out_path: Path, fps: float) -> None:
    if not frames:
        raise ValueError(f"No frames to write: {out_path}")

    duration_ms = max(1, int(round(1000.0 / max(fps, 1e-6))))
    palette_frames = [f.convert("P", palette=Image.ADAPTIVE, colors=256) for f in frames]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    save_kwargs = {
        "save_all": True,
        "append_images": palette_frames[1:],
        "duration": duration_ms,
        "loop": 0,
        "optimize": False,
        "disposal": 2,
    }

    try:
        palette_frames[0].save(out_path, **save_kwargs)
    except TypeError:
        # Older Pillow versions may not support disposal.
        save_kwargs.pop("disposal", None)
        palette_frames[0].save(out_path, **save_kwargs)


def process_run(
    run_dir: Path,
    *,
    fps: float,
    max_side: int,
    inferno_lut: np.ndarray,
    invert_depth: bool,
    overwrite: bool,
    rgb_name: str,
    depth_name: str,
) -> tuple[bool, str]:
    rgb_dir = run_dir / "rgb"
    depth_dir = run_dir / "depth_png16"

    rgb_by_idx = indexed_png_files(rgb_dir)
    depth_by_idx = indexed_png_files(depth_dir)
    shared_idx = sorted(set(rgb_by_idx) & set(depth_by_idx))

    if not shared_idx:
        return False, f"SKIP {run_dir}: no shared RGB/depth_png16 frame indices"

    rgb_out = run_dir / rgb_name
    depth_out = run_dir / depth_name

    if not overwrite and rgb_out.exists() and depth_out.exists():
        return False, f"SKIP {run_dir}: GIFs already exist"

    if overwrite or not rgb_out.exists():
        rgb_frames = [load_rgb_frame(rgb_by_idx[i], max_side=max_side) for i in shared_idx]
        write_gif(rgb_frames, rgb_out, fps=fps)

    if overwrite or not depth_out.exists():
        depth_frames = [
            load_depth_inferno_frame(
                depth_by_idx[i],
                max_side=max_side,
                inferno_lut=inferno_lut,
                invert_depth=invert_depth,
            )
            for i in shared_idx
        ]
        write_gif(depth_frames, depth_out, fps=fps)

    return (
        True,
        f"DONE {run_dir}: {len(shared_idx)} frames -> {rgb_out.name}, {depth_out.name}",
    )


def main() -> int:
    args = parse_args()
    root = args.artifacts.expanduser()
    if not root.exists():
        print(f"Artifacts path not found: {root}", file=sys.stderr)
        return 2

    run_dirs = discover_run_dirs(root)
    if not run_dirs:
        print(f"No run folders found under {root} (expected rgb/ and depth_png16/).")
        return 0

    inferno_lut = build_inferno_lut()
    created = 0
    skipped = 0

    print(f"Found {len(run_dirs)} run folder(s) under {root}")
    for run_dir in run_dirs:
        ok, msg = process_run(
            run_dir,
            fps=args.fps,
            max_side=args.max_side,
            inferno_lut=inferno_lut,
            invert_depth=args.invert_depth,
            overwrite=args.overwrite,
            rgb_name=args.rgb_name,
            depth_name=args.depth_name,
        )
        if ok:
            created += 1
        else:
            skipped += 1
        print(msg)

    print(f"Summary: created/updated {created}, skipped {skipped}, total {len(run_dirs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
