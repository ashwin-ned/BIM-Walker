#!/usr/bin/env python3
"""Run post-generation RGBD cleanup + reindex on an existing Step 1 dataset folder."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cleanup low-information frames in generated dataset")
    p.add_argument("--out", required=True, help="Dataset output folder (contains rgb/depth/pose)")
    return p.parse_args()


def load_render_module(script_dir: Path):
    module_path = script_dir / "render_ifc_step1.py"
    spec = importlib.util.spec_from_file_location("render_ifc_step1_mod", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out).resolve()
    if not out_dir.exists():
        print(f"ERROR: Output folder not found: {out_dir}")
        return 2

    module = load_render_module(Path(__file__).resolve().parent)
    report = module.filter_bad_frames(out_dir)
    if report is None:
        print("No cleanup performed (missing expected files).")
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
