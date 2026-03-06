#!/usr/bin/env python3
"""Blender background script for IFC -> RGB/DEPTH/POSE generation.

Requires Bonsai/BlenderBIM addon enabled in Blender so that:
- bpy.ops.bim.load_project(filepath=...)
"""

from __future__ import annotations

import argparse
import colorsys
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from hashlib import md5
from pathlib import Path
from typing import Iterable

import addon_utils
import bpy
import mathutils
from mathutils.bvhtree import BVHTree


@dataclass
class Bounds:
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]

    @property
    def center(self) -> tuple[float, float, float]:
        return tuple((a + b) * 0.5 for a, b in zip(self.min_xyz, self.max_xyz))

    @property
    def size(self) -> tuple[float, float, float]:
        return tuple(max(1e-3, b - a) for a, b in zip(self.min_xyz, self.max_xyz))


@dataclass
class SemanticObject:
    guid: str
    ifc_class: str
    name: str
    center: tuple[float, float, float]
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--ifc", required=False)
    parser.add_argument("--mesh", required=False, help="Fallback mesh path (.obj)")
    parser.add_argument("--labels", required=False, help="Optional JSON mapping (GUID -> class/name)")
    parser.add_argument(
        "--color-mode",
        default="class",
        choices=["none", "object", "class"],
        help="Material coloring mode for RGB visibility",
    )
    parser.add_argument(
        "--mesh-up-axis",
        default="z",
        choices=["z", "y"],
        help="Up axis of imported fallback mesh. Use y for ifcgeom OBJ fallback.",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--fov-deg", type=float, default=75.0)
    parser.add_argument("--near", type=float, default=0.05)
    parser.add_argument("--far", type=float, default=100.0)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--auto-frame-spacing-m", type=float, default=0.35)
    parser.add_argument("--min-clearance-m", type=float, default=0.8)
    parser.add_argument(
        "--trajectory-algorithm",
        default="auto",
        choices=["auto", "semantic", "occupancy", "ellipse"],
        help="Trajectory planner selection: semantic, occupancy, ellipse, or auto fallback chain",
    )
    parser.add_argument(
        "--export-pointcloud",
        default="true",
        choices=["true", "false"],
        help="Export a colored point cloud (.ply) from IFC/BIM geometry",
    )
    parser.add_argument("--pointcloud-max-points", type=int, default=250000)
    parser.add_argument("--pointcloud-voxel-m", type=float, default=0.03)
    return parser.parse_args(argv)


def clean_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def clear_directory_files(path: Path) -> None:
    for p in path.glob("*"):
        if p.is_file():
            p.unlink()


def enable_ifc_addons() -> list[str]:
    enabled: list[str] = []
    candidates = [
        "bonsai",
        "blenderbim",
        "io_import_scene_ifc",
        "ifcblender",
    ]

    for name in candidates:
        try:
            addon_utils.enable(name, default_set=False, persistent=False)
            enabled.append(name)
        except Exception:
            continue

    return enabled


def import_ifc_with_bonsai(ifc_path: str) -> None:
    _ = enable_ifc_addons()

    if not (hasattr(bpy.ops, "bim") and hasattr(bpy.ops.bim, "load_project")):
        available = [m.__name__ for m in addon_utils.modules()]
        ifc_like = [m for m in available if any(x in m.lower() for x in ("ifc", "bim", "bonsai"))]
        raise RuntimeError(
            "IFC importer operator missing. Required: bpy.ops.bim.load_project "
            "(Bonsai/BlenderBIM addon).\n"
            f"Detected IFC-related addon modules: {ifc_like}\n"
            "Install Bonsai in this Blender instance and rerun."
        )

    result = bpy.ops.bim.load_project(filepath=ifc_path)
    if "FINISHED" not in result:
        raise RuntimeError(f"IFC import failed for {ifc_path}: {result}")


def import_mesh(mesh_path: str) -> None:
    mesh_path_obj = Path(mesh_path)
    if not mesh_path_obj.exists():
        raise RuntimeError(f"Mesh file not found: {mesh_path_obj}")

    suffix = mesh_path_obj.suffix.lower()
    if suffix == ".obj":
        if hasattr(bpy.ops, "wm") and hasattr(bpy.ops.wm, "obj_import"):
            result = bpy.ops.wm.obj_import(filepath=str(mesh_path_obj))
        elif hasattr(bpy.ops, "import_scene") and hasattr(bpy.ops.import_scene, "obj"):
            result = bpy.ops.import_scene.obj(filepath=str(mesh_path_obj))
        else:
            raise RuntimeError("No OBJ importer found in this Blender build")
    elif suffix in {".gltf", ".glb"}:
        if not (hasattr(bpy.ops, "import_scene") and hasattr(bpy.ops.import_scene, "gltf")):
            raise RuntimeError("No glTF importer found in this Blender build")
        result = bpy.ops.import_scene.gltf(filepath=str(mesh_path_obj))
    else:
        raise RuntimeError(f"Unsupported mesh suffix: {suffix}. Use .obj/.gltf/.glb")

    if "FINISHED" not in result:
        raise RuntimeError(f"Mesh import failed for {mesh_path_obj}: {result}")


def rotate_meshes_y_up_to_z_up() -> None:
    # ifcopenshell OBJ fallback is typically Y-up; rotate to Blender Z-up
    rx = math.radians(90.0)
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        obj.rotation_mode = "XYZ"
        obj.rotation_euler.x += rx


def load_labels(path: str | None) -> dict[str, dict]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if isinstance(data, dict):
        return data
    return {}


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return (0.7, 0.7, 0.7)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def _hashed_color(key: str) -> tuple[float, float, float]:
    digest = md5(key.encode("utf-8")).digest()
    hue = int.from_bytes(digest[:2], "big") / 65535.0
    sat = 0.55 + (digest[2] / 255.0) * 0.30
    val = 0.65 + (digest[3] / 255.0) * 0.25
    return colorsys.hsv_to_rgb(hue, sat, val)


def _semantic_palette(ifc_class: str) -> tuple[float, float, float] | None:
    palette = {
        # Conventional BIM-style visualization colors.
        "ifcwall": "#d9d9d9",
        "ifcwallstandardcase": "#d9d9d9",
        "ifcslab": "#b3b3b3",
        "ifcroof": "#c96d53",
        "ifcdoor": "#8b5a3c",
        "ifcwindow": "#7fb3d5",
        "ifccolumn": "#c2c2c2",
        "ifcbeam": "#a8a8a8",
        "ifcstair": "#b8b8b8",
        "ifcrailing": "#8f8f8f",
        "ifcfurnishingelement": "#c7a27a",
        "ifcfurniture": "#c7a27a",
        "ifcspace": "#8fc98f",
        "ifccurtainwall": "#8fbad9",
        "ifcflowterminal": "#6bbf8f",
        "ifcflowsegment": "#5fa8d3",
        "ifcductsegment": "#65c9d6",
        "ifcpipesegment": "#4f81bd",
        "ifccablecarriersegment": "#e89a4d",
    }
    c = palette.get(ifc_class.lower())
    if not c:
        return None
    return _hex_to_rgb01(c)


def _base_name(name: str) -> str:
    # Blender duplicate suffixes look like .001
    return name.split(".", 1)[0]


def apply_semantic_materials(color_mode: str, labels: dict[str, dict]) -> None:
    if color_mode == "none":
        return

    cache: dict[str, bpy.types.Material] = {}

    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue

        obj_key = _base_name(obj.name)
        label = labels.get(obj_key, labels.get(obj.name, {}))
        ifc_class = str(label.get("ifc_class", "") or "")

        if color_mode == "class":
            key = ifc_class or obj_key
            rgb = _semantic_palette(ifc_class) or _hashed_color(key)
        else:
            key = obj_key
            rgb = _hashed_color(key)

        mat = cache.get(key)
        if mat is None:
            mat = bpy.data.materials.new(name=f"databim_{key[:48]}")
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
                if "Roughness" in bsdf.inputs:
                    bsdf.inputs["Roughness"].default_value = 0.62
                if "Specular" in bsdf.inputs:
                    bsdf.inputs["Specular"].default_value = 0.25
                if "Emission Color" in bsdf.inputs:
                    bsdf.inputs["Emission Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
                if "Emission Strength" in bsdf.inputs:
                    bsdf.inputs["Emission Strength"].default_value = 0.18
            cache[key] = mat

        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            obj.data.materials[0] = mat


def compute_bounds() -> Bounds:
    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")
    found = False

    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        found = True
        for corner in obj.bound_box:
            p = obj.matrix_world @ mathutils.Vector(corner)
            min_x = min(min_x, p.x)
            min_y = min(min_y, p.y)
            min_z = min(min_z, p.z)
            max_x = max(max_x, p.x)
            max_y = max(max_y, p.y)
            max_z = max(max_z, p.z)

    if not found:
        raise RuntimeError("No mesh objects found after IFC import")

    return Bounds((min_x, min_y, min_z), (max_x, max_y, max_z))


def _quantile_sorted(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    qq = min(1.0, max(0.0, float(q)))
    idx = int(round(qq * (len(values) - 1)))
    return float(values[idx])


def bounds_from_points(points: list[tuple[float, float, float]]) -> Bounds:
    if not points:
        return compute_bounds()
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return Bounds((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))


def sample_scene_vertices(seed: int, max_points: int = 240000) -> list[tuple[float, float, float]]:
    """Reservoir-sample world-space mesh vertices for robust bounds/planning."""
    rng = random.Random(int(seed))
    points: list[tuple[float, float, float]] = []
    seen = 0
    depsgraph = bpy.context.evaluated_depsgraph_get()

    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        if mesh is None:
            continue
        mesh.transform(obj.matrix_world)

        for v in mesh.vertices:
            seen += 1
            p = (float(v.co.x), float(v.co.y), float(v.co.z))
            if len(points) < max_points:
                points.append(p)
            else:
                j = rng.randint(1, seen)
                if j <= max_points:
                    points[j - 1] = p

        eval_obj.to_mesh_clear()

    return points


def compute_trimmed_bounds(points: list[tuple[float, float, float]], trim: float = 0.01) -> Bounds:
    if not points:
        return compute_bounds()
    t = min(0.2, max(0.0, float(trim)))
    xs = sorted(p[0] for p in points)
    ys = sorted(p[1] for p in points)
    zs = sorted(p[2] for p in points)
    lo = t
    hi = 1.0 - t
    min_xyz = (_quantile_sorted(xs, lo), _quantile_sorted(ys, lo), _quantile_sorted(zs, lo))
    max_xyz = (_quantile_sorted(xs, hi), _quantile_sorted(ys, hi), _quantile_sorted(zs, hi))
    return Bounds(min_xyz, max_xyz)


def infer_ifc_class_from_name(name: str) -> str:
    low = name.lower()
    for token in (
        "ifcspace",
        "ifcdoor",
        "ifcopeningelement",
        "ifcstair",
        "ifcslab",
        "ifcwall",
        "ifcwallstandardcase",
        "ifcfurnishingelement",
    ):
        if token in low:
            return token
    return ""


def collect_semantic_objects(labels: dict[str, dict]) -> list[SemanticObject]:
    out: list[SemanticObject] = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        key = _base_name(obj.name)
        label = labels.get(key, labels.get(obj.name, {}))
        ifc_class = str(label.get("ifc_class", "") or infer_ifc_class_from_name(obj.name))
        name = str(label.get("name", "") or obj.name)
        corners = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
        min_xyz = (
            float(min(c.x for c in corners)),
            float(min(c.y for c in corners)),
            float(min(c.z for c in corners)),
        )
        max_xyz = (
            float(max(c.x for c in corners)),
            float(max(c.y for c in corners)),
            float(max(c.z for c in corners)),
        )
        center = (
            0.5 * (min_xyz[0] + max_xyz[0]),
            0.5 * (min_xyz[1] + max_xyz[1]),
            0.5 * (min_xyz[2] + max_xyz[2]),
        )
        out.append(
            SemanticObject(
                guid=key,
                ifc_class=ifc_class,
                name=name,
                center=center,
                min_xyz=min_xyz,
                max_xyz=max_xyz,
            )
        )
    return out


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _nearest_neighbor_order(
    points: list[tuple[float, float, float]],
    start: tuple[float, float, float] | None = None,
) -> list[tuple[float, float, float]]:
    if not points:
        return []
    remaining = set(range(len(points)))
    if start is None:
        cur = min(remaining, key=lambda i: (points[i][0], points[i][1], points[i][2]))
    else:
        cur = min(remaining, key=lambda i: _dist3(points[i], start))
    order: list[tuple[float, float, float]] = []
    while remaining:
        remaining.remove(cur)
        order.append(points[cur])
        if not remaining:
            break
        cur = min(remaining, key=lambda i: _dist3(points[cur], points[i]))
    return order


def _camera_height_for_object(obj: SemanticObject) -> float:
    z0 = float(obj.min_xyz[2]) + 1.6
    z_hi = float(obj.max_xyz[2]) - 0.35
    if z_hi <= z0:
        return float(obj.center[2])
    return min(max(z0, float(obj.center[2])), z_hi)


def _within_xy(bounds: Bounds, p: tuple[float, float, float], margin_scale: float = 0.05) -> bool:
    sx, sy, _ = bounds.size
    mx = margin_scale * sx
    my = margin_scale * sy
    return (
        (bounds.min_xyz[0] - mx) <= p[0] <= (bounds.max_xyz[0] + mx)
        and (bounds.min_xyz[1] - my) <= p[1] <= (bounds.max_xyz[1] + my)
    )


def plan_semantic_trajectory(
    labels: dict[str, dict],
    planning_bounds: Bounds,
) -> tuple[list[tuple[float, float, float]], str]:
    """Option 1: IFC-semantic path via IfcSpace/IfcDoor-like elements."""
    objs = collect_semantic_objects(labels)
    spaces = [
        o
        for o in objs
        if o.ifc_class.lower() in {"ifcspace", "ifczone"}
        and _within_xy(planning_bounds, o.center)
    ]
    doors = [
        o
        for o in objs
        if o.ifc_class.lower() in {"ifcdoor", "ifcopeningelement"}
        and _within_xy(planning_bounds, o.center)
    ]

    if len(spaces) < 2 and len(doors) < 4:
        return [], f"insufficient semantic anchors spaces={len(spaces)} doors={len(doors)}"

    # Build room waypoints grouped by floor-like z bins. If spaces are sparse,
    # fall back to doorway waypoints to keep semantic mode usable.
    floor_bins: dict[int, list[tuple[float, float, float]]] = {}
    anchors: list[SemanticObject] = spaces if len(spaces) >= 2 else doors
    for s in anchors:
        z = _camera_height_for_object(s)
        pt = (float(s.center[0]), float(s.center[1]), z)
        floor_key = int(round(z / 3.3))
        floor_bins.setdefault(floor_key, []).append(pt)

    if not floor_bins:
        return [], "semantic grouping produced no floor bins"

    floor_order = sorted(floor_bins.keys(), key=lambda k: sum(p[2] for p in floor_bins[k]) / max(1, len(floor_bins[k])))
    route: list[tuple[float, float, float]] = []
    prev: tuple[float, float, float] | None = None
    for fk in floor_order:
        ordered = _nearest_neighbor_order(floor_bins[fk], start=prev)
        if ordered:
            route.extend(ordered)
            prev = ordered[-1]

    if len(route) < 2:
        return [], f"semantic route too short ({len(route)})"

    # Insert doorway waypoints between spaces when useful.
    door_pts = [(float(d.center[0]), float(d.center[1]), _camera_height_for_object(d)) for d in doors]
    if door_pts:
        enriched: list[tuple[float, float, float]] = []
        for i, a in enumerate(route):
            enriched.append(a)
            if i >= len(route) - 1:
                continue
            b = route[i + 1]
            direct = _dist3(a, b)
            best_door = None
            best_score = float("inf")
            for d in door_pts:
                if abs(d[2] - 0.5 * (a[2] + b[2])) > 3.2:
                    continue
                s = _dist3(a, d) + _dist3(d, b)
                if s < best_score:
                    best_score = s
                    best_door = d
            if best_door is not None and best_score < direct * 1.35 and best_score < 28.0:
                enriched.append(best_door)
        route = enriched

    # Densify if semantic anchors are sparse so downstream smoothing/resampling
    # has enough structure to follow.
    while len(route) < 6:
        nxt: list[tuple[float, float, float]] = []
        for i in range(len(route)):
            a = route[i]
            b = route[(i + 1) % len(route)]
            mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]))
            nxt.append(a)
            nxt.append(mid)
        route = nxt

    return route, "ok"


def _free_grid_for_height(
    bvh: BVHTree | None,
    bounds: Bounds,
    z_cam: float,
    min_clearance_m: float,
) -> tuple[set[tuple[int, int]], tuple[float, float, float, int, int]]:
    sx, sy, _ = bounds.size
    step = max(0.5, min(1.0, 0.9 * float(min_clearance_m)))
    margin = max(0.6, 0.8 * float(min_clearance_m))
    x_lo = bounds.min_xyz[0] + margin
    x_hi = bounds.max_xyz[0] - margin
    y_lo = bounds.min_xyz[1] + margin
    y_hi = bounds.max_xyz[1] - margin
    if x_hi <= x_lo:
        x_lo, x_hi = bounds.min_xyz[0], bounds.max_xyz[0]
    if y_hi <= y_lo:
        y_lo, y_hi = bounds.min_xyz[1], bounds.max_xyz[1]
    nx = max(4, min(320, int((x_hi - x_lo) / step) + 1))
    ny = max(4, min(320, int((y_hi - y_lo) / step) + 1))
    if nx <= 1 or ny <= 1:
        return set(), (x_lo, y_lo, step, nx, ny)

    dirs = [
        mathutils.Vector((1.0, 0.0, 0.0)),
        mathutils.Vector((-1.0, 0.0, 0.0)),
        mathutils.Vector((0.0, 1.0, 0.0)),
        mathutils.Vector((0.0, -1.0, 0.0)),
        mathutils.Vector((0.7, 0.7, 0.0)),
        mathutils.Vector((-0.7, 0.7, 0.0)),
        mathutils.Vector((0.7, -0.7, 0.0)),
        mathutils.Vector((-0.7, -0.7, 0.0)),
    ]
    free: set[tuple[int, int]] = set()
    for iy in range(ny):
        y = y_lo + iy * step
        for ix in range(nx):
            x = x_lo + ix * step
            p = mathutils.Vector((x, y, z_cam))
            d, _ = nearest_distance(bvh, p)
            if d < min_clearance_m:
                continue

            down = forward_hit_distance(bvh, p + mathutils.Vector((0.0, 0.0, 0.5)), mathutils.Vector((0.0, 0.0, -1.0)), 4.2)
            if not (0.2 <= down <= 3.2):
                continue

            near_hits = 0
            for dv in dirs:
                fd = forward_hit_distance(bvh, p, dv, 12.0)
                if fd < 10.0:
                    near_hits += 1
            if near_hits < 2:
                continue

            free.add((ix, iy))

    return free, (x_lo, y_lo, step, nx, ny)


def _largest_component(free: set[tuple[int, int]]) -> set[tuple[int, int]]:
    if not free:
        return set()
    seen: set[tuple[int, int]] = set()
    best: set[tuple[int, int]] = set()

    neigh = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
    for start in free:
        if start in seen:
            continue
        stack = [start]
        comp: set[tuple[int, int]] = set()
        seen.add(start)
        while stack:
            u = stack.pop()
            comp.add(u)
            ux, uy = u
            for dx, dy in neigh:
                v = (ux + dx, uy + dy)
                if v in free and v not in seen:
                    seen.add(v)
                    stack.append(v)
        if len(comp) > len(best):
            best = comp
    return best


def _coverage_walk(component: set[tuple[int, int]]) -> list[tuple[int, int]]:
    if not component:
        return []
    start = min(component, key=lambda p: (p[1], p[0]))
    neigh_order = [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, -1), (1, -1), (1, 1), (-1, 1)]

    def neighbors(u: tuple[int, int]) -> list[tuple[int, int]]:
        ux, uy = u
        out: list[tuple[int, int]] = []
        for dx, dy in neigh_order:
            v = (ux + dx, uy + dy)
            if v in component:
                out.append(v)
        return out

    visited: set[tuple[int, int]] = {start}
    walk: list[tuple[int, int]] = [start]
    stack: list[tuple[tuple[int, int], list[tuple[int, int]], int]] = [(start, neighbors(start), 0)]
    while stack:
        node, nbs, idx = stack[-1]
        if idx >= len(nbs):
            stack.pop()
            if stack:
                walk.append(stack[-1][0])
            continue
        nxt = nbs[idx]
        stack[-1] = (node, nbs, idx + 1)
        if nxt in visited:
            continue
        visited.add(nxt)
        walk.append(nxt)
        stack.append((nxt, neighbors(nxt), 0))
    return walk


def plan_occupancy_trajectory(
    bvh: BVHTree | None,
    planning_bounds: Bounds,
    vertex_sample: list[tuple[float, float, float]],
    min_clearance_m: float,
) -> tuple[list[tuple[float, float, float]], str]:
    """Option 2: occupancy-grid free-space coverage with collision avoidance."""
    if not vertex_sample:
        return [], "empty vertex sample"
    zs = sorted(p[2] for p in vertex_sample)
    z_lo = _quantile_sorted(zs, 0.02)
    z_mid = _quantile_sorted(zs, 0.5)
    cand = [
        z_lo + 1.6,
        _quantile_sorted(zs, 0.08) + 1.6,
        _quantile_sorted(zs, 0.15) + 1.6,
        z_mid,
        z_mid + 0.8,
    ]
    z_min = planning_bounds.min_xyz[2] + 0.8
    z_max = planning_bounds.max_xyz[2] - 0.35
    z_candidates: list[float] = []
    for z in cand:
        zz = min(max(z, z_min), z_max)
        if not z_candidates or abs(zz - z_candidates[-1]) > 0.2:
            z_candidates.append(zz)

    best_component: set[tuple[int, int]] = set()
    best_meta: tuple[float, float, float, int, int] = (0.0, 0.0, 1.0, 0, 0)
    best_z = z_candidates[0] if z_candidates else z_mid
    for z in z_candidates:
        free, meta = _free_grid_for_height(bvh, planning_bounds, z, min_clearance_m)
        comp = _largest_component(free)
        if len(comp) > len(best_component):
            best_component = comp
            best_meta = meta
            best_z = z

    if len(best_component) < 18:
        return [], f"occupancy free component too small ({len(best_component)})"

    walk_idx = _coverage_walk(best_component)
    if len(walk_idx) < 6:
        return [], f"occupancy walk too short ({len(walk_idx)})"

    x_lo, y_lo, step, _nx, _ny = best_meta
    out: list[tuple[float, float, float]] = []
    for i, (ix, iy) in enumerate(walk_idx):
        x = x_lo + ix * step
        y = y_lo + iy * step
        z = best_z + 0.12 * math.sin(2.0 * math.pi * i / max(1, len(walk_idx)))
        p = (float(x), float(y), float(z))
        if not out or _dist3(out[-1], p) > 1e-6:
            out.append(p)
    if len(out) < 6:
        return [], "occupancy output collapsed after dedup"
    return out, "ok"


def build_scene_bvh() -> BVHTree | None:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    vertices: list[mathutils.Vector] = []
    polygons: list[tuple[int, int, int]] = []
    v_offset = 0

    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        if mesh is None:
            continue
        mesh.transform(obj.matrix_world)
        mesh.calc_loop_triangles()

        vertices.extend(v.co.copy() for v in mesh.vertices)
        for tri in mesh.loop_triangles:
            polygons.append(
                (
                    v_offset + int(tri.vertices[0]),
                    v_offset + int(tri.vertices[1]),
                    v_offset + int(tri.vertices[2]),
                )
            )
        v_offset += len(mesh.vertices)
        eval_obj.to_mesh_clear()

    if not polygons:
        return None
    return BVHTree.FromPolygons(vertices, polygons, all_triangles=True)


def nearest_distance(bvh: BVHTree | None, p: mathutils.Vector) -> tuple[float, mathutils.Vector | None]:
    if bvh is None:
        return float("inf"), None
    hit = bvh.find_nearest(p)
    if hit is None:
        return float("inf"), None
    location, _normal, _index, distance = hit
    if location is None or distance is None:
        return float("inf"), None
    return float(distance), location.copy()


def forward_hit_distance(
    bvh: BVHTree | None,
    origin: mathutils.Vector,
    direction: mathutils.Vector,
    max_distance: float,
) -> float:
    if bvh is None:
        return float("inf")
    d = direction.copy()
    if d.length < 1e-9:
        return float("inf")
    d.normalize()
    hit = bvh.ray_cast(origin, d, max_distance)
    if hit is None:
        return float("inf")
    _loc, _normal, _index, distance = hit
    if distance is None:
        return float("inf")
    return float(distance)


def setup_world_and_lights(bounds: Bounds) -> None:
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.025, 0.027, 0.03, 1.0)
        bg.inputs[1].default_value = 1.25

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 1.1

    sun_data = bpy.data.lights.new(name="step1_sun", type="SUN")
    sun_data.energy = 5.0
    sun_obj = bpy.data.objects.new(name="step1_sun", object_data=sun_data)
    bpy.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (0.8, 0.0, 0.6)

    cx, cy, cz = bounds.center
    sx, sy, sz = bounds.size
    key = bpy.data.lights.new(name="step1_key", type="AREA")
    key.energy = 2200.0
    key.shape = "RECTANGLE"
    key.size = max(2.0, 0.25 * max(sx, sy, sz))
    key_obj = bpy.data.objects.new(name="step1_key", object_data=key)
    bpy.context.collection.objects.link(key_obj)
    key_obj.location = (cx + 0.6 * sx, cy + 0.3 * sy, cz + 0.7 * sz)
    key_obj.rotation_euler = (1.05, 0.0, 2.3)


def setup_camera(width: int, height: int, fov_deg: float, near: float, far: float):
    scene = bpy.context.scene

    if "BLENDER_EEVEE_NEXT" in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys():
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    else:
        scene.render.engine = "BLENDER_EEVEE"

    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = 8
        scene.eevee.taa_samples = 8

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    cam_data = bpy.data.cameras.new("step1_camera")
    cam_obj = bpy.data.objects.new("step1_camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(fov_deg)
    cam_data.clip_start = near
    cam_data.clip_end = far

    return cam_obj


def look_at_stable(
    cam_location: mathutils.Vector,
    target: mathutils.Vector,
    world_up: mathutils.Vector,
    prev_right: mathutils.Vector | None = None,
) -> tuple[mathutils.Quaternion, mathutils.Vector]:
    forward = target - cam_location
    if forward.length < 1e-6:
        forward = mathutils.Vector((0.0, 1.0, 0.0))
    forward.normalize()

    right = forward.cross(world_up)
    if right.length < 1e-6:
        alt_up = mathutils.Vector((1.0, 0.0, 0.0))
        if abs(forward.dot(alt_up)) > 0.95:
            alt_up = mathutils.Vector((0.0, 1.0, 0.0))
        right = forward.cross(alt_up)
    right.normalize()

    if prev_right is not None and right.dot(prev_right) < 0.0:
        right = -right

    up = right.cross(forward)
    up.normalize()
    right = forward.cross(up)
    right.normalize()

    # Enforce global world-up hemisphere to avoid upside-down roll.
    if up.dot(world_up) < 0.0:
        right = -right
        up = -up

    rot = mathutils.Matrix((right, up, -forward)).transposed()
    quat = rot.to_quaternion()

    # Ensure rendered image is not upside down: camera local +Y should point downward
    # relative to global world-up (equivalent to a 180deg roll correction if needed).
    cam_local_y_world = quat @ mathutils.Vector((0.0, 1.0, 0.0))
    if cam_local_y_world.dot(world_up) > 0.0:
        roll_fix = mathutils.Quaternion(forward, math.pi)
        quat = roll_fix @ quat

    right_out = (quat @ mathutils.Vector((1.0, 0.0, 0.0))).normalized()
    return quat, right_out


def setup_depth_compositor(depth_exr_dir: Path, depth_png_dir: Path, near: float, far: float) -> None:
    scene = bpy.context.scene
    bpy.context.view_layer.use_pass_z = True

    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()

    rl = tree.nodes.new(type="CompositorNodeRLayers")

    exr_out = tree.nodes.new(type="CompositorNodeOutputFile")
    exr_out.base_path = str(depth_exr_dir)
    exr_out.file_slots[0].path = "depth_"
    exr_out.format.file_format = "OPEN_EXR"
    exr_out.format.color_depth = "32"

    png_out = tree.nodes.new(type="CompositorNodeOutputFile")
    png_out.base_path = str(depth_png_dir)
    png_out.file_slots[0].path = "depth_"
    png_out.format.file_format = "PNG"
    png_out.format.color_mode = "BW"
    png_out.format.color_depth = "16"

    map_range = tree.nodes.new(type="CompositorNodeMapRange")
    map_range.inputs[1].default_value = near
    map_range.inputs[2].default_value = far
    map_range.inputs[3].default_value = 0.0
    map_range.inputs[4].default_value = 1.0
    map_range.use_clamp = True

    tree.links.new(rl.outputs["Depth"], exr_out.inputs[0])
    tree.links.new(rl.outputs["Depth"], map_range.inputs[0])
    tree.links.new(map_range.outputs[0], png_out.inputs[0])


def generate_trajectory(bounds: Bounds, frames: int, seed: int) -> list[tuple[float, float, float]]:
    _ = seed
    cx, cy, cz = bounds.center
    sx, sy, sz = bounds.size
    z_base = max(bounds.min_xyz[2] + 1.6, cz)

    pts: list[tuple[float, float, float]] = []
    for i in range(frames):
        t = (2.0 * math.pi * i) / max(1, frames)
        # Elliptic loop avoids center singularities and keeps headings stable.
        x = cx + 0.32 * sx * math.cos(t)
        y = cy + 0.24 * sy * math.sin(t)
        z = z_base + 0.15 * min(2.0, sz) * math.sin(3.0 * t)
        pts.append((x, y, z))
    return pts


def trajectory_length(points: Iterable[tuple[float, float, float]]) -> float:
    pts = [mathutils.Vector(p) for p in points]
    if len(pts) < 2:
        return 0.0
    length = 0.0
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        length += float((pts[j] - pts[i]).length)
    return length


def estimate_frames_from_length(path_length_m: float, spacing_m: float) -> int:
    spacing = max(0.1, float(spacing_m))
    frames = int(math.ceil(path_length_m / spacing))
    return max(12, min(4000, frames))


def resample_closed(points: list[tuple[float, float, float]], count: int) -> list[tuple[float, float, float]]:
    if count <= 0:
        return []
    if len(points) == 0:
        return []
    if len(points) == 1:
        p = points[0]
        return [(p[0], p[1], p[2]) for _ in range(count)]

    pts = [mathutils.Vector(p) for p in points]
    seg_lengths: list[float] = []
    cumulative = [0.0]
    total = 0.0
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        d = float((pts[j] - pts[i]).length)
        seg_lengths.append(d)
        total += d
        cumulative.append(total)

    if total <= 1e-9:
        p = points[0]
        return [(p[0], p[1], p[2]) for _ in range(count)]

    out: list[tuple[float, float, float]] = []
    for k in range(count):
        s = (k / count) * total
        idx = 0
        while idx < len(seg_lengths) and cumulative[idx + 1] < s:
            idx += 1
        start = pts[idx]
        end = pts[(idx + 1) % len(pts)]
        seg_start = cumulative[idx]
        seg_len = max(1e-9, seg_lengths[idx])
        t = (s - seg_start) / seg_len
        p = start.lerp(end, t)
        out.append((float(p.x), float(p.y), float(p.z)))
    return out


def smooth_closed_trajectory(
    points: list[tuple[float, float, float]],
    passes: int = 2,
    beta: float = 0.22,
) -> list[tuple[float, float, float]]:
    if len(points) < 3 or passes <= 0:
        return points
    b = min(0.49, max(0.01, float(beta)))
    pts = [mathutils.Vector(p) for p in points]
    n = len(pts)
    for _ in range(passes):
        nxt: list[mathutils.Vector] = []
        for i in range(n):
            p_prev = pts[(i - 1) % n]
            p_cur = pts[i]
            p_next = pts[(i + 1) % n]
            p = p_cur * (1.0 - 2.0 * b) + p_prev * b + p_next * b
            nxt.append(p)
        pts = nxt
    return [(float(p.x), float(p.y), float(p.z)) for p in pts]


def enforce_min_clearance(
    points: list[tuple[float, float, float]],
    bounds: Bounds,
    center: tuple[float, float, float],
    bvh: BVHTree | None,
    min_clearance_m: float,
) -> tuple[list[tuple[float, float, float]], float]:
    if not points:
        return points, float("inf")

    min_clearance = max(0.05, float(min_clearance_m))
    cx, cy, _cz = center
    sx, sy, _sz = bounds.size
    x_lo = bounds.min_xyz[0] + 0.08 * sx
    x_hi = bounds.max_xyz[0] - 0.08 * sx
    y_lo = bounds.min_xyz[1] + 0.08 * sy
    y_hi = bounds.max_xyz[1] - 0.08 * sy

    adjusted: list[tuple[float, float, float]] = []
    observed_min = float("inf")

    for p in points:
        v = mathutils.Vector(p)
        for _ in range(16):
            d, nearest = nearest_distance(bvh, v)
            observed_min = min(observed_min, d)
            if d >= min_clearance:
                break

            move = mathutils.Vector((0.0, 0.0, 0.0))
            if nearest is not None:
                move = mathutils.Vector((v.x - nearest.x, v.y - nearest.y, 0.0))
            if move.length < 1e-6:
                move = mathutils.Vector((cx - v.x, cy - v.y, 0.0))
            if move.length < 1e-6:
                move = mathutils.Vector((1.0, 0.0, 0.0))
            move.normalize()
            step = max(0.05, (min_clearance - d) + 0.02)
            v.x += move.x * step
            v.y += move.y * step
            v.x = min(max(v.x, x_lo), x_hi)
            v.y = min(max(v.y, y_lo), y_hi)

        d, _ = nearest_distance(bvh, v)
        observed_min = min(observed_min, d)
        adjusted.append((float(v.x), float(v.y), float(v.z)))

    return adjusted, observed_min


def write_trajectory_plot(path: Path, points: list[tuple[float, float, float]], bounds: Bounds) -> None:
    if not points:
        return
    width = 900
    height = 900
    pad = 40.0
    min_x, min_y, _ = bounds.min_xyz
    max_x, max_y, _ = bounds.max_xyz
    sx = max(1e-6, max_x - min_x)
    sy = max(1e-6, max_y - min_y)

    def px(x: float) -> float:
        return pad + (x - min_x) / sx * (width - 2 * pad)

    def py(y: float) -> float:
        # svg y down
        return height - (pad + (y - min_y) / sy * (height - 2 * pad))

    min_z = min(p[2] for p in points)
    max_z = max(p[2] for p in points)
    z_range = max(1e-6, max_z - min_z)

    def color_for_z(z: float) -> str:
        # Low z -> blue, high z -> red.
        t = (z - min_z) / z_range
        t = min(1.0, max(0.0, t))
        r = int(round((1.0 - t) * 47 + t * 231))
        g = int(round((1.0 - t) * 128 + t * 76))
        b = int(round((1.0 - t) * 237 + t * 60))
        return f"#{r:02x}{g:02x}{b:02x}"

    segments: list[str] = []
    for i in range(len(points) - 1):
        x0, y0, z0 = points[i]
        x1, y1, z1 = points[i + 1]
        z_mid = 0.5 * (z0 + z1)
        segments.append(
            f'<line x1="{px(x0):.2f}" y1="{py(y0):.2f}" x2="{px(x1):.2f}" y2="{py(y1):.2f}" '
            f'stroke="{color_for_z(z_mid)}" stroke-width="2.8" stroke-linecap="round"/>'
        )

    # Draw closing segment for closed-loop trajectory visualization.
    x0, y0, z0 = points[-1]
    x1, y1, z1 = points[0]
    z_mid = 0.5 * (z0 + z1)
    segments.append(
        f'<line x1="{px(x0):.2f}" y1="{py(y0):.2f}" x2="{px(x1):.2f}" y2="{py(y1):.2f}" '
        f'stroke="{color_for_z(z_mid)}" stroke-width="2.8" stroke-linecap="round"/>'
    )

    sx0, sy0, _ = points[0]
    ex0, ey0, _ = points[-1]
    legend_x = width - 110
    legend_y = pad + 22
    legend_w = 18
    legend_h = 180
    legend_stops = "".join(
        f'<stop offset="{i}%" stop-color="{color_for_z(min_z + (1.0 - i/100.0) * z_range)}"/>'
        for i in range(0, 101, 10)
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect x="0" y="0" width="{width}" height="{height}" fill="#11161c"/>
  <rect x="{pad}" y="{pad}" width="{width-2*pad}" height="{height-2*pad}" fill="none" stroke="#3a4655" stroke-width="2"/>
  {''.join(segments)}
  <circle cx="{px(sx0):.2f}" cy="{py(sy0):.2f}" r="5" fill="#66bb6a"/>
  <circle cx="{px(ex0):.2f}" cy="{py(ey0):.2f}" r="5" fill="#ef5350"/>
  <text x="{pad}" y="24" fill="#e0e6ed" font-size="16" font-family="sans-serif">Top-Down Trajectory</text>
  <defs>
    <linearGradient id="zgrad" x1="0%" y1="100%" x2="0%" y2="0%">
      {legend_stops}
    </linearGradient>
  </defs>
  <rect x="{legend_x}" y="{legend_y}" width="{legend_w}" height="{legend_h}" fill="url(#zgrad)" stroke="#ffffff55" stroke-width="1"/>
  <text x="{legend_x - 6}" y="{legend_y - 8}" fill="#cfd8dc" font-size="11" text-anchor="end" font-family="sans-serif">{max_z:.2f}m</text>
  <text x="{legend_x - 6}" y="{legend_y + legend_h + 12}" fill="#cfd8dc" font-size="11" text-anchor="end" font-family="sans-serif">{min_z:.2f}m</text>
  <text x="{legend_x + legend_w + 8}" y="{legend_y + legend_h/2:.1f}" fill="#cfd8dc" font-size="11" font-family="sans-serif">Z</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def intrinsics_matrix(width: int, height: int, fov_deg: float) -> list[list[float]]:
    fov = math.radians(fov_deg)
    fx = width / (2.0 * math.tan(fov / 2.0))
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return [
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ]


def matrix_to_flat_row_major(m: mathutils.Matrix) -> list[float]:
    out: list[float] = []
    for r in range(4):
        for c in range(4):
            out.append(float(m[r][c]))
    return out


def normalize_slot_outputs(directory: Path, suffix: str) -> list[Path]:
    files = sorted([p for p in directory.glob(f"*{suffix}") if p.is_file()])
    out: list[Path] = []
    for i, p in enumerate(files):
        target = directory / f"{i:06d}{suffix}"
        if p != target:
            if target.exists():
                target.unlink()
            p.rename(target)
        out.append(target)
    return out


def _object_color_rgb255(obj: bpy.types.Object) -> tuple[int, int, int]:
    default_rgb = _hashed_color(_base_name(obj.name))
    default = (
        int(round(default_rgb[0] * 255.0)),
        int(round(default_rgb[1] * 255.0)),
        int(round(default_rgb[2] * 255.0)),
    )
    if not hasattr(obj.data, "materials") or len(obj.data.materials) == 0:
        return default
    mat = obj.data.materials[0]
    if mat is None:
        return default

    if getattr(mat, "use_nodes", False) and getattr(mat, "node_tree", None) is not None:
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None and "Base Color" in bsdf.inputs:
            c = bsdf.inputs["Base Color"].default_value
            return (
                int(round(min(1.0, max(0.0, float(c[0]))) * 255.0)),
                int(round(min(1.0, max(0.0, float(c[1]))) * 255.0)),
                int(round(min(1.0, max(0.0, float(c[2]))) * 255.0)),
            )

    c = getattr(mat, "diffuse_color", None)
    if c is not None and len(c) >= 3:
        return (
            int(round(min(1.0, max(0.0, float(c[0]))) * 255.0)),
            int(round(min(1.0, max(0.0, float(c[1]))) * 255.0)),
            int(round(min(1.0, max(0.0, float(c[2]))) * 255.0)),
        )
    return default


def _sample_point_on_triangle(
    rng: random.Random,
    a: mathutils.Vector,
    b: mathutils.Vector,
    c: mathutils.Vector,
) -> tuple[float, float, float]:
    u = rng.random()
    v = rng.random()
    if u + v > 1.0:
        u = 1.0 - u
        v = 1.0 - v
    w = 1.0 - u - v
    p = (a * u) + (b * v) + (c * w)
    return (float(p.x), float(p.y), float(p.z))


def export_scene_pointcloud_ply(
    out_dir: Path,
    max_points: int,
    voxel_size_m: float,
    seed: int,
) -> dict[str, object]:
    """Export IFC/BIM geometry as a colored point cloud (.ply)."""
    target_points = max(1000, int(max_points))
    voxel = max(0.0, float(voxel_size_m))
    rng = random.Random(int(seed))
    depsgraph = bpy.context.evaluated_depsgraph_get()

    total_area = 0.0
    tri_count = 0
    mesh_obj_count = 0
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        if mesh is None:
            continue
        mesh.transform(obj.matrix_world)
        mesh.calc_loop_triangles()
        if mesh.loop_triangles:
            mesh_obj_count += 1
        verts = mesh.vertices
        for tri in mesh.loop_triangles:
            a = verts[tri.vertices[0]].co
            b = verts[tri.vertices[1]].co
            c = verts[tri.vertices[2]].co
            total_area += 0.5 * float((b - a).cross(c - a).length)
            tri_count += 1
        eval_obj.to_mesh_clear()

    if tri_count == 0 or total_area <= 1e-9:
        raise RuntimeError("Point cloud export failed: no valid mesh triangles in scene")

    density = float(target_points) / float(total_area)
    sampled: list[tuple[float, float, float, int, int, int]] = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        color = _object_color_rgb255(obj)
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        if mesh is None:
            continue
        mesh.transform(obj.matrix_world)
        mesh.calc_loop_triangles()
        verts = mesh.vertices

        for tri in mesh.loop_triangles:
            a = verts[tri.vertices[0]].co.copy()
            b = verts[tri.vertices[1]].co.copy()
            c = verts[tri.vertices[2]].co.copy()
            area = 0.5 * float((b - a).cross(c - a).length)
            if area <= 1e-12:
                continue
            expected = area * density
            count = int(expected)
            frac = expected - count
            if rng.random() < frac:
                count += 1
            for _ in range(count):
                x, y, z = _sample_point_on_triangle(rng, a, b, c)
                sampled.append((x, y, z, color[0], color[1], color[2]))

        eval_obj.to_mesh_clear()

    if not sampled:
        raise RuntimeError("Point cloud export failed: no points sampled from scene")

    if voxel > 0.0:
        vox: dict[tuple[int, int, int], tuple[float, float, float, int, int, int]] = {}
        for p in sampled:
            k = (
                int(math.floor(p[0] / voxel)),
                int(math.floor(p[1] / voxel)),
                int(math.floor(p[2] / voxel)),
            )
            if k not in vox:
                vox[k] = p
        points = list(vox.values())
    else:
        points = sampled

    if len(points) > target_points:
        keep = sorted(rng.sample(range(len(points)), target_points))
        points = [points[i] for i in keep]

    if not points:
        raise RuntimeError("Point cloud export failed after downsampling")

    out_dir.mkdir(parents=True, exist_ok=True)
    ply_path = out_dir / "scene.ply"
    with ply_path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for x, y, z, r, g, b in points:
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")

    return {
        "enabled": True,
        "path": str(ply_path),
        "points": int(len(points)),
        "target_points": int(target_points),
        "voxel_size_m": float(voxel),
        "mesh_objects": int(mesh_obj_count),
        "triangles": int(tri_count),
        "surface_area_m2": float(total_area),
    }


def main() -> None:
    args = parse_args()
    if not args.ifc and not args.mesh:
        raise ValueError("One of --ifc or --mesh is required")
    if int(args.pointcloud_max_points) < 1:
        raise ValueError("--pointcloud-max-points must be >= 1")
    if float(args.pointcloud_voxel_m) < 0.0:
        raise ValueError("--pointcloud-voxel-m must be >= 0")

    out_dir = Path(args.out)
    rgb_dir = out_dir / "rgb"
    depth_exr_dir = out_dir / "depth_exr"
    depth_png16_dir = out_dir / "depth_png16"
    pose_dir = out_dir / "pose"
    pointcloud_dir = out_dir / "pointcloud"

    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_exr_dir.mkdir(parents=True, exist_ok=True)
    depth_png16_dir.mkdir(parents=True, exist_ok=True)
    pose_dir.mkdir(parents=True, exist_ok=True)
    pointcloud_dir.mkdir(parents=True, exist_ok=True)
    clear_directory_files(rgb_dir)
    clear_directory_files(depth_exr_dir)
    clear_directory_files(depth_png16_dir)
    clear_directory_files(pose_dir)
    clear_directory_files(pointcloud_dir)

    clean_scene()
    import_mode = "mesh"
    if args.mesh:
        import_mesh(args.mesh)
        if args.mesh_up_axis == "y":
            rotate_meshes_y_up_to_z_up()
        imported_source = str(Path(args.mesh).resolve())
    else:
        import_ifc_with_bonsai(args.ifc)
        import_mode = "bonsai"
        imported_source = str(Path(args.ifc).resolve())

    labels = load_labels(args.labels)
    apply_semantic_materials(args.color_mode, labels)
    pointcloud_enabled = str(args.export_pointcloud).lower() == "true"
    pointcloud_meta: dict[str, object] = {"enabled": pointcloud_enabled}
    if pointcloud_enabled:
        pointcloud_meta = export_scene_pointcloud_ply(
            pointcloud_dir,
            max_points=int(args.pointcloud_max_points),
            voxel_size_m=float(args.pointcloud_voxel_m),
            seed=int(args.seed),
        )
    bounds = compute_bounds()
    bvh = build_scene_bvh()
    vertex_sample = sample_scene_vertices(args.seed)
    planning_bounds = compute_trimmed_bounds(vertex_sample, trim=0.01) if vertex_sample else bounds

    setup_world_and_lights(planning_bounds)
    cam = setup_camera(args.width, args.height, args.fov_deg, args.near, args.far)
    setup_depth_compositor(depth_exr_dir, depth_png16_dir, args.near, args.far)

    trajectory_algorithm_requested = str(args.trajectory_algorithm).lower()
    trajectory_algorithm_used = trajectory_algorithm_requested
    trajectory_fallbacks: list[str] = []
    base_trajectory: list[tuple[float, float, float]] = []

    if trajectory_algorithm_requested == "auto":
        sem_traj, sem_reason = plan_semantic_trajectory(labels, planning_bounds)
        if sem_traj:
            base_trajectory = sem_traj
            trajectory_algorithm_used = "semantic"
        else:
            trajectory_fallbacks.append(f"semantic:{sem_reason}")

        if not base_trajectory:
            occ_traj, occ_reason = plan_occupancy_trajectory(
                bvh, planning_bounds, vertex_sample, args.min_clearance_m
            )
            if occ_traj:
                base_trajectory = occ_traj
                trajectory_algorithm_used = "occupancy"
            else:
                trajectory_fallbacks.append(f"occupancy:{occ_reason}")

        if not base_trajectory:
            trajectory_algorithm_used = "ellipse"
            trajectory_fallbacks.append("ellipse:legacy_fallback")

    if trajectory_algorithm_requested == "semantic":
        sem_traj, sem_reason = plan_semantic_trajectory(labels, planning_bounds)
        if not sem_traj:
            raise RuntimeError(f"semantic trajectory failed: {sem_reason}")
        base_trajectory = sem_traj
        trajectory_algorithm_used = "semantic"

    if trajectory_algorithm_requested == "occupancy":
        occ_traj, occ_reason = plan_occupancy_trajectory(
            bvh, planning_bounds, vertex_sample, args.min_clearance_m
        )
        if not occ_traj:
            raise RuntimeError(f"occupancy trajectory failed: {occ_reason}")
        base_trajectory = occ_traj
        trajectory_algorithm_used = "occupancy"

    if trajectory_algorithm_requested == "ellipse" or not base_trajectory:
        base_count = max(120, min(960, int(round(max(planning_bounds.size[0], planning_bounds.size[1]) * 10.0))))
        base_trajectory = generate_trajectory(planning_bounds, base_count, args.seed)
        trajectory_algorithm_used = "ellipse"

    base_trajectory, clearance_observed_base_m = enforce_min_clearance(
        base_trajectory, planning_bounds, planning_bounds.center, bvh, args.min_clearance_m
    )
    path_length_m = trajectory_length(base_trajectory)
    auto_frames = args.frames <= 0
    frame_count = args.frames if args.frames > 0 else estimate_frames_from_length(path_length_m, args.auto_frame_spacing_m)
    trajectory = resample_closed(base_trajectory, frame_count)
    trajectory = smooth_closed_trajectory(trajectory, passes=2, beta=0.22)
    trajectory, clearance_observed_final_m = enforce_min_clearance(
        trajectory, planning_bounds, planning_bounds.center, bvh, args.min_clearance_m
    )
    trajectory = smooth_closed_trajectory(trajectory, passes=1, beta=0.15)
    trajectory, clearance_observed_postsmooth_m = enforce_min_clearance(
        trajectory, planning_bounds, planning_bounds.center, bvh, args.min_clearance_m
    )
    clearance_observed_m = min(clearance_observed_base_m, clearance_observed_final_m, clearance_observed_postsmooth_m)

    plot_path = out_dir / "trajectory_topdown.svg"
    traj_bounds = bounds_from_points(trajectory)
    plot_bounds = Bounds(
        (
            min(traj_bounds.min_xyz[0], planning_bounds.min_xyz[0]),
            min(traj_bounds.min_xyz[1], planning_bounds.min_xyz[1]),
            min(traj_bounds.min_xyz[2], planning_bounds.min_xyz[2]),
        ),
        (
            max(traj_bounds.max_xyz[0], planning_bounds.max_xyz[0]),
            max(traj_bounds.max_xyz[1], planning_bounds.max_xyz[1]),
            max(traj_bounds.max_xyz[2], planning_bounds.max_xyz[2]),
        ),
    )
    write_trajectory_plot(plot_path, trajectory, plot_bounds)

    world_up = mathutils.Vector((0.0, 0.0, 1.0))
    prev_right: mathutils.Vector | None = None
    look_ahead = max(1, min(8, frame_count // 24))

    poses_txt = pose_dir / "poses.txt"
    frames_json: list[dict] = []
    min_forward_clearance_m = float("inf")

    with poses_txt.open("w", encoding="utf-8") as f:
        for i, xyz in enumerate(trajectory):
            scene = bpy.context.scene
            scene.frame_set(i + 1)

            cam.location = xyz
            cam.rotation_mode = "QUATERNION"
            target = mathutils.Vector(trajectory[(i + look_ahead) % frame_count])
            quat, prev_right = look_at_stable(cam.location.copy(), target, world_up, prev_right=prev_right)
            cam.rotation_quaternion = quat

            # Nudge camera if immediate forward obstacle is too close.
            forward = (cam.matrix_world.to_quaternion() @ mathutils.Vector((0.0, 0.0, -1.0))).normalized()
            front_d = forward_hit_distance(bvh, cam.location.copy(), forward, args.far)
            target_front_clearance = max(0.2, 0.7 * args.min_clearance_m)
            if front_d < target_front_clearance:
                push = target_front_clearance - front_d + 0.05
                cam.location -= forward * push
                quat, prev_right = look_at_stable(cam.location.copy(), target, world_up, prev_right=prev_right)
                cam.rotation_quaternion = quat
                forward = (cam.matrix_world.to_quaternion() @ mathutils.Vector((0.0, 0.0, -1.0))).normalized()
                front_d = forward_hit_distance(bvh, cam.location.copy(), forward, args.far)
            min_forward_clearance_m = min(min_forward_clearance_m, front_d)

            scene.render.filepath = str(rgb_dir / f"{i:06d}.png")
            bpy.ops.render.render(write_still=True)

            mat = cam.matrix_world.copy()
            flat = matrix_to_flat_row_major(mat)
            f.write(" ".join(f"{v:.8f}" for v in flat) + "\n")

            q = cam.rotation_quaternion
            frames_json.append(
                {
                    "frame_id": i,
                    "t_xyz_m": [float(cam.location.x), float(cam.location.y), float(cam.location.z)],
                    "q_xyzw": [float(q.x), float(q.y), float(q.z), float(q.w)],
                    "timestamp_s": float(i / args.fps if args.fps > 0 else i),
                }
            )

    exr_files = normalize_slot_outputs(depth_exr_dir, ".exr")
    png_files = normalize_slot_outputs(depth_png16_dir, ".png")
    rgb_files = sorted(rgb_dir.glob("*.png"))

    if not (len(exr_files) == len(png_files) == len(rgb_files) == frame_count):
        raise RuntimeError(
            f"Render count mismatch expected={frame_count} rgb={len(rgb_files)} exr={len(exr_files)} png={len(png_files)}"
        )

    intrinsics = intrinsics_matrix(args.width, args.height, args.fov_deg)
    (out_dir / "camera_info.json").write_text(
        json.dumps(
            {
                "width": args.width,
                "height": args.height,
                "intrinsics": intrinsics,
                "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
                "near_m": args.near,
                "far_m": args.far,
                "fps": args.fps,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (out_dir / "frames.json").write_text(json.dumps(frames_json, indent=2), encoding="utf-8")
    (out_dir / "render_summary.json").write_text(
        json.dumps(
            {
                "input_source": imported_source,
                "import_mode": import_mode,
                "frames_requested": args.frames if args.frames > 0 else None,
                "frames": frame_count,
                "frames_auto_estimated": auto_frames,
                "auto_frame_spacing_m": args.auto_frame_spacing_m,
                "trajectory_length_m": path_length_m,
                "min_clearance_target_m": args.min_clearance_m,
                "min_clearance_observed_m": clearance_observed_m,
                "min_forward_clearance_m": min_forward_clearance_m,
                "rgb_dir": str(rgb_dir),
                "depth_exr_dir": str(depth_exr_dir),
                "depth_png16_dir": str(depth_png16_dir),
                "pose_file": str(poses_txt),
                "pointcloud": pointcloud_meta,
                "trajectory_plot": str(plot_path),
                "bounds": {
                    "min_xyz": list(bounds.min_xyz),
                    "max_xyz": list(bounds.max_xyz),
                    "center": list(bounds.center),
                    "size": list(bounds.size),
                },
                "blender_version": list(bpy.app.version),
                "import_operator": "bpy.ops.bim.load_project" if import_mode == "bonsai" else "bpy.ops.wm.obj_import",
                "color_mode": args.color_mode,
                "labels_count": len(labels),
                "mesh_up_axis": args.mesh_up_axis,
                "trajectory_algorithm_requested": trajectory_algorithm_requested,
                "trajectory_algorithm_used": trajectory_algorithm_used,
                "trajectory_fallbacks": trajectory_fallbacks,
                "trajectory_smoothing": {
                    "enabled": True,
                    "passes": [2, 1],
                    "beta": [0.22, 0.15],
                },
                "planning_bounds": {
                    "min_xyz": list(planning_bounds.min_xyz),
                    "max_xyz": list(planning_bounds.max_xyz),
                    "center": list(planning_bounds.center),
                    "size": list(planning_bounds.size),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
