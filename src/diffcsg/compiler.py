"""Compile CSG trees to OpenCASCADE B-Rep solids and compare B-Reps exactly.

The boolean sharpness of the tree is ignored: compilation always takes the exact
``k = inf`` limit, so faces are planes, cylinders, spheres and tori with the recovered
parameters rather than a tessellation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import build123d as bd
import numpy as np
import trimesh

from .sdf import (
    BoxSDF,
    CSGNode,
    CylinderSDF,
    Primitive,
    SmoothBoolean,
    SphereSDF,
    TorusSDF,
)

__all__ = [
    "BRepComparison",
    "CompileError",
    "brep_iou",
    "brep_to_mesh",
    "chamfer_distance",
    "compare_breps",
    "compile_to_brep",
]


class CompileError(RuntimeError):
    """The tree does not describe a single valid solid."""


@dataclass(frozen=True)
class BRepComparison:
    is_valid: bool
    num_solids: int
    volume: float
    iou: float
    chamfer: float


def _orient(shape: bd.Part, axis: str) -> bd.Part:
    if axis == "x":
        return shape.rotate(bd.Axis.Y, 90)
    if axis == "y":
        return shape.rotate(bd.Axis.X, 90)
    return shape


def _compile_primitive(node: Primitive) -> bd.Part:
    size = [float(s) for s in node.shape]
    if min(size) <= 0:
        raise CompileError(f"{node.name}: non-positive size {size}")
    if isinstance(node, BoxSDF):
        shape = bd.Box(*(2.0 * s for s in size))
    elif isinstance(node, CylinderSDF):
        shape = _orient(bd.Cylinder(size[0], 2.0 * size[1]), node.axis)
    elif isinstance(node, SphereSDF):
        shape = bd.Sphere(size[0])
    elif isinstance(node, TorusSDF):
        if size[1] >= size[0]:
            raise CompileError(f"{node.name}: self-intersecting torus {size}")
        shape = _orient(bd.Torus(size[0], size[1]), node.axis)
    else:
        raise CompileError(f"no B-Rep rule for {type(node).__name__}")
    angle = float(np.linalg.norm(node.rotation))
    if angle > 0:
        axis = bd.Axis((0, 0, 0), tuple(float(c) for c in node.rotation / angle))
        shape = shape.rotate(axis, np.degrees(angle))
    return shape.moved(bd.Location(tuple(float(c) for c in node.center)))


def _compile(node: CSGNode) -> bd.Part:
    if isinstance(node, Primitive):
        return _compile_primitive(node)
    if not isinstance(node, SmoothBoolean):
        raise CompileError(f"no B-Rep rule for {type(node).__name__}")
    a, b = _compile(node.a), _compile(node.b)
    if node.symbol == "|":
        return a + b
    if node.symbol == "&":
        return a & b
    return a - b


def compile_to_brep(
    node: CSGNode, step_path: str | Path | None = None, *, require_single_solid: bool = True
) -> bd.Part:
    """Compile a tree to a ``bd.Part`` and optionally export it as STEP.

    Raises ``CompileError`` if the result is empty or invalid, or if it is not exactly one
    solid while ``require_single_solid`` is set.
    """
    solids = _compile(node).solids()
    if not solids:
        raise CompileError("tree compiles to an empty shape")
    if require_single_solid and len(solids) != 1:
        raise CompileError(f"expected one solid, got {len(solids)}")
    part = bd.Part(children=list(solids))
    if not part.is_valid:
        raise CompileError("OpenCASCADE reports an invalid shape")
    if step_path is not None:
        step_path = Path(step_path)
        step_path.parent.mkdir(parents=True, exist_ok=True)
        if not bd.export_step(part, str(step_path)):
            raise CompileError(f"STEP export to {step_path} failed")
    return part


def brep_iou(a: bd.Part, b: bd.Part) -> float:
    """Volumetric intersection over union from exact B-Rep booleans."""
    common = a & b
    shared = 0.0 if common is None else float(common.volume)
    return shared / (float(a.volume) + float(b.volume) - shared)


def brep_to_mesh(
    part: bd.Part, tolerance: float = 0.01, angular_tolerance: float = 0.05
) -> trimesh.Trimesh:
    """Watertight tessellation with the given chordal tolerance."""
    vertices, faces = part.tessellate(tolerance, angular_tolerance)
    mesh = trimesh.Trimesh(np.array([tuple(v) for v in vertices]), np.array(faces), process=True)
    mesh.merge_vertices()
    return mesh


def chamfer_distance(a: bd.Part, b: bd.Part, n_samples: int = 5000, seed: int = 0) -> float:
    """Symmetric mean surface distance, ``(mean d(a -> b) + mean d(b -> a)) / 2``.

    Distances run from area-uniform samples on one surface to the closest point of the other
    surface, not to its samples, so there is no sampling-density floor.
    """
    meshes = brep_to_mesh(a), brep_to_mesh(b)
    total = 0.0
    for i, (src, dst) in enumerate((meshes, meshes[::-1])):
        points, _ = trimesh.sample.sample_surface(src, n_samples, seed=seed + i)
        _, dist, _ = trimesh.proximity.closest_point(dst, np.asarray(points))
        total += float(np.mean(dist))
    return 0.5 * total


def compare_breps(part: bd.Part, truth: bd.Part, n_samples: int = 5000) -> BRepComparison:
    """Validity, solid count, volume, IoU and Chamfer distance against a reference."""
    return BRepComparison(
        is_valid=bool(part.is_valid),
        num_solids=len(part.solids()),
        volume=float(part.volume),
        iou=brep_iou(part, truth),
        chamfer=chamfer_distance(part, truth, n_samples),
    )
