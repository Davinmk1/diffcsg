"""Differentiable CSG in NumPy: analytical Jacobians, sphere tracing and inverse CAD."""

from .compiler import (
    BRepComparison,
    CompileError,
    brep_iou,
    chamfer_distance,
    compare_breps,
    compile_to_brep,
)
from .optimizer import FitResult, InverseCadOptimizer, PointCloudTarget, parameter_bounds
from .renderer import (
    Camera,
    MultiViewTarget,
    camera_rig,
    render_views,
    silhouette_loss_and_grad,
)
from .sdf import (
    BoxSDF,
    CSGNode,
    CylinderSDF,
    SmoothDifference,
    SmoothIntersection,
    SmoothUnion,
    SphereSDF,
    TorusSDF,
)

__version__ = "0.1.0"

__all__ = [
    "BRepComparison",
    "BoxSDF",
    "CSGNode",
    "Camera",
    "CompileError",
    "CylinderSDF",
    "FitResult",
    "InverseCadOptimizer",
    "MultiViewTarget",
    "PointCloudTarget",
    "SmoothDifference",
    "SmoothIntersection",
    "SmoothUnion",
    "SphereSDF",
    "TorusSDF",
    "brep_iou",
    "camera_rig",
    "chamfer_distance",
    "compare_breps",
    "compile_to_brep",
    "parameter_bounds",
    "render_views",
    "silhouette_loss_and_grad",
]
