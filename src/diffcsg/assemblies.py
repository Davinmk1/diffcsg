"""Five mechanical reference assemblies.

Each assembly holds a CSG tree with the true parameters and an independently modelled
``build123d`` ground truth, so the B-Rep comparison does not depend on this package's own
compiler.

Through cutters are longer than the stock. Their length and axial position do not affect the
solid, so those parameters are frozen (``free`` is ``False``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import build123d as bd
import numpy as np
from scipy.optimize import Bounds

from .optimizer import parameter_bounds
from .sdf import BoxSDF, CSGNode, CylinderSDF, SmoothBoolean

__all__ = ["ASSEMBLIES", "Assembly", "build_assembly", "perturb"]

_AXIS = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class Assembly:
    name: str
    node: CSGNode
    part: bd.Part
    free: np.ndarray

    def bounds(self, padding: float = 0.2) -> Bounds:
        """Parameter box derived from the bounding box of the observed part.

        Frozen parameters are unbounded.
        """
        box = self.part.bounding_box()
        lo, hi = np.array(tuple(box.min)), np.array(tuple(box.max))
        pad = padding * (hi - lo)
        bounds = parameter_bounds(self.node, lo - pad, hi + pad)
        return Bounds(
            np.where(self.free, bounds.lb, -np.inf), np.where(self.free, bounds.ub, np.inf)
        )


def _hole(name, center, radius, axis="z", half_length=60.0) -> CylinderSDF:
    return CylinderSDF(center, radius, half_length, axis=axis, name=name)


def _at(shape, x=0.0, y=0.0, z=0.0):
    return shape.moved(bd.Location((x, y, z)))


def mounting_plate():
    node = BoxSDF((0, 0, 4), (30, 20, 4), name="plate")
    part = _at(bd.Box(60, 40, 8), z=4)
    for i, (x, y) in enumerate([(-21, -12), (21, -12), (-21, 12), (21, 12)]):
        node = node - _hole(f"hole{i}", (x, y, 4), 3.5)
        part = part - _at(bd.Cylinder(3.5, 40), x, y)
    return node, part


def flanged_hub():
    node = CylinderSDF((0, 0, 4), 30, 4, name="flange")
    node = node | CylinderSDF((0, 0, 17), 16, 15, name="hub")
    node = node - _hole("bore", (0, 0, 16), 9)
    part = _at(bd.Cylinder(30, 8), z=4) + _at(bd.Cylinder(16, 30), z=17)
    return node, part - bd.Cylinder(9, 100)


def stepped_block():
    node = BoxSDF((0, 0, 10), (28, 20, 10), name="base")
    node = node | BoxSDF((-8, 0, 25), (16, 20, 13), name="step")
    node = node - _hole("bore", (-8, 0, 25), 7, axis="y")
    part = _at(bd.Box(56, 40, 20), z=10) + _at(bd.Box(32, 40, 26), -8, 0, 25)
    return node, part - _at(bd.Cylinder(7, 100).rotate(bd.Axis.X, 90), -8, 0, 25)


def l_bracket():
    node = BoxSDF((0, 0, 4), (28, 20, 4), name="foot")
    node = node | BoxSDF((-24, 0, 24), (4, 20, 21), name="wall")
    node = node - _hole("bore", (-24, 0, 28), 7, axis="x")
    part = _at(bd.Box(56, 40, 8), z=4) + _at(bd.Box(8, 40, 42), -24, 0, 24)
    return node, part - _at(bd.Cylinder(7, 200).rotate(bd.Axis.Y, 90), -24, 0, 28)


def dual_boss_manifold():
    node = BoxSDF((0, 0, 9), (36, 18, 9), name="body")
    part = _at(bd.Box(72, 36, 18), z=9)
    for name, x in (("boss_a", -18), ("boss_b", 18)):
        node = node | CylinderSDF((x, 0, 21), 12, 13, name=name)
        part = part + _at(bd.Cylinder(12, 26), x, 0, 21)
    for name, x in (("port_a", -18), ("port_b", 18)):
        node = node - _hole(name, (x, 0, 17), 6)
        part = part - _at(bd.Cylinder(6, 100), x)
    return node, part


ASSEMBLIES: dict[str, Callable] = {
    "mounting_plate": mounting_plate,
    "flanged_hub": flanged_hub,
    "stepped_block": stepped_block,
    "l_bracket": l_bracket,
    "dual_boss_manifold": dual_boss_manifold,
}


def _cutters(node: CSGNode, subtracted: bool = False):
    """Yield ``(leaf, is_cutter)`` in parameter order."""
    if isinstance(node, SmoothBoolean):
        yield from _cutters(node.a, subtracted)
        yield from _cutters(node.b, subtracted ^ (node.symbol == "-"))
    else:
        yield node, subtracted


def build_assembly(name: str) -> Assembly:
    node, part = ASSEMBLIES[name]()
    free = []
    for leaf, is_cutter in _cutters(node):
        mask = np.ones(leaf.n_params, dtype=bool)
        if is_cutter:
            mask[_AXIS[leaf.axis]] = False
            mask[4] = False  # half height
        free.append(mask)
    return Assembly(name, node, bd.Part(children=list(part.solids())), np.concatenate(free))


def perturb(assembly: Assembly, seed: int, low: float = 0.2, high: float = 0.4) -> CSGNode:
    """Corrupt every free parameter with relative errors drawn from ``[low, high]``.

    Sizes are scaled by ``1 +/- u``. Centres of added material move by ``u`` times the size
    of the primitive along that axis, and hole centres by ``4 u`` radii per axis, each with a
    random sign.
    """
    rng = np.random.default_rng(seed)
    theta, start = assembly.node.params, 0
    for leaf, is_cutter in _cutters(assembly.node):
        n = leaf.n_params
        change = rng.uniform(low, high, n) * rng.choice([-1.0, 1.0], n)
        if isinstance(leaf, BoxSDF):
            reach = leaf.shape
        else:
            radius, half_height = leaf.shape
            reach = np.full(3, 4.0 * radius if is_cutter else radius)
            reach[_AXIS[leaf.axis]] = half_height
        scale = np.concatenate([reach, leaf.shape])
        delta = change * scale
        delta[~assembly.free[start : start + n]] = 0.0
        theta[start : start + n] += delta
        start += n
    return assembly.node.with_params(theta)
