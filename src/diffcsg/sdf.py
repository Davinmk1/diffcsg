"""Composable analytical CSG trees with exact forward-mode derivatives.

Every node maps a batch of points ``X`` of shape ``(N, 3)`` and a flat parameter vector
``theta`` of shape ``(P,)`` to

* ``phi``      ``(N,)``    signed distance (negative inside),
* ``dphi_dx``  ``(N, 3)``  spatial gradient,
* ``dphi_dp``  ``(N, P)``  parameter Jacobian.

Primitives are exact Euclidean signed distance functions, so ``|dphi_dx| = 1`` almost
everywhere. Booleans combine the children's derivatives with convex weights, so any tree is
1-Lipschitz in ``X``. Sphere tracing the zero set of a tree is therefore safe for every
sharpness ``k``, although a boolean field is in general only a bound on the true distance.

At the measure-zero sets where the distance is not differentiable (medial axes, ties of a
sharp boolean) one element of the subdifferential is returned.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

__all__ = [
    "BoxSDF",
    "CSGNode",
    "CylinderSDF",
    "Evaluation",
    "SmoothDifference",
    "SmoothIntersection",
    "SmoothUnion",
    "SphereSDF",
    "TorusSDF",
    "axis_angle_from_zyx",
    "smooth_max",
    "smooth_min",
]

_AXES = {"x": 0, "y": 1, "z": 2}
_TINY = 1e-300


@dataclass(frozen=True)
class Evaluation:
    """Field value and derivatives at a batch of points."""

    phi: np.ndarray
    dphi_dx: np.ndarray
    dphi_dp: np.ndarray


# --------------------------------------------------------------------------------------
# Rotations
# --------------------------------------------------------------------------------------


def _skew(w: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def _rotation_and_left_jacobian(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``R = exp([w])`` and the SO(3) left Jacobian ``J_l(w)``.

    ``exp([w + dw]) = exp([J_l dw]) exp([w])`` to first order in ``dw``.
    """
    t2 = float(w @ w)
    t = np.sqrt(t2)
    if t < 1e-3:
        a = 1.0 - t2 / 6.0 + t2 * t2 / 120.0
        b = 0.5 - t2 / 24.0 + t2 * t2 / 720.0
        c = 1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0
    else:
        a = np.sin(t) / t
        b = (1.0 - np.cos(t)) / t2
        c = (t - np.sin(t)) / (t2 * t)
    K = _skew(w)
    K2 = K @ K
    eye = np.eye(3)
    return eye + a * K + b * K2, eye + b * K + c * K2


def axis_angle_from_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Axis-angle vector of ``Rz(yaw) @ Ry(pitch) @ Rx(roll)`` (angles in radians)."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_rotvec()


# --------------------------------------------------------------------------------------
# Smooth minimum / maximum
# --------------------------------------------------------------------------------------


def smooth_min(
    a: np.ndarray, b: np.ndarray, k: float, kind: str = "lse"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth minimum with sharpness ``k`` (1/length) and its partial derivatives.

    ``kind="lse"``   ``-log(exp(-k a) + exp(-k b)) / k``
    ``kind="poly"``  quadratic polynomial blend of compact support ``|a - b| < 4 ln(2) / k``

    Both satisfy ``min(a, b) - ln(2)/k <= smin <= min(a, b)`` and reduce to the exact
    minimum for ``k = inf``. Returns ``(value, d/da, d/db)``; the weights are non-negative
    and sum to one.
    """
    if not k > 0:
        raise ValueError(f"sharpness k must be positive, got {k}")
    lower = np.minimum(a, b)
    if np.isinf(k):
        wa = np.where(a < b, 1.0, np.where(a > b, 0.0, 0.5))
        return lower, wa, 1.0 - wa
    gap = np.abs(a - b)
    if kind == "lse":
        wa = expit(k * (b - a))
        return lower - np.log1p(np.exp(-k * gap)) / k, wa, expit(k * (a - b))
    if kind == "poly":
        width = 4.0 * np.log(2.0) / k
        h = np.maximum(width - gap, 0.0) / width
        wa = np.where(a <= b, 1.0 - 0.5 * h, 0.5 * h)
        return lower - 0.25 * width * h * h, wa, 1.0 - wa
    raise ValueError(f"unknown blend kind {kind!r}")


def smooth_max(
    a: np.ndarray, b: np.ndarray, k: float, kind: str = "lse"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth maximum, ``smax(a, b) = -smin(-a, -b)``, with its partial derivatives."""
    value, wa, wb = smooth_min(-a, -b, k, kind)
    return -value, wa, wb


# --------------------------------------------------------------------------------------
# Tree
# --------------------------------------------------------------------------------------


class CSGNode:
    """Base class of all tree nodes.

    ``theta`` is the depth-first concatenation of the leaf parameters. ``evaluate`` and
    ``value`` are pure functions of their arguments; stored parameters are only defaults.
    """

    @property
    def n_params(self) -> int:
        raise NotImplementedError

    @property
    def params(self) -> np.ndarray:
        """Copy of the current parameter vector."""
        raise NotImplementedError

    @property
    def param_names(self) -> list[str]:
        raise NotImplementedError

    @property
    def param_kinds(self) -> list[str]:
        """``"center"``, ``"size"`` or ``"rotation"`` for each parameter."""
        raise NotImplementedError

    def leaves(self) -> Iterator[Primitive]:
        raise NotImplementedError

    def _assign(self, theta: np.ndarray) -> None:
        raise NotImplementedError

    def _eval(self, X, theta, k, grad):
        raise NotImplementedError

    def with_params(self, theta: np.ndarray) -> CSGNode:
        """Return a copy of the tree carrying the parameter vector ``theta``."""
        theta = self._check_theta(theta)
        node = copy.deepcopy(self)
        node._assign(theta)
        return node

    def evaluate(
        self, X: np.ndarray, theta: np.ndarray | None = None, k: float | None = None
    ) -> Evaluation:
        """Value, spatial gradient and parameter Jacobian.

        ``k`` overrides the sharpness of every boolean in the tree; ``k = inf`` evaluates
        the exact min/max tree.
        """
        X, theta = self._check(X, theta)
        return Evaluation(*self._eval(X, theta, k, True))

    def value(
        self, X: np.ndarray, theta: np.ndarray | None = None, k: float | None = None
    ) -> np.ndarray:
        """Field value only (no derivative work)."""
        X, theta = self._check(X, theta)
        return self._eval(X, theta, k, False)[0]

    def _check_theta(self, theta) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.n_params,):
            raise ValueError(f"expected {self.n_params} parameters, got shape {theta.shape}")
        return theta

    def _check(self, X, theta):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {X.shape}")
        return X, self.params if theta is None else self._check_theta(theta)

    def __or__(self, other: CSGNode) -> SmoothUnion:
        return SmoothUnion(self, other)

    def __and__(self, other: CSGNode) -> SmoothIntersection:
        return SmoothIntersection(self, other)

    def __sub__(self, other: CSGNode) -> SmoothDifference:
        return SmoothDifference(self, other)


class Primitive(CSGNode):
    """Leaf with parameters ``[center(3), shape(S)]`` plus ``[rotation(3)]`` if rotatable.

    ``rotation`` is an axis-angle vector in radians. When it is omitted the primitive has no
    rotational parameters.
    """

    shape_names: tuple[str, ...] = ()

    def __init__(self, center, shape, rotation=None, name: str | None = None):
        center = np.asarray(center, dtype=float).reshape(3)
        shape = np.atleast_1d(np.asarray(shape, dtype=float))
        if shape.shape != (len(self.shape_names),):
            raise ValueError(f"{type(self).__name__} expects sizes {self.shape_names}")
        if np.any(shape <= 0):
            raise ValueError(f"{type(self).__name__} sizes must be positive, got {shape}")
        self.rotatable = rotation is not None
        parts = [center, shape]
        if self.rotatable:
            parts.append(np.asarray(rotation, dtype=float).reshape(3))
        self._theta = np.concatenate(parts)
        self.name = name or type(self).__name__.removesuffix("SDF").lower()

    @property
    def n_params(self) -> int:
        return self._theta.size

    @property
    def params(self) -> np.ndarray:
        return self._theta.copy()

    @property
    def param_names(self) -> list[str]:
        names = ["cx", "cy", "cz", *self.shape_names]
        if self.rotatable:
            names += ["wx", "wy", "wz"]
        return [f"{self.name}.{n}" for n in names]

    @property
    def param_kinds(self) -> list[str]:
        kinds = ["center"] * 3 + ["size"] * len(self.shape_names)
        return kinds + ["rotation"] * (3 if self.rotatable else 0)

    @property
    def center(self) -> np.ndarray:
        return self._theta[:3].copy()

    @property
    def shape(self) -> np.ndarray:
        return self._theta[3 : 3 + len(self.shape_names)].copy()

    @property
    def rotation(self) -> np.ndarray:
        return self._theta[-3:].copy() if self.rotatable else np.zeros(3)

    def leaves(self) -> Iterator[Primitive]:
        yield self

    def _assign(self, theta) -> None:
        self._theta = np.array(theta, dtype=float)

    def _eval(self, X, theta, k, grad):
        s_end = 3 + len(self.shape_names)
        v = X - theta[:3]
        size = theta[3:s_end]
        if self.rotatable:
            R, J_left = _rotation_and_left_jacobian(theta[s_end:])
            p = v @ R
        else:
            p = v
        phi, g_local, g_size = self._local(p, size, grad)
        if not grad:
            return phi, None, None
        gx = g_local @ R.T if self.rotatable else g_local
        J = np.empty((len(X), theta.size))
        J[:, :3] = -gx
        J[:, 3:s_end] = g_size
        if self.rotatable:
            # p = R(w)^T v, hence dphi/dw = J_l(w)^T (dphi/dx  x  v).
            J[:, s_end:] = np.cross(gx, v) @ J_left
        return phi, gx, J

    def _local(self, p, size, grad):
        """Return ``(phi, dphi/dp, dphi/dsize)`` in the primitive's own frame."""
        raise NotImplementedError


def _sign(x: np.ndarray) -> np.ndarray:
    return np.where(x < 0.0, -1.0, 1.0)


def _corner_distance(q: np.ndarray, grad: bool):
    """Signed distance to the orthant ``q <= 0`` and its gradient with respect to ``q``.

    ``f(q) = ||max(q, 0)|| + min(max_i q_i, 0)``. The gradient is ``max(q, 0)/||max(q, 0)||``
    outside and the one-hot vector of the largest component inside.
    """
    qp = np.maximum(q, 0.0)
    outer = np.sqrt(np.einsum("ij,ij->i", qp, qp))
    top = q[:, 0]
    for i in range(1, q.shape[1]):  # faster than q.max(axis=1) on short rows
        top = np.maximum(top, q[:, i])
    f = outer + np.minimum(top, 0.0)
    if not grad:
        return f, None
    outside = outer > 0.0
    g = np.zeros_like(q)
    g[outside] = qp[outside] / outer[outside, None]
    inside = np.flatnonzero(~outside)
    g[inside, q[inside].argmax(axis=1)] = 1.0
    return f, g


class SphereSDF(Primitive):
    """Sphere of the given radius."""

    shape_names = ("radius",)

    def __init__(self, center, radius, name=None):
        super().__init__(center, [radius], None, name)

    def _local(self, p, size, grad):
        r = np.sqrt(np.einsum("ij,ij->i", p, p))
        phi = r - size[0]
        if not grad:
            return phi, None, None
        return phi, p / np.maximum(r, _TINY)[:, None], np.full((len(p), 1), -1.0)


class BoxSDF(Primitive):
    """Box with the given half extents."""

    shape_names = ("hx", "hy", "hz")

    def __init__(self, center, half_extents, rotation=None, name=None):
        super().__init__(center, half_extents, rotation, name)

    def _local(self, p, size, grad):
        phi, g = _corner_distance(np.abs(p) - size, grad)
        if not grad:
            return phi, None, None
        return phi, g * _sign(p), -g


class _Axial(Primitive):
    """Shared handling of solids of revolution about a coordinate axis."""

    def __init__(self, center, shape, axis, rotation, name):
        if axis not in _AXES:
            raise ValueError(f"axis must be one of {sorted(_AXES)}, got {axis!r}")
        self.axis = axis
        super().__init__(center, shape, rotation, name)

    def _split(self, p):
        a = _AXES[self.axis]
        i, j = (a + 1) % 3, (a + 2) % 3
        return a, i, j, np.hypot(p[:, i], p[:, j])

    @staticmethod
    def _assemble(p, a, i, j, rho, g_rho, g_axial):
        g = np.empty_like(p)
        scale = g_rho / np.maximum(rho, _TINY)
        g[:, i] = scale * p[:, i]
        g[:, j] = scale * p[:, j]
        g[:, a] = g_axial
        return g


class CylinderSDF(_Axial):
    """Capped cylinder about ``axis`` with the given radius and half height."""

    shape_names = ("radius", "half_height")

    def __init__(self, center, radius, half_height, axis="z", rotation=None, name=None):
        super().__init__(center, [radius, half_height], axis, rotation, name)

    def _local(self, p, size, grad):
        a, i, j, rho = self._split(p)
        q = np.stack([rho - size[0], np.abs(p[:, a]) - size[1]], axis=1)
        phi, g = _corner_distance(q, grad)
        if not grad:
            return phi, None, None
        return phi, self._assemble(p, a, i, j, rho, g[:, 0], g[:, 1] * _sign(p[:, a])), -g


class TorusSDF(_Axial):
    """Torus about ``axis`` with the given major and minor radii."""

    shape_names = ("major_r", "minor_r")

    def __init__(self, center, major_r, minor_r, axis="z", rotation=None, name=None):
        super().__init__(center, [major_r, minor_r], axis, rotation, name)

    def _local(self, p, size, grad):
        a, i, j, rho = self._split(p)
        d = rho - size[0]
        tube = np.hypot(d, p[:, a])
        phi = tube - size[1]
        if not grad:
            return phi, None, None
        safe = np.maximum(tube, _TINY)
        g_rho = d / safe
        g_size = np.stack([-g_rho, np.full(len(p), -1.0)], axis=1)
        return phi, self._assemble(p, a, i, j, rho, g_rho, p[:, a] / safe), g_size


class SmoothBoolean(CSGNode):
    """Binary boolean with sharpness ``k`` (1/length); ``k = inf`` is exact."""

    symbol = "?"

    def __init__(self, a: CSGNode, b: CSGNode, k: float = np.inf, kind: str = "lse"):
        if not k > 0:
            raise ValueError(f"sharpness k must be positive, got {k}")
        if kind not in ("lse", "poly"):
            raise ValueError(f"unknown blend kind {kind!r}")
        self.a, self.b, self.k, self.kind = a, b, float(k), kind

    @property
    def n_params(self) -> int:
        return self.a.n_params + self.b.n_params

    @property
    def params(self) -> np.ndarray:
        return np.concatenate([self.a.params, self.b.params])

    @property
    def param_names(self) -> list[str]:
        return self.a.param_names + self.b.param_names

    @property
    def param_kinds(self) -> list[str]:
        return self.a.param_kinds + self.b.param_kinds

    def leaves(self) -> Iterator[Primitive]:
        yield from self.a.leaves()
        yield from self.b.leaves()

    def _assign(self, theta) -> None:
        n = self.a.n_params
        self.a._assign(theta[:n])
        self.b._assign(theta[n:])

    def _eval(self, X, theta, k, grad):
        n = self.a.n_params
        pa, gxa, Ja = self.a._eval(X, theta[:n], k, grad)
        pb, gxb, Jb = self.b._eval(X, theta[n:], k, grad)
        phi, wa, wb = self._blend(pa, pb, self.k if k is None else k)
        if not grad:
            return phi, None, None
        wa, wb = wa[:, None], wb[:, None]
        return phi, wa * gxa + wb * gxb, np.hstack([wa * Ja, wb * Jb])

    def _blend(self, pa, pb, k):
        """Return ``(phi, dphi/dpa, dphi/dpb)``."""
        raise NotImplementedError


class SmoothUnion(SmoothBoolean):
    """``smin_k(a, b)``."""

    symbol = "|"

    def _blend(self, pa, pb, k):
        return smooth_min(pa, pb, k, self.kind)


class SmoothIntersection(SmoothBoolean):
    """``smax_k(a, b)``."""

    symbol = "&"

    def _blend(self, pa, pb, k):
        return smooth_max(pa, pb, k, self.kind)


class SmoothDifference(SmoothBoolean):
    """``smax_k(a, -b)``."""

    symbol = "-"

    def _blend(self, pa, pb, k):
        phi, wa, wb = smooth_max(pa, -pb, k, self.kind)
        return phi, wa, -wb
