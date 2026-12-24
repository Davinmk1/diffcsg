"""Vectorised sphere tracing and exact silhouette/depth gradients for CSG trees.

Silhouette term
    For each ray the field minimum ``m(theta) = min_t phi(o + t d; theta)`` decides whether
    the ray hits the solid. The soft occupancy is ``sigmoid(-alpha m)`` and its derivative
    follows from Danskin's envelope theorem, ``dm/dtheta = dphi/dtheta`` at the minimiser
    ``t*``. Where the minimum sits on a crease of the field (box medial axis, sharp boolean)
    the two one-sided derivatives are combined with the unique convex weight that makes the
    slope along the ray vanish.

Depth term
    The hit distance satisfies ``phi(o + t_hit d; theta) = 0``, so the implicit function
    theorem gives ``dt_hit/dtheta = -(dphi/dtheta) / (dphi/dx . d)``.

Back-projection term
    The hit residual exists only where the current model is hit, so it cannot pull a misplaced
    hole towards the observed one. Every observed depth pixel also defines a point
    ``x = o + t_observed d`` on the true surface, and ``phi(x; theta)^2`` is defined and
    differentiable for any model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .sdf import CSGNode

__all__ = [
    "Camera",
    "MultiViewTarget",
    "RenderResult",
    "SilhouetteLoss",
    "camera_rig",
    "closest_approach",
    "render_views",
    "silhouette_loss_and_grad",
    "sphere_trace",
]

_GOLDEN = 0.5 * (np.sqrt(5.0) - 1.0)
_CREASE_STEP = 1e-5


@dataclass(frozen=True)
class Camera:
    """Calibrated camera looking from ``target + distance * direction`` at ``target``.

    ``extent`` is the half width of the visible square at the target plane. It also bounds
    the scene: rays are only searched within ``extent * sqrt(3)`` of the target.
    """

    name: str
    direction: tuple[float, float, float]
    target: tuple[float, float, float]
    extent: float
    resolution: int = 64
    projection: str = "orthographic"
    distance_factor: float = 4.0

    def __post_init__(self):
        if self.projection not in ("orthographic", "perspective"):
            raise ValueError(f"unknown projection {self.projection!r}")

    @property
    def scene_radius(self) -> float:
        return self.extent * np.sqrt(3.0)

    @property
    def distance(self) -> float:
        return self.extent * self.distance_factor

    @property
    def near(self) -> float:
        return self.distance - self.scene_radius

    @property
    def far(self) -> float:
        # Off-axis perspective rays are longer than the central one.
        stretch = np.sqrt(1.0 + 2.0 / self.distance_factor**2)
        scale = stretch if self.projection == "perspective" else 1.0
        return (self.distance + self.scene_radius) * scale

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Right, up and backward (towards the camera) unit vectors."""
        back = np.asarray(self.direction, dtype=float)
        back = back / np.linalg.norm(back)
        up_hint = np.array([0.0, 0.0, 1.0]) if abs(back[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
        right = np.cross(up_hint, back)
        right /= np.linalg.norm(right)
        return right, np.cross(back, right), back

    def rays(self) -> tuple[np.ndarray, np.ndarray]:
        """Origins and unit directions of the pixel-centre rays in row-major order."""
        right, up, back = self.basis()
        n = self.resolution
        s = ((np.arange(n) + 0.5) / n * 2.0 - 1.0) * self.extent
        u, v = np.meshgrid(s, -s)
        offsets = u.reshape(-1, 1) * right + v.reshape(-1, 1) * up
        eye = np.asarray(self.target, dtype=float) + self.distance * back
        if self.projection == "orthographic":
            return eye + offsets, np.tile(-back, (n * n, 1))
        d = offsets - self.distance * back
        return np.tile(eye, (n * n, 1)), d / np.linalg.norm(d, axis=1, keepdims=True)


def camera_rig(
    target: Sequence[float],
    extent: float,
    resolution: int = 64,
    projection: str = "orthographic",
) -> list[Camera]:
    """Six calibrated views: front, right, top and three isometric corners.

    The third corner looks from below, so all six sides of the object are observed.
    """
    directions = {
        "front": (0.0, -1.0, 0.0),
        "right": (1.0, 0.0, 0.0),
        "top": (0.0, 0.0, 1.0),
        "iso_a": (1.0, -1.0, 1.0),
        "iso_b": (-1.0, 1.0, 1.0),
        "iso_c": (-1.0, -1.0, -1.0),
    }
    centre = tuple(float(c) for c in target)
    return [
        Camera(name, d, centre, float(extent), resolution, projection)
        for name, d in directions.items()
    ]


@dataclass(frozen=True)
class RenderResult:
    """Images of shape ``(H, W)`` (normals ``(H, W, 3)``); missing depth is ``nan``."""

    camera: Camera
    depth: np.ndarray
    normals: np.ndarray
    shaded: np.ndarray
    mask: np.ndarray


# --------------------------------------------------------------------------------------
# Ray queries
# --------------------------------------------------------------------------------------


def sphere_trace(
    node: CSGNode,
    origins: np.ndarray,
    directions: np.ndarray,
    near: np.ndarray | float,
    far: np.ndarray | float,
    *,
    theta: np.ndarray | None = None,
    k: float | None = None,
    eps: float = 1e-5,
    max_steps: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """First hit distance along each ray and the boolean hit mask.

    Every tree is 1-Lipschitz, so steps of length ``phi`` never cross the surface. Hits are
    polished with Newton steps to well below ``eps``.

    A ray that runs parallel to a wall at a tiny distance would need an unbounded number of
    steps. Rays still active after ``max_steps`` therefore continue with a minimum step of
    1/1000 of the search interval, and a sign change is resolved by bisection.
    """
    n = len(origins)
    theta = node.params if theta is None else theta
    t0 = np.broadcast_to(np.asarray(near, dtype=float), (n,))
    t = t0.copy()
    far = np.broadcast_to(np.asarray(far, dtype=float), (n,))
    hit = np.zeros(n, dtype=bool)
    active = np.arange(n)
    for _ in range(max_steps):
        if active.size == 0:
            break
        phi = node.value(origins[active] + t[active, None] * directions[active], theta, k)
        landed = phi < eps
        hit[active[landed]] = True
        active, phi = active[~landed], phi[~landed]
        t[active] += phi
        active = active[t[active] < far[active]]
    floor = (far - t0) / 1000.0
    while active.size:
        phi = node.value(origins[active] + t[active, None] * directions[active], theta, k)
        advance = np.maximum(phi, floor[active])
        crossed = phi < eps
        rays = active[crossed]
        if rays.size:
            lo, hi = np.maximum(t[rays] - floor[rays], t0[rays]), t[rays]
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                inside = node.value(origins[rays] + mid[:, None] * directions[rays], theta, k) < eps
                lo, hi = np.where(inside, lo, mid), np.where(inside, mid, hi)
            t[rays], hit[rays] = hi, True
        active, advance = active[~crossed], advance[~crossed]
        t[active] += advance
        active = active[t[active] < far[active]]
    idx = np.flatnonzero(hit)
    for _ in range(3):
        if idx.size == 0:
            break
        d = directions[idx]
        ev = node.evaluate(origins[idx] + t[idx, None] * d, theta, k)
        slope = np.einsum("ij,ij->i", ev.dphi_dx, d)
        steep = slope < -0.02
        t[idx[steep]] -= ev.phi[steep] / slope[steep]
    return np.where(hit, t, np.nan), hit


def closest_approach(
    node: CSGNode,
    origins: np.ndarray,
    directions: np.ndarray,
    near: np.ndarray | float,
    far: np.ndarray | float,
    *,
    theta: np.ndarray | None = None,
    k: float | None = None,
    n_samples: int = 48,
    relevant: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimiser ``t*`` and minimum ``m`` of the field along each ray.

    A dense scan brackets the global minimum and golden-section search refines it.
    ``relevant`` maps the sampled minima to the mask of rays worth refining (default: all).
    """
    n = len(origins)
    theta = node.params if theta is None else theta
    near = np.broadcast_to(np.asarray(near, dtype=float), (n,))
    far = np.broadcast_to(np.asarray(far, dtype=float), (n,))
    step = (far - near) / (n_samples - 1)
    best = np.full(n, np.inf)
    index = np.zeros(n, dtype=int)
    for i in range(n_samples):
        phi = node.value(origins + (near + i * step)[:, None] * directions, theta, k)
        better = phi < best
        best[better] = phi[better]
        index[better] = i
    t = near + index * step

    sel = np.arange(n) if relevant is None else np.flatnonzero(relevant(best))
    if sel.size == 0:
        return t, best
    o, d = origins[sel], directions[sel]

    def f(s):
        return node.value(o + s[:, None] * d, theta, k)

    lo = np.maximum(t[sel] - step[sel], near[sel])
    hi = np.minimum(t[sel] + step[sel], far[sel])
    x1, x2 = hi - _GOLDEN * (hi - lo), lo + _GOLDEN * (hi - lo)
    f1, f2 = f(x1), f(x2)
    while np.max(hi - lo) > 1e-7:
        left = f1 <= f2
        hi, lo = np.where(left, x2, hi), np.where(left, lo, x1)
        probe = np.where(left, hi - _GOLDEN * (hi - lo), lo + _GOLDEN * (hi - lo))
        fp = f(probe)
        x1, x2 = np.where(left, probe, x2), np.where(left, x1, probe)
        f1, f2 = np.where(left, fp, f2), np.where(left, f1, fp)
    t_ref = 0.5 * (lo + hi)
    f_ref = f(t_ref)
    improved = f_ref <= best[sel]
    t[sel[improved]] = t_ref[improved]
    best[sel[improved]] = f_ref[improved]
    return t, best


def _minimum_jacobian(node, o, d, t, near, far, theta, k) -> np.ndarray:
    """``d/dtheta min_t phi`` at the minimiser ``t`` (shape ``(M, P)``)."""
    left = node.evaluate(o + np.maximum(t - _CREASE_STEP, near)[:, None] * d, theta, k)
    right = node.evaluate(o + np.minimum(t + _CREASE_STEP, far)[:, None] * d, theta, k)
    s_left = np.minimum(np.einsum("ij,ij->i", left.dphi_dx, d), 0.0)
    s_right = np.maximum(np.einsum("ij,ij->i", right.dphi_dx, d), 0.0)
    span = s_right - s_left
    w = np.where(span > 1e-12, s_right / np.maximum(span, 1e-12), 0.5)[:, None]
    return w * left.dphi_dp + (1.0 - w) * right.dphi_dp


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------


def _shade(normals: np.ndarray, view: np.ndarray, cam: Camera) -> np.ndarray:
    right, up, back = cam.basis()
    light = 0.45 * right + 0.65 * up + 0.8 * back
    light /= np.linalg.norm(light)
    lambert = np.clip(normals @ light, 0.0, 1.0)
    facing = np.clip(-np.einsum("ij,ij->i", normals, view), 0.0, 1.0)
    rim = (1.0 - facing) ** 3
    return np.clip(0.18 + 0.72 * lambert + 0.18 * rim, 0.0, 1.0)


def render_views(
    node: CSGNode,
    cameras: Sequence[Camera],
    *,
    theta: np.ndarray | None = None,
    k: float | None = np.inf,
) -> list[RenderResult]:
    """Render depth, normals, Lambertian-plus-rim shading and hit mask for each camera."""
    theta = node.params if theta is None else np.asarray(theta, dtype=float)
    results = []
    for cam in cameras:
        o, d = cam.rays()
        t, hit = sphere_trace(node, o, d, cam.near, cam.far, theta=theta, k=k)
        normals = np.full((len(o), 3), np.nan)
        shaded = np.full(len(o), np.nan)
        if hit.any():
            g = node.evaluate(o[hit] + t[hit, None] * d[hit], theta, k).dphi_dx
            g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            normals[hit] = g
            shaded[hit] = _shade(g, d[hit], cam)
        shape = (cam.resolution, cam.resolution)
        results.append(
            RenderResult(
                cam,
                t.reshape(shape),
                normals.reshape(*shape, 3),
                shaded.reshape(shape),
                hit.reshape(shape),
            )
        )
    return results


# --------------------------------------------------------------------------------------
# Differentiable loss
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiViewTarget:
    """Observed silhouettes and depth maps flattened into one ray batch."""

    cameras: tuple[Camera, ...]
    origins: np.ndarray
    directions: np.ndarray
    near: np.ndarray
    far: np.ndarray
    mask: np.ndarray
    depth: np.ndarray

    @classmethod
    def from_images(
        cls,
        cameras: Sequence[Camera],
        masks: Sequence[np.ndarray],
        depths: Sequence[np.ndarray] | None = None,
    ) -> MultiViewTarget:
        """Bundle per-view images. ``depths=None`` gives a silhouette-only target."""
        rays = [c.rays() for c in cameras]
        mask = np.concatenate([np.asarray(m, dtype=bool).ravel() for m in masks])
        if depths is None:
            depth = np.full(len(mask), np.nan)
        else:
            depth = np.concatenate([np.asarray(d, dtype=float).ravel() for d in depths])
        origins = np.concatenate([r[0] for r in rays])
        if not len(origins) == len(mask) == len(depth):
            raise ValueError("image sizes do not match the camera resolutions")
        return cls(
            tuple(cameras),
            origins,
            np.concatenate([r[1] for r in rays]),
            np.concatenate([np.full(c.resolution**2, c.near) for c in cameras]),
            np.concatenate([np.full(c.resolution**2, c.far) for c in cameras]),
            mask,
            depth,
        )

    @classmethod
    def from_node(cls, node: CSGNode, cameras: Sequence[Camera]) -> MultiViewTarget:
        views = render_views(node, cameras)
        return cls.from_images(cameras, [v.mask for v in views], [v.depth for v in views])

    @classmethod
    def from_brep(cls, part, cameras: Sequence[Camera]) -> MultiViewTarget:
        """Ray cast a reference B-Rep through its tessellation, independently of the SDF."""
        from .compiler import brep_to_mesh

        mesh = brep_to_mesh(part)
        masks, depths = [], []
        for cam in cameras:
            o, d = cam.rays()
            points, ray, _ = mesh.ray.intersects_location(o, d, multiple_hits=True)
            depth = np.full(len(o), np.inf)
            np.minimum.at(depth, ray, np.einsum("ij,ij->i", points - o[ray], d[ray]))
            masks.append(np.isfinite(depth))
            depths.append(np.where(masks[-1], depth, np.nan))
        return cls.from_images(cameras, masks, depths)


@dataclass(frozen=True)
class SilhouetteLoss:
    """Loss value, its three unweighted components and the gradient (``None`` if not requested)."""

    value: float
    silhouette: float
    depth: float
    backprojection: float
    grad: np.ndarray | None


def silhouette_loss_and_grad(
    node: CSGNode,
    target: MultiViewTarget,
    *,
    theta: np.ndarray | None = None,
    k: float | None = None,
    alpha: float = 4.0,
    depth_weight: float = 1.0,
    depth_scale: float = 1.0,
    backprojection_weight: float = 1.0,
    n_samples: int = 48,
    grad: bool = True,
) -> SilhouetteLoss:
    """Silhouette, depth and back-projection loss with its exact gradient in the CAD parameters.

    Silhouette: mean binary cross-entropy between ``sigmoid(-alpha m)`` and the observed
    mask, divided by ``alpha`` so its slope is a length for every ``alpha``.

    Depth: pseudo-Huber penalty of width ``depth_scale`` on ``t_hit - t_observed``, summed
    over rays hit non-tangentially in both images and divided by the number of observed depth
    pixels.

    Back-projection: mean of ``phi^2`` at the observed surface points.

    The loss is differentiable wherever the set of hit rays is locally constant.
    """
    theta = node.params if theta is None else np.asarray(theta, dtype=float)
    o, d = target.origins, target.directions
    total_grad = np.zeros(node.n_params) if grad else None

    sign = np.where(target.mask, 1.0, -1.0)
    # A correctly classified ray with |alpha m| > 40 contributes < 1e-17. The sampled minimum
    # is off by at most half a scan step because the field is 1-Lipschitz.
    slack = 40.0 + alpha * float(np.max(target.far - target.near)) / (n_samples - 1)
    t_min, m = closest_approach(
        node,
        o,
        d,
        target.near,
        target.far,
        theta=theta,
        k=k,
        n_samples=n_samples,
        relevant=lambda sampled: alpha * sign * sampled > -slack,
    )
    z = alpha * sign * m
    sil = float(np.mean(np.logaddexp(0.0, z))) / alpha
    if grad:
        weight = sign * expit(z) / len(m)
        live = np.flatnonzero(np.abs(weight) * len(m) > 1e-12)
        if live.size:
            J = _minimum_jacobian(
                node, o[live], d[live], t_min[live], target.near[live], target.far[live], theta, k
            )
            total_grad += weight[live] @ J

    dep = 0.0
    observed = np.flatnonzero(target.mask & np.isfinite(target.depth))
    if depth_weight > 0 and observed.size:
        # Rays whose minimum is positive cannot hit, so they are never traced.
        cand = observed[m[observed] < 0.0]
        t_hit, hit = sphere_trace(
            node, o[cand], d[cand], target.near[cand], target.far[cand], theta=theta, k=k
        )
        cand, t_hit = cand[hit], t_hit[hit]
        if cand.size:
            ev = node.evaluate(o[cand] + t_hit[:, None] * d[cand], theta, k)
            slope = np.einsum("ij,ij->i", ev.dphi_dx, d[cand])
            ok = slope < -0.05  # tangential hits have no usable depth derivative
            r = (t_hit - target.depth[cand])[ok] / depth_scale
            root = np.sqrt(1.0 + r * r)
            dep = float(np.sum(root - 1.0)) * depth_scale**2 / observed.size
            if grad:
                w = depth_scale * r / root / observed.size
                total_grad += depth_weight * ((w / -slope[ok]) @ ev.dphi_dp[ok])

    back = 0.0
    if backprojection_weight > 0 and observed.size:
        X = o[observed] + target.depth[observed, None] * d[observed]
        if grad:
            ev = node.evaluate(X, theta, k)
            phi = ev.phi
            total_grad += (2.0 * backprojection_weight / observed.size) * (phi @ ev.dphi_dp)
        else:
            phi = node.value(X, theta, k)
        back = float(phi @ phi) / observed.size
    value = sil + depth_weight * dep + backprojection_weight * back
    return SilhouetteLoss(value, sil, dep, back, total_grad)
