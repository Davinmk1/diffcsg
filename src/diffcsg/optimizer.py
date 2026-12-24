"""Inverse CAD: recover tree parameters from point clouds or calibrated views.

Point-cloud objective, for surface samples ``s`` and volume samples ``v`` with known signed
distance ``d``:

    L = mean phi(s)^2 + w * mean [max(0, -sgn(d) phi(v))^2 + max(0, sgn(d) phi(v) - |d|)^2]

The volume term only asks that ``phi`` has the right sign and does not exceed the true
distance. Both hold exactly for the true min/max tree, whose field is a 1-Lipschitz bound on
the distance, so the objective is unbiased in the sharp limit. Regressing ``phi`` on ``d``
directly would be biased wherever a boolean field is not the exact distance.

The hidden faces inside a union do not influence surface data, so they may drift until two
bodies are separated by an invisible gap. ``overlap_loss_and_grad`` removes that ambiguity by
requiring the operands of every union to interpenetrate by a small margin.

An Eikonal penalty is unnecessary: primitives satisfy ``|grad phi| = 1`` identically. The
only regulariser is a box constraint on the parameters.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import Bounds, minimize

from .renderer import MultiViewTarget, silhouette_loss_and_grad
from .sdf import CSGNode, SmoothBoolean

__all__ = [
    "FitResult",
    "InverseCadOptimizer",
    "PointCloudTarget",
    "TraceEntry",
    "carve_views",
    "overlap_loss_and_grad",
    "parameter_bounds",
    "point_cloud_loss_and_grad",
]

DEFAULT_SCHEDULE = (0.5, 2.0, 8.0, 32.0)


@dataclass(frozen=True)
class PointCloudTarget:
    """Surface samples plus volume samples with signed distance (negative inside).

    A signed distance of ``+inf`` marks a point that is only known to be outside.
    """

    surface: np.ndarray
    volume: np.ndarray
    signed_distance: np.ndarray

    @classmethod
    def from_brep(
        cls,
        part,
        n_surface: int = 3000,
        n_volume: int = 4000,
        padding: float = 0.4,
        seed: int = 0,
    ) -> PointCloudTarget:
        """Sample a reference B-Rep through its tessellation (0.01 chordal tolerance).

        Surface points are area-uniform. Volume points are uniform in the bounding box
        grown by ``padding`` times its edge lengths on every side. The samples must cover the
        region that an oversized initial guess occupies: excess material outside the sampled
        domain produces no loss and is never removed.
        """
        import trimesh

        from .compiler import brep_to_mesh

        mesh = brep_to_mesh(part)
        surface, _ = trimesh.sample.sample_surface(mesh, n_surface, seed=seed)
        lo, hi = mesh.bounds
        pad = padding * (hi - lo)
        volume = np.random.default_rng(seed).uniform(lo - pad, hi + pad, (n_volume, 3))
        sd = -trimesh.proximity.signed_distance(mesh, volume)
        return cls(np.asarray(surface), volume, np.asarray(sd))


def carve_views(target: MultiViewTarget, n_free: int = 6000, seed: int = 0) -> PointCloudTarget:
    """Point-cloud evidence contained in calibrated silhouette and depth images.

    Observed depth pixels back-project to surface points. Everything in front of an observed
    depth, and everything along a ray that misses the object, is known free space and is
    sampled at ``n_free`` points. Nothing is assumed about unobserved space.
    """
    seen = target.mask & np.isfinite(target.depth)
    surface = target.origins[seen] + target.depth[seen, None] * target.directions[seen]
    usable = np.flatnonzero(seen | ~target.mask)
    rng = np.random.default_rng(seed)
    rays = rng.choice(usable, n_free)
    stop = np.where(seen, target.depth, target.far)[rays]
    t = target.near[rays] + rng.uniform(size=n_free) * (stop - target.near[rays])
    free = target.origins[rays] + t[:, None] * target.directions[rays]
    return PointCloudTarget(surface, free, np.full(n_free, np.inf))


def point_cloud_loss_and_grad(
    node: CSGNode,
    target: PointCloudTarget,
    *,
    theta: np.ndarray | None = None,
    k: float | None = None,
    volume_weight: float = 1.0,
    grad: bool = True,
) -> tuple[float, np.ndarray | None]:
    """Objective described in the module docstring and its exact gradient."""
    n_s, n_v = len(target.surface), len(target.volume)
    X = np.vstack([target.surface, target.volume])
    if grad:
        ev = node.evaluate(X, theta, k)
        phi = ev.phi
    else:
        phi = node.value(X, theta, k)
    ps, pv = phi[:n_s], phi[n_s:]
    side = np.where(target.signed_distance < 0, -1.0, 1.0)
    signed = side * pv
    wrong = np.minimum(signed, 0.0)
    excess = np.maximum(signed - np.abs(target.signed_distance), 0.0)
    loss = float(ps @ ps) / n_s + volume_weight * float(wrong @ wrong + excess @ excess) / n_v
    if not grad:
        return loss, None
    weights = np.concatenate([2.0 * ps / n_s, 2.0 * volume_weight * side * (wrong + excess) / n_v])
    return loss, weights @ ev.dphi_dp


def overlap_loss_and_grad(
    node: CSGNode,
    points: np.ndarray,
    margin: float,
    *,
    theta: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Penalty that keeps the operands of every union connected.

    For a union of ``a`` and ``b`` the interpenetration is measured by
    ``g = min_x max(phi_a, phi_b)`` over the given points, and the penalty is
    ``max(0, g + margin)^2``. It vanishes as soon as some point lies ``margin`` deep inside
    both operands. The gradient is that of the active branch.
    """
    theta = node.params if theta is None else np.asarray(theta, dtype=float)
    grad = np.zeros(theta.size)

    def visit(sub: CSGNode, offset: int) -> float:
        if not isinstance(sub, SmoothBoolean):
            return 0.0
        n_a = sub.a.n_params
        total = visit(sub.a, offset) + visit(sub.b, offset + n_a)
        if sub.symbol != "|":
            return total
        spans = slice(offset, offset + n_a), slice(offset + n_a, offset + sub.n_params)
        fields = [
            c.value(points, theta[s], np.inf) for c, s in zip((sub.a, sub.b), spans, strict=True)
        ]
        i = int(np.argmin(np.maximum(*fields)))
        side = int(fields[1][i] > fields[0][i])
        violation = fields[side][i] + margin
        if violation <= 0.0:
            return total
        child, span = (sub.a, sub.b)[side], spans[side]
        row = child.evaluate(points[i : i + 1], theta[span], np.inf).dphi_dp[0]
        grad[span] += 2.0 * violation * row
        return total + float(violation) ** 2

    return visit(node, 0), grad


def parameter_bounds(
    node: CSGNode, lower: Sequence[float], upper: Sequence[float], min_size: float = 0.5
) -> Bounds:
    """Box constraints from a scene bounding box.

    Centres stay inside the box, sizes lie between ``min_size`` and its largest edge, and
    rotations are limited to ``[-pi, pi]`` per component.
    """
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    edge = float(np.max(upper - lower))
    lo, hi, axis = [], [], 0
    for kind in node.param_kinds:
        if kind == "center":
            lo.append(lower[axis])
            hi.append(upper[axis])
            axis = (axis + 1) % 3
        elif kind == "size":
            lo.append(min_size)
            hi.append(edge)
        else:
            lo.append(-np.pi)
            hi.append(np.pi)
    return Bounds(np.array(lo), np.array(hi))


@dataclass(frozen=True)
class TraceEntry:
    """State after one accepted optimiser iteration."""

    k: float
    seconds: float
    evaluations: int
    loss: float
    theta: np.ndarray
    parameter_rmse: float
    attempt: int
    phase: str = "points"


@dataclass
class FitResult:
    """Recovered tree and optimisation record."""

    node: CSGNode
    theta: np.ndarray
    loss: float
    seconds: float
    evaluations: int
    method: str
    attempts: int = 1
    trace: list[TraceEntry] = field(default_factory=list)


class _BudgetExhausted(Exception):
    pass


class InverseCadOptimizer:
    """Fit the free parameters of a tree by sharpness continuation.

    Parameters
    ----------
    node
        Initial guess; its topology is kept.
    bounds
        Box constraints on the full parameter vector (see ``parameter_bounds``).
    free
        Boolean mask of the optimised parameters. Parameters that the data cannot determine,
        such as the length of a cutter that passes right through, should be frozen.
    schedule
        Increasing boolean sharpness values. Each stage starts from the previous optimum.
    overlap_margin
        Required interpenetration depth of union operands (0 disables the constraint).
    """

    def __init__(
        self,
        node: CSGNode,
        bounds: Bounds | None = None,
        free: np.ndarray | None = None,
        schedule: Sequence[float] = DEFAULT_SCHEDULE,
        overlap_margin: float = 1.0,
    ):
        n = node.n_params
        self.node = node
        self.free = np.ones(n, dtype=bool) if free is None else np.asarray(free, dtype=bool)
        if self.free.shape != (n,) or not self.free.any():
            raise ValueError(f"free must be a boolean mask of length {n} with a True entry")
        self.bounds = bounds or Bounds(np.full(n, -np.inf), np.full(n, np.inf))
        self.overlap_margin = float(overlap_margin)
        self.schedule = tuple(float(k) for k in schedule)
        if not self.schedule or min(self.schedule) <= 0:
            raise ValueError("schedule must contain positive sharpness values")

    def fit_points(
        self,
        target: PointCloudTarget,
        *,
        volume_weight: float = 1.0,
        truth: np.ndarray | None = None,
        method: str = "L-BFGS-B",
        max_iter: int = 200,
        max_seconds: float = np.inf,
        restarts: int = 0,
        accept_loss: float = 1e-4,
    ) -> FitResult:
        """Fit to surface samples and signed volume samples.

        If the final loss exceeds ``accept_loss`` (squared length), the fit is repeated from
        up to ``restarts`` jittered copies of the initial guess and the lowest loss wins. The
        criterion uses the data residual only, never the true parameters; ``truth`` is only
        used to log the parameter error.
        """

        def objective(theta, k, stage, grad):
            return point_cloud_loss_and_grad(
                self.node, target, theta=theta, k=k, volume_weight=volume_weight, grad=grad
            )

        limits = max_iter, max_seconds, restarts, accept_loss
        return self._run(objective, target.volume, truth, method, *limits)

    def fit_views(
        self,
        target: MultiViewTarget,
        *,
        alphas: Sequence[float] = (0.5, 1.0, 4.0, 16.0),
        depth_weight: float = 1.0,
        depth_scale: float = 1.0,
        backprojection_weight: float = 1.0,
        truth: np.ndarray | None = None,
        method: str = "L-BFGS-B",
        warm_start: bool = True,
        refine_stages: int = 1,
        max_iter: int = 40,
        max_seconds: float = np.inf,
        restarts: int = 0,
        accept_loss: float = 1e-4,
    ) -> FitResult:
        """Fit to silhouettes and depth maps.

        ``alphas`` is the occupancy sharpness (1/length) paired with each stage of the
        schedule; the last entry is reused if the schedule is longer.

        With ``warm_start`` the full schedule first runs on the points carved from the same
        images (``carve_views``), which needs no ray tracing. ``restarts`` and
        ``accept_loss`` apply to that phase as in ``fit_points``. The silhouette and depth
        loss then refines the result over the last ``refine_stages`` stages. Without
        ``warm_start`` the image loss is used for the whole schedule from the initial guess.
        """
        coarse = None
        first = 0
        if warm_start:
            coarse = self.fit_points(
                carve_views(target),
                truth=truth,
                method=method,
                max_seconds=max_seconds,
                restarts=restarts,
                accept_loss=accept_loss,
            )
            first = max(len(self.schedule) - refine_stages, 0)
            max_seconds -= coarse.seconds

        def objective(theta, k, stage, grad):
            out = silhouette_loss_and_grad(
                self.node,
                target,
                theta=theta,
                k=k,
                alpha=alphas[min(first + stage, len(alphas) - 1)],
                depth_weight=depth_weight,
                depth_scale=depth_scale,
                backprojection_weight=backprojection_weight,
                grad=grad,
            )
            return out.value, out.grad

        centre = np.asarray(target.cameras[0].target, dtype=float)
        extent = target.cameras[0].extent
        points = np.random.default_rng(0).uniform(-extent, extent, (4000, 3)) + centre
        if coarse is None:
            limits = max_iter, max_seconds, restarts, accept_loss
            return self._run(objective, points, truth, method, *limits)

        refiner = InverseCadOptimizer(
            coarse.node, self.bounds, self.free, self.schedule[first:], self.overlap_margin
        )
        limits = max_iter, max_seconds, 0, np.inf
        fine = refiner._run(objective, points, truth, method, *limits)
        shifted = [
            replace(
                e,
                seconds=e.seconds + coarse.seconds,
                evaluations=e.evaluations + coarse.evaluations,
                phase="views",
            )
            for e in fine.trace
        ]
        return replace(
            fine,
            seconds=coarse.seconds + fine.seconds,
            evaluations=coarse.evaluations + fine.evaluations,
            attempts=coarse.attempts,
            trace=coarse.trace + shifted,
        )

    def _jitter(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Random restart point: sizes scaled by up to 30 %, centres moved by up to 10 %."""
        kinds = np.array(self.node.param_kinds)
        u = rng.uniform(-1.0, 1.0, theta.size)
        width = self.bounds.ub - self.bounds.lb
        width = np.where(np.isfinite(width), width, np.abs(theta) + 1.0)
        out = theta + 0.1 * u * width
        out = np.where(kinds == "size", theta * np.exp(0.3 * u), out)
        return np.where(self.free, out, theta)

    def _run(
        self, objective, points, truth, method, max_iter, max_seconds, restarts, accept_loss
    ) -> FitResult:
        if method not in ("L-BFGS-B", "Powell", "Nelder-Mead"):
            raise ValueError(f"unsupported method {method!r}")
        use_grad = method == "L-BFGS-B"
        free = self.free
        lo, hi = self.bounds.lb[free], self.bounds.ub[free]
        full = self.node.params
        rng = np.random.default_rng(0)
        start = time.perf_counter()
        trace: list[TraceEntry] = []
        evaluations = 0

        def expand(x):
            theta = full.copy()
            theta[free] = x
            return theta

        def run_stage(x, k, stage, attempt):
            """Minimise one stage; return ``(x, loss, budget_exhausted)``."""
            best_x, best_loss = x, np.inf

            def fun(z):
                nonlocal evaluations, best_x, best_loss
                if evaluations and time.perf_counter() - start > max_seconds:
                    raise _BudgetExhausted
                theta = expand(z)
                loss, g = objective(theta, k, stage, use_grad)
                if self.overlap_margin > 0:
                    extra, extra_grad = overlap_loss_and_grad(
                        self.node, points, self.overlap_margin, theta=theta
                    )
                    loss += extra
                    g = g + extra_grad if use_grad else None
                evaluations += 1
                if loss < best_loss:
                    best_x, best_loss = z.copy(), loss
                return (loss, g[free]) if use_grad else loss

            def record(*_):
                theta = expand(best_x)
                rmse = np.nan
                if truth is not None:
                    rmse = float(np.sqrt(np.mean((theta - truth)[free] ** 2)))
                elapsed = time.perf_counter() - start
                trace.append(TraceEntry(k, elapsed, evaluations, best_loss, theta, rmse, attempt))

            options = {
                "L-BFGS-B": {"maxiter": max_iter, "maxcor": 20, "ftol": 1e-12, "gtol": 1e-8},
                "Powell": {"maxiter": max_iter, "xtol": 1e-4, "ftol": 1e-8},
                "Nelder-Mead": {"maxiter": max_iter * x.size, "adaptive": True, "xatol": 1e-4},
            }[method]
            exhausted = False
            try:
                fun(x)
                record()
                minimize(
                    fun,
                    x,
                    method=method,
                    jac=True if use_grad else None,
                    bounds=Bounds(lo, hi),
                    callback=record,
                    options=options,
                )
            except _BudgetExhausted:
                exhausted = True
            if np.isfinite(best_loss):
                record()
            return best_x, best_loss, exhausted

        def run_attempt(x, attempt):
            loss = np.inf
            for stage, k in enumerate(self.schedule):
                x, loss, exhausted = run_stage(x, k, stage, attempt)
                if exhausted:
                    # Losses of different sharpness are not comparable; score at the last one.
                    final = len(self.schedule) - 1
                    loss = objective(expand(x), self.schedule[-1], final, False)[0]
                    return x, loss, True
            return x, loss, False

        best_x, best_loss, attempts = None, np.inf, 0
        for attempt in range(restarts + 1):
            guess = full if attempt == 0 else self._jitter(full, rng)
            x, loss, exhausted = run_attempt(np.clip(guess[free], lo, hi), attempt)
            attempts += 1
            if best_x is None or loss < best_loss:
                best_x, best_loss = x, loss
            if best_loss <= accept_loss or exhausted:
                break
        theta = expand(best_x)
        return FitResult(
            node=self.node.with_params(theta),
            theta=theta,
            loss=best_loss,
            seconds=time.perf_counter() - start,
            evaluations=evaluations,
            method=method,
            attempts=attempts,
            trace=trace,
        )
