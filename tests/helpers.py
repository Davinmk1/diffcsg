"""Shared finite-difference utilities."""

import numpy as np


def central_difference(fun, x, h=1e-6):
    """Jacobian of ``fun: R^n -> R^m`` (or scalar) by central differences, shape (m, n)."""
    x = np.asarray(x, dtype=float)
    columns = []
    for i in range(x.size):
        step = np.zeros_like(x)
        step[i] = h
        columns.append((np.atleast_1d(fun(x + step)) - np.atleast_1d(fun(x - step))) / (2 * h))
    return np.stack(columns, axis=1)


def smooth_points(node, points, k=None, h=1e-6):
    """Drop points within ``h`` of a crease, where the field has no derivative.

    A crease is detected from a jump of the analytical derivatives between nearby points; the
    fraction kept is returned so that tests can assert that hardly anything is dropped.
    """
    base = node.evaluate(points, k=k)
    keep = np.ones(len(points), dtype=bool)
    for axis in np.eye(3):
        for sign in (-4 * h, 4 * h):
            other = node.evaluate(points + sign * axis, k=k)
            keep &= np.abs(other.dphi_dx - base.dphi_dx).max(axis=1) < 1e-2
            keep &= np.abs(other.dphi_dp - base.dphi_dp).max(axis=1) < 1e-2
    return points[keep], keep.mean()
