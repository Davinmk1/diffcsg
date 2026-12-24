import numpy as np
import pytest
from helpers import central_difference, smooth_points
from scipy.spatial.transform import Rotation

from diffcsg.sdf import (
    BoxSDF,
    CylinderSDF,
    SmoothDifference,
    SmoothIntersection,
    SmoothUnion,
    SphereSDF,
    TorusSDF,
    axis_angle_from_zyx,
    smooth_max,
    smooth_min,
)

ROT = (0.4, -0.7, 0.3)

PRIMITIVES = {
    "box": BoxSDF((0.3, -0.2, 0.5), (1.5, 1.0, 0.7)),
    "box_rotated": BoxSDF((0.3, -0.2, 0.5), (1.5, 1.0, 0.7), rotation=ROT),
    "box_zero_rotation": BoxSDF((0.3, -0.2, 0.5), (1.5, 1.0, 0.7), rotation=(0, 0, 0)),
    "cylinder_x": CylinderSDF((0.1, 0.2, -0.3), 0.9, 1.4, axis="x"),
    "cylinder_y": CylinderSDF((0.1, 0.2, -0.3), 0.9, 1.4, axis="y"),
    "cylinder_z": CylinderSDF((0.1, 0.2, -0.3), 0.9, 1.4, axis="z"),
    "cylinder_rotated": CylinderSDF((0.1, 0.2, -0.3), 0.9, 1.4, axis="y", rotation=ROT),
    "sphere": SphereSDF((0.2, 0.1, -0.4), 1.2),
    "torus_x": TorusSDF((0.2, 0.1, -0.4), 1.3, 0.4, axis="x"),
    "torus_z": TorusSDF((0.2, 0.1, -0.4), 1.3, 0.4),
    "torus_rotated": TorusSDF((0.2, 0.1, -0.4), 1.3, 0.4, rotation=ROT),
}


def _operands():
    return (
        BoxSDF((0.0, 0.1, 0.0), (1.2, 1.0, 0.8)),
        CylinderSDF((0.5, 0.2, 0.3), 0.7, 1.5, rotation=ROT),
    )


def _nested(k, kind):
    a, b = _operands()
    body = SmoothUnion(a, b, k, kind)
    body = SmoothIntersection(body, SphereSDF((0.1, 0, 0), 1.6), k, kind)
    return SmoothDifference(body, TorusSDF((0, 0, 0.5), 1.0, 0.3), k, kind)


TREES = {
    f"{name}_{kind}_k{k}": build(k, kind)
    for kind in ("lse", "poly")
    for k in (0.5, 4.0, 32.0, np.inf)
    for name, build in {
        "union": lambda k, kind: SmoothUnion(*_operands(), k, kind),
        "intersection": lambda k, kind: SmoothIntersection(*_operands(), k, kind),
        "difference": lambda k, kind: SmoothDifference(*_operands(), k, kind),
        "nested": _nested,
    }.items()
}


@pytest.fixture(scope="module")
def points():
    return np.random.default_rng(0).uniform(-2.5, 2.5, (400, 3))


@pytest.mark.parametrize("node", [*PRIMITIVES.values(), *TREES.values()], ids=[*PRIMITIVES, *TREES])
def test_jacobians_match_central_differences(node, points):
    X, kept = smooth_points(node, points)
    assert kept > 0.97
    ev = node.evaluate(X)
    fd_params = central_difference(lambda th: node.value(X, th), node.params)
    fd_space = np.stack(
        [(node.value(X + 1e-6 * e) - node.value(X - 1e-6 * e)) / 2e-6 for e in np.eye(3)], axis=1
    )
    assert np.abs(ev.dphi_dp - fd_params).max() < 1e-5
    assert np.abs(ev.dphi_dx - fd_space).max() < 1e-5
    np.testing.assert_array_equal(ev.phi, node.value(X))


@pytest.mark.parametrize("node", PRIMITIVES.values(), ids=PRIMITIVES)
def test_primitives_satisfy_the_eikonal_equation(node, points):
    norms = np.linalg.norm(node.evaluate(points).dphi_dx, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)


@pytest.mark.parametrize("node", PRIMITIVES.values(), ids=PRIMITIVES)
def test_primitives_are_exact_distances(node, points):
    """x - phi grad(phi) must land on the surface, and no closer surface point may exist."""
    ev = node.evaluate(points)
    foot = points - ev.phi[:, None] * ev.dphi_dx
    assert np.abs(node.value(foot)).max() < 1e-12
    gap = np.linalg.norm(points[:, None] - foot[None], axis=2).min(axis=1)
    assert np.all(np.abs(ev.phi) <= gap + 1e-12)


@pytest.mark.parametrize("node", TREES.values(), ids=TREES)
def test_trees_are_one_lipschitz(node, points):
    assert np.linalg.norm(node.evaluate(points).dphi_dx, axis=1).max() <= 1.0 + 1e-12


def test_box_interior_and_exterior_values():
    box = BoxSDF((0, 0, 0), (2, 1, 1))
    X = np.array([[0.0, 0.0, 0.2], [1.9, 0.0, 0.0], [5.0, 5.0, 0.0], [2.0, 0.0, 0.0]])
    np.testing.assert_allclose(box.value(X), [-0.8, -0.1, 5.0, 0.0], atol=1e-15)


@pytest.mark.parametrize("kind", ["lse", "poly"])
def test_smooth_min_bounds_weights_and_limit(kind):
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 500))
    for k in (0.5, 2.0, 8.0, 32.0, 1e4):
        value, wa, wb = smooth_min(a, b, k, kind)
        lower = np.minimum(a, b)
        assert np.all(value <= lower + 1e-15)
        assert np.all(value >= lower - np.log(2.0) / k - 1e-15)
        np.testing.assert_allclose(wa + wb, 1.0, atol=1e-14)
        assert min(wa.min(), wb.min()) >= 0.0
    np.testing.assert_array_equal(smooth_min(a, b, np.inf, kind)[0], np.minimum(a, b))
    np.testing.assert_array_equal(smooth_max(a, b, np.inf, kind)[0], np.maximum(a, b))


def test_smooth_min_does_not_overflow():
    for k in (0.5, 32.0, 1e6):
        value, wa, wb = smooth_min(np.array([1e6, -1e6]), np.array([-1e6, 1e6]), k)
        np.testing.assert_allclose(value, -1e6)
        np.testing.assert_allclose([wa, wb], [[0, 1], [1, 0]])


def test_zyx_conversion_rotates_the_primitive(points):
    yaw, pitch, roll = 0.5, -0.3, 0.9
    node = BoxSDF((0, 0, 0), (1.5, 1, 0.5), rotation=axis_angle_from_zyx(yaw, pitch, roll))
    R = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
    np.testing.assert_allclose(
        node.value(points), BoxSDF((0, 0, 0), (1.5, 1, 0.5)).value(points @ R), atol=1e-12
    )


def test_with_params_does_not_mutate():
    node = _nested(4.0, "lse")
    before = node.params
    other = node.with_params(before + 0.1)
    np.testing.assert_array_equal(node.params, before)
    np.testing.assert_allclose(other.params, before + 0.1)
    assert len(node.param_names) == len(node.param_kinds) == node.n_params


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        BoxSDF((0, 0, 0), (1, -1, 1))
    with pytest.raises(ValueError):
        CylinderSDF((0, 0, 0), 1, 1, axis="w")
    with pytest.raises(ValueError):
        SmoothUnion(*_operands(), k=0)
    with pytest.raises(ValueError):
        SphereSDF((0, 0, 0), 1).value(np.zeros(3))
