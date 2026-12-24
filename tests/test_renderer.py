import numpy as np
import pytest
from helpers import central_difference

from diffcsg.assemblies import build_assembly, perturb
from diffcsg.renderer import (
    MultiViewTarget,
    camera_rig,
    closest_approach,
    render_views,
    silhouette_loss_and_grad,
    sphere_trace,
)
from diffcsg.sdf import BoxSDF, CylinderSDF, SphereSDF


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_sphere_depth_mask_and_normals(projection):
    radius = 3.0
    node = SphereSDF((0.4, -0.3, 0.2), radius)
    for view in render_views(node, camera_rig((0, 0, 0), 5.0, 40, projection)):
        o, d = view.camera.rays()
        oc = o - node.center
        b = np.einsum("ij,ij->i", oc, d)
        disc = b**2 - (np.einsum("ij,ij->i", oc, oc) - radius**2)
        clear = np.abs(disc) > 1e-2
        np.testing.assert_array_equal(view.mask.ravel()[clear], disc[clear] > 0)
        inside = clear & (disc > 0)
        t = -b[inside] - np.sqrt(disc[inside])
        np.testing.assert_allclose(view.depth.ravel()[inside], t, atol=1e-6)
        n = (o[inside] + t[:, None] * d[inside] - node.center) / radius
        np.testing.assert_allclose(view.normals.reshape(-1, 3)[inside], n, atol=1e-6)
        assert np.nanmin(view.shaded) >= 0 and np.nanmax(view.shaded) <= 1
        assert np.isnan(view.depth[~view.mask]).all()


def test_renderer_agrees_with_mesh_ray_casting_of_the_brep():
    asm = build_assembly("flanged_hub")
    cams = camera_rig((0, 0, 16), 42.0, 20)
    ours = MultiViewTarget.from_node(asm.node, cams)
    mesh = MultiViewTarget.from_brep(asm.part, cams)
    assert np.mean(ours.mask != mesh.mask) < 0.005
    both = ours.mask & mesh.mask
    assert np.abs(ours.depth[both] - mesh.depth[both]).max() < 0.05


@pytest.mark.parametrize("gap", [1e-2, 1e-3, 2e-5])
def test_rays_grazing_a_wall_reach_the_surface_behind_it(gap):
    """The ray runs parallel to the hub wall at distance ``gap`` before it hits the flange."""
    asm = build_assembly("flanged_hub")
    origin, direction = np.array([[16.0 + gap, 0.0, 80.0]]), np.array([[0.0, 0.0, -1.0]])
    t, hit = sphere_trace(asm.node, origin, direction, 0.0, 200.0)
    assert hit[0]
    assert t[0] == pytest.approx(72.0, abs=1e-4)


def test_closest_approach_of_a_sphere_is_the_perpendicular_foot():
    node = SphereSDF((0.1, 0.2, 0.3), 1.0)
    cam = camera_rig((0, 0, 0), 4.0, 16)[3]
    o, d = cam.rays()
    t, m = closest_approach(node, o, d, cam.near, cam.far)
    expected = np.einsum("ij,ij->i", node.center - o, d)
    np.testing.assert_allclose(t, expected, atol=1e-5)
    foot = np.linalg.norm(o + expected[:, None] * d - node.center, axis=1)
    np.testing.assert_allclose(m, foot - 1.0, atol=1e-10)


def _check_gradient(node, target, tol=1e-5, **options):
    def value(theta):
        return silhouette_loss_and_grad(node, target, theta=theta, grad=False, **options).value

    out = silhouette_loss_and_grad(node, target, **options)
    fd = central_difference(value, node.params, h=1e-5)[0]
    assert np.abs(out.grad).max() > 1e-3
    assert np.abs(out.grad - fd).max() < tol
    return out


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
@pytest.mark.parametrize("k", [0.5, 8.0, np.inf])
def test_silhouette_gradient_matches_finite_differences(projection, k):
    """Includes k = inf, where minima sit on creases of the field."""
    asm = build_assembly("flanged_hub")
    target = MultiViewTarget.from_node(asm.node, camera_rig((0, 0, 16), 42.0, 12, projection))
    out = _check_gradient(
        perturb(asm, 0), target, k=k, alpha=1.0, depth_weight=0, backprojection_weight=0
    )
    assert out.depth == out.backprojection == 0.0


@pytest.mark.parametrize("rotation", [None, (0.3, -0.5, 0.2)])
def test_silhouette_gradient_of_a_box(rotation):
    cams = camera_rig((0, 0, 0), 4.0, 14)
    target = MultiViewTarget.from_node(BoxSDF((0, 0, 0), (1.5, 1.0, 0.8)), cams)
    node = BoxSDF((0.31, -0.23, 0.17), (1.13, 1.37, 0.59), rotation=rotation)
    _check_gradient(node, target, alpha=4.0, depth_weight=0, backprojection_weight=0)


def test_depth_and_backprojection_gradient_matches_finite_differences():
    """The model covers the observed silhouette, so the set of hit rays is locally constant."""
    cams = camera_rig((0, 0, 0), 4.0, 12)
    target = MultiViewTarget.from_node(SphereSDF((0, 0, 0), 1.2), cams)
    node = CylinderSDF((0.05, -0.04, 0.03), 1.9, 1.7) & SphereSDF((0.02, 0.03, 0), 2.1)
    out = _check_gradient(node, target, k=4.0, alpha=2.0)
    assert out.depth > 0.1 and out.backprojection > 0.1


def test_loss_is_minimal_at_the_truth():
    asm = build_assembly("flanged_hub")
    target = MultiViewTarget.from_node(asm.node, camera_rig((0, 0, 16), 42.0, 16))
    truth = silhouette_loss_and_grad(asm.node, target, k=np.inf, alpha=16.0, grad=False)
    wrong = silhouette_loss_and_grad(perturb(asm, 0), target, k=np.inf, alpha=16.0, grad=False)
    assert truth.depth < 1e-12 and truth.backprojection < 1e-12
    assert truth.value < 1e-2 < wrong.value
