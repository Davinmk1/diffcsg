import numpy as np
import pytest
from helpers import central_difference

from diffcsg import (
    BoxSDF,
    CylinderSDF,
    InverseCadOptimizer,
    MultiViewTarget,
    PointCloudTarget,
    SphereSDF,
    camera_rig,
    compare_breps,
    compile_to_brep,
)
from diffcsg.assemblies import ASSEMBLIES, build_assembly, perturb
from diffcsg.compiler import brep_iou
from diffcsg.optimizer import carve_views, overlap_loss_and_grad, point_cloud_loss_and_grad


@pytest.mark.parametrize("k", [0.5, 32.0])
def test_point_cloud_gradient(k):
    asm = build_assembly("l_bracket")
    target = PointCloudTarget.from_brep(asm.part, 500, 500)
    node = perturb(asm, 0)
    _, grad = point_cloud_loss_and_grad(node, target, k=k)
    fd = central_difference(
        lambda th: point_cloud_loss_and_grad(node, target, theta=th, k=k, grad=False)[0],
        node.params,
    )[0]
    assert np.abs(grad - fd).max() < 1e-5 * max(1.0, np.abs(grad).max())


@pytest.mark.parametrize("name", ASSEMBLIES)
def test_point_cloud_objective_is_unbiased_in_the_sharp_limit(name):
    asm = build_assembly(name)
    target = PointCloudTarget.from_brep(asm.part, 1000, 1000)
    # Only the 0.01 chordal error of the reference tessellation remains.
    assert point_cloud_loss_and_grad(asm.node, target, k=np.inf, grad=False)[0] < 1e-4


def test_overlap_penalty_value_and_gradient():
    points = np.random.default_rng(0).uniform(-4, 4, (3000, 3))
    apart = BoxSDF((-1.5, 0, 0), (1, 1, 1)) | SphereSDF((1.5, 0.2, 0), 1.0)
    loss, grad = overlap_loss_and_grad(apart, points, 0.5)
    fd = central_difference(
        lambda th: overlap_loss_and_grad(apart, points, 0.5, theta=th)[0], apart.params
    )[0]
    assert loss > 0.5
    np.testing.assert_allclose(grad, fd, atol=1e-5)
    joined = BoxSDF((0, 0, 0), (2, 2, 2)) | CylinderSDF((0, 0, 1), 1.5, 3)
    loss, grad = overlap_loss_and_grad(joined, points, 0.5)
    assert loss == 0.0 and not grad.any()


def test_carved_points_are_consistent_with_the_object():
    asm = build_assembly("flanged_hub")
    target = MultiViewTarget.from_node(asm.node, camera_rig((0, 0, 16), 42.0, 24))
    cloud = carve_views(target, 2000)
    assert np.abs(asm.node.value(cloud.surface)).max() < 1e-6
    assert asm.node.value(cloud.volume).min() > -1e-6


def test_frozen_parameters_and_bounds_are_respected():
    asm = build_assembly("mounting_plate")
    target = PointCloudTarget.from_brep(asm.part, 500, 500)
    start, bounds = perturb(asm, 1), asm.bounds()
    result = InverseCadOptimizer(start, bounds, asm.free, (2.0,)).fit_points(target, max_iter=20)
    np.testing.assert_array_equal(result.theta[~asm.free], start.params[~asm.free])
    assert np.all(result.theta >= bounds.lb) and np.all(result.theta <= bounds.ub)


@pytest.mark.parametrize("method", ["Powell", "Nelder-Mead"])
def test_gradient_free_methods_respect_the_time_budget(method):
    asm = build_assembly("flanged_hub")
    target = PointCloudTarget.from_brep(asm.part, 300, 300)
    optimizer = InverseCadOptimizer(perturb(asm, 0), asm.bounds(), asm.free)
    result = optimizer.fit_points(target, method=method, max_seconds=0.5)
    assert result.seconds < 5.0
    assert np.isfinite(result.loss) and result.evaluations > 10


@pytest.mark.parametrize("name", ASSEMBLIES)
def test_inverse_cad_from_points_to_step(name, tmp_path):
    asm = build_assembly(name)
    start = perturb(asm, 0)
    before = brep_iou(compile_to_brep(start, require_single_solid=False), asm.part)
    assert before < 0.6
    target = PointCloudTarget.from_brep(asm.part)
    optimizer = InverseCadOptimizer(start, asm.bounds(), asm.free)
    result = optimizer.fit_points(target, restarts=8)
    path = tmp_path / f"{name}.step"
    report = compare_breps(compile_to_brep(result.node, path), asm.part, 1000)
    assert path.stat().st_size > 0
    assert report.is_valid and report.num_solids == 1
    assert report.iou > 0.97 and report.chamfer < 0.15


def test_inverse_cad_from_views_to_step(tmp_path):
    asm = build_assembly("flanged_hub")
    target = MultiViewTarget.from_node(asm.node, camera_rig((0, 0, 16), 42.0, 32))
    optimizer = InverseCadOptimizer(perturb(asm, 0), asm.bounds(), asm.free)
    result = optimizer.fit_views(target, restarts=4)
    path = tmp_path / "hub.step"
    report = compare_breps(compile_to_brep(result.node, path), asm.part, 1000)
    assert path.stat().st_size > 0
    assert report.is_valid and report.num_solids == 1
    assert report.iou > 0.95 and report.chamfer < 0.15
    assert {e.phase for e in result.trace} == {"points", "views"}
