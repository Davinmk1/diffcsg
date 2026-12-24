import build123d as bd
import numpy as np
import pytest

from diffcsg.assemblies import ASSEMBLIES, build_assembly
from diffcsg.compiler import (
    CompileError,
    brep_iou,
    brep_to_mesh,
    chamfer_distance,
    compare_breps,
    compile_to_brep,
)
from diffcsg.sdf import BoxSDF, CylinderSDF, SphereSDF, TorusSDF

ROT = (0.4, -0.7, 0.3)


@pytest.mark.parametrize(
    ("node", "volume"),
    [
        (BoxSDF((1, 2, 3), (3, 2, 1), rotation=ROT), 48.0),
        (CylinderSDF((1, 2, 3), 2, 3, axis="x"), 24 * np.pi),
        (CylinderSDF((1, 2, 3), 2, 3, axis="y", rotation=ROT), 24 * np.pi),
        (SphereSDF((1, 2, 3), 2), 32 / 3 * np.pi),
        (TorusSDF((1, 2, 3), 4, 1, axis="x", rotation=ROT), 8 * np.pi**2),
    ],
)
def test_primitive_volume_and_placement(node, volume):
    part = compile_to_brep(node)
    assert part.volume == pytest.approx(volume, rel=1e-9)
    # The vertices of the B-Rep tessellation must lie on the zero set of the SDF.
    assert np.abs(node.value(np.asarray(brep_to_mesh(part).vertices))).max() < 1e-6


@pytest.mark.parametrize("name", ASSEMBLIES)
def test_tree_compiles_to_the_independently_modelled_part(name):
    asm = build_assembly(name)
    result = compare_breps(compile_to_brep(asm.node), asm.part, n_samples=500)
    assert result.is_valid and result.num_solids == 1
    assert result.iou == pytest.approx(1.0, abs=1e-9)
    assert result.chamfer < 1e-9
    assert brep_to_mesh(asm.part).is_watertight


def test_step_round_trip(tmp_path):
    asm = build_assembly("l_bracket")
    path = tmp_path / "nested" / "part.step"
    part = compile_to_brep(asm.node, path)
    loaded = bd.import_step(str(path))
    assert loaded.volume == pytest.approx(part.volume, rel=1e-9)
    assert len(loaded.solids()) == 1
    # Analytic faces survive: 8 planes of the L section (caps included) and one bore.
    kinds = [f.geom_type for f in loaded.faces()]
    assert kinds.count(bd.GeomType.CYLINDER) == 1
    assert kinds.count(bd.GeomType.PLANE) == len(kinds) - 1


def test_iou_and_chamfer_of_shifted_boxes():
    a = compile_to_brep(BoxSDF((0, 0, 0), (5, 5, 5)))
    b = compile_to_brep(BoxSDF((2, 0, 0), (5, 5, 5)))
    far = compile_to_brep(BoxSDF((50, 0, 0), (5, 5, 5)))
    assert brep_iou(a, b) == pytest.approx(8 / 12)
    assert brep_iou(a, a) == pytest.approx(1.0)
    assert brep_iou(a, far) == 0.0
    # Mean distance per face: 2 for the end face outside the other box. For the end face inside
    # it, E[min(2, 5 (1 - m))] = 0.72 + 0.88 / 1.5 with m = max(|y|, |z|) / 5 of density 2 m.
    # Each of the four side faces sticks out over 20 % of its length at mean distance 1.
    expected = (2.0 + 0.72 + 0.88 / 1.5 + 4 * 0.2) / 6
    assert chamfer_distance(a, b, 20000) == pytest.approx(expected, rel=0.03)


def test_invalid_trees_are_rejected():
    a, b = BoxSDF((0, 0, 0), (1, 1, 1)), BoxSDF((9, 0, 0), (1, 1, 1))
    with pytest.raises(CompileError, match="one solid"):
        compile_to_brep(a | b)
    assert len(compile_to_brep(a | b, require_single_solid=False).solids()) == 2
    with pytest.raises(CompileError, match="empty"):
        compile_to_brep(a & b)
