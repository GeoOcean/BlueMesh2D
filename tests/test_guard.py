"""Final orthogonality guard of mesh_pslg (do_smood=True)."""
import numpy as np
import pytest

from bluemesh2d.meshgen import MeshCriteriaError, check_smood_criteria, mesh_pslg


def _square_with_hole():
    node = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [4, 4], [6, 4], [6, 6], [4, 6]], float)
    edge = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4]])
    return node, edge


def test_square_split_by_its_diagonal_is_one_small_link():
    # both circumcentres at the square centre: zero-length flow link
    vert = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    nc, ns, mc, where = check_smood_criteria(vert, np.array([[0, 1, 2], [0, 2, 3]]), 0.48, 0.12)
    assert ns == 1 and nc == 0
    assert np.allclose(where, [[50, 50]])


def test_equilateral_pair_passes_in_metres_and_on_the_sphere():
    h = np.sqrt(3) / 2 * 1000
    vert = np.array([[0, 0], [1000, 0], [500, h], [500, -h]], float)
    tria = np.array([[0, 1, 2], [1, 0, 3]])
    nc, ns, mc, _ = check_smood_criteria(vert, tria, 0.48, 0.12)
    assert (nc, ns) == (0, 0) and mc < 1e-9
    deg = 1 / 111e3
    lonlat = lambda v: np.column_stack([-85 + v[:, 0] * deg / np.cos(np.radians(30)), 30 + v[:, 1] * deg])
    nc, ns, mc, _ = check_smood_criteria(vert, tria, 0.48, 0.12, lonlat=lonlat)
    assert (nc, ns) == (0, 0) and mc < 0.01


def test_mesh_pslg_raises_instead_of_returning_a_mesh_breaking_the_final_check():
    node, edge = _square_with_hole()
    with pytest.raises(MeshCriteriaError, match="No mesh is returned"):
        mesh_pslg(node, edge, lambda xy: np.full(len(xy), 0.8), do_smood=True,
                  final_check={"orthogonality_threshold": 0.0})


def test_mesh_pslg_returns_the_mesh_when_the_final_check_holds():
    node, edge = _square_with_hole()
    vert, tria = mesh_pslg(node, edge, lambda xy: np.full(len(xy), 0.8), do_smood=True)
    nc, ns, _, _ = check_smood_criteria(vert, tria)
    assert (nc, ns) == (0, 0)


def test_mesh_pslg_rejects_quad_output():
    node, edge = _square_with_hole()
    with pytest.raises(ValueError, match="preserve_merged_quads"):
        mesh_pslg(node, edge, 1.0, do_smood=True, smood_opts={"preserve_merged_quads": True})


def test_geographic_output_gets_stricter_smood_targets_and_a_spherical_check():
    from bluemesh2d.meshgen import geographic_criteria
    assert geographic_criteria("EPSG:32616", "EPSG:32616") == ({}, None)
    sopts, final = geographic_criteria("EPSG:32616", "EPSG:4326", 0.48, 0.12)
    assert sopts["orthogonality_threshold"] == pytest.approx(0.45)
    assert sopts["smalllink_threshold"] == pytest.approx(0.14)
    assert final["orthogonality_threshold"] == 0.48 and final["smalllink_threshold"] == 0.12
    lon, lat = final["lonlat"](np.array([[500000.0, 3300000.0]]))[0]
    assert lon == pytest.approx(-87.0) and 29.5 < lat < 30.0
