"""Tests for the parallel meshing mode's process start-up (fork / spawn)."""
import multiprocessing as mp
import pickle
import sys
import types

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

import bluemesh2d.parallel as par
from bluemesh2d.feedback import _NullFeedback
from bluemesh2d.hfun_util.smooth_and_precomput import (
    GridSizeFunction, smooth_precomput_hfun,
)


class _Feedback:
    def __init__(self):
        self.warnings = []

    def pushInfo(self, msg):
        pass

    def pushWarning(self, msg):
        self.warnings.append(msg)

    def setProgress(self, p):
        pass

    def isCanceled(self):
        return False


def _grid_hfun():
    xs = np.linspace(-500, 40500, 60)
    ys = np.linspace(-500, 4500, 20)
    X, _ = np.meshgrid(xs, ys)
    H = 300 + 0.01 * X
    interp = RegularGridInterpolator((ys, xs), H, bounds_error=False, fill_value=None)
    return GridSizeFunction(interp, H.min(), H.max())


def _wide_strip_with_hole():
    # much wider than par.NUDGE, so the cut cannot slide to the domain edge
    node = np.array([[0, 0], [40000, 0], [40000, 4000], [0, 4000],
                     [8000, 1500], [9000, 1500], [9000, 2500], [8000, 2500.]])
    edge = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4]])
    return node, edge


def _square_with_hole():
    node = np.array([[0, 0], [6000, 0], [6000, 4000], [0, 4000],
                     [2000, 1500], [2500, 1500], [2500, 2500], [2000, 2500.]])
    edge = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4]])
    return node, edge


def test_smoothed_size_function_pickles():
    def hfun(xy):
        xy = np.atleast_2d(xy)
        return 20.0 + 0.01 * xy[:, 0]

    hfun.bounds = (0.0, 0.0, 1000.0, 1000.0)
    hfuns = smooth_precomput_hfun(hfun, max_gradient=0.1)
    copy = pickle.loads(pickle.dumps(hfuns))
    pts = np.array([[10.0, 20.0], [500.0, 900.0]])
    np.testing.assert_array_equal(copy(pts), hfuns(pts))
    assert np.ndim(hfuns(pts[0])) == 0


def _fake_sys(monkeypatch, **kw):
    fields = ("executable", "version_info", "exec_prefix", "base_exec_prefix", "stdout", "stderr")
    fake = types.SimpleNamespace(**{k: getattr(sys, k) for k in fields})
    for k, v in kw.items():
        setattr(fake, k, v)
    monkeypatch.setattr(par, "sys", fake)
    monkeypatch.setattr(par, "_SPAWN_EXE", {})


def test_spawn_finds_a_python_when_embedded_in_an_application(monkeypatch):
    _fake_sys(monkeypatch, platform="darwin", executable="/opt/host/QGIS")
    ctx = par._context()
    assert ctx.get_start_method() == "spawn"
    assert par._PY_NAME.match(par._SPAWN_EXE["exe"].rsplit("/", 1)[-1])
    assert sorted(par._run_pool(abs, [-1, -2], 2, _Feedback(), 0, 1, "t")) == [1, 2]


def test_no_python_to_spawn_means_serial(monkeypatch, tmp_path):
    _fake_sys(monkeypatch, platform="win32", executable=str(tmp_path / "qgis-bin.exe"),
              exec_prefix=str(tmp_path), base_exec_prefix=str(tmp_path))
    monkeypatch.setattr(par.sysconfig, "get_config_var", lambda name: None)
    assert par._context() is None
    assert par.parallel_available() is False


def test_unpicklable_size_function_meshes_serially_with_spawn(monkeypatch):
    monkeypatch.setattr(par, "_context", lambda: mp.get_context("spawn"))
    node, edge = _square_with_hole()
    fb = _Feedback()
    out = par.mesh_pslg_parallel(node, edge, lambda xy: np.full(len(np.atleast_2d(xy)), 20.0), 2,
                                 feedback=fb)
    assert out is None
    assert any("cannot be sent" in w for w in fb.warnings)


@pytest.mark.parametrize("n", [2, 3])
def test_cuts_keep_strips_balanced_on_a_small_domain(n):
    node, edge = _square_with_hole()
    res = par.pslg_polygon(node, edge)
    hfun = _grid_hfun()
    x, w = par.triangle_density(res, hfun)
    cuts = par.balanced_cuts(res, x, w, n, hfun)[0]
    share = np.diff(np.concatenate([[0], [w[x < c].sum() for c in cuts], [w.sum()]])) / w.sum()
    assert np.all(share > (1 - 2 * par.BALANCE - 0.05) / n), share
    assert np.all(share < (1 + 2 * par.BALANCE + 0.05) / n), share


@pytest.mark.slow
def test_spawn_gives_the_same_mesh_as_fork(monkeypatch):
    monkeypatch.setattr(par, "MIN_TRI_PER_STRIP", 200)
    node, edge = _wide_strip_with_hole()
    hfun = _grid_hfun()
    fork = par.mesh_pslg_parallel(node, edge, hfun, 2, feedback=_Feedback())
    monkeypatch.setattr(par, "_context", lambda: mp.get_context("spawn"))
    spawn = par.mesh_pslg_parallel(node, edge, hfun, 2, feedback=_Feedback())
    assert fork is not None and spawn is not None
    np.testing.assert_allclose(spawn[0], fork[0], atol=1e-9)
    np.testing.assert_array_equal(spawn[1], fork[1])


def test_minus_one_workers_means_all_available_cores(monkeypatch):
    monkeypatch.setattr(par, "available_cpus", lambda: 12)
    assert par.resolve_workers(-1) == 12
    assert par.resolve_workers(None) == par.resolve_workers(0) == 1
    assert par.resolve_workers(4) == 4
    with pytest.raises(ValueError):
        par.resolve_workers(-2)


def _die(job):
    import os
    if job == 1:
        os._exit(3)
    return job


def test_a_dead_worker_stops_the_run_instead_of_hanging():
    with pytest.raises(RuntimeError, match="exit code 3"):
        par._run_pool(_die, [0, 1, 2], 2, _NullFeedback(), 0, 10, "Test")


def _coast_along_the_cut(h=300.0):
    # water rectangle with a land block whose west coast runs along x = 6000
    # at 0.2-0.3 h: the cut there leaves a thin piece of water in strip 1
    node = np.array([[0, 0], [12000, 0], [12000, 4000], [8000, 4000], [8000, 1000],
                     [6000 + 0.3 * h, 1000], [6000 + 0.2 * h, 4000], [0, 4000.]])
    edge = np.c_[np.arange(8), np.roll(np.arange(8), -1)]
    return node, edge, lambda xy: np.full(len(np.atleast_2d(xy)), h)


def _corner_angles_at_cuts(poly, cuts):
    out = []
    for r in [poly.exterior, *poly.interiors]:
        c = np.asarray(r.coords)[:-1]
        for p, a, b in zip(c, np.roll(c, 1, 0), np.roll(c, -1, 0)):
            if np.any(np.abs(p[0] - cuts) < 1e-6):
                u, v = a - p, b - p
                out.append(np.degrees(np.arccos(np.clip(u @ v / np.hypot(*u) / np.hypot(*v), -1, 1))))
    return np.array(out)


def test_snap_and_junction_chords_make_no_sharp_corner_on_a_cut():
    node, edge, hfun = _coast_along_the_cut()
    cuts = np.array([6000.0])
    res, moved = par.snap_to_cuts(par.pslg_polygon(node, edge), cuts, hfun)
    assert moved == 0                     # moving (6060, 4000) onto the cut would leave a 1.7 deg corner
    for _, polys in par.split_strips(res, hfun, cuts):
        for p in polys:
            assert _corner_angles_at_cuts(p, cuts).min() >= par.SNAP_MIN_ANGLE - 1e-6


def test_a_coast_running_along_a_cut_is_snapped_onto_it():
    # coast 5-12 m east of x = 1000 over 1 km (h = 100): left alone it is a sliver refine never finishes
    run = [(1012.0 - 0.7 * i, 1000.0 + 100.0 * i) for i in range(11)]
    ring = np.array([(0, 0), (2000, 0), (2000, 1000)] + run + [(0, 2000)], float)
    n = len(ring)
    edge = np.c_[np.arange(n), (np.arange(n) + 1) % n]
    hfun = lambda xy: np.full(len(np.atleast_2d(xy)), 100.0)
    cuts = np.array([1000.0])
    res, moved = par.snap_to_cuts(par.pslg_polygon(ring, edge), cuts, hfun)
    assert moved == len(run)
    strips = dict(par.split_strips(res, hfun, cuts))
    assert sum(p.area for p in strips[1]) == pytest.approx(1000.0 * 1000.0)
    for polys in strips.values():
        for p in polys:
            assert _corner_angles_at_cuts(p, cuts).min() >= par.SNAP_MIN_ANGLE - 1e-6


def test_a_vertex_almost_on_a_cut_is_always_snapped():
    # notch tip 2 m (0.002 h) from x = 1000, its edges meet the cut at 16.7 deg:
    # the 2 m gap to the unsplit cut is worse than the corner
    ring = np.array([(0, 0), (2000, 0), (2000, 2000), (1300, 2000), (1002, 1000), (700, 2000), (0, 2000)], float)
    n = len(ring)
    edge = np.c_[np.arange(n), (np.arange(n) + 1) % n]
    hfun = lambda xy: np.full(len(np.atleast_2d(xy)), 1000.0)
    cuts = np.array([1000.0])
    res, moved = par.snap_to_cuts(par.pslg_polygon(ring, edge), cuts, hfun)
    assert moved == 1
    assert np.asarray(res.exterior.coords)[:, 0].tolist().count(1000.0) == 1


def test_snap_moves_the_stretch_with_the_widest_end_corners():
    # coast leaving the cut at 4 deg: moving the whole near stretch ends it at 18.7 deg, not 8 deg
    c = 1000.0
    run = [(c + 52.9, 0.0), (c + 104.5, -718.9), (c + 155.1, -1449.7), (c + 206.6, -2197.0), (c + 259.3, -2962.5)]
    ring = np.array([(c - 341.7, 598.8)] + run + [(c + 400, -4000), (3000, -4000), (3000, 3000), (0, 3000)], float)
    h = np.full(len(ring), 900.0)
    m = par._snap_mask(ring, c, h, par.SNAP)
    assert m.tolist() == [False, True, True, True, True, False, False, False, False, False]


def test_junction_chords_do_not_cross_the_outline():
    from shapely.geometry import Polygon
    r = np.array([(0, 0), (-10, 1), (-10, 6), (-1, 0.3), (-20, 20), (-30, 20), (-30, -10), (0, -10)], float)
    hfun = lambda xy: np.full(len(np.atleast_2d(xy)), 22.0)
    assert Polygon(r).is_valid
    out = par._drop_near_junctions(r, np.array([0.0]), hfun)
    assert Polygon(out).is_valid


def _square_mesh(n=12, h=100.0):
    xs = np.arange(n + 1) * h
    X, Y = np.meshgrid(xs, xs)
    v = np.c_[X.ravel(), Y.ravel()].astype(float)
    i = np.arange(n)[:, None] * (n + 1) + np.arange(n)[None]
    i = i.ravel()
    t = np.vstack([np.c_[i, i + 1, i + n + 2], np.c_[i, i + n + 2, i + n + 1]])
    return v, t


def test_remesh_keeps_the_patch_border_and_area(monkeypatch):
    v, t = _square_mesh()
    hfun = lambda xy: np.full(len(np.atleast_2d(xy)), 60.0)
    monkeypatch.setattr(par, "_G", {"kind": "delaunay"})
    sel = v[t].mean(1)[:, 0] < 600                       # west half: border = outline + one interface line
    nodes, tt, bnd = par._submesh(t[sel])
    vv = v[nodes]
    on_outline = ((vv[bnd][:, :, 0] == 0).all(1) | (vv[bnd][:, :, 1] == 0).all(1)
                  | (vv[bnd][:, :, 1] == 1200).all(1))
    v2, t2, b2, _, _ = par._remesh(vv, tt, bnd, on_outline, np.zeros(0, int), hfun)
    assert abs(par._area(v2, t2).sum() - 600 * 1200) < 1e-6
    interface = np.unique(bnd[~on_outline])
    for p in vv[interface]:                              # interface nodes kept as they are
        assert np.min(np.hypot(*(v2 - p).T)) < 1e-9
    xb = v2[np.unique(b2)]                               # border nodes stay on the border
    assert np.all((np.abs(xb[:, 0]) < 1e-9) | (np.abs(xb[:, 0] - 600) < 1e-9)
                  | (np.abs(xb[:, 1]) < 1e-9) | (np.abs(xb[:, 1] - 1200) < 1e-9))
    assert len(np.unique(b2)) > len(np.unique(bnd))     # outline re-split for h = 60 < 100
    assert par._quality(v2, t2).min() > 0.3


def _ring_with_bump_and_notch():
    side = lambda a, b: [a + (b - a) * i / 12 for i in range(12)]
    pts = side(np.array([0.0, 0.0]), np.array([1200.0, 0.0])) + side(np.array([1200.0, 0.0]), np.array([1200.0, 1200.0])) \
        + side(np.array([1200.0, 1200.0]), np.array([0.0, 1200.0]))
    west = [(0, 1200), (0, 1100), (0, 1000), (0, 900), (30, 800), (0, 700), (0, 600), (-40, 500), (0, 400),
            (0, 300), (0, 200), (0, 100)]
    r = np.vstack([np.asarray(pts)[:-1], np.asarray(west, float)])
    return np.vstack([r, r[:1]])


def test_remesh_restores_the_input_outline(monkeypatch):
    v, t = _square_mesh()
    hfun = lambda xy: np.full(len(np.atleast_2d(xy)), 100.0)
    monkeypatch.setattr(par, "_G", {"kind": "delaunay", "rings": [_ring_with_bump_and_notch()]})
    sel = v[t].mean(1)[:, 0] < 600
    nodes, tt, bnd = par._submesh(t[sel])
    vv = v[nodes]
    on_outline = ((vv[bnd][:, :, 0] == 0).all(1) | (vv[bnd][:, :, 1] == 0).all(1)
                  | (vv[bnd][:, :, 1] == 1200).all(1))
    east = v[t[~sel]]
    v2, t2, b2, area, restored = par._remesh(vv, tt, bnd, on_outline, np.zeros(0, int), hfun, east)
    assert restored == 1
    assert abs(par._area(v2, t2).sum() - (600 * 1200 + 4000 - 3000)) < 1e-6
    for p in ([-40, 500], [30, 800]):                    # the bump and the notch are back
        assert np.min(np.hypot(*(v2[np.unique(b2)] - p).T)) < 1e-9
    for p in vv[np.unique(bnd[~on_outline])]:            # interface nodes kept
        assert np.min(np.hypot(*(v2 - p).T)) < 1e-9
    assert par._quality(v2, t2).min() > 0.3


def test_remesh_does_not_restore_over_the_mesh_around(monkeypatch):
    v, t = _square_mesh()
    hfun = lambda xy: np.full(len(np.atleast_2d(xy)), 100.0)
    monkeypatch.setattr(par, "_G", {"kind": "delaunay", "rings": [_ring_with_bump_and_notch()]})
    sel = v[t].mean(1)[:, 0] < 600
    nodes, tt, bnd = par._submesh(t[sel])
    vv = v[nodes]
    on_outline = ((vv[bnd][:, :, 0] == 0).all(1) | (vv[bnd][:, :, 1] == 0).all(1)
                  | (vv[bnd][:, :, 1] == 1200).all(1))
    other = np.array([[[-50, 450], [-10, 450], [-10, 550]]], float)   # mesh where the bump would go
    v2, t2, b2, area, restored = par._remesh(vv, tt, bnd, on_outline, np.zeros(0, int), hfun, other)
    assert restored == 0                                 # the patch keeps its outline
    assert abs(par._area(v2, t2).sum() - 600 * 1200) < 1e-6


def test_a_cut_along_the_coast_gives_a_clean_mesh(monkeypatch):
    monkeypatch.setattr(par, "MIN_TRI_PER_STRIP", 200)
    monkeypatch.setattr(par, "balanced_cuts",
                        lambda *a, **k: (np.array([6000.0]), np.array([90.0]), np.array([0.2])))
    node, edge, hfun = _coast_along_the_cut()
    fb = _Feedback()
    v, t = par.mesh_pslg_parallel(node, edge, hfun, 2, feedback=fb)
    assert par.defect_counts(v, t, 0.11, ortho_check=False) == (0, 0, 0)
    assert abs(par._area(v, t).sum() - par.pslg_polygon(node, edge).area) < 1e-3
    assert not any("Left in the mesh" in w for w in fb.warnings)


def _lattice(n=10, h=100.0):
    ij = [(i, j) for j in range(n + 1) for i in range(n + 1)]
    v = np.array([(i * h + 0.5 * h * (j % 2), j * h * np.sqrt(3) / 2) for i, j in ij], float)
    k = lambda i, j: j * (n + 1) + i
    t = []
    for j in range(n):
        for i in range(n):
            if j % 2 == 0:
                t += [(k(i, j), k(i + 1, j), k(i, j + 1)), (k(i + 1, j), k(i + 1, j + 1), k(i, j + 1))]
            else:
                t += [(k(i, j), k(i + 1, j + 1), k(i, j + 1)), (k(i, j), k(i + 1, j), k(i + 1, j + 1))]
    return v, np.array(t)


def _outline(v, t):
    from shapely.ops import unary_union
    from shapely.geometry import LineString
    u, c = np.unique(par._edges(t), axis=0, return_counts=True)
    return unary_union([LineString(v[e]) for e in u[c == 1]])


def test_polish_fixes_a_misplaced_node_and_keeps_outline_area_and_pinned_nodes():
    v, t = _lattice()
    a = 5 * 11 + 5                                    # interior node pushed next to its neighbour
    v[a] += 0.8 * (v[a + 1] - v[a])
    assert par.defects(v, t, 0.11, cmax=0.48).sum() > 0
    pinned = [a + 11]
    v2, t2, fixed, left = par.polish(v, t, 0.11, 0.48, pinned)
    assert left == 0 and fixed > 0
    assert not par.defects(v2, t2, 0.11, cmax=0.48).any()
    assert par._area(v2, t2).sum() == pytest.approx(par._area(v, t).sum(), rel=1e-12)
    assert _outline(v, t).hausdorff_distance(_outline(v2, t2)) < 1e-9
    assert np.isclose(v2, v[pinned[0]]).all(1).any()
    u, c = np.unique(par._edges(t2), axis=0, return_counts=True)
    assert c.max() <= 2


def test_polish_leaves_a_sharp_input_corner_alone():
    # a 14 deg corner of the outline holds one triangle: nothing can raise its q
    ang = np.radians(14.0)
    v = np.array([(0, 0), (100 * np.cos(ang / 2), -100 * np.sin(ang / 2)), (100 * np.cos(ang / 2), 100 * np.sin(ang / 2))])
    t = np.array([[0, 1, 2]])
    v2, t2, fixed, left = par.polish(v, t, 0.11, 0.48)
    assert (fixed, left) == (0, 1)
    assert np.allclose(v2, v) and (t2 == t).all()


def test_auto_strips_serial_for_small_meshes_and_strips_of_about_the_target_size():
    from bluemesh2d.parallel import AUTO_MIN_TRI, AUTO_PROC_BYTES, AUTO_TRI_PER_STRIP, TRI_BYTES, auto_strips
    assert auto_strips(AUTO_MIN_TRI - 1, 48) == 0
    assert auto_strips(3.16e6, 1) == 0
    assert auto_strips(3.16e6, 48) == round(3.16e6 / AUTO_TRI_PER_STRIP)
    assert auto_strips(3.16e6, 8) == 8
    assert auto_strips(AUTO_MIN_TRI, 48) == max(2, round(AUTO_MIN_TRI / AUTO_TRI_PER_STRIP))
    est = 3.16e6
    assert auto_strips(est, 48, avail_bytes=TRI_BYTES * est + 4.5 * AUTO_PROC_BYTES) == 4
    assert auto_strips(est, 48, avail_bytes=TRI_BYTES * est) == 2


def test_auto_mode_meshes_a_small_domain_serially():
    from bluemesh2d.parallel import mesh_pslg_parallel
    node = np.array([[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0]])
    edge = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    msgs = []

    class FB:
        def pushInfo(self, s):
            msgs.append(s)
        pushWarning = pushInfo

        def setProgress(self, p):
            pass

        def isCanceled(self):
            return False

    assert mesh_pslg_parallel(node, edge, lambda xy: np.full(len(xy), 5.0), 8, auto=True, feedback=FB()) is None
    assert any("meshing serially" in m for m in msgs)


def test_pool_size_fits_the_free_memory():
    import multiprocessing as mp
    from bluemesh2d import parallel as P

    class FB:
        msgs = []

        def pushWarning(self, s):
            self.msgs.append(s)
    ctx = mp.get_context("spawn")
    P._G.clear()
    per = P.WORKER_SPAWN_BYTES + len(__import__("pickle").dumps({})) + P.WORKER_TRI_BYTES * 100_000
    fb = FB()
    assert P._pool_size(8, [100_000] * 10, ctx, fb, "Strips", avail=100e9) == 8 and not fb.msgs
    n = P._pool_size(8, [100_000] * 10, ctx, fb, "Strips", avail=3 * per / P.MEM_USE + 1)
    assert n == 3 and "hold 3 processes" in fb.msgs[-1]
    assert P._pool_size(8, [100_000] * 10, ctx, fb, "Strips", avail=1e6) == 1


def test_dead_worker_message_names_the_cause():
    from bluemesh2d.parallel import _death_reason
    assert "lack of memory" in _death_reason(-9)
    assert "not for lack of memory" in _death_reason(-11)
    assert "not for lack of memory" in _death_reason(3221225477)


def test_check_pslg_rejects_what_crashes_triangle():
    from bluemesh2d.parallel import _check_pslg
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    ring = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    _check_pslg(sq, ring)
    with pytest.raises(ValueError, match="duplicate"):
        _check_pslg(np.vstack([sq, [[1, 1]]]), np.array([[0, 1], [1, 4], [4, 3], [3, 0], [1, 2], [2, 3]]))
    with pytest.raises(ValueError, match="cross"):
        _check_pslg(sq, np.array([[0, 2], [2, 1], [1, 3], [3, 0]]))
