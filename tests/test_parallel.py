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
