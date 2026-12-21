"""Tests for the progress bar: forward only, and updated within each stage."""
import numpy as np

import bluemesh2d.parallel as par
from bluemesh2d.feedback import _StageProgress, count_fraction
from bluemesh2d.meshgen import mesh_pslg


class _Recorder:
    def __init__(self):
        self.p = []

    def pushInfo(self, msg):
        pass

    def pushWarning(self, msg):
        pass

    def setProgress(self, p):
        self.p.append(p)

    def isCanceled(self):
        return False


def _square(h):
    node = np.array([[0, 0], [3000, 0], [3000, 2000], [0, 2000.]])
    edge = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])

    def hfun(xy):
        return np.full(len(np.atleast_2d(xy)), h)
    return node, edge, hfun


def test_stage_progress_splits_by_weight_and_never_goes_back():
    fb = _Recorder()
    bar = _StageProgress(fb, 0, 100, {"a": 1, "b": 3})
    bar.stage("a")(0.5)
    bar.stage("a")(0.2)
    bar.done("a")
    bar.stage("b")(0.5)
    bar.stage("b")(7)
    assert fb.p == [12.5, 25.0, 62.5, 100.0]


def test_count_fraction_eases_past_the_estimate():
    f = [count_fraction(n, 100) for n in range(0, 400, 5)]
    assert f[0] == 0 and np.all(np.diff(f) > 0) and f[-1] < 1
    assert count_fraction(50, 100) == 0.5


def test_serial_mesh_reports_progress_inside_each_stage():
    node, edge, hfun = _square(40.0)
    fb = _Recorder()
    mesh_pslg(node, edge, hfun, do_smooth=True, feedback=fb)
    p = np.array(fb.p)
    assert np.all(np.diff(p) >= 0)
    # refine and smooth both report several intermediate values
    assert ((p > 5) & (p < 30)).sum() >= 3
    assert ((p > 30) & (p < 99)).sum() >= 3


def _slow_job(n):
    import time
    par._SlotFeedback().setProgress(0.5)
    time.sleep(0.5)
    return n


def test_pool_progress_comes_from_inside_the_jobs(monkeypatch):
    monkeypatch.setattr(par, "POLL", 0.01)
    fb = _Recorder()
    assert sorted(par._run_pool(_slow_job, [3, 2], 2, fb, 10, 60, "t")) == [2, 3]
    p = np.array(fb.p)
    assert np.all(np.diff(p) >= 0) and p[-1] == 60
    assert np.any(np.isclose(p, 35)), p   # both jobs half done
