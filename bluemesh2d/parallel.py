"""Optional multicore meshing by domain decomposition.

Workers are forked on Linux and spawned on Windows and macOS (see :func:`_context`).

The domain is cut by vertical lines into strips of equal estimated triangle
count. Each strip is refined, smoothed and orthogonalized in its own process,
with the nodes on the cuts pinned so that neighbouring strips share them. The
strips are merged, then the triangles around the cuts and around any remaining
defect are smoothed again in parallel patches (each with a pinned ghost ring).

Used by :func:`bluemesh2d.meshgen.mesh_pslg` when ``workers > 1``.
"""
from __future__ import annotations

import contextlib
import io
import multiprocessing as mp
import os
import pickle
import re
import subprocess  # nosec B404 -- fixed argv, shell=False
import sys
import sysconfig
import time

import numpy as np

import functools

from .feedback import STAGE_WEIGHTS, _check, _StageProgress, count_fraction

NUDGE = 6000.0            # m, how far a cut may move from its balanced position
BALANCE = 0.25            # ... and at most this fraction of one strip's triangles,
BALANCE_MAX = 0.4         # or this one when no clean crossing is closer
SEAM = 4.0               # the seams re-meshed after the merge reach SEAM * h from each cut
SNAP = 0.25               # outline vertices closer than SNAP * h to a cut are moved onto it
MIN_CROSS = 40.0          # deg, > acos(0.8): refine treats sharper junctions as features
SNAP_MIN_ANGLE = 20.0     # deg, snap/drop may not leave a sharper corner between the cut and the outline (refine loops on ~2 deg)
SNAP_FORCE = 0.1          # x h, an outline vertex this close to a cut is always snapped onto it
MIN_TRI_PER_STRIP = 20000
# workers=-1 (auto): serial below AUTO_MIN_TRI estimated triangles, else strips of about AUTO_TRI_PER_STRIP
AUTO_MIN_TRI = 100_000
AUTO_TRI_PER_STRIP = 100_000
AUTO_PROC_BYTES = 0.5e9   # memory per worker process besides its strip (Python, libraries, size function)
TRI_BYTES = 1000.0        # memory per triangle while meshing (same estimate as the size warning)
# time shares inside a strip (Elkut, 3.1 M triangles in 24 strips, one smood cycle)
STRIP_WEIGHTS = {"refine": 0.32, "smooth": 0.41, "smood": 0.27}
_QUIET = {"disp": np.inf}
_G = {}                   # shared job data, handed to each pool's workers at start-up
_PY_NAME = re.compile(r"^python(\d+(\.\d+)?)?w?(\.exe)?$", re.IGNORECASE)
_SPAWN_EXE = {}
_PROG = None              # worker side: shared array of per-job fractions done
_SLOT = 0                 # worker side: this job's index in _PROG
# memory of a worker process (private, measured on Linux: peak ~2.8 kB per
# triangle of its job); a spawned worker (Windows, macOS) also loads Python
# and the libraries and gets its own copy of the shared data (size function)
WORKER_TRI_BYTES = 4000.0
WORKER_FORK_BYTES = 0.15e9
WORKER_SPAWN_BYTES = 0.4e9
MEM_USE = 0.8             # share of the available memory the workers may take
POLL = 0.5                # s, how often the parent refreshes progress and checks cancel


def _runs_this_python(exe):
    """True when ``exe`` starts and is the running ``major.minor`` Python.

    Run without ``-I``, like spawn runs it: the environment the host set up
    (PYTHONHOME, PATH...) is what makes a bundled interpreter work.
    """
    flags = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if sys.platform == "win32" else {}
    code = "import sys; sys.exit(0 if sys.version_info[:2] == (%d, %d) else 3)" % sys.version_info[:2]
    try:
        return subprocess.run([exe, "-c", code], capture_output=True, timeout=30,  # nosec B603
                              **flags).returncode == 0
    except Exception:
        return False


def _spawn_python():
    """Interpreter for spawned workers: ``""`` for the default, None if none.

    Embedded in an application (QGIS), ``sys.executable`` is the application
    itself, which spawn would start instead of Python: a standalone Python of
    the same version next to it is used instead. On Windows ``pythonw.exe``
    comes first, so no console window opens per worker.
    """
    if "exe" in _SPAWN_EXE:
        return _SPAWN_EXE["exe"]
    found = None
    if _PY_NAME.match(os.path.basename(sys.executable or "")):
        found = ""
    else:
        ver = "%d.%d" % sys.version_info[:2]
        if sys.platform == "win32":
            names = ("pythonw.exe", "python.exe", "python3.exe")
        else:
            names = (f"python{ver}", "python3", "python")
        base = getattr(sys, "base_exec_prefix", sys.exec_prefix)
        dirs = [sysconfig.get_config_var("BINDIR"), sys.exec_prefix, os.path.join(sys.exec_prefix, "bin"),
                base, os.path.join(base, "bin"), os.path.dirname(sys.executable or ""),
                os.path.join(os.path.dirname(sys.executable or ""), "bin")]
        seen = set()
        for d in dirs:
            for n in names:
                c = os.path.join(d, n) if d else None
                if not c or c in seen or not os.path.isfile(c):
                    continue
                seen.add(c)
                if _runs_this_python(c):
                    found = c
                    break
            if found:
                break
    _SPAWN_EXE["exe"] = found
    return found


def _context():
    """Multiprocessing context for the worker pools, or None if none can run.

    Linux: fork (workers inherit the parent's memory). Windows (no fork) and
    macOS (fork is unsafe in a GUI process such as QGIS): spawn, with the
    interpreter from :func:`_spawn_python`.
    """
    if sys.platform.startswith("linux") and "fork" in mp.get_all_start_methods():
        return mp.get_context("fork")
    exe = _spawn_python()
    if exe is None:
        return None
    ctx = mp.get_context("spawn")
    if exe:
        ctx.set_executable(exe)
    return ctx


def available_cpus():
    """CPU cores this process may use (its affinity mask where the OS has one,
    e.g. a cluster job's allocation), at least 1."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def resolve_workers(workers):
    """Number of processes for a ``workers`` setting: -1 means all available
    cores, None or 0 means 1 (serial)."""
    n = int(workers or 1)
    if n == -1:
        return available_cpus()
    if n < -1:
        raise ValueError(f"workers must be -1 (all cores) or a positive number, not {n}")
    return n


def auto_strips(est, workers, avail_bytes=None):
    """Strips for ``workers=-1`` (auto) from the estimated triangle count.

    0 (serial) below :data:`AUTO_MIN_TRI`; otherwise about one strip per
    :data:`AUTO_TRI_PER_STRIP` triangles, at most ``workers``, and no more
    processes than the free memory holds (``avail_bytes``, unknown: no cap)."""
    if est < AUTO_MIN_TRI or workers < 2:
        return 0
    n = min(int(workers), max(2, int(round(est / AUTO_TRI_PER_STRIP))))
    if avail_bytes is not None:
        n = min(n, max(2, int((avail_bytes - TRI_BYTES * est) // AUTO_PROC_BYTES)))
    return n


def parallel_available():
    """True when multicore meshing can run here (see :func:`_context`)."""
    return _context() is not None


# --------------------------------------------------------------- geometry ---

def _locate(v, pts, tol=1e-6):
    if pts is None or len(pts) == 0 or len(v) == 0:
        return np.zeros(0, int)
    from scipy.spatial import cKDTree
    d, i = cKDTree(v).query(np.asarray(pts, float).reshape(-1, 2))
    return np.unique(i[d < tol])


def _hval(hfun, xy, chunk=1_000_000):
    xy = np.asarray(xy, float).reshape(-1, 2)
    out = np.empty(len(xy))
    for i in range(0, len(xy), chunk):
        out[i:i + chunk] = np.asarray(hfun(xy[i:i + chunk]), float).ravel()
    return np.nan_to_num(out, nan=np.inf, posinf=np.inf)


def pslg_polygon(node, edge):
    """Polygon of a PSLG made of closed rings, or None if the PSLG has other
    constraints (open lines, branching nodes) or the rings do not build one."""
    import shapely
    deg = np.bincount(np.asarray(edge).ravel(), minlength=len(node))
    if len(edge) == 0 or np.any(deg[np.unique(edge)] != 2):
        return None
    lines = shapely.linestrings(np.asarray(node, float)[np.asarray(edge)])
    poly = shapely.build_area(shapely.GeometryCollection(list(lines)))
    if poly.is_empty or poly.geom_type not in ("Polygon", "MultiPolygon"):
        return None
    nv = sum(len(r.coords) - 1 for g in getattr(poly, "geoms", [poly])
             for r in [g.exterior, *g.interiors])
    return poly if nv == len(np.unique(edge)) else None


def triangle_density(poly, hfun, max_points=4_000_000):
    """(x, estimated triangles) samples: a quadtree on the bounding box, a cell
    is split while hfun at its centre is below half its size."""
    import shapely
    shapely.prepare(poly)
    x0, y0, x1, y1 = poly.bounds
    cs = max(x1 - x0, y1 - y0) / 256.0
    gx = np.arange(x0 + cs / 2, x1 + cs / 2, cs)
    gy = np.arange(y0 + cs / 2, y1 + cs / 2, cs)
    X, Y = np.meshgrid(gx, gy)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    xs, ws = [], []
    for depth in range(12):
        pts = pts[shapely.dwithin(poly, shapely.points(pts), 0.71 * cs)]
        if len(pts) == 0:
            break
        h = _hval(hfun, pts)
        split = h < 0.5 * cs
        if depth == 11 or 4 * split.sum() > max_points:
            split[:] = False
        leaf = ~split & shapely.contains_xy(poly, pts[:, 0], pts[:, 1]) & np.isfinite(h)
        xs.append(pts[leaf, 0])
        ws.append(cs ** 2 / (np.sqrt(3) / 4 * h[leaf] ** 2))
        if not split.any():
            break
        q = cs / 4
        p = pts[split]
        pts = np.concatenate([p + [dx, dy] for dx in (-q, q) for dy in (-q, q)])
        cs /= 2
    if not xs:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(xs), np.concatenate(ws)


def _crossing_angle(edges, c):
    """Smallest angle (deg) between x = c and the boundary edges it crosses."""
    d0, d1 = edges[:, 0, 0] - c, edges[:, 1, 0] - c
    if np.any(np.abs(d0) < 1e-3):
        return 0.0
    x = edges[d0 * d1 < 0]
    if len(x) == 0:
        return 90.0
    dx, dy = np.abs(x[:, 1, 0] - x[:, 0, 0]), np.abs(x[:, 1, 1] - x[:, 0, 1])
    return float(np.degrees(np.arctan2(dx, dy)).min())


def _clearance(edges, prev, hv, c, fixed=None, hf=None):
    """Clearance of x = c in local sizes h, target 0.5: |x - c| / h for the
    outline vertices next to a crossing edge and the fixed points, half of it
    for the other outline vertices (a feature tip pointing at the cut needs a
    full h, or the triangles between them are flat and smood bends the
    coastline), and half the gap / h between crossings."""
    d0, d1 = edges[:, 0, 0] - c, edges[:, 1, 0] - c
    cross = d0 * d1 < 0
    ends = cross | cross[prev]
    nxt = np.empty_like(prev)
    nxt[prev] = np.arange(len(prev))
    near = ~ends & (ends[prev] | ends[nxt])
    far = ~ends & ~near
    r = np.abs(d0) / hv
    cl = min(float(r[near].min()) if near.any() else np.inf, 0.5 * float(r[far].min()) if far.any() else np.inf)
    if fixed is not None and len(fixed):
        cl = min(cl, float((np.abs(fixed[:, 0] - c) / hf).min()))
    x = edges[cross]
    if len(x) > 1:
        y = x[:, 0, 1] + (c - x[:, 0, 0]) * (x[:, 1, 1] - x[:, 0, 1]) / (x[:, 1, 0] - x[:, 0, 0])
        o = np.argsort(y)
        hc = hv[cross][o]
        cl = min(cl, float((np.diff(y[o]) / (2 * np.minimum(hc[1:], hc[:-1]))).min()))
    return cl


def balanced_cuts(res, x, w, n, hfun, fixed=None):
    """n-1 cut abscissas at equal cumulative weight, each nudged to cross the
    boundary at >= MIN_CROSS deg, keep outline vertices >= h/2 away, then to
    maximise its shortest piece inside res. A cut moves at most NUDGE and at
    most BALANCE of one strip's weight (BALANCE_MAX when no clean crossing
    is closer); ties go to the balanced position.
    Returns cuts, angles, clearances."""
    from shapely.geometry import LineString
    o = np.argsort(x)
    cum = np.cumsum(w[o])
    y0, y1 = res.bounds[1] - 1, res.bounds[3] + 1
    rings = [np.asarray(r.coords) for g in getattr(res, "geoms", [res]) for r in [g.exterior, *g.interiors]]
    edges = np.concatenate([np.stack([r[:-1], r[1:]], 1) for r in rings])
    hv = _hval(hfun, edges[:, 0])
    sizes = [len(r) - 1 for r in rings]
    prev = np.concatenate([s + np.roll(np.arange(m), 1) for s, m in zip(np.cumsum([0] + sizes[:-1]), sizes)])
    hf = _hval(hfun, fixed) if fixed is not None and len(fixed) else None
    xo = x[o]

    def at(frac):
        return xo[min(np.searchsorted(cum, frac * cum[-1]), len(xo) - 1)]

    c0s = np.array([at(k / n) for k in range(1, n)])
    mids = np.concatenate([[-np.inf], 0.5 * (c0s[1:] + c0s[:-1]), [np.inf]])
    cuts, angles, clears = [], [], []
    for i, c0 in enumerate(c0s):
        best, score, a, b = c0, (-1.0, -1.0, -1.0), 0.0, 0.0
        cand = c0 + np.linspace(-NUDGE, NUDGE, 241)
        for frac in (BALANCE, BALANCE_MAX):    # widen only when no clean crossing is near the balanced position
            lo, hi = at((i + 1 - frac) / n), at((i + 1 + frac) / n)
            win = cand[(cand > mids[i]) & (cand < mids[i + 1]) & (cand >= lo) & (cand <= hi)]
            win = win[np.argsort(np.abs(win - c0), kind="stable")]
            for c in np.append(c0, win):
                ang = _crossing_angle(edges, c)
                if min(ang, MIN_CROSS) < score[0]:
                    continue
                cl = _clearance(edges, prev, hv, c, fixed, hf)
                if (min(ang, MIN_CROSS), min(cl, 0.5)) < score[:2]:
                    continue
                seg = res.intersection(LineString([(c, y0), (c, y1)]))
                parts = [g for g in getattr(seg, "geoms", [seg]) if g.length > 0]
                sc = (min(ang, MIN_CROSS), min(cl, 0.5), min(g.length for g in parts) if parts else 0.0)
                if sc > score:
                    best, score, a, b = c, sc, ang, cl
            if score[:2] < (MIN_CROSS, 0.5) and len(win):   # the coarse grid misses narrow gaps
                fine = np.arange(max(win.min() - 25.0, lo), min(win.max() + 25.0, hi), 2.5)
                fine = fine[(fine > mids[i]) & (fine < mids[i + 1])]
                for c in fine[np.argsort(np.abs(fine - c0))]:
                    ang = _crossing_angle(edges, c)
                    if min(ang, MIN_CROSS) < score[0]:
                        continue
                    cl = _clearance(edges, prev, hv, c, fixed, hf)
                    sc = (min(ang, MIN_CROSS), min(cl, 0.5))
                    if sc > score[:2]:
                        best, score, a, b = c, sc + (0.0,), ang, cl
                        if sc == (MIN_CROSS, 0.5):
                            break
            if score[:2] >= (MIN_CROSS, 0.5):
                break
        cuts.append(best)
        angles.append(a)
        clears.append(b)
    o = np.argsort(cuts)
    return np.asarray(cuts)[o], np.asarray(angles)[o], np.asarray(clears)[o]


def _resample_segment(p, q, hfun):
    """Points from p to q (excluded) at hfun spacing, from the lower end."""
    flip = (p[1], p[0]) > (q[1], q[0])
    a, b = (q, p) if flip else (p, q)
    L = np.hypot(*(b - a))
    s = np.linspace(0, 1, max(int(L / 5), 50))
    h = _hval(hfun, a + s[:, None] * (b - a))
    cum = np.concatenate([[0], np.cumsum(0.5 * (1 / h[1:] + 1 / h[:-1]) * np.diff(s * L))])
    n = max(int(round(cum[-1])), 1)
    t = np.interp(np.linspace(0, cum[-1], n + 1), cum, s)
    pts = a + t[:, None] * (b - a)
    return (pts[::-1] if flip else pts)[:-1]


def _drop_near_junctions(r, cuts, hfun, tol=1e-6):
    """Drop outline vertices closer than h/2 to a cut/outline junction, unless
    the chord that replaces them would meet the cut at less than SNAP_MIN_ANGLE
    or cross the rest of the ring."""
    import shapely
    oncut = np.array([np.any(np.abs(cuts - x) < tol) for x in r[:, 0]])
    n, drop = len(r), np.zeros(len(r), bool)
    segs = shapely.linestrings(np.stack([r, np.roll(r, -1, axis=0)], 1))
    tree = shapely.STRtree(segs)

    def crosses(a, b, removed):
        """The chord r[a]-r[b] meets a kept ring segment elsewhere than at its ends."""
        chord = shapely.LineString([r[a], r[b]])
        ends = shapely.MultiPoint([r[a], r[b]]).buffer(tol)
        for e in tree.query(chord, predicate="intersects"):
            if e not in removed and not ends.contains(shapely.intersection(chord, segs[e])):
                return True
        return False

    for j in np.where(oncut)[0]:
        h = float(_hval(hfun, r[j][None])[0])
        for step in (1, -1):
            i = (j + step) % n
            while not oncut[i] and not drop[i] and np.hypot(*(r[i] - r[j])) < 0.5 * h and (~drop).sum() > 4:
                dx, dy = np.abs(r[(i + step) % n] - r[j])
                if dx > tol and np.degrees(np.arctan2(dx, dy)) < SNAP_MIN_ANGLE:
                    break
                k = (i + step) % n
                run = [(m if step == 1 else (m - 1) % n) for m in _between(j, k, step, n)]
                if crosses(j, k, set(run)):
                    break
                drop[i] = True
                i = (i + step) % n
    for run in np.split(np.arange(n), np.where(oncut)[0]):   # keep one vertex of a fully dropped run
        run = run[~oncut[run]]
        if len(run) and drop[run].all():
            dist = np.min(np.abs(r[run, 0][:, None] - cuts[None]), 1)
            drop[run[np.argmax(dist)]] = False
    return r[~drop]


def _between(j, k, step, n):
    """Ring indices from j to k (j included, k excluded) in direction step."""
    out, m = [], j
    while m != k:
        out.append(m)
        m = (m + step) % n
    return out


def _densify_ring(coords, cuts, hfun, tol=1e-6, drop=True):
    c = np.asarray(coords)[:-1]
    out = []
    for p, q in zip(c, np.roll(c, -1, axis=0)):
        on = np.any((np.abs(p[0] - cuts) < tol) & (np.abs(q[0] - cuts) < tol))
        out.append(_resample_segment(p, q, hfun) if on else p[None])
    return _drop_near_junctions(np.vstack(out), cuts, hfun, tol) if drop else np.vstack(out)


def _snap_mask(r, c, h, frac):
    """Vertices of the open ring r to move onto x = c. Candidates are closer
    than frac * h; in each run of consecutive candidates one stretch moves,
    the one whose end edges meet the cut at the widest angle (largest stretch
    on ties). A stretch is moved only if that angle is >= SNAP_MIN_ANGLE,
    unless the run holds a vertex closer than SNAP_FORCE * h: that gap to the
    cut (whose edges the strips may not split) is never meshed, so the stretch
    then always covers it."""
    k = len(r)
    d = np.abs(r[:, 0] - c)
    cand = (d > 0) & (d < frac * h)
    force = cand & (d < SNAP_FORCE * h)
    m = np.zeros(k, bool)
    if not cand.any() or cand.all():
        return m
    idx = (np.arange(k) + int(np.argmin(cand))) % k
    cc = cand[idx]
    i = 0
    while i < k:
        if not cc[i]:
            i += 1
            continue
        j = i
        while j < k and cc[j]:
            j += 1
        run = idx[i:j]

        def end_angle(p, q):
            return 90.0 if d[q] == 0 else float(np.degrees(np.arctan2(d[q], abs(r[q, 1] - r[p, 1]))))
        A = np.array([end_angle(p, (p - 1) % k) if a == 0 else end_angle(p, run[a - 1]) for a, p in enumerate(run)])
        B = np.array([end_angle(p, (p + 1) % k) if b == len(run) - 1 else end_angle(p, run[b + 1])
                      for b, p in enumerate(run)])
        a, b = np.meshgrid(np.arange(len(run)), np.arange(len(run)), indexing="ij")
        ok = a <= b
        f = np.where(force[run])[0]
        if len(f):
            ok &= (a <= f[0]) & (b >= f[-1])
        ang = np.minimum(A[a], B[b])
        sc = np.where(ok, np.minimum(ang, SNAP_MIN_ANGLE) * 1e6 + (b - a + 1) * 1e2 + ang * 1e-3, -np.inf)
        ia, ib = np.unravel_index(int(np.argmax(sc)), sc.shape)
        if len(f) or ang[ia, ib] >= SNAP_MIN_ANGLE:
            m[run[ia:ib + 1]] = True
        i = j
    return m


def snap_to_cuts(res, cuts, hfun, frac=SNAP):
    """Move outline vertices closer than frac * h to a cut onto it (x only),
    so the cut meets the outline at a vertex instead of a few metres from
    one. Which vertices move is chosen by :func:`_snap_mask` (no corner
    sharper than SNAP_MIN_ANGLE unless a vertex lies within SNAP_FORCE * h),
    and a cut whose snap would make the polygon invalid is left as is.
    Returns the polygon and the number of vertices moved."""
    from shapely.geometry import MultiPolygon, Polygon
    polys = list(getattr(res, "geoms", [res]))
    rings = [[np.asarray(r.coords) for r in [g.exterior, *g.interiors]] for g in polys]
    cuts = np.asarray(cuts, float)

    def build(rr):
        out = [Polygon(r[0], r[1:]) for r in rr]
        return out[0] if len(out) == 1 else MultiPolygon(out)

    moved = 0
    for c in cuts:
        new, n = [], 0
        for rr in rings:
            nr = []
            for r in rr:
                m = np.append(_snap_mask(r[:-1], c, _hval(hfun, r[:-1]), frac), False)
                m[-1] = m[0]
                r = r.copy()
                r[m, 0] = c
                n += int(m[:-1].sum())
                nr.append(r)
            new.append(nr)
        if n and build(new).is_valid:
            rings, moved = new, moved + n
    return (build(rings) if moved else res), moved


def split_strips(res, hfun, cuts):
    """[(k, [polygons of strip k])], interface edges resampled identically."""
    from shapely.geometry import Polygon, box
    x0, y0, x1, y1 = res.bounds
    xs = [x0 - 1] + list(cuts) + [x1 + 1]
    jobs = []
    for k in range(len(xs) - 1):
        part = res.intersection(box(xs[k], y0 - 1, xs[k + 1], y1 + 1))
        polys = []
        for g in getattr(part, "geoms", [part]):
            if g.geom_type != "Polygon" or g.area <= 0:
                continue
            p = Polygon(_densify_ring(g.exterior.coords, cuts, hfun),
                        [_densify_ring(r.coords, cuts, hfun) for r in g.interiors])
            if not p.is_valid:              # the junction chords made it cross itself
                p = Polygon(_densify_ring(g.exterior.coords, cuts, hfun, drop=False),
                            [_densify_ring(r.coords, cuts, hfun, drop=False) for r in g.interiors])
            polys.append(p)
        jobs.append((k, polys))
    return jobs


# ------------------------------------------------------------- mesh utils ---

def _edges(t):
    return np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)


def _submesh(sub):
    nodes, t = np.unique(sub, return_inverse=True)
    t = t.reshape(-1, 3)
    u, cnt = np.unique(_edges(t), axis=0, return_counts=True)
    return nodes, t, u[cnt == 1]


def merge(parts, tol=1e-6):
    """Concatenate (k, vert, tria) parts in k order, snapping nodes within tol."""
    from scipy.spatial import cKDTree
    verts, trias, off = [], [], 0
    for _, v, t in sorted(parts, key=lambda r: r[0]):
        verts.append(v)
        trias.append(t + off)
        off += len(v)
    v, t = np.vstack(verts), np.vstack(trias)
    rep = np.array([min(g) for g in cKDTree(v).query_ball_point(v, tol)])
    keep, inv = np.unique(rep, return_inverse=True)
    return v[keep], inv.ravel()[t], len(v) - len(keep)


def _compact(v, t):
    used = np.unique(t)
    remap = np.full(len(v), -1)
    remap[used] = np.arange(len(used))
    return v[used], remap[t]


def _area(v, t):
    return np.abs(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])) / 2


def _quality(v, t):
    a = _area(v, t)
    return 4 * np.sqrt(3) * a / sum(((v[t[:, (i + 1) % 3]] - v[t[:, i]]) ** 2).sum(1) for i in range(3))


def _size(v, t):
    return np.sqrt(4 * _area(v, t) / np.sqrt(3))


def unsplit_cuts(node0, vert, conn, cuts, tol=1e-6):
    """Outline of a refine(ref1='refine') pass without its cut-edge splits, so
    both sides of a cut keep the same interface nodes."""
    from scipy.spatial import cKDTree
    oncut = np.zeros(len(vert), bool)
    for x in cuts:
        oncut |= np.abs(vert[:, 0] - x) < tol
    orig = cKDTree(node0).query(vert)[0] < tol
    nbr = {}
    for a, b in conn:
        nbr.setdefault(a, set()).add(b)
        nbr.setdefault(b, set()).add(a)
    for n in [n for n in nbr if oncut[n] and not orig[n]]:
        a, b = nbr.pop(n)
        nbr[a].discard(n)
        nbr[b].discard(n)
        nbr[a].add(b)
        nbr[b].add(a)
    used = np.array(sorted(nbr))
    idx = np.full(len(vert), -1)
    idx[used] = np.arange(len(used))
    edge = np.array(sorted({(min(a, b), max(a, b)) for a in nbr for b in nbr[a]}))
    return vert[used], idx[edge]


def fix_tjunctions(vert, tria, cuts, tol=1e-6):
    """Split the triangle opposite each hanging node on a cut."""
    nsplit = 0
    while True:
        u, inv, cnt = np.unique(_edges(tria), axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        new, drop = [], set()
        for x in cuts:
            on = np.where(np.abs(vert[:, 0] - x) < tol)[0]
            bnd = np.where((cnt == 1) & np.isin(u[:, 0], on) & np.isin(u[:, 1], on))[0]
            yb = vert[np.unique(u[bnd]), 1]
            for i in bnd:
                p, q = u[i]
                lo, hi = sorted((vert[p, 1], vert[q, 1]))
                m = yb[(yb > lo + tol) & (yb < hi - tol)]
                if len(m) == 0:
                    continue
                n = on[np.argmin(np.abs(vert[on, 1] - m[np.argmin(np.abs(m - lo))]))]
                t = np.where(inv.reshape(3, -1).T == i)[0][0]
                if t in drop:
                    continue
                drop.add(t)
                new += [np.where(tria[t] == q, n, tria[t]), np.where(tria[t] == p, n, tria[t])]
        if not new:
            return vert, tria, nsplit
        keep = np.ones(len(tria), bool)
        keep[list(drop)] = False
        tria = np.vstack([tria[keep], new])
        nsplit += len(drop)


def _tri_keys(v, t):
    """Order-free triangle keys from vertex coordinates rounded to 1 mm."""
    p = np.round(v[t] * 1e3).astype(np.int64)
    k = np.sort(p[:, :, 0] * 4_000_000_000 + p[:, :, 1], axis=1)
    return np.array([hash(r.tobytes()) for r in k], np.int64)


def defect_counts(vert, tria, smalllink, qmin=0.5, cmax=0.49, ortho_check=True):
    """(triangles with q < qmin, links with |cos phi| > cmax, small flow links)."""
    nq = int((_quality(vert, tria) < qmin).sum())
    if not ortho_check:
        return nq, 0, 0
    import bluemesh2d.ortho_merge.orthogonalize as ortho
    from bluemesh2d.ortho_merge.geometry import build_edges_from_tria
    en, ef = build_edges_from_tria(tria)
    _, _, cs = ortho.compute_cosphi_abs_from_arrays(vert[:, 0], vert[:, 1], tria, en, ef, use_file_centers=False,
                                                    use_circumcenter_3d=True, jsferic=0)
    n, _ = ortho.compute_small_links_from_arrays(vert[:, 0], vert[:, 1], tria, en, ef,
                                                 removesmalllinkstrsh=smalllink,
                                                 edge_indices=np.arange(len(en)), jsferic=0)
    return nq, int((np.nan_to_num(np.asarray(cs, float)) > cmax).sum()), int(n)


def defects(vert, tria, smalllink, qmin=0.5, cmax=0.49, ortho_check=True):
    """Triangles with q < qmin, or (ortho_check) on an edge with |cos phi| >
    cmax or a small flow link."""
    bad = _quality(vert, tria) < qmin
    if not ortho_check:
        return bad
    import bluemesh2d.ortho_merge.orthogonalize as ortho
    from bluemesh2d.ortho_merge.geometry import build_edges_from_tria
    en, ef = build_edges_from_tria(tria)
    _, _, cs = ortho.compute_cosphi_abs_from_arrays(vert[:, 0], vert[:, 1], tria, en, ef, use_file_centers=False,
                                                    use_circumcenter_3d=True, jsferic=0)
    _, sm = ortho.compute_small_links_from_arrays(vert[:, 0], vert[:, 1], tria, en, ef,
                                                  removesmalllinkstrsh=smalllink,
                                                  edge_indices=np.arange(len(en)), jsferic=0)
    bad_e = np.nan_to_num(np.asarray(cs, float)) > cmax
    bad_e[np.asarray(sm, int)] = True
    f = ef[bad_e].ravel()
    bad[f[f >= 0]] = True
    return bad


# ---------------------------------------------------------------- workers ---

class _SlotFeedback:
    """Worker-side feedback: progress goes to this job's slot in _PROG."""

    def setProgress(self, f):
        if _PROG is not None:
            _PROG[_SLOT] = max(_PROG[_SLOT], float(f))


def _worker_progress(weights):
    return _StageProgress(_SlotFeedback(), 0.0, 1.0, weights)


def _tracked(func, item):
    global _SLOT
    _SLOT, job = item
    out = func(job)
    _SlotFeedback().setProgress(1.0)
    return out


def _worker_init(g=None, prog=None):
    global _PROG
    _PROG = prog
    if g is not None:
        _G.clear()
        _G.update(g)
    # a windowless worker (pythonw.exe) has no stdout/stderr to write to
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def _death_reason(code):
    """Plain-language cause of a worker's exit code (negative: killed by that signal)."""
    if code == -9:
        return ("was killed by the system (SIGKILL), most likely for lack of memory. "
                "Use fewer parallel processes, or 1 (serial)")
    if code == -11 or code == 3221225477:              # SIGSEGV / Windows 0xC0000005
        return ("crashed (memory access violation) inside a compiled library, not for lack of memory. "
                "Please report it; 1 (serial) avoids it")
    if code in (3221225725, 3221226505):               # Windows stack overflow / buffer overrun
        return f"crashed (exit code {code:#x}). Please report it; 1 (serial) avoids it"
    return f"stopped unexpectedly (exit code {code}). Use fewer parallel processes, or 1 (serial)"


def _pool_size(workers, weights, ctx, feedback, label, avail=None):
    """Processes to run at once: at most `workers`, and as many as the free
    memory holds (MEM_USE of it), each sized for the largest job."""
    from .feedback import _available_ram_bytes
    n = max(1, min(int(workers), len(weights)))
    avail = _available_ram_bytes() if avail is None else avail
    if avail is None or n == 1:
        return n
    if ctx.get_start_method() == "fork":
        per = WORKER_FORK_BYTES
    else:
        try:
            per = WORKER_SPAWN_BYTES + len(pickle.dumps(dict(_G)))
        except Exception:
            per = WORKER_SPAWN_BYTES
    per += WORKER_TRI_BYTES * float(max(weights))
    fit = int(MEM_USE * avail // per)
    if fit < n:
        feedback.pushWarning(f"{label}: {avail / 1e9:.1f} GB of free memory hold {max(fit, 1)} processes at a time "
                             f"(about {per / 1e9:.2f} GB each) instead of {n}.")
        n = max(fit, 1)
    return n


def _run_pool(func, jobs, workers, feedback, p0, p1, label, weights=None, on_result=None):
    """Map func over jobs in a worker pool, reporting progress between p0 and
    p1 and stopping (pool terminated) if the run is canceled. The workers get
    a copy of :data:`_G` (inherited when forked, pickled when spawned).

    Each job writes its fraction done to a shared array (see
    :class:`_SlotFeedback`); every POLL seconds the parent sums them, weighted
    by ``weights`` (default: equal), and checks for cancel."""
    out = []
    ctx = _context()
    w = np.ones(len(jobs)) if weights is None else np.maximum(np.asarray(weights, float), 1e-12)
    prog = ctx.RawArray("d", max(len(jobs), 1))
    bar = _StageProgress(feedback, p0, p1, {"all": 1.0})
    on_all = bar.stage("all")
    nproc = _pool_size(workers, [1.0] * max(len(jobs), 1) if weights is None else list(weights) or [1.0],
                       ctx, feedback, label)
    with ctx.Pool(nproc, initializer=_worker_init,
                  initargs=(dict(_G), prog)) as pool:
        it = pool.imap_unordered(functools.partial(_tracked, func), list(enumerate(jobs)), chunksize=1)
        procs = list(getattr(pool, "_pool", []))     # a worker that dies takes its job with it: never wait on it
        while len(out) < len(jobs):
            try:
                out.append(it.next(timeout=POLL))
                if on_result is not None:
                    on_result(out[-1], len(out), len(jobs))
            except mp.TimeoutError:
                pass
            on_all(float(np.dot(w, np.frombuffer(prog, dtype=float)[:len(jobs)])) / w.sum())
            _check(feedback)
            dead = [p.exitcode for p in procs if p.exitcode is not None]
            if dead and len(out) < len(jobs):
                raise RuntimeError(f"{label}: a worker process {_death_reason(dead[0])}.")
    feedback.pushInfo(f"{label}: {len(jobs)} jobs done")
    return out


def _smood_opts(extra=None):
    return {**_QUIET, **_G["smood_opts"], **(extra or {})}


def _mesh_strip(args):
    from bluemesh2d.refine import refine
    from bluemesh2d.smood import smood
    from bluemesh2d.smooth import smooth
    import shapely
    k, polys = args
    hfun, fixed_pts, cuts = _G["hfun"], _G["fixed"], _G["cuts"]
    verts, trias, off, notes = [], [], 0, []
    t = np.zeros(3)
    sink = io.StringIO()
    est = _G.get("strip_est", {}).get(k)
    weights = {"refine1": 0.5 * STRIP_WEIGHTS["refine"], "refine2": 0.5 * STRIP_WEIGHTS["refine"]}
    if _G["do_smooth"]:
        weights["smooth"] = STRIP_WEIGHTS["smooth"]
    if _G["do_smood"]:
        weights["smood"] = STRIP_WEIGHTS["smood"] * _G["strip_smood_iter"]
    area = sum(p.area for p in polys) or 1.0
    a_done = 0.0
    for poly in polys:
        f0, f1 = a_done / area, (a_done + poly.area) / area
        a_done += poly.area
        bar = _StageProgress(_SlotFeedback(), f0, f1, weights)
        e = est * poly.area / area if est else None

        def on_count(stage, e=e, bar=bar):
            cb = bar.stage(stage)
            return lambda n: cb(count_fraction(n, e))
        t0 = time.time()
        ring = [np.asarray(r.coords)[:-1] for r in [poly.exterior, *poly.interiors]]
        node = np.vstack(ring)
        s = np.cumsum([0] + [len(r) for r in ring])
        edge = np.vstack([np.column_stack([np.arange(a, b), np.roll(np.arange(a, b), -1)])
                          for a, b in zip(s[:-1], s[1:])])
        g = fixed_pts[shapely.contains_xy(poly, fixed_pts[:, 0], fixed_pts[:, 1])] if len(fixed_pts) else fixed_pts
        with contextlib.redirect_stdout(sink):
            v1, e1, _, _ = refine(node, edge, [np.arange(len(edge))],
                                  {"kind": _G["kind"], "ref1": "refine", **_QUIET,
                                   **({"progress": on_count("refine1")} if e else {})}, hfun)
            bar.done("refine1")
            node, edge = unsplit_cuts(node, v1, e1, cuts)
            vert, etri, tria, tnum = refine(np.vstack([node, g]) if len(g) else node, edge, [np.arange(len(edge))],
                                            {"kind": _G["kind"], "ref1": "preserve", **_QUIET,
                                             **({"progress": on_count("refine2")} if e else {})}, hfun)
            bar.done("refine2")
        t1 = time.time()
        if len(tria) == 0:
            notes.append(f"strip {k}: {poly.area:.0f} m2 piece gave no triangle")
            continue

        def pinned(v):
            on = np.zeros(len(v), bool)
            for x in cuts:
                on |= np.abs(v[:, 0] - x) < 1e-6
            return np.union1d(np.where(on)[0], _locate(v, g))

        if _G["do_smooth"]:
            try:
                with contextlib.redirect_stdout(sink):
                    vert, etri, tria, tnum = smooth(vert, etri, tria, tnum,
                                                    {**_QUIET, "progress": bar.stage("smooth")}, hfun,
                                                    fixed=pinned(vert))
            except ValueError as err:
                notes.append(f"strip {k}: smooth failed ({err})")
        t2 = time.time()
        if _G["do_smood"]:
            # triangles wider than half the strip cannot be fixed with the cut
            # nodes pinned (smood loops on them); the band pass redoes them
            lo = cuts[cuts <= poly.bounds[0] + 1e-6]
            hi = cuts[cuts >= poly.bounds[2] - 1e-6]
            width = (hi[0] if len(hi) else np.inf) - (lo[-1] if len(lo) else -np.inf)
            big = _size(vert, tria) > 0.5 * width
            try:
                with contextlib.redirect_stdout(sink):
                    if big.any():
                        nodes, ts, bnd = _submesh(tria[~big])
                        vs = vert[nodes]
                        fx = np.union1d(_locate(vs, vert[pinned(vert)]), _locate(vs, vert[np.unique(tria[big])]))
                        vs, _, ts, _ = smood(vs, bnd, ts, np.ones((len(ts), 1), int),
                                             _smood_opts({"iter": _G["strip_smood_iter"],
                                                          "progress": bar.stage("smood")}), fixed=fx)
                        nb, tb, _ = _submesh(tria[big])
                        vert, tria, _ = merge([(0, vs, ts), (1, vert[nb], tb)])
                    else:
                        vert, etri, tria, tnum = smood(vert, etri, tria, tnum,
                                                       _smood_opts({"iter": _G["strip_smood_iter"],
                                                                    "progress": bar.stage("smood")}),
                                                       fixed=pinned(vert))
            except (ValueError, RuntimeError) as err:
                notes.append(f"strip {k}: smood failed ({str(err)[:120]})")
        t += (t1 - t0, t2 - t1, time.time() - t2)
        verts.append(vert)
        trias.append(tria + off)
        off += len(vert)
    v = np.vstack(verts) if verts else np.empty((0, 2))
    tr = np.vstack(trias) if trias else np.empty((0, 3), int)
    return k, v, tr, t, notes


def _straight_outline_nodes(v, bnd, outline, keep):
    """Patch-border nodes that only split a straight piece of the domain
    outline: both their border edges are outline edges, in line."""
    deg = np.bincount(bnd.ravel(), minlength=len(v))
    on = np.zeros(len(v), int)
    np.add.at(on, bnd[outline].ravel(), 1)
    cand = np.where((deg == 2) & (on == 2))[0]
    cand = cand[~np.isin(cand, keep)]
    if len(cand) == 0:
        return cand
    nb = {}
    for a, b in bnd[outline]:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    out = []
    for n in cand:
        p, q = nb[n]
        d1, d2 = v[p] - v[n], v[q] - v[n]
        l1, l2 = np.hypot(*d1), np.hypot(*d2)
        if abs(d1[0] * d2[1] - d1[1] * d2[0]) <= 1e-9 * l1 * l2 and np.dot(d1, d2) < 0:
            out.append(n)
    return np.asarray(out, int)


def _coast():
    """Input outline rings (before snapping) as shapely lines, with a search tree."""
    if "_coast" not in _G:
        import shapely
        lines = [shapely.LineString(r) for r in _G.get("rings", [])]
        _G["_coast"] = (lines, shapely.STRtree(lines) if lines else None)
    return _G["_coast"]


def _coast_path(chain, hfun, closed=False):
    """Input outline vertices replacing the outline piece chain ((n, 2), end
    nodes included): those between the projections of its end nodes (both
    excluded), the way round that keeps closest to the piece; for a closed
    loop, the whole nearest ring. Vertices closer than 0.3 h to an end node
    are left out. None when the piece is not within 0.6 h of one ring."""
    import shapely
    lines, tree = _coast()
    if tree is None:
        return None
    h = _hval(hfun, chain)
    near = [set(tree.query(shapely.Point(p).buffer(0.6 * hh)).tolist()) for p, hh in zip(chain[[0, -1]], h[[0, -1]])]
    for i in sorted(near[0] & near[1]):
        ring = lines[i]
        if np.any(shapely.distance(shapely.points(chain), ring) > 0.6 * h):
            continue
        r = np.asarray(ring.coords)
        if closed:
            return _split_long(r, hfun)[:-1]
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(r, axis=0).T))])
        L = s[-1]
        rv, sv = r[:-1], s[:-1]
        pa, pb = chain[0], chain[-1]
        sa, sb = ring.project(shapely.Point(pa)), ring.project(shapely.Point(pb))
        best = None
        for u, span in (((sv - sa) % L, (sb - sa) % L), ((sa - sv) % L, (sa - sb) % L)):
            sel = np.where((u > 0) & (u < span))[0]
            pts = rv[sel[np.argsort(u[sel])]]
            path = shapely.LineString(np.vstack([pa, pts, pb]))
            dev = float(np.max(shapely.distance(shapely.points(chain), path)))
            if best is None or dev < best[0]:
                best = (dev, pts)
        if best[0] > 0.6 * h.max():
            continue
        pts = best[1]
        if len(pts):
            pts = pts[(np.hypot(*(pts - pa).T) > 0.3 * h[0]) & (np.hypot(*(pts - pb).T) > 0.3 * h[-1])]
        return _split_long(np.vstack([pa, pts, pb]), hfun)[1:-1]
    return None


def _split_long(path, hfun):
    """path ((n, 2), open) with each segment split in equal pieces of about h."""
    out = [path[:1]]
    s = np.linspace(0, 1, 9)[:, None]
    for p0, p1 in zip(path[:-1], path[1:]):
        L = np.hypot(*(p1 - p0))
        h = float(np.min(_hval(hfun, p0 + s * (p1 - p0))))
        m = max(1, int(np.ceil(L / h - 0.2)))
        out.append(p0 + (p1 - p0) * (np.arange(1, m + 1) / m)[:, None])
    return np.vstack(out)


def _check_pslg(node, edge, tol=1e-9):
    """Raise ValueError if the PSLG has (nearly) duplicate nodes or edges that
    cross or overlap: the triangle library does not check its input and
    crashes the process (segmentation fault) on them."""
    import shapely
    from scipy.spatial import cKDTree
    node, edge = np.asarray(node, float), np.asarray(edge, np.int64)
    scale = max(1.0, float(np.abs(node).max())) if len(node) else 1.0
    if cKDTree(node).query_pairs(tol * scale):
        raise ValueError("outline with duplicate vertices")
    ls = shapely.linestrings(node[edge])
    a, b = shapely.STRtree(ls).query(ls, predicate="intersects")
    m = a < b
    a, b = a[m], b[m]
    share = (edge[a, 0] == edge[b, 0]) | (edge[a, 0] == edge[b, 1]) | (edge[a, 1] == edge[b, 0]) | \
        (edge[a, 1] == edge[b, 1])
    if np.any(~share):
        raise ValueError("outline edges cross or touch")
    if np.any(shapely.get_type_id(shapely.intersection(ls[a], ls[b])) != 0):
        raise ValueError("outline edges overlap")


def _remesh(v, t, bnd, outline, keep, hfun, obstacles=None):
    """Triangulate the patch again inside its border. The patch's pieces of
    the domain outline are replaced by the input outline between the same end
    nodes (undoing the chords cut near the strip cuts), and kept as they are
    where that fails or would overlap the mesh around (obstacles: (m, 3, 2)
    triangles); kept pieces drop the nodes that only split a straight piece,
    which is split again for the size function. Other border nodes are kept.
    keep: local nodes that must stay (fixed points).
    Returns vert, tria, border edges."""
    import shapely
    from bluemesh2d.refine import refine
    drop = set(_straight_outline_nodes(v, bnd, outline, keep).tolist())
    keepset = set(np.asarray(keep, int).tolist())
    onb = {}
    for (a, b), o in zip(bnd.tolist(), outline):
        if o:
            onb.setdefault(a, []).append(b)
            onb.setdefault(b, []).append(a)
    deg = np.bincount(bnd.ravel(), minlength=len(v))
    ends = [n for n, m in onb.items() if len(m) == 1 or deg[n] != 2]
    chains, used = [], set()

    def walk(a, b):
        ch = [a, b]
        used.add((min(a, b), max(a, b)))
        while ch[-1] not in ends and ch[-1] != ch[0]:
            nx = [m for m in onb[ch[-1]] if (min(ch[-1], m), max(ch[-1], m)) not in used]
            if not nx:
                break
            used.add((min(ch[-1], nx[0]), max(ch[-1], nx[0])))
            ch.append(nx[0])
        return ch

    for a in ends:
        for b in onb[a]:
            if (min(a, b), max(a, b)) not in used:
                chains.append(walk(a, b))
    for a in list(onb):
        for b in onb[a]:
            if (min(a, b), max(a, b)) not in used:
                chains.append(walk(a, b))

    cand = [None] * len(chains)
    for i, ch in enumerate(chains):
        closed = ch[0] == ch[-1]
        if not keepset.intersection(ch[1:-1] if not closed else ch):
            c = _coast_path(v[ch], hfun, closed)
            if c is not None and (len(c) >= 3 or not closed):
                cand[i] = c
    ob = None
    if obstacles is not None and len(obstacles):
        ob = shapely.union_all(shapely.polygons(obstacles))

    def build(use):
        pts, idx, edges = [], {}, []

        def node(n):
            if n not in idx:
                idx[n] = len(pts)
                pts.append(v[n])
            return idx[n]

        def add_path(ids):
            edges.extend(zip(ids[:-1], ids[1:]))

        for (a, b), o in zip(bnd.tolist(), outline):
            if not o:
                edges.append((node(a), node(b)))
        for i, ch in enumerate(chains):
            if i in use:
                new = cand[i]
                if ch[0] == ch[-1]:
                    ids = [len(pts) + j for j in range(len(new))]
                    pts.extend(new)
                    add_path(ids + [ids[0]])
                else:
                    ids = [node(ch[0])] + [len(pts) + j for j in range(len(new))]
                    pts.extend(new)
                    add_path(ids + [node(ch[-1])])
                continue
            ids = [node(ch[0])]                  # keep the piece, re-splitting straight runs
            run = []
            for n in ch[1:]:
                if n in drop and n != ch[-1]:
                    run.append(n)
                    continue
                p0, p1 = np.asarray(pts[ids[-1]]), v[n]
                if run:
                    L = np.hypot(*(p1 - p0))
                    s = np.linspace(0, 1, 9)[:, None]
                    h = float(np.min(_hval(hfun, p0 + s * (p1 - p0))))
                    m = max(1, int(np.ceil(L / h - 0.2)))
                    for j in range(1, m):
                        pts.append(p0 + (p1 - p0) * j / m)
                        ids.append(len(pts) - 1)
                    run = []
                ids.append(node(n))
            add_path(ids)
        pv, pe = np.asarray(pts, float), np.asarray(edges, int)
        segs = shapely.linestrings(pv[pe])
        if not shapely.is_simple(shapely.multilinestrings(segs)):
            raise ValueError("new patch border crosses itself")
        nb = {}
        for a, b in pe.tolist():
            nb.setdefault(a, []).append(b)
            nb.setdefault(b, []).append(a)
        if any(len(m) != 2 for m in nb.values()):
            raise ValueError("patch border is not made of closed loops")
        region, seen = None, set()
        for s0 in nb:                           # even-odd: the loops' symmetric difference
            if s0 in seen:
                continue
            loop, prev, cur = [s0], None, s0
            seen.add(s0)
            while True:
                nx = nb[cur][0] if nb[cur][0] != prev else nb[cur][1]
                if nx == s0:
                    break
                loop.append(nx)
                seen.add(nx)
                prev, cur = cur, nx
            p = shapely.Polygon(pv[loop])
            region = p if region is None else region.symmetric_difference(p)
        area = float(region.area) if region is not None else 0.0
        if area <= 0:
            raise ValueError("new patch border encloses nothing")
        if use and ob is not None and region.intersection(ob).area > 1e-6 * area:
            raise ValueError("restored outline overlaps the mesh around the patch")
        for n in keep:
            node(n)
        return np.asarray(pts, float), pe, area

    use = {i for i, c in enumerate(cand) if c is not None}
    try:
        pv, pe, area = build(use)
    except ValueError:                      # restore the pieces one by one, keeping those that fit
        ok = set()
        for i in sorted(use):
            try:
                build(ok | {i})
                ok.add(i)
            except ValueError:
                pass
        use = ok
        pv, pe, area = build(use)
    restored = len(use)
    _check_pslg(pv, pe)
    with contextlib.redirect_stdout(io.StringIO()):
        vert, etri, tria, tnum = refine(pv, pe, [np.arange(len(pe))],
                                        {"kind": _G["kind"], "ref1": "preserve", **_QUIET}, hfun)
    if len(tria) == 0:
        raise ValueError("refine gave no triangle")
    if abs(_area(vert, tria).sum() - area) > 1e-6 * area:
        raise ValueError("re-meshed area does not match the new border")
    u, c = np.unique(_edges(tria), axis=0, return_counts=True)
    return vert, tria, u[c == 1], area, restored


def _score(v, t):
    """(defective triangles, -min quality): lower is better."""
    if len(t) == 0:
        return (0, 0.0)
    bad = defects(v, t, _G["smalllink"], cmax=_G["cmax"], ortho_check=_G["do_smood"])
    return (int(bad.sum()), -float(_quality(v, t).min()))


def _patch_job(args, remesh=False):
    """smooth on one patch (its border and the fixed points pinned), then
    smood on the patch plus its pinned ghost ring. With remesh, the patch is
    first triangulated again (see :func:`_remesh`).

    Of the input, the re-meshed, the smoothed and the smoothed+smood patch,
    the last one is kept whose patch + ghost ring has no more defective
    triangles than the best one before it, so a patch never gets worse."""
    from bluemesh2d.smood import smood
    from bluemesh2d.smooth import smooth
    k, sub, gh, oe, obs = args
    vert, fixed_pts, notes = _G["vert"], _G["fixed"], []
    sink = io.StringIO()
    nodes, t, bnd = _submesh(sub[~gh])
    v = vert[nodes]
    weights = {}
    if remesh:
        weights["refine"] = STAGE_WEIGHTS["refine"]
    if _G["do_smooth"]:
        weights["smooth"] = STAGE_WEIGHTS["smooth"]
    if _G["do_smood"]:
        weights["smood"] = STAGE_WEIGHTS["smood"]
    bar = _worker_progress(weights or {"none": 1.0})
    ghost = None
    if gh.any():
        gnodes, gt, _ = _submesh(sub[gh])
        ghost = (vert[gnodes], gt)

    def with_ghost(v, t):
        if ghost is None:
            return v, t
        vv, tt, _ = merge([(0, v, t), (1, *ghost)])
        return vv, tt

    def score(v, t):
        return _score(*with_ghost(v, t))

    a0 = _area(v, t).sum()
    best = (v, t, score(v, t), "input")
    last = "input"

    def offer(v, t, what):
        nonlocal best, last
        last = what
        s, b = score(v, t), best[2]
        if s[0] < b[0] or (s[0] == b[0] and (s[0] == 0 or s[1] <= b[1])):
            best = (v, t, s, what)

    t0 = time.time()
    if remesh:
        key = {n: i for i, n in enumerate(nodes)}
        ok = {(min(key[a], key[b]), max(key[a], key[b])) for a, b in oe.tolist()}
        outline = np.array([(min(a, b), max(a, b)) in ok for a, b in bnd.tolist()], bool)
        keep = _locate(v, fixed_pts)
        try:
            v1, t1_, b1, a1_, _ = _remesh(v, t, bnd, outline, keep, _G["hfun"], obs)
            v, t, bnd, a0 = v1, t1_, b1, a1_
            offer(v, t, "re-mesh")
        except (ValueError, RuntimeError, IndexError) as err:
            notes.append(f"patch {k}: re-mesh failed ({str(err)[:120]})")
        bar.done("refine")
    if _G["do_smooth"]:
        try:
            with contextlib.redirect_stdout(sink):
                v1, _, t1_, _ = smooth(v, bnd, t, np.ones((len(t), 1), int),
                                       {**_QUIET, "progress": bar.stage("smooth")}, _G["hfun"],
                                       fixed=np.union1d(np.unique(bnd), _locate(v, fixed_pts)))
            if abs(_area(v1, t1_).sum() - a0) > 1e-6 * a0:
                notes.append(f"patch {k}: smooth changed the area, not kept")
            else:
                v, t = v1, t1_
                offer(v, t, "smooth")
        except ValueError as err:
            notes.append(f"patch {k}: smooth failed ({err})")
    t1 = time.time()
    if _G["do_smood"]:
        vg, tg = with_ghost(v, t)
        _, _, bnd = _submesh(tg)
        fixed = np.union1d(np.union1d(np.unique(bnd.ravel()),
                                      _locate(vg, vert[np.unique(sub[gh])]) if ghost is not None
                                      else np.zeros(0, int)),
                           _locate(vg, fixed_pts))
        a1 = _area(vg, tg).sum()
        try:
            with contextlib.redirect_stdout(sink):
                v2, _, t2_, _ = smood(vg, bnd, tg, np.ones((len(tg), 1), int),
                                      _smood_opts({"progress": bar.stage("smood")}), fixed=fixed)
            da = _area(v2, t2_).sum() / a1 - 1
            if abs(da) > 1e-6:
                notes.append(f"patch {k}: smood changed the area by {da:.1e}, not kept")
            else:
                isg = np.zeros(len(t2_), bool)
                if ghost is not None:
                    gk = _tri_keys(vert, sub[gh])
                    k2 = _tri_keys(v2, t2_)
                    isg = np.isin(k2, gk)
                    if isg.sum() != len(gk) or len(np.unique(k2[isg])) != len(gk):
                        notes.append(f"patch {k}: smood changed the ghost ring, not kept")
                        isg = None
                if isg is not None:
                    offer(*_compact(v2, t2_[~isg]), "smood")
        except (ValueError, RuntimeError) as err:
            notes.append(f"patch {k}: smood failed ({str(err)[:120]})")
    if best[3] != last:
        notes.append(f"patch {k}: {best[3]} kept ({best[2][0]} defective triangles; {last} gave more "
                     "or a lower quality)")
    return k, best[0], best[1], (t1 - t0, time.time() - t1), notes


def _seam_job(args):
    return _patch_job(args, remesh=True)


def patch_pass(vert, tria, sel, workers, feedback, p0, p1, label, remesh=False):
    """Parallel smooth + smood on the selected triangles, one job per
    node-connected patch, each with its own pinned ghost ring; with remesh,
    each patch is triangulated again first (see :func:`_patch_job`)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    u, inv, cnt = np.unique(_edges(tria), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    sel = sel.copy()
    for _ in range(20):                   # no pinch node in a patch outline
        ue, ce = np.unique(inv.reshape(3, -1).T[sel].ravel(), return_counts=True)
        deg = np.bincount(u[ue[ce == 1]].ravel(), minlength=len(vert))
        pinch = np.where(deg > 2)[0]
        if len(pinch) == 0:
            break
        sel |= np.isin(tria, pinch).any(1)
    okey = u[cnt == 1, 0].astype(np.int64) * len(vert) + u[cnt == 1, 1]
    n, nv = len(tria), len(vert)
    ti = np.where(sel)[0]
    if len(ti) == 0:
        return vert, tria, 0, []
    M = coo_matrix((np.ones(3 * len(ti)), (np.repeat(ti, 3), n + tria[ti].ravel())), shape=(n + nv, n + nv))
    _, lab = connected_components(M, directed=False)
    o = np.argsort(lab[ti], kind="stable")
    groups = np.split(ti[o], np.where(np.diff(lab[ti][o]))[0] + 1)
    flat = tria.ravel()
    order = np.argsort(flat, kind="stable")
    ptr = np.searchsorted(flat[order], np.arange(nv + 1))

    def around(nodes):
        return np.unique(np.concatenate([order[ptr[a]:ptr[a + 1]] for a in nodes]) // 3)

    jobs = []
    for k, g in enumerate(groups):
        ring = np.setdiff1d(around(np.unique(tria[g])), g)
        for _ in range(5):
            sub = np.concatenate([g, ring])
            ue, ce = np.unique(_edges(tria[sub]), axis=0, return_counts=True)
            d = np.unique(ue[ce == 1].ravel(), return_counts=True)
            pinch = d[0][d[1] > 2]
            if len(pinch) == 0:
                break
            ring = np.setdiff1d(np.union1d(ring, around(pinch)), g)
        sub = np.concatenate([g, ring])
        oe, obs = np.zeros((0, 2), int), None
        if remesh:
            ge = np.unique(_edges(tria[g]), axis=0)
            oe = ge[np.isin(ge[:, 0].astype(np.int64) * len(vert) + ge[:, 1], okey)]
            near = np.zeros(n, bool)
            near[sub] = True
            near = _grow(tria, nv, near, 3)
            near[g] = False
            obs = vert[tria[near]]
        jobs.append((k, tria[sub], np.r_[np.zeros(len(g), bool), np.ones(len(ring), bool)], oe, obs))
    jobs.sort(key=lambda j: -len(j[1]))
    _G.update(vert=vert)
    res = _run_pool(_seam_job if remesh else _patch_job, jobs, workers, feedback, p0, p1, label, weights=[len(j[1]) for j in jobs])
    keep = np.ones(len(tria), bool)
    keep[sel] = False
    v, t, _ = merge([(0, vert, tria[keep])] + [(k + 1, vv, tt) for k, vv, tt, _, _ in res])
    v, t = _compact(v, t)
    return v, t, len(groups), [s for r in res for s in r[4]]


def _grow(tria, nv, sel, rings):
    for _ in range(rings):
        nd = np.zeros(nv, bool)
        nd[tria[sel].ravel()] = True
        sel = nd[tria].any(1)
    return sel


# ----------------------------------------------------------------- polish ---

_DIRS = np.array([(np.cos(x), np.sin(x)) for x in np.linspace(0, 2 * np.pi, 8, endpoint=False)])


def _signed_area(v, t):
    return np.cross(np.c_[v[t[:, 1]] - v[t[:, 0]], np.zeros(len(t))],
                    np.c_[v[t[:, 2]] - v[t[:, 0]], np.zeros(len(t))])[:, 2]


def _polish_moves(lv, lt, inner, free, slide, score, rounds=6):
    """Pattern search on the free nodes (straight-coast nodes slide along the
    coast): a move is kept if it lowers score and inverts no triangle."""
    best = score(lv, lt, inner)
    h = {a: np.mean(np.hypot(*(lv[lt[np.any(lt == a, 1)]].reshape(-1, 2) - lv[a]).T)) for a in free}
    for _ in range(rounds if free else 0):
        improved = False
        for a in free:
            for step in (0.3, 0.15, 0.07, 0.03):
                for dv in ([slide[a], -slide[a]] if a in slide else _DIRS):
                    old = lv[a].copy()
                    lv[a] = old + step * h[a] * np.asarray(dv)
                    s = score(lv, lt, inner) if (_signed_area(lv, lt) > 0).all() else (np.inf, 0.0)
                    if s < best:
                        best, improved = s, True
                    else:
                        lv[a] = old
        if not improved:
            break
    return lv, best


def polish(vert, tria, smalllink, cmax, pinned=None, ortho_check=True, feedback=None):
    """Last local fix of the defective triangles (q < 0.5, |cos phi| > cmax,
    small flow links), one at a time: the nodes around it move (pattern
    search), after an optional flip or collapse of one of its edges; the best
    option is kept only if it lowers (defective triangles, -min q) over the
    region it changes. Outline nodes only slide along a straight outline and
    pinned nodes stay, so the outline, the area and the fixed points are kept.
    At most 3 tries per defective triangle found first, plus 10.
    Returns vert, tria, the number of triangles fixed and of those left."""
    pin = np.zeros(len(vert), bool)
    if pinned is not None:
        pin[np.asarray(pinned, int)] = True
    v, t = vert.copy(), tria.copy()

    def score(lv, lt, inner):
        d = defects(lv, lt, smalllink, cmax=cmax, ortho_check=ortho_check)[inner]
        return (int(d.sum()), -float(_quality(lv, lt[inner]).min()))

    u, cnt = np.unique(_edges(t), axis=0, return_counts=True)
    ob = u[cnt == 1]                              # the outline never changes here
    bn = np.zeros(len(v), bool)
    bn[ob.ravel()] = True
    isbad = defects(v, t, smalllink, cmax=cmax, ortho_check=ortho_check)
    tried, n0, jobs = set(), int(isbad.sum()), 0
    while jobs < 3 * n0 + 10:
        bad = np.where(isbad)[0]
        keys = [tuple(np.round(np.sort(v[t[g]], 0).ravel(), 3)) for g in bad]
        todo = [(g, k) for g, k in zip(bad, keys) if k not in tried]
        if not todo:
            break
        g, k = todo[0]
        tried.add(k)
        jobs += 1
        if feedback is not None:
            _check(feedback)
        flat = t.ravel()
        order = np.argsort(flat, kind="stable")
        ptr = np.searchsorted(flat[order], np.arange(len(v) + 1))

        def ring(nodes):
            return np.unique(np.concatenate([order[ptr[a]:ptr[a + 1]] for a in nodes]) // 3)
        n1 = np.unique(t[ring(np.unique(t[g]))])
        t3 = ring(np.unique(t[ring(np.unique(t[ring(n1)]))]))
        t4 = ring(np.unique(t[t3]))               # scored on t3, whose edges are all inside t4
        nodes, lt, lb = _submesh(t[t4])
        lv = v[nodes].copy()
        neg = _signed_area(lv, lt) < 0
        lt[neg] = lt[neg][:, [0, 2, 1]]
        inner = np.isin(t4, t3)
        bkey = set(map(tuple, np.sort(lb, 1).tolist()))

        def L(a):
            return int(np.searchsorted(nodes, a))

        def valid(nt):
            if (_signed_area(lv, nt) <= 0).any():
                return False
            ue, ce = np.unique(_edges(nt), axis=0, return_counts=True)
            return not (ce > 2).any() and set(map(tuple, ue[ce == 1].tolist())) == bkey
        slide = {}
        for a in n1:
            if bn[a] and not pin[a]:
                nb = ob[(ob == a).any(1)].ravel()
                nb = nb[nb != a]
                if len(nb) == 2:
                    d1, d2 = v[a] - v[nb[0]], v[nb[1]] - v[a]
                    if abs(d1[0] * d2[1] - d1[1] * d2[0]) <= 1e-9 * np.hypot(*d1) * np.hypot(*d2) and d1 @ d2 > 0:
                        slide[L(a)] = d2 / np.hypot(*d2)
        free = [a for a in n1 if not pin[a] and (not bn[a] or L(a) in slide)]
        rows = np.arange(len(lt))
        options = [(lt, rows, [L(a) for a in free])]
        tri = t[g]
        for i in range(3):
            a, b = tri[i], tri[(i + 1) % 3]
            for x, y in ((a, b), (b, a)):                  # collapse x into y
                if not (pin[x] or bn[x]):
                    nt = lt.copy()
                    nt[nt == L(x)] = L(y)
                    keep = (nt[:, 0] != nt[:, 1]) & (nt[:, 1] != nt[:, 2]) & (nt[:, 0] != nt[:, 2])
                    if valid(nt[keep]):
                        options.append((nt[keep], rows[keep], [L(c) for c in free if c != x]))
            ta = np.where((lt == L(a)).any(1) & (lt == L(b)).any(1))[0]
            if len(ta) == 2:                               # flip a-b
                c1, c2 = (int(np.setdiff1d(lt[j], [L(a), L(b)])[0]) for j in ta)
                r0 = list(lt[ta[0]])
                fwd = r0[(r0.index(L(a)) + 1) % 3] == L(b)
                nt = lt.copy()
                nt[ta[0]], nt[ta[1]] = ([L(a), c2, c1], [L(b), c1, c2]) if fwd else ([L(a), c1, c2], [L(b), c2, c1])
                if valid(nt):
                    options.append((nt, rows, [L(c) for c in free]))
        best = (score(lv, lt, inner), None, None, None)
        for nt, rw, fr in options:
            v2, s = _polish_moves(lv.copy(), nt, inner[rw], fr, slide, score)
            if s < best[0]:
                best = (s, nt, v2, rw)
        if best[1] is not None:
            _, nt, v2, rw = best
            st = isbad[t4][rw]                     # the outer ring t4 - t3 is unchanged
            st[inner[rw]] = defects(v2, nt, smalllink, cmax=cmax, ortho_check=ortho_check)[inner[rw]]
            v[nodes] = v2
            keep = np.ones(len(t), bool)
            keep[t4] = False
            t = np.vstack([t[keep], nodes[nt]])
            isbad = np.r_[isbad[keep], st]
            tried.clear()
    v, t = _compact(v, t)
    left = int(defects(v, t, smalllink, cmax=cmax, ortho_check=ortho_check).sum())
    return v, t, max(0, n0 - left), left


# ------------------------------------------------------------------- main ---

def mesh_pslg_parallel(node, edge, hfun, workers, kind="delaunay", do_smooth=True, do_smood=False,
                       smood_opts=None, fixed_points=None, feedback=None, n_strips=None, auto=False,
                       band_width=20.0, band_wmax=2000.0, repair_rounds=3, strip_smood_iter=1):
    """Mesh a PSLG of closed rings in parallel strips (see module docstring).

    Returns ``(vert, tria)``, or ``None`` when the input does not suit the
    parallel mode (PSLG with open or branching constraints, or too few
    estimated triangles for two strips): the caller then meshes serially.
    With ``auto``, the strip count comes from :func:`auto_strips` (serial
    below :data:`AUTO_MIN_TRI` triangles).
    """
    import shapely
    from .feedback import _NullFeedback
    feedback = feedback or _NullFeedback()
    smood_opts = dict(smood_opts or {})
    from .ortho_merge.constants import DEFAULT_SMALLLINK_THRESHOLD
    smalllink = float(smood_opts.get("smalllink_threshold", DEFAULT_SMALLLINK_THRESHOLD))
    cmax = float(smood_opts.get("orthogonality_threshold", 0.48))
    t0 = time.time()

    res = pslg_polygon(node, edge)
    if res is None:
        feedback.pushWarning("Parallel meshing needs a boundary made of closed rings only; meshing serially.")
        return None
    x, w = triangle_density(res, hfun)
    est = float(w.sum())
    if auto and not n_strips:
        from .feedback import _available_ram_bytes
        n = auto_strips(est, workers, _available_ram_bytes())
        if n < 2:
            feedback.pushInfo(f"About {est:.0f} triangles expected, below {AUTO_MIN_TRI} where parallel meshing "
                              "gains little: meshing serially (set the processes above 1 to force it).")
            return None
    else:
        n = int(n_strips or workers)
    n = min(n, int(est // MIN_TRI_PER_STRIP))
    if n < 2:
        feedback.pushInfo(f"About {est:.0f} triangles expected: too few to split, meshing serially.")
        return None
    fixed = np.zeros((0, 2)) if fixed_points is None else np.asarray(fixed_points, float).reshape(-1, 2)
    fixed = fixed[shapely.contains_xy(res, fixed[:, 0], fixed[:, 1])] if len(fixed) else fixed
    cuts, angles, clears = balanced_cuts(res, x, w, n, hfun, fixed)
    feedback.pushInfo(f"Parallel meshing: about {est / 1e6:.2f} M triangles, {n} strips, {min(workers, n)} processes")
    if np.any(angles < MIN_CROSS) or np.any(clears < 0.5):
        feedback.pushInfo("Some cuts could not avoid the boundary features (angles "
                          f"{np.round(angles, 1).tolist()} deg, clearances {np.round(clears, 2).tolist()} h); "
                          "the repair pass will fix the triangles there.")
    _check(feedback)
    rings = [np.asarray(r.coords) for g in getattr(res, "geoms", [res]) for r in [g.exterior, *g.interiors]]
    res, nsnap = snap_to_cuts(res, cuts, hfun)
    if nsnap:
        feedback.pushInfo(f"{nsnap} outline vertices within {SNAP:g} h of a cut moved onto it")
    jobs = split_strips(res, hfun, cuts)
    jobs.sort(key=lambda j: -sum(p.area for p in j[1]))
    feedback.setProgress(10)
    if _context().get_start_method() != "fork":
        try:
            pickle.dumps(hfun)
        except Exception:
            feedback.pushWarning("This size function cannot be sent to worker processes on this system "
                                 "(only to forked ones, on Linux); meshing serially.")
            return None

    _G.clear()
    _G.update(rings=rings, hfun=hfun, fixed=fixed, cuts=cuts, kind=kind, do_smooth=do_smooth, do_smood=do_smood,
              smalllink=smalllink, cmax=cmax,
              smood_opts=smood_opts, strip_smood_iter=int(strip_smood_iter))
    edges_x = np.concatenate([[-np.inf], cuts, [np.inf]])
    strip_est = {k: float(w[(x >= edges_x[k]) & (x < edges_x[k + 1])].sum()) for k, _ in jobs}
    _G["strip_est"] = strip_est
    try:
        t1 = time.time()
        def strip_done(r, i, n):
            k, v, tr, tt, notes = r
            feedback.pushInfo(f"Strip {k} done ({i}/{n}): {len(tr)} triangles; refine {tt[0]:.0f} s, "
                              f"smooth {tt[1]:.0f} s, smood {tt[2]:.0f} s")
            for s in notes:
                feedback.pushWarning(s)

        results = _run_pool(_mesh_strip, jobs, workers, feedback, 10, 57, "Strips",
                            weights=[strip_est[k] for k, _ in jobs], on_result=strip_done)
        vert, tria, _ = merge([(k, v, t) for k, v, t, _, _ in results])
        feedback.setProgress(59)
        vert, tria, nsplit = fix_tjunctions(vert, tria, cuts)
        feedback.setProgress(60)
        feedback.pushInfo(f"Strips merged in {time.time() - t1:.0f} s: {len(vert)} nodes, {len(tria)} triangles"
                          + (f", {nsplit} hanging interface nodes fixed" if nsplit else ""))
        if not (do_smooth or do_smood):
            return vert, tria

        t1 = time.time()
        xc = vert[tria].mean(1)[:, 0]
        size = _size(vert, tria)
        gap = np.diff(np.concatenate([[-np.inf], cuts, [np.inf]]))
        gap = np.minimum(gap[:-1], gap[1:])
        dist = np.abs(xc[:, None] - cuts[None])
        near = np.argmin(dist, 1)
        sel = dist[np.arange(len(xc)), near] < np.minimum(np.minimum(band_width * size, band_wmax),
                                                          0.45 * gap[near])
        seam = dist[np.arange(len(xc)), near] < np.minimum(SEAM * size, 0.45 * gap[near])
        seam &= 2 * size < gap[near]
        vert, tria, nb, notes = patch_pass(vert, tria, seam, workers, feedback, 60, 70, "Seam re-mesh", remesh=True)
        for s in notes:
            feedback.pushInfo(s)
        feedback.pushInfo(f"Seams re-meshed: {nb} patches in {time.time() - t1:.0f} s, {len(tria)} triangles")
        t1 = time.time()
        xc = vert[tria].mean(1)[:, 0]
        size = _size(vert, tria)
        dist = np.abs(xc[:, None] - cuts[None])
        near = np.argmin(dist, 1)
        sel = dist[np.arange(len(xc)), near] < np.minimum(np.minimum(band_width * size, band_wmax),
                                                          0.45 * gap[near])
        sel &= 2 * size < gap[near]
        vert, tria, nb, notes = patch_pass(vert, tria, sel, workers, feedback, 70, 85, "Band pass")
        for s in notes:
            feedback.pushInfo(s)
        feedback.pushInfo(f"Band pass around the cuts: {nb} bands in {time.time() - t1:.0f} s")

        rounds = int(repair_rounds) + 1           # the last one re-meshes its patches
        for it in range(rounds):
            bad = defects(vert, tria, smalllink, cmax=cmax, ortho_check=do_smood)
            if not bad.any():
                break
            t1 = time.time()
            last = it == rounds - 1
            p0 = 85 + 10 * it / rounds
            vert, tria, nb, notes = patch_pass(vert, tria, _grow(tria, len(vert), bad, 8 if last else 4 * 2 ** it),
                                               workers, feedback, p0, p0 + 10 / rounds,
                                               "Re-mesh repair" if last else "Repair pass", remesh=last)
            for s in notes:
                feedback.pushInfo(s)
            feedback.pushInfo(f"{'Re-mesh repair' if last else f'Repair pass {it + 1}'}: {int(bad.sum())} "
                              f"defective triangles, {nb} patches in {time.time() - t1:.0f} s")
        if defects(vert, tria, smalllink, cmax=cmax, ortho_check=do_smood).any():
            t1 = time.time()
            vert, tria, nfix, nleft = polish(vert, tria, smalllink, cmax, _locate(vert, fixed), do_smood, feedback)
            feedback.pushInfo(f"Polish: {nfix} defective triangles fixed, {nleft} left, in {time.time() - t1:.0f} s")
        feedback.setProgress(99)
        nq, nc, ns = defect_counts(vert, tria, smalllink, cmax=cmax, ortho_check=do_smood)
        if nq or nc or ns:
            feedback.pushWarning(f"Left in the mesh: {nq} triangles with quality below 0.5"
                                 + (f", {nc} links with |cos phi| above {cmax:g}, {ns} small flow links"
                                    if do_smood else ""))
    finally:
        _G.clear()
    feedback.pushInfo(f"Parallel meshing done in {time.time() - t0:.0f} s: {len(vert)} nodes, {len(tria)} triangles")
    return vert, tria
