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
SNAP = 0.25               # outline vertices closer than SNAP * h to a cut are moved onto it
MIN_CROSS = 40.0          # deg, > acos(0.8): refine treats sharper junctions as features
MIN_TRI_PER_STRIP = 20000
_QUIET = {"disp": np.inf}
_G = {}                   # shared job data, handed to each pool's workers at start-up
_PY_NAME = re.compile(r"^python(\d+(\.\d+)?)?w?(\.exe)?$", re.IGNORECASE)
_SPAWN_EXE = {}
_PROG = None              # worker side: shared array of per-job fractions done
_SLOT = 0                 # worker side: this job's index in _PROG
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
    """Drop outline vertices closer than h/2 to a cut/outline junction."""
    oncut = np.array([np.any(np.abs(cuts - x) < tol) for x in r[:, 0]])
    n, drop = len(r), np.zeros(len(r), bool)
    for j in np.where(oncut)[0]:
        h = float(_hval(hfun, r[j][None])[0])
        for step in (1, -1):
            i = (j + step) % n
            while not oncut[i] and not drop[i] and np.hypot(*(r[i] - r[j])) < 0.5 * h and (~drop).sum() > 4:
                drop[i] = True
                i = (i + step) % n
    for run in np.split(np.arange(n), np.where(oncut)[0]):   # keep one vertex of a fully dropped run
        run = run[~oncut[run]]
        if len(run) and drop[run].all():
            dist = np.min(np.abs(r[run, 0][:, None] - cuts[None]), 1)
            drop[run[np.argmax(dist)]] = False
    return r[~drop]


def _densify_ring(coords, cuts, hfun, tol=1e-6):
    c = np.asarray(coords)[:-1]
    out = []
    for p, q in zip(c, np.roll(c, -1, axis=0)):
        on = np.any((np.abs(p[0] - cuts) < tol) & (np.abs(q[0] - cuts) < tol))
        out.append(_resample_segment(p, q, hfun) if on else p[None])
    return _drop_near_junctions(np.vstack(out), cuts, hfun, tol)


def snap_to_cuts(res, cuts, hfun, frac=SNAP):
    """Move outline vertices closer than frac * h to a cut onto it (x only),
    so the cut meets the outline at a vertex instead of a few metres from
    one. A cut whose snap would make the polygon invalid is left as is.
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
                d = np.abs(r[:, 0] - c)
                m = (d > 0) & (d < frac * _hval(hfun, r))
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
        polys = [Polygon(_densify_ring(g.exterior.coords, cuts, hfun),
                         [_densify_ring(r.coords, cuts, hfun) for r in g.interiors])
                 for g in getattr(part, "geoms", [part]) if g.geom_type == "Polygon" and g.area > 0]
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
    with ctx.Pool(min(workers, max(len(jobs), 1)), initializer=_worker_init,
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
                raise RuntimeError(f"{label}: a worker process stopped unexpectedly (exit code {dead[0]}), "
                                   "most likely out of memory. Use fewer parallel processes, or 1 (serial).")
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
    weights = {"refine1": 0.5 * STAGE_WEIGHTS["refine"], "refine2": 0.5 * STAGE_WEIGHTS["refine"]}
    if _G["do_smooth"]:
        weights["smooth"] = STAGE_WEIGHTS["smooth"]
    if _G["do_smood"]:
        # the strips run fewer smood cycles than a serial run (default 4)
        weights["smood"] = STAGE_WEIGHTS["smood"] * min(1.0, _G["strip_smood_iter"] / 4.0)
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


def _patch_job(args):
    """smooth on one patch (its border and the fixed points pinned), then
    smood on the patch plus its pinned ghost ring."""
    from bluemesh2d.smood import smood
    from bluemesh2d.smooth import smooth
    k, sub, gh = args
    vert, fixed_pts, notes = _G["vert"], _G["fixed"], []
    sink = io.StringIO()
    nodes, t, bnd = _submesh(sub[~gh])
    v = vert[nodes]
    border = bnd[np.isin(nodes[bnd], _G["inner"]).all(1)]
    weights = {}
    if _G["do_smooth"]:
        weights["smooth"] = STAGE_WEIGHTS["smooth"]
    if _G["do_smood"]:
        weights["smood"] = STAGE_WEIGHTS["smood"]
    bar = _worker_progress(weights or {"none": 1.0})
    t0 = time.time()
    if _G["do_smooth"]:
        a0 = _area(v, t).sum()
        try:
            with contextlib.redirect_stdout(sink):
                v1, _, t1_, _ = smooth(v, bnd, t, np.ones((len(t), 1), int),
                                       {**_QUIET, "progress": bar.stage("smooth")}, _G["hfun"],
                                       fixed=np.union1d(border.ravel(), _locate(v, fixed_pts)))
            if abs(_area(v1, t1_).sum() - a0) > 1e-6 * a0:
                notes.append(f"patch {k}: smooth changed the area, patch kept as is")
            else:
                v, t = v1, t1_
        except ValueError as err:
            notes.append(f"patch {k}: smooth failed ({err})")
    t1 = time.time()
    vc, tc = v, t
    if _G["do_smood"]:
        if gh.any():
            gnodes, gt, _ = _submesh(sub[gh])
            v, t, _ = merge([(0, v, t), (1, vert[gnodes], gt)])
        _, _, bnd = _submesh(t)
        fixed = np.union1d(np.union1d(np.unique(bnd.ravel()), _locate(v, vert[np.unique(sub[gh])])),
                           _locate(v, fixed_pts))
        a1 = _area(v, t).sum()
        try:
            with contextlib.redirect_stdout(sink):
                v2, _, t2_, _ = smood(v, bnd, t, np.ones((len(t), 1), int),
                                      _smood_opts({"progress": bar.stage("smood")}), fixed=fixed)
            da = _area(v2, t2_).sum() / a1 - 1
            if abs(da) > 1e-6:
                notes.append(f"patch {k}: smood changed the area by {da:.1e}, smooth result kept")
            elif _quality(v2, t2_).min() < 0.5 * _quality(v, t).min():
                notes.append(f"patch {k}: smood lowered the min quality, smooth result kept")
            else:
                gk = _tri_keys(vert, sub[gh])
                k2 = _tri_keys(v2, t2_)
                isg = np.isin(k2, gk)
                if isg.sum() != len(gk) or len(np.unique(k2[isg])) != len(gk):
                    notes.append(f"patch {k}: smood changed the ghost ring, smooth result kept")
                else:
                    vc, tc = v2, t2_[~isg]
        except (ValueError, RuntimeError) as err:
            notes.append(f"patch {k}: smood failed ({str(err)[:120]})")
    return k, vc, tc, (t1 - t0, time.time() - t1), notes


def patch_pass(vert, tria, sel, workers, feedback, p0, p1, label):
    """Parallel smooth + smood on the selected triangles, one job per
    node-connected patch, each with its own pinned ghost ring."""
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
    inner = np.setdiff1d(np.arange(len(vert)), u[cnt == 1].ravel())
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
        jobs.append((k, tria[sub], np.r_[np.zeros(len(g), bool), np.ones(len(ring), bool)]))
    jobs.sort(key=lambda j: -len(j[1]))
    _G.update(vert=vert, inner=inner)
    res = _run_pool(_patch_job, jobs, workers, feedback, p0, p1, label, weights=[len(j[1]) for j in jobs])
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


# ------------------------------------------------------------------- main ---

def mesh_pslg_parallel(node, edge, hfun, workers, kind="delaunay", do_smooth=True, do_smood=False,
                       smood_opts=None, fixed_points=None, feedback=None, n_strips=None,
                       band_width=20.0, band_wmax=2000.0, repair_rounds=3, strip_smood_iter=1):
    """Mesh a PSLG of closed rings in parallel strips (see module docstring).

    Returns ``(vert, tria)``, or ``None`` when the input does not suit the
    parallel mode (PSLG with open or branching constraints, or too few
    estimated triangles for two strips): the caller then meshes serially.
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
    _G.update(hfun=hfun, fixed=fixed, cuts=cuts, kind=kind, do_smooth=do_smooth, do_smood=do_smood,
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

        results = _run_pool(_mesh_strip, jobs, workers, feedback, 10, 60, "Strips",
                            weights=[strip_est[k] for k, _ in jobs], on_result=strip_done)
        vert, tria, _ = merge([(k, v, t) for k, v, t, _, _ in results])
        vert, tria, nsplit = fix_tjunctions(vert, tria, cuts)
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
        sel &= 2 * size < gap[near]
        vert, tria, nb, notes = patch_pass(vert, tria, sel, workers, feedback, 60, 85, "Band pass")
        for s in notes:
            feedback.pushInfo(s)
        feedback.pushInfo(f"Band pass around the cuts: {nb} bands in {time.time() - t1:.0f} s")

        for it in range(int(repair_rounds)):
            bad = defects(vert, tria, smalllink, cmax=cmax, ortho_check=do_smood)
            if not bad.any():
                break
            t1 = time.time()
            p0 = 85 + 10 * it / repair_rounds
            vert, tria, nb, notes = patch_pass(vert, tria, _grow(tria, len(vert), bad, 4 * 2 ** it), workers, feedback,
                                               p0, p0 + 10 / repair_rounds, "Repair pass")
            for s in notes:
                feedback.pushInfo(s)
            feedback.pushInfo(f"Repair pass {it + 1}: {int(bad.sum())} defective triangles, {nb} patches "
                              f"in {time.time() - t1:.0f} s")
        bad = defects(vert, tria, smalllink, cmax=cmax, ortho_check=do_smood)
        if bad.any():
            feedback.pushWarning(f"{int(bad.sum())} triangles still below the quality/orthogonality limits")
    finally:
        _G.clear()
    feedback.pushInfo(f"Parallel meshing done in {time.time() - t0:.0f} s: {len(vert)} nodes, {len(tria)} triangles")
    return vert, tria
