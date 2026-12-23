"""Stage 4: PSLG + hfun -> triangular mesh (refine / smooth / smood)."""
from __future__ import annotations

import contextlib

from .dependencies import smood_dependencies
from .feedback import (
    STAGE_WEIGHTS, _LogWriter, _NullFeedback, _StageProgress, _available_ram_bytes, _check,
    count_fraction,
)


def _warn_if_mesh_too_big(node, edge, hfuns, feedback):
    """Estimate the refined mesh size and warn when it looks RAM-risky.

    The expected triangle count is ``~(2/sqrt(3)) * integral(dA / h^2)``,
    evaluated by sampling `hfuns` on a coarse grid over the PSLG polygons.
    Estimation errors are fine here -- this only decides whether to warn
    and paces the progress bar. Returns the estimate, or None.
    """
    try:
        import numpy as np
        import shapely
        from shapely.ops import polygonize

        rings = polygonize(
            [((node[a][0], node[a][1]), (node[b][0], node[b][1]))
             for a, b in edge])
        area_geom = shapely.unary_union(list(rings))
        if area_geom.is_empty:
            return
        xmin, ymin, xmax, ymax = area_geom.bounds
        n = 128
        xs = np.linspace(xmin, xmax, n)
        ys = np.linspace(ymin, ymax, n)
        X, Y = np.meshgrid(xs, ys)
        xy = np.column_stack([X.ravel(), Y.ravel()])
        inside = shapely.contains_xy(area_geom, xy[:, 0], xy[:, 1])
        if not inside.any():
            return
        h = np.asarray(hfuns(xy[inside]), dtype=float)
        cell_area = area_geom.area / inside.sum()
        n_tria = 2.0 / np.sqrt(3.0) * cell_area * np.sum(1.0 / h ** 2)
        if n_tria > 500_000:
            msg = (f"The size function implies roughly {n_tria / 1e6:.1f} "
                   "million triangles; refinement may take a long time.")
            est_bytes = 1000.0 * n_tria  # ~1 kB per triangle during refine/smooth
            avail = _available_ram_bytes()
            if avail is not None and est_bytes > 0.5 * avail:
                msg += (f" Estimated memory ~{est_bytes / 1e9:.1f} GB of "
                        f"~{avail / 1e9:.1f} GB available -- QGIS may become "
                        "unresponsive or crash.")
            msg += (" Consider increasing Min element size or reducing the "
                    "domain.")
            feedback.pushWarning(msg)
        return n_tria
    except Exception:
        return None  # a failed estimate must never block the run


class MeshCriteriaError(RuntimeError):
    """The mesh breaks the D-Flow FM orthogonality / small-link criteria after smood."""


def check_smood_criteria(vert, tria, orthogonality_threshold=0.48, smalllink_threshold=None, lonlat=None):
    """Count the links that break the D-Flow FM criteria.

    Parameters
    ----------
    vert : ndarray of shape (N, 2)
        Node coordinates (working CRS, metres).
    tria : ndarray of shape (T, 3)
        Triangles (0-based).
    orthogonality_threshold : float, optional
        Largest admissible ``|cos phi|`` on a flow link. Default ``0.48``.
    smalllink_threshold : float, optional
        Small flow-link threshold (D-Flow FM ``removesmalllinkstrsh``);
        default :data:`~bluemesh2d.ortho_merge.constants.DEFAULT_SMALLLINK_THRESHOLD`.
    lonlat : callable, optional
        ``lonlat(vert) -> (N, 2)`` longitude/latitude of the nodes. When given,
        the criteria are evaluated on the sphere, as D-Flow FM does for a mesh
        written in geographic coordinates; otherwise in the working CRS.

    Returns
    -------
    n_cos : int
        Links with ``|cos phi|`` above the threshold.
    n_small : int
        Small flow links.
    max_cos : float
        Largest ``|cos phi|``.
    where : ndarray of shape (K, 2)
        Midpoints (working CRS) of the offending links.
    """
    import numpy as np
    from .ortho_merge import orthogonalize as ortho
    from .ortho_merge.constants import DEFAULT_SMALLLINK_THRESHOLD
    from .ortho_merge.geometry import build_edges_from_tria
    vert = np.asarray(vert, float)
    tria = np.asarray(tria, np.int64)
    if smalllink_threshold is None:
        smalllink_threshold = DEFAULT_SMALLLINK_THRESHOLD
    xy, js = (np.asarray(lonlat(vert), float).reshape(-1, 2), 1) if lonlat is not None else (vert, 0)
    en, ef = build_edges_from_tria(tria)
    _, _, cs = ortho.compute_cosphi_abs_from_arrays(xy[:, 0], xy[:, 1], tria, en, ef, use_file_centers=False,
                                                    use_circumcenter_3d=True, jsferic=js)
    cs = np.nan_to_num(np.asarray(cs, float))
    ns, small = ortho.compute_small_links_from_arrays(xy[:, 0], xy[:, 1], tria, en, ef,
                                                      removesmalllinkstrsh=float(smalllink_threshold),
                                                      edge_indices=np.arange(len(en)), jsferic=js)
    bad = np.union1d(np.where(cs > orthogonality_threshold)[0], small)
    where = vert[en[bad]].mean(1) if len(bad) else np.zeros((0, 2))
    return int((cs > orthogonality_threshold).sum()), int(ns), float(cs.max(initial=0.0)), where


# margins measured on a 10 deg wide Gulf of Mexico mesh (UTM vs sphere):
# |cos phi| up to +0.028, small-link ratio up to ~12 % stricter
SPHERE_COS_MARGIN = 0.03
SPHERE_SMALLLINK_FACTOR = 0.14 / 0.12


def geographic_criteria(work_crs, out_crs, orthogonality_threshold=0.48, smalllink_threshold=None):
    """``(smood_opts, final_check)`` for a mesh made in `work_crs` and written in `out_crs`.

    When `out_crs` is geographic, D-Flow FM evaluates the criteria on the
    sphere: smood then works to stricter targets (margins
    :data:`SPHERE_COS_MARGIN` and :data:`SPHERE_SMALLLINK_FACTOR`) and the
    final check is made on the sphere with the given limits. Otherwise
    ``({}, None)``: smood's own targets, checked in the working CRS.
    """
    import numpy as np
    import pyproj
    from .ortho_merge.constants import DEFAULT_SMALLLINK_THRESHOLD
    out_crs = pyproj.CRS.from_user_input(out_crs)
    if not out_crs.is_geographic:
        return {}, None
    small = DEFAULT_SMALLLINK_THRESHOLD if smalllink_threshold is None else float(smalllink_threshold)
    tf = pyproj.Transformer.from_crs(pyproj.CRS.from_user_input(work_crs), out_crs, always_xy=True)

    def lonlat(v):
        return np.column_stack(tf.transform(v[:, 0], v[:, 1]))

    return ({"orthogonality_threshold": orthogonality_threshold - SPHERE_COS_MARGIN,
             "smalllink_threshold": small * SPHERE_SMALLLINK_FACTOR},
            {"orthogonality_threshold": orthogonality_threshold, "smalllink_threshold": small, "lonlat": lonlat})


def _guard(vert, tria, smood_opts, final_check, feedback):
    """Raise MeshCriteriaError unless the smood mesh meets the criteria (see mesh_pslg)."""
    fc = dict(final_check or {})
    cmax = float(fc.get("orthogonality_threshold", smood_opts.get("orthogonality_threshold", 0.48)))
    small = fc.get("smalllink_threshold", smood_opts.get("smalllink_threshold"))
    lonlat = fc.get("lonlat")
    nc, ns, mc, where = check_smood_criteria(vert, tria, cmax, small, lonlat)
    on = "on the sphere" if lonlat is not None else "in the working CRS"
    if nc or ns:
        pts = ", ".join(f"({x:.0f}, {y:.0f})" for x, y in where[:5])
        raise MeshCriteriaError(
            f"The mesh breaks the orthogonality criteria {on}: {nc} links with |cos phi| above {cmax:g} "
            f"(max {mc:.4f}), {ns} small flow links; first at {pts} (working CRS). No mesh is returned. "
            "Make smood stricter than the target (a lower orthogonality_threshold and a higher "
            "smalllink_threshold in smood_opts) and mesh again.")
    feedback.pushInfo(f"Orthogonality checked {on}: max |cos phi| {mc:.4f} (limit {cmax:g}), no small flow link")


def _locate_fixed(vert, fixed_points, feedback, tol=1e-6):
    """Return indices in ``vert`` of each fixed point (nearest within tol)."""
    import numpy as np

    idx = []
    for p in np.asarray(fixed_points, dtype=float):
        d2 = np.sum((vert - p) ** 2, axis=1)
        j = int(np.argmin(d2))
        if d2[j] <= tol * tol:
            idx.append(j)
        else:
            feedback.pushWarning(
                f"Fixed point ({p[0]:.3f}, {p[1]:.3f}) not found in mesh "
                f"(nearest node {np.sqrt(d2[j]):.3g} m away); skipped.")
    return np.asarray(idx, dtype=int)


def mesh_pslg(node, edge, hfuns, kind="delaunay", do_smooth=True,
              do_smood=False, smood_merge_small_links=False,
              smood_recovery_merge=True, smood_recovery_merge_from=2,
              fixed_points=None, feedback=None, workers=1, smood_opts=None, final_check=None):
    """Refine a PSLG, then optionally smooth and/or smood it.

    Parameters
    ----------
    node : ndarray of shape (N, 2)
        PSLG node coordinates (working CRS).
    edge : ndarray of shape (E, 2)
        PSLG edges (0-based node indices).
    hfuns : callable
        Element-size function, ``hfuns(xy) -> h``.
    kind : {'delaunay', 'delfront'}, optional
        Refinement scheme passed to ``refine``. Default is ``'delaunay'``.
    do_smooth : bool, optional
        If ``True`` (default), run non-linear mesh optimisation (``smooth``)
        after refinement.
    do_smood : bool, optional
        If ``True``, additionally run orthogonalization (``smood``) after
        smoothing. Default is ``False``.
    smood_merge_small_links : bool, optional
        Enable the merge step inside smood's ortho-merge cycles (pairs of
        triangles whose circumcenters are too close are merged, then
        re-split). Use only when the default triangle-only smood cannot
        remove the remaining small flow links. Default is ``False``.
    smood_recovery_merge : bool, optional
        Merge only the elements smood's recovery cycles cannot fix, instead of
        failing with "mesh still violates dual criteria". Triangle-only
        recovery stagnates when the last small flow links sit on nodes it may
        not move (fixed points, boundary vertices); this lets the merge step
        clear exactly those. Default is ``True``.
    smood_recovery_merge_from : int, optional
        Recovery cycle the last-resort merge starts at, matching the
        ``recovery=N`` rows of smood's progress table: the default ``2`` gives
        the triangle-only pass two attempts first, ``0`` merges immediately.
        Ignored unless `smood_recovery_merge` is ``True``.
    fixed_points : ndarray of shape (K, 2), optional
        XY coordinates (working CRS) of points that must appear as mesh
        nodes at exactly these positions: they are inserted before
        refinement and pinned during smoothing and orthogonalization.
        Points outside the meshed domain or coincident with boundary
        nodes are ignored (with a warning).
    feedback : object or None, optional
        Feedback sink, see :func:`extract_water_polygon`.
    workers : int, optional
        Number of processes. ``1`` (default) runs the serial pipeline; ``-1``
        is automatic: serial for small meshes (below
        :data:`bluemesh2d.parallel.AUTO_MIN_TRI` estimated triangles),
        otherwise parallel with about one strip per
        :data:`~bluemesh2d.parallel.AUTO_TRI_PER_STRIP` triangles, up to all
        available CPU cores and the free memory. Above 1, the domain is meshed in parallel strips (see
        :mod:`bluemesh2d.parallel`); when no worker process can be started,
        the size function cannot be sent to spawned workers, the boundary is
        not made of closed rings or the mesh is too small to split, it falls
        back to the serial pipeline.
    smood_opts : dict, optional
        Extra smood options, e.g. ``orthogonality_threshold`` (default 0.48)
        and ``smalllink_threshold``: the targets smood works to.
    final_check : dict, optional
        Criteria the returned mesh must meet when `do_smood` is ``True``:
        ``orthogonality_threshold`` and ``smalllink_threshold`` (default: the
        smood targets) and ``lonlat``, a callable ``vert -> (N, 2)`` lon/lat,
        to check them on the sphere as D-Flow FM does for a mesh written in
        geographic coordinates. Set the smood targets stricter than these to
        leave a margin for the projection.

    Raises
    ------
    MeshCriteriaError
        With `do_smood`, when any link breaks the final criteria: no mesh is
        returned.

    Returns
    -------
    vert : ndarray of shape (M, 2)
        Mesh vertex coordinates (working CRS).
    tria : ndarray of shape (T, 3)
        Triangle connectivity (0-based vertex indices).
    """
    feedback = feedback or _NullFeedback()
    from bluemesh2d.refine import refine
    from bluemesh2d.smooth import smooth

    kind = str(kind).lower()
    if kind not in ("delaunay", "delfront"):
        raise ValueError("kind must be 'delaunay' or 'delfront'")

    import numpy as np

    if fixed_points is not None:
        fixed_points = np.asarray(fixed_points, dtype=float).reshape(-1, 2)
        if fixed_points.size:
            # drop fixed points (nearly) coincident with existing PSLG nodes:
            # a duplicate vertex would break the triangulation
            keep_fp = np.ones(fixed_points.shape[0], dtype=bool)
            for i, p in enumerate(fixed_points):
                if np.min(np.sum((node - p) ** 2, axis=1)) < 1e-6:
                    keep_fp[i] = False
                    feedback.pushWarning(
                        f"Fixed point ({p[0]:.3f}, {p[1]:.3f}) coincides with "
                        "a boundary node; skipped.")
            fixed_points = fixed_points[keep_fp]
        if fixed_points.size:
            feedback.pushInfo(f"Inserting {len(fixed_points)} fixed point(s)")
            node = np.vstack([node, fixed_points])
        else:
            fixed_points = None

    n_est = _warn_if_mesh_too_big(node, edge, hfuns, feedback)
    feedback.setProgress(5)

    smood_opts = dict(smood_opts or {})
    if smood_opts.get("preserve_merged_quads"):
        raise ValueError("mesh_pslg returns triangles only: preserve_merged_quads is not supported here")
    if smood_merge_small_links:
        smood_opts["merge_small_links"] = True
    if smood_recovery_merge:
        smood_opts["recovery_merge_small_links"] = True
        smood_opts["recovery_merge_from_iter"] = int(smood_recovery_merge_from)

    from bluemesh2d.parallel import resolve_workers
    auto = int(workers or 1) == -1
    workers = resolve_workers(workers)
    if workers > 1:
        from bluemesh2d.parallel import mesh_pslg_parallel, parallel_available
        if do_smood and smood_dependencies():
            raise RuntimeError(
                "smood (orthogonalization) requires: " + ", ".join(smood_dependencies())
                + ". Install it, or disable the smood option.")
        if not parallel_available():
            feedback.pushWarning("Parallel meshing found no Python interpreter to start worker processes "
                                 "with; meshing serially.")
        else:
            out = mesh_pslg_parallel(node, edge, hfuns, int(workers), kind=kind, do_smooth=do_smooth,
                                     do_smood=do_smood, smood_opts=smood_opts, fixed_points=fixed_points,
                                     feedback=feedback, auto=auto)
            if out is not None:
                vert, tria = out
                if fixed_points is not None:
                    _locate_fixed(vert, fixed_points, feedback)
                if do_smood:
                    _guard(vert, tria, smood_opts, final_check, feedback)
                return vert, tria

    weights = {"refine": STAGE_WEIGHTS["refine"]}
    if do_smooth:
        weights["smooth"] = STAGE_WEIGHTS["smooth"]
    if do_smood:
        weights["smood"] = STAGE_WEIGHTS["smood"]
    bar = _StageProgress(feedback, 5, 100, weights)
    ref_opts = {"kind": kind}
    if n_est:
        on_refine = bar.stage("refine")
        ref_opts["progress"] = lambda n: on_refine(count_fraction(n, n_est))

    feedback.pushInfo(f"Refining mesh ({len(node)} boundary nodes, kind={kind}) ...")
    with contextlib.redirect_stdout(_LogWriter(feedback)):
        vert, etri, tria, tnum = refine(node, edge, [], ref_opts, hfuns)
    _check(feedback)
    feedback.pushInfo(f"Refined: {len(vert)} nodes, {len(tria)} triangles")
    bar.done("refine")

    # refine never moves input nodes, so fixed points can be re-located by
    # coordinate after each stage (indices change with mesh compaction)
    fixed_idx = None
    if fixed_points is not None:
        fixed_idx = _locate_fixed(vert, fixed_points, feedback)
        # keep only the points actually present (e.g. outside the domain,
        # dropped by refine) so later stages don't re-warn about them
        fixed_points = vert[fixed_idx, :].copy()
        if fixed_points.size == 0:
            fixed_points = None
            fixed_idx = None

    if do_smooth:
        feedback.pushInfo("Smoothing mesh ...")
        with contextlib.redirect_stdout(_LogWriter(feedback)):
            vert, etri, tria, tnum = smooth(vert, etri, tria, tnum, {"progress": bar.stage("smooth")}, hfuns,
                                            fixed=fixed_idx)
        _check(feedback)
        if fixed_points is not None:
            fixed_idx = _locate_fixed(vert, fixed_points, feedback)
        bar.done("smooth")

    if do_smood:
        missing = smood_dependencies()
        if missing:
            raise RuntimeError(
                "smood (orthogonalization) requires: " + ", ".join(missing)
                + ". Install it, or disable the smood option.")
        feedback.pushInfo("Applying smood (orthogonalization) ...")
        from bluemesh2d.smood import smood
        if smood_merge_small_links:
            feedback.pushInfo("smood: small-link merging enabled")
        if smood_recovery_merge:
            feedback.pushInfo(
                "smood: recovery merging enabled (from recovery="
                f"{int(smood_recovery_merge_from)})")
        try:
            with contextlib.redirect_stdout(_LogWriter(feedback)):
                vert, etri, tria, tnum = smood(vert, etri, tria, tnum, {**smood_opts, "progress": bar.stage("smood")},
                                               fixed=fixed_idx)
        except ImportError as exc:
            raise RuntimeError(
                f"smood needs an optional package that is not installed: {exc}. "
                "Install it or disable the smood option.")
        _check(feedback)
        bar.done("smood")
        feedback.pushInfo(f"After smood: {len(vert)} nodes, {len(tria)} faces")
        _guard(vert, tria, smood_opts, final_check, feedback)

    return vert, tria


# UGRID fill values matching bluemesh2d.geomesh_util.grd_util
