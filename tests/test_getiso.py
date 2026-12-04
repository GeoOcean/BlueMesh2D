import numpy as np
import pytest
from shapely.ops import unary_union

from bluemesh2d.geom_util.getiso import getiso_polygon


def _field(n=61, island=20, lake=8):
    x = np.arange(n) - n // 2
    X, Y = np.meshgrid(x, x)
    r = np.maximum(abs(X), abs(Y))
    z = np.full(X.shape, -1.0)
    if island:
        z[r < island] = 10.0
    if lake:
        z[r < lake] = -1.0
    return X.astype(float), Y.astype(float), z


def test_island_becomes_hole():
    X, Y, z = _field(lake=0)
    polys = getiso_polygon(X, Y, z, zmax=0.0)
    assert len(polys) == 1
    assert polys[0].is_valid
    assert len(polys[0].interiors) == 1


def test_lake_on_island_is_its_own_polygon():
    X, Y, z = _field()
    polys = getiso_polygon(X, Y, z, zmax=0.0)
    assert len(polys) == 2
    assert all(p.is_valid for p in polys)
    sea, lake = polys
    assert len(sea.interiors) == 1
    assert len(lake.interiors) == 0
    assert sea.intersection(lake).area == 0
    assert lake.within(type(sea)(sea.interiors[0]))


def test_nested_rings_alternate_with_depth():
    n = 101
    x = np.arange(n) - n // 2
    X, Y = np.meshgrid(x, x)
    r = np.maximum(abs(X), abs(Y))
    z = np.where((r // 10) % 2 == 0, -1.0, 10.0)
    polys = getiso_polygon(X.astype(float), Y.astype(float), z, zmax=0.0)
    assert all(p.is_valid for p in polys)
    assert sorted(len(p.interiors) for p in polys) == [0, 1, 1]
    union = unary_union(polys)
    assert sum(p.area for p in polys) == pytest.approx(union.area)


def test_no_region_returns_none():
    X, Y, z = _field()
    assert getiso_polygon(X, Y, z, zmax=-5.0) is None
