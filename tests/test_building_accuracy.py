#!/usr/bin/env python3
"""
Unit tests of tools/building_accuracy.py's rules on synthetic squares: the IoU >= 0.5 match, 4-connectivity, the
window edge, size classes, pixel IoU, merging overlapping outlines, and the bootstrap. No project data needed.

    python tests/test_building_accuracy.py        (or: python -m pytest tests)
"""
import os
import sys
import tempfile

import geopandas as gpd
import numpy as np
import rasterio.transform
from shapely.geometry import box

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import building_accuracy as A  # noqa: E402

CRS = "EPSG:3011"
WINDOW = box(0, 0, 200, 200)
ONE_BLOCK = [("w", WINDOW)]
PIXEL = 1.0      # metres; the synthetic rasters' pixel side


def reference(*polys):
    """A Reference from polygons, through a GeoPackage as the scorer reads it."""
    d = tempfile.mkdtemp()
    path = os.path.join(d, "ref.gpkg")
    gpd.GeoDataFrame(geometry=list(polys), crs=CRS).to_file(path, driver="GPKG")
    return A.Reference(path)


def raster(*squares, side=200):
    """Probability 0.9 inside each (x0, y0, x1, y1) square, 0.1 elsewhere, on a 1 m grid with origin (0, side)."""
    prob = np.full((side, side), 0.1, dtype="float32")
    for x0, y0, x1, y1 in squares:
        prob[side - y1:side - y0, x0:x1] = 0.9
    return prob, rasterio.transform.from_origin(0, side, PIXEL, PIXEL)


def score(ref, *squares):
    objs, region, union = A.raster_objects(*raster(*squares))
    objects, areas, ignored = A.score_window(objs, region, ref, [("w", region)], union)
    kinds = [k for _, k, _ in objects]
    return {k: kinds.count(k) for k in A.KINDS}, areas, ignored, objects


def test_match_at_iou_half():
    ref = reference(box(100, 100, 110, 110))
    hit, _, _, _ = score(ref, (102, 100, 112, 110))     # IoU 80 / 120 = 0.67
    assert hit == {"tp": 1, "fp": 0, "fn": 0}, hit
    miss, _, _, _ = score(ref, (104, 100, 114, 110))    # IoU 60 / 140 = 0.43
    assert miss == {"tp": 0, "fp": 1, "fn": 1}, miss


def test_four_connectivity():
    prob, tf = raster((10, 10, 12, 12), (12, 12, 14, 14))     # touch only at a corner
    objs, _, _ = A.raster_objects(prob, tf)
    assert len(objs) == 2, len(objs)
    prob, tf = raster((10, 10, 12, 12), (12, 10, 14, 12))     # share an edge
    objs, _, _ = A.raster_objects(prob, tf)
    assert len(objs) == 1, len(objs)


def test_window_edge():
    # mostly outside the window: belongs to the neighbour, not scored here; a prediction on it is ignored
    ref = reference(box(195, 50, 215, 60))
    got, _, ignored, _ = score(ref, (195, 50, 200, 60))
    assert got == {"tp": 0, "fp": 0, "fn": 0} and ignored == 1, (got, ignored)
    # mostly inside: scored on its part inside the window (IoU 1 with a prediction filling that part)
    ref = reference(box(185, 50, 205, 60))
    got, _, ignored, _ = score(ref, (185, 50, 200, 60))
    assert got == {"tp": 1, "fp": 0, "fn": 0} and ignored == 0, (got, ignored)


def test_size_classes():
    ref = reference(box(10, 10, 20, 20), box(100, 100, 104, 105))   # 100 m2 found; 20 m2 missed
    _, _, _, objects = score(ref, (10, 10, 20, 20), (50, 50, 52, 55))  # plus a 10 m2 false alarm
    got = sorted((k, A.SIZE_NAMES[s]) for _, k, s in objects)
    assert got == [("fn", "15-50"), ("fp", "<15"), ("tp", ">=50")], got


def test_pixel_iou():
    ref = reference(box(10, 10, 20, 20))
    _, areas, _, _ = score(ref, (10, 10, 20, 20), (50, 50, 55, 55))   # 100 on target, 25 beside
    inter, union = areas["w"]
    assert abs(inter - 100) < 1e-6 and abs(union - 125) < 1e-6, (inter, union)


def test_merge_outlines():
    merged = A.merge_outlines([box(0, 0, 10, 10), box(2, 2, 8, 8), box(50, 50, 60, 60)])
    assert len(merged) == 2, len(merged)
    assert sorted(round(g.area) for g in merged) == [100, 100]
    apart = A.merge_outlines([box(0, 0, 10, 10), box(9, 0, 19, 10)])   # overlap 10 m2 of 100: separate
    assert len(apart) == 2, len(apart)


def test_polygonal_drops_lines_and_points():
    touching = box(0, 0, 10, 10).intersection(box(10, 0, 20, 10).union(box(5, 5, 8, 8)))   # a square and a line
    assert touching.geom_type == "GeometryCollection", touching.geom_type
    clean = A.polygonal(touching)
    assert clean.geom_type == "Polygon" and abs(clean.area - 9) < 1e-9, clean
    assert A.polygonal(box(10, 0, 20, 10).intersection(box(0, 0, 10, 10))).is_empty    # a shared edge only


def test_bootstrap_identical_blocks():
    counts = np.zeros((10, len(A.SIZE_NAMES) + 1, 3))
    counts[:, :, 0], counts[:, :, 1], counts[:, :, 2] = 3, 1, 2     # every block: tp 3, fp 1, fn 2
    areas = np.tile([[30.0, 50.0]], (10, 1))
    (plo, phi), (rlo, rhi), (flo, fhi), (ilo, ihi) = A.bootstrap(counts, areas, np.random.default_rng(0))
    assert np.allclose(plo, 0.75) and np.allclose(phi, 0.75), (plo, phi)
    assert np.allclose(rlo, 0.6) and np.allclose(rhi, 0.6), (rlo, rhi)
    assert np.allclose(flo, 6 / 9) and np.allclose(ihi, 0.6), (flo, ihi)


def test_window_gets_a_block_per_object():
    region = box(0, 0, 500, 500)
    blocks = A.block_grid(region)
    assert len(blocks) == 4 and abs(sum(b.area for _, b in blocks) - region.area) < 1e-6
    ref = reference(box(10, 10, 20, 20), box(300, 300, 310, 310))
    objects, areas, _ = A.score_window(np.array([box(10, 10, 20, 20)], dtype=object), region, ref, blocks)
    assert sorted(b for b, _, _ in objects) == ["0_0", "250_250"], objects
    assert set(areas) == {k for k, _ in blocks}


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
