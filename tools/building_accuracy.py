#!/usr/bin/env python3
"""
building_accuracy.py -- object- and pixel-level accuracy of building outlines against reference footprints, per
building-size class, with 95 % bootstrap intervals and a chance baseline.

Each run in a runs file (JSON, e.g. results/haninge/runs.json) is one of:
  kind "tiles"  a folder of probability GeoTIFFs, one per map tile, each tagged RS_split = train | val | test from the
                model's own checkpoint. Only the tiles tagged `test` are scored: the model never trained or tuned on them.
  kind "area"   predicted building outlines (a GeoPackage, `outlines`) or a probability folder (`rasters`), scored
                inside a named area (`area`, a GeoPackage) cut to the held-out tiles of `test_tiles_of`.
All are scored against one GeoPackage of reference building polygons (the runs file's `reference`).

    python tools/building_accuracy.py --runs results/haninge/runs.json --data-root <folder the runs' paths are under>
        --out results/haninge/accuracy.csv

THE RULES (docs/results.md quotes them)
  Predicted object  pixels with probability > THRESHOLD that share an edge (4-connectivity) form one object; every
                    object counts, however small (no size floor). Outlines (kind "area" with `outlines`) are objects as
                    given, except that outlines overlapping by at least MERGE_OVERLAP of the smaller one are merged
                    (a tiled model sees one building in several overlapping chips).
  Match             predicted object and reference polygon match when IoU >= MATCH_IOU, IoU = area of intersection /
                    area of union, computed on polygons (prediction pixels as squares, the reference as surveyed);
                    one-to-one, highest IoU first. A merged blob over two buildings matches neither when neither
                    reaches MATCH_IOU.
  Window edge       a reference polygon belongs to the window (tile or area) that holds its representative point and is
                    scored on its part inside the window. A prediction that overlaps no reference of its own window but
                    one of another window is ignored, neither right nor wrong.
  Size class        a hit (TP) and a miss (FN) by the reference polygon's whole area; a false alarm (FP) by the predicted
                    object's area.
  Pixel IoU         area of predicted building pixels on reference footprints / area covered by either, summed over
                    the windows, against every reference polygon in the window.
  Interval          percentile bootstrap, BOOT draws of whole blocks with replacement: a tile, or BLOCK_M squares inside
                    an area. Buildings in one block share ground, light and roofing, so they are not independent draws.
  Chance baseline   the same predictions moved onto other ground and scored the same way, NULL_DRAWS times: a tile's
                    onto another held-out tile (no tile onto itself); an area's by a random shift of NULL_SHIFT_M.

FAILURE CONDITIONS
  - The reference is the truth: its own errors (a building missing from the register, an outline drawn at ground level
    while the photo shows the roof displaced) count against the model.
  - A tile without the RS_split tag stops the run: the split cannot be taken on trust from a file name.
  - A probability raster must be in the reference's CRS (asserted); nothing is reprojected.
"""
import argparse
import csv
import glob
import json
import os
import time

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.features import shapes
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import box, shape

THRESHOLD = 0.5        # probability cut; strict '>', the cut the models' own training IoU was read at
MATCH_IOU = 0.5        # the object rule; the same cut as SpaceNet (Van Etten, Lindenbaum & Bacastow 2018,
                       # "SpaceNet: A Remote Sensing Dataset and Challenge Series", arXiv:1807.01232)
SIZE_EDGES = (0.0, 15.0, 50.0, np.inf)     # m2. 15 m2: a friggebod; attefallshus up to 30 m2 fall in 15-50
SIZE_NAMES = ("<15", "15-50", ">=50")
ALL = "all"
SPLIT_TAG, HELD_OUT = "RS_split", "test"
MERGE_OVERLAP = 0.5    # outlines overlapping by this share of the smaller are one object
BLOCK_M = 250.0        # bootstrap block side inside an area (16 blocks per km2)
BOOT = 2000            # bootstrap draws
NULL_DRAWS = 20        # chance-baseline draws
NULL_SHIFT_M = (100.0, 400.0)   # area baseline: shift length, uniform in this range, random direction
SEED = 20261211        # one seed for every random draw, so a rerun gives the same intervals
CI = (2.5, 97.5)       # percentiles of a 95 % interval
CSV_DECIMALS = 6       # stored precision: a page rounding to 0.1 % must not round an already rounded number
KINDS = ("tp", "fp", "fn")
POLYGON_TYPES = (3, 6)  # shapely geometry type ids of Polygon and MultiPolygon
CSV_FIELDS = ["run", "model", "imagery", "gsd_m", "unit", "n_units", "area_km2", "size_class", "n_reference", "tp",
              "fp", "fn", "ignored", "precision", "precision_lo", "precision_hi", "recall", "recall_lo", "recall_hi",
              "f1", "f1_lo", "f1_hi", "pixel_iou", "pixel_iou_lo", "pixel_iou_hi", "null_precision", "null_recall",
              "null_f1", "null_f1_max", "null_pixel_iou"]


# ---------------------------------------------------------------- inputs

class Reference:
    """The reference polygons, their whole areas and a spatial index."""

    def __init__(self, path):
        g = gpd.read_file(path)
        if g.crs is None:
            raise ValueError(f"{path} has no CRS")
        geom = g.geometry.to_numpy()
        bad = ~shapely.is_valid(geom)
        if bad.any():
            print(f"  reference: {int(bad.sum())} invalid polygons repaired with make_valid", flush=True)
            geom[bad] = shapely.make_valid(geom[bad])
        keep = ~shapely.is_empty(geom) & (shapely.area(geom) > 0)
        if not keep.all():
            raise ValueError(f"{path}: {int((~keep).sum())} empty or zero-area polygons")
        self.crs = g.crs
        self.geom = geom
        self.area = shapely.area(geom)
        self.point = shapely.point_on_surface(geom)    # decides which window a polygon belongs to
        self.tree = shapely.STRtree(geom)
        print(f"  reference: {len(geom):,} polygons from {path}", flush=True)


def raster_objects(prob, transform):
    """(predicted objects, valid region, union of predicted pixels) from one probability raster."""
    valid = np.isfinite(prob)
    on = valid & (prob > THRESHOLD)
    lab, n = ndimage.label(on)                     # scipy's default structure in 2-D: 4-connectivity
    parts = [[] for _ in range(n)]
    for g, v in shapes(lab.astype("int32"), mask=on, transform=transform, connectivity=4):
        parts[int(v) - 1].append(shape(g))
    if any(len(p) != 1 for p in parts):
        raise AssertionError("a 4-connected component polygonised into several pieces")
    objs = np.array([p[0] for p in parts], dtype=object)
    region = shapely.union_all([shape(g) for g, _ in shapes(valid.astype("uint8"), mask=valid,
                                                            transform=transform, connectivity=4)])
    return objs, region, shapely.union_all(objs) if n else shapely.Polygon()


def read_tile(path, ref_crs):
    """(name, split tag, objects, region, union, origin) of one probability GeoTIFF."""
    with rasterio.open(path) as s:
        if s.crs != ref_crs:
            raise ValueError(f"{path} is {s.crs}, the reference {ref_crs}")
        split = s.tags().get(SPLIT_TAG)
        if split is None:
            raise ValueError(f"{path} has no {SPLIT_TAG} tag")
        prob = s.read(1).astype("float32")
        if s.nodata is not None and not np.isnan(s.nodata):
            prob[prob == s.nodata] = np.nan
        objs, region, union = raster_objects(prob, s.transform)
        return os.path.splitext(os.path.basename(path))[0], split, objs, region, union, (s.bounds.left, s.bounds.top)


def merge_outlines(geom):
    """Outlines overlapping by MERGE_OVERLAP of the smaller one, unioned into one object each."""
    geom = shapely.make_valid(np.asarray(geom, dtype=object))
    geom = geom[~shapely.is_empty(geom) & (shapely.area(geom) > 0)]
    a, b = shapely.STRtree(geom).query(geom, predicate="intersects")
    pair = a < b
    a, b = a[pair], b[pair]
    share = shapely.area(shapely.intersection(geom[a], geom[b])) / np.minimum(shapely.area(geom[a]), shapely.area(geom[b]))
    a, b = a[share >= MERGE_OVERLAP], b[share >= MERGE_OVERLAP]
    n, group = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(geom), len(geom))), directed=False)
    return np.array([shapely.union_all(geom[group == k]) for k in range(n)], dtype=object)


def polygonal(g):
    """The polygon parts of a set-operation result. Polygons that only touch leave lines and points in a clip, and
    GEOS cannot overlay such a mixed collection again ("Unable to determine overlay result geometry dimension")."""
    if shapely.is_empty(g) or shapely.get_type_id(g) in POLYGON_TYPES:
        return g
    parts = shapely.get_parts(g)
    parts = parts[np.isin(shapely.get_type_id(parts), POLYGON_TYPES)]
    return shapely.union_all(parts) if len(parts) else shapely.Polygon()


def polygonal_all(geoms):
    """polygonal() over an array, touching only the members that need it."""
    geoms = np.asarray(geoms, dtype=object).copy()
    mixed = ~np.isin(shapely.get_type_id(geoms), POLYGON_TYPES) & ~shapely.is_empty(geoms)
    geoms[mixed] = [polygonal(g) for g in geoms[mixed]]
    return geoms


def size_class(area):
    """Index into SIZE_NAMES for each area (m2)."""
    return np.searchsorted(SIZE_EDGES, area, side="right") - 1


# ---------------------------------------------------------------- scoring

def score_window(pred, region, ref, blocks, pred_union=None):
    """Score predicted objects `pred` (inside `region`) against the reference.

    blocks: [(block id, polygon)] tiling the region (one block = the region itself for a tile).
    Returns (objects: list of (block id, kind, size index), areas: {block id: [intersection, union]}, ignored).
    """
    region = polygonal(region)
    blocks = [(k, polygonal(b)) for k, b in blocks]
    pred = np.asarray(pred, dtype=object)
    if len(pred):
        pred = polygonal_all(shapely.intersection(pred, region))
        pred = pred[~shapely.is_empty(pred) & (shapely.area(pred) > 0)]
    if pred_union is None:
        pred_union = shapely.union_all(pred) if len(pred) else shapely.Polygon()
    pred_union = polygonal(pred_union)
    cand = ref.tree.query(region, predicate="intersects")
    own_mask = shapely.contains(region, ref.point[cand])
    own, foreign = cand[own_mask], cand[~own_mask]
    own_clip = polygonal_all(shapely.intersection(ref.geom[own], region))

    # every overlapping (own reference, prediction) pair and its IoU
    if len(pred) and len(own):
        ri, pj = shapely.STRtree(pred).query(own_clip, predicate="intersects")
        inter = shapely.area(shapely.intersection(own_clip[ri], pred[pj]))
        iou = inter / (shapely.area(own_clip[ri]) + shapely.area(pred[pj]) - inter)
    else:
        ri = pj = np.array([], dtype=int)
        inter = iou = np.array([], dtype=float)
    ref_hit, pred_hit = np.zeros(len(own), bool), np.zeros(len(pred), bool)
    for k in np.argsort(-iou, kind="stable"):                 # one-to-one, highest IoU first
        if iou[k] < MATCH_IOU:
            break
        if not ref_hit[ri[k]] and not pred_hit[pj[k]]:
            ref_hit[ri[k]] = pred_hit[pj[k]] = True

    # an unmatched prediction is a false alarm unless it overlaps only another window's buildings
    on_own = np.zeros(len(pred), bool)
    on_own[pj[inter > 0]] = True
    on_foreign = np.zeros(len(pred), bool)
    if len(pred) and len(foreign):
        pk, fk = shapely.STRtree(ref.geom[foreign]).query(pred, predicate="intersects")
        over = shapely.area(shapely.intersection(pred[pk], ref.geom[foreign][fk])) > 0
        on_foreign[pk[over]] = True
    ignored = ~pred_hit & ~on_own & on_foreign
    false_alarm = ~pred_hit & ~ignored

    btree = shapely.STRtree([b for _, b in blocks])
    bid = [k for k, _ in blocks]

    def block_of(points):
        # the first block a point falls in (a point on a shared edge goes to the first)
        pi, bi = btree.query(points, predicate="intersects")
        out = np.full(len(points), -1)
        first = np.unique(pi, return_index=True)
        out[first[0]] = bi[first[1]]
        if (out < 0).any():
            raise AssertionError(f"{int((out < 0).sum())} objects outside every block")
        return [bid[i] for i in out]

    objects = []
    own_size = size_class(ref.area[own])
    own_block = block_of(ref.point[own]) if len(own) else []
    for i in range(len(own)):
        objects.append((own_block[i], "tp" if ref_hit[i] else "fn", own_size[i]))
    if false_alarm.any():
        fa = pred[false_alarm]
        for b, s in zip(block_of(shapely.point_on_surface(fa)), size_class(shapely.area(fa))):
            objects.append((b, "fp", s))

    ref_union = polygonal(shapely.intersection(shapely.union_all(ref.geom[cand]), region)) if len(cand) \
        else shapely.Polygon()
    both = polygonal(shapely.intersection(pred_union, ref_union))
    either = polygonal(shapely.union(pred_union, ref_union))
    areas = {k: [shapely.area(polygonal(shapely.intersection(both, b))),
                 shapely.area(polygonal(shapely.intersection(either, b)))] for k, b in blocks}
    return objects, areas, int(ignored.sum())


def block_grid(region):
    """BLOCK_M squares over the region's bounds, cut to the region."""
    x0, y0, x1, y1 = region.bounds
    out = []
    for x in np.arange(x0, x1, BLOCK_M):
        for y in np.arange(y0, y1, BLOCK_M):
            b = polygonal(box(x, y, x + BLOCK_M, y + BLOCK_M).intersection(region))
            if b.area > 0:
                out.append((f"{x:.0f}_{y:.0f}", b))
    return out


# ---------------------------------------------------------------- statistics

def tally(objects, areas):
    """(block ids, counts[block, class incl. ALL, kind], areas[block, (intersection, union)])."""
    ids = sorted(areas)
    pos = {k: i for i, k in enumerate(ids)}
    counts = np.zeros((len(ids), len(SIZE_NAMES) + 1, len(KINDS)))
    for b, kind, s in objects:
        counts[pos[b], s, KINDS.index(kind)] += 1
    counts[:, -1, :] = counts[:, :-1, :].sum(axis=1)
    return ids, counts, np.array([areas[k] for k in ids], dtype=float)


def rates(c):
    """precision, recall, F1 from counts [..., (tp, fp, fn)]; NaN where undefined."""
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        p = tp / (tp + fp)
        r = tp / (tp + fn)
        f = 2 * tp / (2 * tp + fp + fn)
    return p, r, f


def pixel_iou(a):
    with np.errstate(invalid="ignore", divide="ignore"):
        return a[..., 0] / a[..., 1]


def bootstrap(counts, areas, rng):
    """95 % percentile intervals of precision, recall, F1 per class, and of pixel IoU, over resampled blocks."""
    n = len(counts)
    draw = rng.integers(0, n, size=(BOOT, n))
    c, a = counts[draw].sum(axis=1), areas[draw].sum(axis=1)
    p, r, f = rates(c)
    ci = lambda x: np.nanpercentile(x, CI, axis=0)            # noqa: E731  (lo, hi) per column
    return ci(p), ci(r), ci(f), ci(pixel_iou(a))


# ---------------------------------------------------------------- runs

def tile_run(run, root, ref, rng):
    """Score the held-out tiles of a probability folder, and its chance baseline."""
    paths = sorted(glob.glob(os.path.join(root, run["rasters"], "*.tif")))
    if not paths:
        raise FileNotFoundError(f"no GeoTIFFs in {os.path.join(root, run['rasters'])}")
    tiles = []
    for p in paths:
        with rasterio.open(p) as s:
            split = s.tags().get(SPLIT_TAG)
        if split is None:
            raise ValueError(f"{p} has no {SPLIT_TAG} tag")
        if split == HELD_OUT:
            tiles.append(read_tile(p, ref.crs))
    print(f"  {run['name']}: {len(tiles)} held-out tiles of {len(paths)}", flush=True)
    if len(tiles) < 2:
        raise ValueError(f"{run['name']}: {len(tiles)} held-out tiles; a bootstrap over tiles needs several")
    objects, areas, ignored = [], {}, 0
    for name, _, objs, region, union, _ in tiles:
        o, a, ig = score_window(objs, region, ref, [(name, region)], union)
        objects += o
        areas.update(a)
        ignored += ig
    ids, counts, area_arr = tally(objects, areas)
    region_km2 = sum(shapely.area(t[3]) for t in tiles) / 1e6

    # chance: tile i's predictions on tile j's ground, j a derangement of i (a shift by whole tiles)
    null = []
    n = len(tiles)
    for _ in range(NULL_DRAWS):
        perm = rng.permutation(n)
        while (perm == np.arange(n)).any():
            perm = rng.permutation(n)
        no, na = [], {}
        for i, j in enumerate(perm):
            _, _, objs, region_i, union_i, (xi, yi) = tiles[i]
            name_j, _, _, region_j, _, (xj, yj) = tiles[j]
            dx, dy = xj - xi, yj - yi
            moved = lambda g: shapely.transform(g, lambda c: c + [dx, dy])   # noqa: E731
            region = shapely.intersection(moved(region_i), region_j)
            o, a, _ = score_window(moved(objs) if len(objs) else objs, region, ref, [(name_j, region)],
                                   shapely.intersection(moved(union_i), region))
            no += o
            na.update(a)
        null.append(tally(no, na))
    return ids, counts, area_arr, ignored, region_km2, null


def area_run(run, root, ref, rng):
    """Score outlines or a probability folder inside an area cut to held-out tiles, and its chance baseline."""
    area = shapely.union_all(gpd.read_file(os.path.join(root, run["area"])).to_crs(ref.crs).geometry.to_numpy())
    held, extents = [], []
    for p in sorted(glob.glob(os.path.join(root, run["test_tiles_of"], "*.tif"))):
        with rasterio.open(p) as s:
            # sharing ground, not only an edge: a tile that merely touches the area adds nothing to score
            if s.tags().get(SPLIT_TAG) == HELD_OUT and shapely.area(shapely.intersection(box(*s.bounds), area)) > 0:
                held.append(p)
                extents.append(box(*s.bounds))
    if not held:
        raise ValueError(f"{run['name']}: no held-out tile of {run['test_tiles_of']} meets the area")
    region = polygonal(shapely.intersection(area, shapely.union_all(extents)))
    if "outlines" in run:
        g = gpd.read_file(os.path.join(root, run["outlines"])).to_crs(ref.crs)
        pred = merge_outlines(g.geometry[g.geometry.intersects(region)].to_numpy())
    else:
        parts, valid = [], []
        for p in held:
            _, _, objs, reg, _, _ = read_tile(p, ref.crs)
            parts.append(objs)
            valid.append(reg)
        pred = np.concatenate(parts)
        region = polygonal(shapely.intersection(region, shapely.union_all(valid)))
    names = [os.path.splitext(os.path.basename(p))[0] for p in held]
    print(f"  {run['name']}: area {shapely.area(area) / 1e6:.3f} km2, held-out tiles {names}, "
          f"scored {shapely.area(region) / 1e6:.3f} km2, {len(pred)} predicted objects in the tiles", flush=True)
    blocks = block_grid(region)
    objects, areas, ignored = score_window(pred, region, ref, blocks)
    ids, counts, area_arr = tally(objects, areas)

    null = []
    for _ in range(NULL_DRAWS):
        d, t = rng.uniform(*NULL_SHIFT_M), rng.uniform(0, 2 * np.pi)
        moved = shapely.transform(pred, lambda c: c + [d * np.cos(t), d * np.sin(t)])
        o, a, _ = score_window(moved, region, ref, blocks)
        null.append(tally(o, a))
    return ids, counts, area_arr, ignored, shapely.area(region) / 1e6, null


def rows_of(run, unit, ids, counts, areas, ignored, region_km2, null, rng):
    """CSV rows of one run: a row per size class and ALL."""
    p, r, f = rates(counts.sum(axis=0))
    iou = pixel_iou(areas.sum(axis=0))
    (plo, phi), (rlo, rhi), (flo, fhi), (ilo, ihi) = bootstrap(counts, areas, rng)
    nul = np.array([rates(c.sum(axis=0)) for _, c, _ in null])              # draw, (p, r, f), class
    nul_iou = np.array([pixel_iou(a.sum(axis=0)) for _, _, a in null])
    out = []
    for k, name in enumerate(SIZE_NAMES + (ALL,)):
        tp, fp, fn = counts[:, k, :].sum(axis=0)
        row = {"run": run["name"], "model": run["model"], "imagery": run["imagery"], "gsd_m": run["gsd_m"],
               "unit": unit, "n_units": len(ids), "area_km2": round(region_km2, 3), "size_class": name,
               "n_reference": int(tp + fn), "tp": int(tp), "fp": int(fp), "fn": int(fn),
               "ignored": ignored if name == ALL else "",
               "precision": p[k], "precision_lo": plo[k], "precision_hi": phi[k],
               "recall": r[k], "recall_lo": rlo[k], "recall_hi": rhi[k],
               "f1": f[k], "f1_lo": flo[k], "f1_hi": fhi[k],
               "pixel_iou": iou if name == ALL else "", "pixel_iou_lo": ilo if name == ALL else "",
               "pixel_iou_hi": ihi if name == ALL else "",
               "null_precision": np.nanmean(nul[:, 0, k]), "null_recall": np.nanmean(nul[:, 1, k]),
               "null_f1": np.nanmean(nul[:, 2, k]), "null_f1_max": np.nanmax(nul[:, 2, k]),
               "null_pixel_iou": np.nanmean(nul_iou) if name == ALL else ""}
        out.append({k2: (round(float(v), CSV_DECIMALS) if isinstance(v, (float, np.floating)) else v) for k2, v in row.items()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--runs", required=True, help="runs file (JSON)")
    ap.add_argument("--data-root", required=True, help="the folder the runs file's paths are relative to")
    ap.add_argument("--out", required=True, help="CSV to write")
    ap.add_argument("--only", nargs="+", help="run names to score (default: all)")
    a = ap.parse_args()
    with open(a.runs, encoding="utf-8") as fh:
        spec = json.load(fh)
    ref = Reference(os.path.join(a.data_root, spec["reference"]))
    rows = []
    for run in spec["runs"]:
        if a.only and run["name"] not in a.only:
            continue
        t0 = time.time()
        rng = np.random.default_rng(SEED)     # each run draws the same way whatever ran before it
        if run["kind"] == "tiles":
            res, unit = tile_run(run, a.data_root, ref, rng), "tile"
        elif run["kind"] == "area":
            res, unit = area_run(run, a.data_root, ref, rng), f"{BLOCK_M:g} m block"
        else:
            raise ValueError(f"run {run['name']}: kind {run['kind']!r} is neither 'tiles' nor 'area'")
        got = rows_of(run, unit, *res, rng)
        rows += got
        g = got[-1]
        print(f"    all sizes: TP {g['tp']} FP {g['fp']} FN {g['fn']} | P {g['precision']} R {g['recall']} "
              f"F1 {g['f1']} [{g['f1_lo']}, {g['f1_hi']}] | pixel IoU {g['pixel_iou']} | chance F1 {g['null_f1']} "
              f"({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"  {len(rows)} rows -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
