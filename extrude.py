"""Top-down extrusion: one mask + metric depth -> one prism mesh (a '2.5D' object).

For a camera looking (roughly) straight down:
  top    = median depth inside the mask, eroded 2 px so edge pixels do not bias it
  bottom = a high percentile (75th) of depth in a thin ring just outside the mask, ignoring
           every other object's pixels: the surface the object stands on (a gear inside a
           ring stands on the ring floor, not on the table)
  shape  = the mask outline with its holes, back-projected to metres on the plane z = top,
           X = (u - cx) z / fx,  Y = (v - cy) z / fy, grown by half a pixel (contours run
           through boundary-pixel centres), extruded from top down to bottom.
"""
from __future__ import annotations

import re

import cv2
import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.validation import make_valid

from .types import Camera, Detection, Part


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40] or "object"


def _valid(depth):
    return np.isfinite(depth) & (depth > 0)


def top_bottom(mask, depth, others, band_px=6, bottom_pct=75.0, table_z=None):
    ok = _valid(depth)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    inner = inner if (inner & ok).sum() >= 10 else mask
    z_top = float(np.median(depth[inner & ok]))
    if table_z is not None:
        return z_top, float(table_z)
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=band_px).astype(bool)
    band = ring & ~others & ~mask & ok        # surroundings that are not any object
    if band.sum() < 10:
        band = ring & ~mask & ok              # boxed in by other objects: use them
    z_bot = float(np.percentile(depth[band], bottom_pct)) if band.any() else z_top
    return z_top, z_bot


def mask_polygon(mask, z, cam: Camera, simplify_px=0.5):
    """Mask outline (with holes) -> shapely Polygon, metres, on the plane at depth z."""
    cnts, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    to_m = lambda c: np.c_[(c[:, 0, 0] + 0.5 - cam.cx) * z / cam.fx, (c[:, 0, 1] + 0.5 - cam.cy) * z / cam.fy]
    polys = []
    for i, c in enumerate(cnts):
        if hier[0][i][3] != -1 or len(c) < 3:
            continue
        holes = [to_m(cnts[j]) for j in range(len(cnts)) if hier[0][j][3] == i and len(cnts[j]) >= 3]
        g = make_valid(Polygon(to_m(c), holes))
        polys += [p for p in getattr(g, "geoms", [g]) if isinstance(p, Polygon)]
    if not polys:
        return None
    poly = max(polys, key=lambda p: p.area).buffer(0.5 * z / cam.fx, join_style=2)
    tol = simplify_px * z / cam.fx
    return poly.simplify(tol, preserve_topology=True) if tol > 0 else poly


def footprint(poly):
    rect = poly.minimum_rotated_rectangle
    xy = np.asarray(rect.exterior.coords)[:4]
    e = [xy[1] - xy[0], xy[2] - xy[1]]
    lens = [float(np.linalg.norm(v)) for v in e]
    v = e[int(np.argmax(lens))]
    return tuple(sorted(lens, reverse=True)), float(np.degrees(np.arctan2(v[1], v[0]))) % 180.0


def extrude_detections(dets: list[Detection], depth: np.ndarray, cam: Camera, band_px=6,
                       bottom_pct=75.0, to_table=False, simplify_px=0.5, min_height=0.002) -> list[Part]:
    """One prism per detection. Bottom = the surface just outside the mask; for pieces of one
    union mask (same Detection.group) it is at least the deepest top in that group. Parts flatter
    than min_height (default 2 mm) are then dropped: fragments flush with their surroundings."""
    depth = np.asarray(depth, np.float32)
    if dets and dets[0].mask.shape != depth.shape:
        raise ValueError(f"mask {dets[0].mask.shape} and depth {depth.shape} differ: "
                         "RGB and depth must be captured together and aligned")
    union = np.logical_or.reduce([d.mask for d in dets]) if dets else np.zeros(depth.shape, bool)
    table_z = float(np.median(depth[~union & _valid(depth)])) if to_table else None
    # pieces of one union mask (Detection.group): a piece's surroundings may be another piece of a
    # different height, or more of itself (a wall), so its bottom is also pushed down to the
    # deepest top in its group, normally the floor the union covers
    floor = {}
    for d in dets:
        if d.group is not None and (d.mask & _valid(depth)).sum() >= 10:
            floor[d.group] = max(floor.get(d.group, -np.inf), top_bottom(d.mask, depth, union, 0, bottom_pct, 0.0)[0])
    parts, counts = [], {}
    for d in dets:
        if (d.mask & _valid(depth)).sum() < 10:
            continue
        z_top, z_bot = top_bottom(d.mask, depth, union & ~d.mask, band_px, bottom_pct, table_z)
        if d.group is not None:
            z_bot = max(z_bot, floor[d.group])
        poly = mask_polygon(d.mask, z_top, cam, simplify_px)
        if poly is None or poly.is_empty or poly.area <= 0:
            continue
        if z_bot - z_top < min_height:
            continue
        mesh = trimesh.creation.extrude_polygon(poly, z_bot - z_top)
        mesh.apply_translation([0, 0, z_top])
        size, fyaw = footprint(poly)
        c = poly.centroid
        k = slug(d.label); counts[k] = counts.get(k, 0) + 1
        parts.append(Part(index=len(parts), name=k, label=d.label, score=d.score, mask=d.mask,
                          top_z=z_top, bottom_z=z_bot, mesh=mesh, polygon=poly,
                          center=np.array([c.x, c.y, (z_top + z_bot) / 2]), footprint=size,
                          footprint_yaw_deg=fyaw, holes=len(poly.interiors)))
    seen = {}
    for p in parts:                                  # unique names: gear_0, gear_1 ... when repeated
        if counts[p.name] > 1:
            base = p.name
            p.name = f"{base}_{seen.get(base, 0)}"
            seen[base] = seen.get(base, 0) + 1
    return parts
