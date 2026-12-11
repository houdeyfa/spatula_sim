"""Double-spatula yaw sweep: pure collision geometry (trimesh + FCL), no physics.

For each yaw the open gripper is placed where it would be just before closing:
  grasp axis = (cos yaw, sin yaw) through the target's footprint centre (image plane)
  plate      = box thickness x width x length; its inner face sits `gap` outside the target's
               extent along the axis, on its own side
  plate tip  = target top + grasp_frac * target height (never below the target's support)
Per yaw:
  collide    = FCL surface crossing  OR  any plate probe point inside another (watertight) part
               (FCL alone misses a plate buried completely inside a wall)
  overlap    = fraction of a 3x9x9 point grid through both plates lying inside other parts
  clearance  = FCL minimum distance from the plates to every other part (0 when colliding)
  valid      = not collide and clearance >= margin and opening <= max_opening
"""
from __future__ import annotations

import numpy as np
import trimesh
from trimesh.collision import CollisionManager

from .types import Camera, GraspResult, Part, SpatulaGripper, YawRow


def plate_pose(center_xy, yaw_rad, side, offset, tip_z, g: SpatulaGripper) -> np.ndarray:
    a = np.array([np.cos(yaw_rad), np.sin(yaw_rad)])
    c = np.asarray(center_xy) + side * (offset + g.thickness / 2) * a
    T = trimesh.transformations.rotation_matrix(yaw_rad, [0, 0, 1])
    T[:3, 3] = [c[0], c[1], tip_z - g.length / 2]        # plate spans [tip - length, tip] in camera z
    return T


def plate_mesh(T, g: SpatulaGripper):
    return trimesh.primitives.Box(extents=[g.thickness, g.width, g.length], transform=T)


def _probe(T, g: SpatulaGripper, n=(3, 9, 9)):
    half = 0.5 * np.array([g.thickness, g.width, g.length])
    grid = np.stack(np.meshgrid(*[np.linspace(-h, h, k) for h, k in zip(half, n)], indexing="ij"), -1)
    return trimesh.transform_points(grid.reshape(-1, 3), T)


def sweep_target(parts: list[Part], target: Part, gripper: SpatulaGripper, step_deg=5.0,
                 camera: Camera | None = None) -> GraspResult:
    g = gripper
    others = [p for p in parts if p is not target]
    mgr = CollisionManager()
    for p in others:
        mgr.add_object(p.name, p.mesh)
    solid = [p for p in others if p.mesh.is_watertight]
    c = target.center[:2]
    tip = min(target.top_z + g.grasp_frac * target.height, target.bottom_z - 0.001)
    tip = max(tip, target.top_z + 1e-4)
    xy = target.mesh.vertices[:, :2] - c
    rows = []
    for yaw in np.arange(0.0, 180.0, step_deg):
        ang = np.radians(yaw)
        proj = xy @ np.array([np.cos(ang), np.sin(ang)])
        ext = {-1: -proj.min(), 1: proj.max()}
        opening = ext[-1] + ext[1] + 2 * g.gap
        hits, clear, inside, total, poses = set(), np.inf, 0, 0, []
        for side in (-1, 1):
            T = plate_pose(c, ang, side, ext[side] + g.gap, tip, g)
            poses.append(T)
            box = plate_mesh(T, g)
            if others:
                _, names = mgr.in_collision_single(box, return_names=True)
                hits |= set(names)
                clear = min(clear, mgr.min_distance_single(box))
            pts = _probe(T, g)
            in_any = np.zeros(len(pts), bool)
            for p in solid:
                ins = p.mesh.contains(pts)
                if ins.any():
                    hits.add(p.name)
                    in_any |= ins
            inside += int(in_any.sum()); total += len(pts)
        collide = bool(hits)
        clearance = 0.0 if collide else float(min(clear, 1.0))   # 1 m = "nothing nearby"
        rows.append(YawRow(yaw_deg=float(yaw), collide=collide, hits=sorted(hits), clearance=clearance,
                           overlap=inside / total, opening=float(opening),
                           valid=bool(not collide and clearance >= g.margin and opening <= g.max_opening),
                           plates=poses))
    status, best = pick_best(rows, g)
    res = GraspResult(target=target.name, status=status, best=best, rows=rows, tip_z=float(tip),
                      center_cam=np.array([c[0], c[1], tip]))
    if camera is not None and camera.pose is not None and best is not None:
        P = np.asarray(camera.pose, float)
        res.center_world = (P @ np.r_[res.center_cam, 1.0])[:3]
        ang = np.radians(best.yaw_deg)
        a = P[:3, :3] @ np.array([np.cos(ang), np.sin(ang), 0.0])
        res.best_yaw_world_deg = float(np.degrees(np.arctan2(a[1], a[0])) % 180.0)
    return res


def pick_best(rows: list[YawRow], g: SpatulaGripper):
    """The least-colliding yaw (see GraspResult for the status meanings)."""
    fits = [r for r in rows if r.opening <= g.max_opening]
    if not fits:
        return "too_wide", min(rows, key=lambda r: r.opening)
    valid = [r for r in fits if r.valid]
    if valid:
        return "valid", max(valid, key=lambda r: (r.clearance, -r.opening))
    free = [r for r in fits if not r.collide]
    if free:
        return "tight", max(free, key=lambda r: (r.clearance, -r.opening))
    return "collides", min(fits, key=lambda r: (r.overlap, len(r.hits), r.opening))
