"""The whole pipeline behind one class.

    from spatula_sim import SpatulaGripSim
    sim = SpatulaGripSim()
    res = sim.run(masks={"gear": m1, "white ring": m2}, depth=depth, camera=K, targets="gear")
    res.grasps["gear"].yaw_deg                          # least-collision yaw for that gear
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import trimesh
from PIL import Image

from .extrude import extrude_detections, slug
from .masks import as_detections, clean_detections, load_mask, target_and_obstacles
from .sweep import plate_mesh, sweep_target
from .types import Camera, Detection, GraspResult, Part, SpatulaGripper


# ----------------------------------------------------------------------------- input helpers
def load_rgb(x) -> np.ndarray:
    if isinstance(x, (str, Path)):
        x = Image.open(x)
    if isinstance(x, Image.Image):
        x = np.asarray(x.convert("RGB"))
    x = np.asarray(x)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, -1)
    if x.dtype != np.uint8:
        x = (np.clip(x, 0, 1) * 255).astype(np.uint8) if x.max() <= 1.0 else x.astype(np.uint8)
    return np.ascontiguousarray(x[..., :3])


def load_depth(x, depth_scale: float = 1.0) -> np.ndarray:
    """Metric depth (camera z, metres). .npy, 16-bit PNG/TIFF (times depth_scale) or an array."""
    if isinstance(x, (str, Path)):
        x = np.load(x) if str(x).endswith(".npy") else np.asarray(Image.open(x))
    d = np.asarray(x, np.float32).squeeze() * depth_scale
    d[~np.isfinite(d)] = 0
    return d


# ----------------------------------------------------------------------------- result
@dataclass
class SimResult:
    rgb: Optional[np.ndarray]
    depth: np.ndarray
    camera: Camera
    gripper: SpatulaGripper
    detections: list
    parts: list
    grasps: dict = field(default_factory=dict)      # part name -> GraspResult

    @property
    def target(self) -> Optional[GraspResult]:
        """The GraspResult of SpatulaGripSim.grasp() (the part named 'target')."""
        return self.grasps.get("target")

    def part(self, name: str) -> Part:
        return next(p for p in self.parts if p.name == name)

    def best(self) -> Optional[GraspResult]:
        """The easiest object to grasp: valid > tight > collides, then clearance / overlap."""
        rank = {"valid": 0, "tight": 1, "collides": 2, "too_wide": 3}
        gs = [g for g in self.grasps.values() if g.best is not None]
        return min(gs, key=lambda g: (rank[g.status], -g.best.clearance, g.best.overlap), default=None)

    def scene(self, target: Optional[str] = None, yaw_deg: Optional[float] = None) -> trimesh.Scene:
        """trimesh Scene (camera frame) of all parts, plus the plates of `target` at `yaw_deg`
        (default: its best yaw). Green plates = valid, orange = tight, red = colliding."""
        sc = trimesh.Scene()
        for p in self.parts:
            m = p.mesh.copy()
            m.visual.face_colors = [235, 130, 30, 255] if p.name == target else [185, 185, 195, 255]
            sc.add_geometry(m, node_name=p.name)
        g = self.grasps.get(target)
        if g is not None:
            row = g.best if yaw_deg is None else min(g.rows, key=lambda r: abs(r.yaw_deg - yaw_deg))
            col = [40, 190, 80, 255] if row.valid else ([240, 170, 40, 255] if not row.collide else [210, 50, 40, 255])
            for i, T in enumerate(row.plates):
                b = plate_mesh(T, self.gripper).to_mesh()
                b.visual.face_colors = col
                sc.add_geometry(b, node_name=f"plate_{i}")
        return sc

    def summary(self) -> dict:
        return {"camera": self.camera.to_dict(), "gripper": self.gripper.to_dict(), "frame": "camera (OpenCV)",
                "parts": [p.summary() for p in self.parts],
                "grasps": {k: {kk: vv for kk, vv in g.to_dict().items() if kk != "rows"}
                           for k, g in self.grasps.items()}}

    def save(self, out: Union[str, Path]) -> Path:
        """image.png (if rgb given), depth.npy, camera.json, masks/, overlay.png, parts/*.obj (+ _world.obj),
        scene.obj, grasp/<part>/{sweep.json, sweep.csv, best.glb}, result.json."""
        out = Path(out)
        for sub in ("masks", "parts", "grasp"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        for f in list((out / "masks").glob("*.png")) + list((out / "parts").glob("*.obj")):
            f.unlink()
        if self.rgb is not None:
            Image.fromarray(self.rgb).save(out / "image.png")
        np.save(out / "depth.npy", self.depth)
        (out / "camera.json").write_text(json.dumps(self.camera.to_dict(), indent=2))
        over = None if self.rgb is None else self.rgb.astype(np.float32)
        rng = np.random.default_rng(0)
        pose = self.camera.pose
        for p in self.parts:
            Image.fromarray(p.mask.astype(np.uint8) * 255).save(out / "masks" / f"{p.index:02d}_{p.name}.png")
            col = rng.integers(60, 255, 3)
            if over is not None:
                over[p.mask] = 0.45 * over[p.mask] + 0.55 * col
            p.mesh.export(out / "parts" / f"{p.index:02d}_{p.name}.obj")
            if pose is not None:
                p.mesh.copy().apply_transform(pose).export(out / "parts" / f"{p.index:02d}_{p.name}_world.obj")
        if over is not None:
            Image.fromarray(over.astype(np.uint8)).save(out / "overlay.png")
        if self.parts:
            trimesh.util.concatenate([p.mesh for p in self.parts]).export(out / "scene.obj")
        for name, g in self.grasps.items():
            d = out / "grasp" / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "sweep.json").write_text(json.dumps(g.to_dict(), indent=2))
            with open(d / "sweep.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["yaw_deg", "score", "valid", "collide", "hits", "clearance_mm", "overlap_pct", "opening_mm"])
                for r in g.rows:
                    w.writerow([r.yaw_deg, round(r.score, 3), r.valid, r.collide, "|".join(r.hits), round(r.clearance * 1000, 2),
                                round(r.overlap * 100, 1), round(r.opening * 1000, 1)])
            if g.best is not None:
                self.scene(name).export(d / "best.glb")
        (out / "result.json").write_text(json.dumps(self.summary(), indent=2))
        return out

    def report(self) -> str:
        lines = [f"{len(self.parts)} part(s):"]
        for p in self.parts:
            lines.append(f"  {p.name:16s} height {p.height*1000:6.1f} mm  footprint "
                         f"{p.footprint[0]*1000:5.1f} x {p.footprint[1]*1000:5.1f} mm  holes {p.holes}")
        for g in self.grasps.values():
            lines.append("  " + repr(g))
        return "\n".join(lines)


# ----------------------------------------------------------------------------- pipeline
class SpatulaGripSim:
    """Masks + depth + camera -> extruded parts -> double-spatula yaw sweep.

    Segmentation is yours: pass the masks your agent already has. The RGB image is optional
    (only used for the saved overlay); the geometry comes from depth + masks + intrinsics.

    gripper   : SpatulaGripper (defaults: 20 x 4 x 30 mm plates, 80 mm max opening).
    step_deg  : yaw resolution; yaws cover [0, 180) because the gripper is symmetric.
    """

    def __init__(self, gripper: Optional[SpatulaGripper] = None, step_deg: float = 5.0,
                 depth_scale: float = 1.0, band_px: int = 6, bottom_pct: float = 75.0, to_table: bool = False,
                 min_height: float = 0.002, min_area_px: int = 30, dedup_iou: float = 0.7,
                 clean: bool = True, verbose: bool = False):
        self.gripper = gripper or SpatulaGripper()
        self.step_deg, self.depth_scale = step_deg, depth_scale
        self.band_px, self.bottom_pct, self.to_table = band_px, bottom_pct, to_table
        self.min_height, self.min_area_px, self.dedup_iou = min_height, min_area_px, dedup_iou
        self.clean, self.verbose = clean, verbose

    # --- steps, each usable on its own -------------------------------------------------
    def detections(self, masks) -> list[Detection]:
        dets = as_detections(masks)
        return clean_detections(dets, self.min_area_px, self.dedup_iou) if self.clean else dets

    def extrude(self, masks, depth, camera) -> list[Part]:
        parts = extrude_detections(self.detections(masks), load_depth(depth, self.depth_scale),
                                   Camera.from_any(camera), self.band_px, self.bottom_pct, self.to_table,
                                   min_height=self.min_height)
        self._log(f"extrude: {len(parts)} part(s)")
        return parts

    def sweep(self, parts: list[Part], target: Union[str, int, Part], camera=None) -> GraspResult:
        if isinstance(target, Part):
            t = target
        else:
            hit = _pick(parts, target)
            if len(hit) != 1:
                raise ValueError(f"target {target!r} matches {[p.name for p in hit]}; be more specific")
            t = hit[0]
        g = sweep_target(parts, t, self.gripper, self.step_deg, None if camera is None else Camera.from_any(camera))
        self._log(repr(g))
        return g

    # --- everything --------------------------------------------------------------------
    def run(self, masks, depth, camera, rgb=None, targets: Union[str, int, list, None] = None,
            out_dir: Union[str, Path, None] = None) -> SimResult:
        """masks   : your segmentation, see spatula_sim.masks (dict label->mask, list, label image ...)
        depth   : HxW metric depth (camera z) array or path (.npy, or 16-bit PNG with depth_scale)
        camera  : Camera, dict / camera.json path ({fx, fy, cx, cy[, camera_pose]}), 3x3 K or (fx, fy, cx, cy)
        rgb     : optional image (array, PIL or path), only for the saved overlay
        targets : parts to sweep: name/label/substring, index, list of those, or None (= all)
        out_dir : if given, save everything there (see SimResult.save)
        """
        cam, depth = Camera.from_any(camera), load_depth(depth, self.depth_scale)
        dets = self.detections(masks)
        parts = extrude_detections(dets, depth, cam, self.band_px, self.bottom_pct, self.to_table,
                                   min_height=self.min_height)
        self._log(f"extrude: {len(parts)} part(s)")
        res = SimResult(None if rgb is None else load_rgb(rgb), depth, cam, self.gripper, dets, parts)
        for p in (parts if targets is None else _pick_many(parts, targets)):
            res.grasps[p.name] = sweep_target(parts, p, self.gripper, self.step_deg, cam)
            self._log(repr(res.grasps[p.name]))
        if out_dir is not None:
            res.save(out_dir)
        return res

    def grasp(self,
              target: Union[np.ndarray, Image.Image, str, Path],
              obstacles: Union[list, np.ndarray, str, Path, None],
              depth: Union[np.ndarray, str, Path],
              camera: Union[tuple, list, np.ndarray, dict, str, Path, Camera],
              rgb: Union[np.ndarray, Image.Image, str, Path, None] = None,
              out_dir: Union[str, Path, None] = None,
              accept_multi_depth: bool = True,
              depth_jump: Optional[float] = None) -> SimResult:
        """One target mask, everything else is an obstacle.

        target    : np.ndarray (H, W) bool or uint8 0/255 (or PIL image / PNG path): the object to pick
        obstacles : list[np.ndarray (H, W)], np.ndarray (N, H, W), ONE np.ndarray (H, W) union mask
                    (split into connected blobs, each with its own height), list of PNG paths, or None
        depth     : np.ndarray (H, W) float, metres (camera z), aligned with the masks; or .npy path
        camera    : (fx, fy, cx, cy), np.ndarray (3, 3), dict / camera.json path (+ optional camera_pose 4x4)
        rgb       : optional np.ndarray (H, W, 3) uint8, only for the saved overlay
        accept_multi_depth : only when obstacles is ONE (H, W) mask. True: each connected blob is
                    split again by depth (4-neighbours joined while depth changes by < depth_jump,
                    default min_height), and every piece is its own prism, with its bottom at
                    least the deepest top among the pieces (normally the floor). A loose crop
                    "around the target minus the target" then keeps a taller neighbour instead of
                    collapsing to the floor's median height. False: one prism per blob (as before).
        Returns a SimResult; result.target is the GraspResult (yaw_deg, status, clearance ...).
        """
        cam, depth = Camera.from_any(camera), load_depth(depth, self.depth_scale)
        jump = (self.min_height if depth_jump is None else depth_jump) if accept_multi_depth else None
        dets = target_and_obstacles(target, obstacles, self.min_area_px, self.dedup_iou, self.clean,
                                    depth=depth if accept_multi_depth else None, depth_jump=jump)
        parts = extrude_detections(dets, depth, cam, self.band_px, self.bottom_pct, self.to_table,
                                   min_height=self.min_height)
        if not parts or parts[0].name != "target":
            raise ValueError("target could not be extruded: empty mask, no valid depth under it, "
                             f"or flatter than min_height={self.min_height} m")
        res = SimResult(None if rgb is None else load_rgb(rgb), depth, cam, self.gripper, dets, parts)
        res.grasps["target"] = sweep_target(parts, parts[0], self.gripper, self.step_deg, cam)
        self._log(f"{len(parts) - 1} obstacle(s); {res.grasps['target']!r}")
        if out_dir is not None:
            res.save(out_dir)
        return res

    def _log(self, s):
        if self.verbose:
            print(f"[spatula_sim] {s}")


def _pick(parts, key):
    if isinstance(key, int):
        return [p for p in parts if p.index == key]
    k = str(key).lower()
    return ([p for p in parts if p.name == k or p.label.lower() == k and sum(q.label.lower() == k for q in parts) == 1]
            or [p for p in parts if p.label.lower() == k]
            or [p for p in parts if k in p.name or k in p.label.lower()])


def _pick_many(parts, targets):
    keys = targets if isinstance(targets, (list, tuple)) else [targets]
    seen, out = set(), []
    for k in keys:
        hit = _pick(parts, k)
        if not hit:
            raise ValueError(f"target {k!r} matches nothing; parts: {[p.name for p in parts]}")
        for p in hit:
            if p.name not in seen:
                seen.add(p.name); out.append(p)
    return out
