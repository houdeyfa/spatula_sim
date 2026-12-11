"""Plain data types shared by the pipeline. All lengths are metres, angles degrees.

Frames
------
camera : OpenCV convention, x right, y down (image u, v), z forward (away from the camera).
         A top-down camera looks along +z, so a larger z is *lower* in the world.
world  : whatever `Camera.pose` (4x4, camera -> world) maps to; optional.
yaw    : angle of the grasp axis (the line joining the two plates) in the image plane,
         measured from +u (image right) towards +v (image down), in [0, 180).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class Camera:
    """Pinhole intrinsics (pixels) and an optional camera->world pose."""
    fx: float
    fy: float
    cx: float
    cy: float
    pose: Optional[np.ndarray] = None   # 4x4 camera -> world

    @classmethod
    def from_any(cls, cam) -> "Camera":
        """Accepts a Camera, a dict {fx,fy,cx,cy[,camera_pose|pose]}, a camera.json path,
        a 3x3 K matrix or a (fx, fy, cx, cy) sequence."""
        if isinstance(cam, Camera):
            return cam
        if isinstance(cam, (str, Path)):
            cam = json.loads(Path(cam).read_text())
        if isinstance(cam, dict):
            if "intrinsics" in cam and "fx" not in cam:
                cam = {**cam["intrinsics"], **{k: v for k, v in cam.items() if k != "intrinsics"}}
            pose = cam.get("camera_pose", cam.get("pose"))
            return cls(float(cam["fx"]), float(cam["fy"]), float(cam["cx"]), float(cam["cy"]),
                       None if pose is None else np.asarray(pose, float))
        a = np.asarray(cam, float)
        if a.shape == (3, 3):
            return cls(a[0, 0], a[1, 1], a[0, 2], a[1, 2])
        if a.shape == (4,):
            return cls(*map(float, a))
        raise ValueError(f"cannot read camera from {type(cam).__name__} {getattr(a, 'shape', '')}")

    def to_dict(self):
        d = {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy}
        if self.pose is not None:
            d["camera_pose"] = np.asarray(self.pose).tolist()
        return d


@dataclass
class SpatulaGripper:
    """Two flat plates closing along one axis (a parallel 'double spatula' gripper).

    Each plate is a box: thickness (along the closing axis) x width (across it) x length
    (vertical). When open, each plate's inner face sits `gap` outside the target's extent
    on its side; its tip goes `grasp_frac` of the target height below the target top.
    """
    width: float = 0.020
    thickness: float = 0.004
    length: float = 0.030
    max_opening: float = 0.080     # largest distance between the inner faces
    gap: float = 0.003             # inner face to target, when open
    grasp_frac: float = 0.6        # how far down the target the tips go (0 = top, 1 = bottom)
    margin: float = 0.002          # min clearance to other objects for a yaw to count as safe

    def to_dict(self):
        return dict(self.__dict__)


@dataclass
class Detection:
    """One segmented object: a boolean mask the size of the image."""
    label: str
    mask: np.ndarray
    score: float = 1.0
    group: Optional[int] = None     # pieces cut from one union mask share a group (see split_by_depth)


@dataclass
class Part:
    """One extruded object (camera frame)."""
    index: int
    name: str                       # unique, e.g. "gear_2"
    label: str                      # segmentation label, e.g. "gear"
    score: float
    mask: np.ndarray
    top_z: float                    # depth of the top face
    bottom_z: float                 # depth of the surface it stands on
    mesh: object                    # trimesh.Trimesh, camera frame
    polygon: object                 # shapely Polygon, metres, camera x-y
    center: np.ndarray              # (x, y, z) camera frame, z = mid-height
    footprint: tuple                # (long, short) side of the min-area rectangle
    footprint_yaw_deg: float        # direction of the long side
    holes: int

    @property
    def height(self) -> float:
        return self.bottom_z - self.top_z

    def summary(self) -> dict:
        return {"index": self.index, "name": self.name, "label": self.label, "score": round(self.score, 4),
                "top_z_m": round(self.top_z, 5), "bottom_z_m": round(self.bottom_z, 5),
                "height_m": round(self.height, 5), "center_cam_m": np.round(self.center, 5).tolist(),
                "footprint_m": [round(v, 5) for v in self.footprint],
                "footprint_yaw_deg": round(self.footprint_yaw_deg, 1), "holes": self.holes,
                "area_px": int(self.mask.sum()), "watertight": bool(self.mesh.is_watertight)}


@dataclass
class YawRow:
    """Result of one yaw."""
    yaw_deg: float
    collide: bool
    hits: list                      # names of the parts the plates hit
    clearance: float                # min distance plates -> other parts (0 if colliding)
    overlap: float                  # fraction of plate volume inside other parts
    opening: float                  # needed distance between the inner faces
    valid: bool                     # no collision, clearance >= margin, opening <= max_opening
    plates: list = field(default_factory=list)   # two 4x4 plate poses (camera frame)
    fits: bool = True               # opening <= max_opening

    @property
    def score(self) -> float:
        """One number per yaw, higher is better; the best yaw is the max score.
          collision-free : clearance in mm (>= 0; capped at 1000 = nothing nearby)
          colliding      : -(percent of plate volume inside other parts) - 0.01   (in (-100.01, 0))
          too wide       : -101 (opening > max_opening)"""
        if not self.fits:
            return -101.0
        if self.collide:
            return -100.0 * self.overlap - 0.01
        return 1000.0 * self.clearance

    def to_dict(self):
        return {"yaw_deg": self.yaw_deg, "score": round(self.score, 3), "valid": self.valid, "collide": self.collide, "hits": self.hits,
                "clearance_m": round(self.clearance, 5), "overlap_frac": round(self.overlap, 4),
                "opening_m": round(self.opening, 5),
                "plates": [np.round(p, 6).tolist() for p in self.plates]}


@dataclass
class GraspResult:
    """Yaw sweep for one target. `best` is the least-colliding yaw:
    status 'valid'    : collision-free with clearance >= margin (largest clearance wins)
           'tight'    : collision-free but closer than margin to something (largest clearance wins)
           'collides' : every yaw collides; the one with the least plate overlap
           'too_wide' : the target is wider than max_opening at every yaw
    """
    target: str
    status: str
    best: Optional[YawRow]
    rows: list
    tip_z: float                    # plate tip depth (camera z)
    center_cam: np.ndarray          # grasp point (x, y, tip_z), camera frame
    center_world: Optional[np.ndarray] = None
    best_yaw_world_deg: Optional[float] = None

    @property
    def yaw_deg(self) -> Optional[float]:
        return None if self.best is None else self.best.yaw_deg

    @property
    def valid_yaws(self) -> list:
        return [r.yaw_deg for r in self.rows if r.valid]

    def to_dict(self):
        return {"target": self.target, "status": self.status,
                "best_yaw_deg": self.yaw_deg, "best_yaw_world_deg": self.best_yaw_world_deg,
                "grasp_point_cam_m": np.round(self.center_cam, 5).tolist(),
                "grasp_point_world_m": None if self.center_world is None else np.round(self.center_world, 5).tolist(),
                "plate_tip_z_m": round(self.tip_z, 5), "valid_yaws_deg": self.valid_yaws,
                "best": None if self.best is None else self.best.to_dict(),
                "rows": [r.to_dict() for r in self.rows]}

    def __repr__(self):
        b = self.best
        s = f"GraspResult({self.target!r}, status={self.status!r}"
        if b is not None:
            s += f", score={b.score:.2f}"
            cl = "nothing nearby" if b.clearance >= 1.0 else f"{b.clearance*1000:.1f} mm"
            s += (f", yaw={b.yaw_deg:g} deg, clearance={cl}, "
                  f"overlap={b.overlap*100:.1f} %, opening={b.opening*1000:.1f} mm")
        return s + f", valid {len(self.valid_yaws)}/{len(self.rows)})"
