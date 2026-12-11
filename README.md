# spatula_sim

Your masks + top-down depth -> extruded 3D parts -> double-spatula gripper yaw sweep
-> the least-collision yaw for each object. Collision geometry only (trimesh + FCL): no
segmentation model, no GPU, no physics engine. Bring the masks from your own agent.

## Install

    pip install --user git+https://github.com/houdeyfa/spatula_sim.git      # any Python >= 3.9, no env needed
    python -m spatula_sim cheatsheet                                         # short guide for agents

On Ubuntu 22.04's stock pip (22.0) the install silently registers as `UNKNOWN`: run
`python3 -m pip install --user -U pip` first. For development: `pip install -e .` from a clone.

## Use

One target, everything else an obstacle:

```python
import numpy as np
from spatula_sim import SpatulaGripSim

sim = SpatulaGripSim()
res = sim.grasp(
    target_mask,      # np.ndarray (H, W), bool or uint8 0/255  -- or a PIL image / PNG path
    obstacle_masks,   # list[np.ndarray (H, W)]                  -- or np.ndarray (N, H, W),
                      #   or ONE np.ndarray (H, W) union mask (split into blobs), or a list of PNG paths, or None
    depth,            # np.ndarray (H, W) float, metres (camera z), aligned with the masks  -- or a .npy path
    K,                # (fx, fy, cx, cy) tuple, or np.ndarray (3, 3), or dict / camera.json path
    out_dir="runs/x", # optional: save meshes, sweep.csv, best.glb
)
g = res.target                 # GraspResult
g.yaw_deg                      # float: least-collision yaw, degrees, image plane, [0, 180)
g.status                       # str: 'valid' | 'tight' | 'collides' | 'too_wide'
g.best.clearance               # float, metres
g.center_world                 # np.ndarray (3,) or None (needs camera_pose in K dict)
```
All masks and the depth must be the same H x W. The target keeps pixels it shares with an obstacle.

A single union obstacle mask may cover several heights, e.g. "a crop around the target minus the target".
With `accept_multi_depth=True` (default) each connected blob is split again wherever depth jumps by at least
`depth_jump` (default `min_height`, 2 mm); every piece becomes its own prism, with its bottom at least the deepest
top among the pieces (normally the floor). `accept_multi_depth=False` gives one prism per blob at its median
height, as before. Lists, stacks and paths are never split.

Tests: `python -m pytest -q tests`

Several labelled objects at once:

```python
from spatula_sim import SpatulaGripSim, SpatulaGripper

sim = SpatulaGripSim(gripper=SpatulaGripper(), step_deg=5)   # plates 20 x 4 x 30 mm, max opening 80 mm
res = sim.run(
    masks={"gear": gear_mask, "white ring": ring_mask},   # or a list, [(label, mask)], NxHxW stack, label image
    depth=depth,                                          # HxW metric depth (camera z), aligned with the masks
    camera=K,                                             # camera.json / dict / 3x3 K / (fx, fy, cx, cy)
    rgb=image,                                            # optional, only for the saved overlay
    targets="gear",                                       # None = every part
    out_dir="runs/scene01",                               # optional
)
print(res.report())
g = res.grasps["gear"]
g.status            # 'valid' | 'tight' | 'collides' | 'too_wide'
g.yaw_deg           # least-collision yaw, image plane, [0, 180)
g.best_yaw_world_deg, g.center_world      # if camera has camera_pose (camera -> world)
res.best()          # easiest object to grasp
res.scene("gear").show()                   # parts + plates at the best yaw
```

Steps one by one: `parts = sim.extrude(masks, depth, K)`, then `sim.sweep(parts, "gear", K)`.
Repeated labels become `gear_0`, `gear_1` ... Pass `clean=False` to use your masks exactly as given.

Command line: `python -m spatula_sim depth.npy camera.json --mask gear.png --mask ring.png --target gear --out runs/x`

## Method

* **Masks** – yours; by default cleaned (specks dropped, small holes filled, bores kept),
  duplicates merged, overlaps given to the smaller (more specific) mask.
* **Extrude** – top = median depth inside the mask; bottom = 75th percentile of depth in a 6 px ring
  around it (other objects excluded) = the surface it stands on; outline (holes kept) back-projected
  X = (u − cx)·z/fx at the top depth and extruded top → bottom. Parts under 2 mm tall are dropped.
* **Sweep** – for each yaw, two plates sit `gap` outside the target along the grasp axis, tips at
  `grasp_frac` of its height. Collision = FCL surface hit OR plate points inside another part;
  overlap = share of plate volume inside other parts; clearance = FCL min distance.
  Best = valid with most clearance, else collision-free with most clearance, else least overlap.

Assumptions: camera looks roughly straight down; depth is metric camera z, aligned with RGB;
each object is a vertical prism (no overhangs); the check is static (open gripper before closing).

Frames: camera = OpenCV (x right, y down, z away from camera); yaw measured from image +x toward +y.
