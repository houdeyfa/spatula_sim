# spatula_sim — agent cheatsheet

Picks the gripper yaw with the least collision for one object, for a two-plate ("double spatula")
parallel gripper, from a **top-down** depth image + segmentation masks. CPU only, ~0.5 s per target.

## Inputs (all the same H x W, aligned)
| arg | type |
|---|---|
| `target` | `np.ndarray (H, W)` bool or uint8 0/255 (also PIL image or PNG path) |
| `obstacles` | `list[np.ndarray (H, W)]`, or `np.ndarray (N, H, W)`, or one `np.ndarray (H, W)` union mask, or list of PNG paths, or `None`. A single union mask may cover several heights (e.g. a crop around the target minus the target): it is split by depth into one prism per height (`accept_multi_depth=True`, default) |
| `depth` | `np.ndarray (H, W)` float, **metres** (camera z), or `.npy` path. Millimetres -> `SpatulaGripSim(depth_scale=0.001)` |
| `K` | `(fx, fy, cx, cy)` tuple, or `np.ndarray (3, 3)`, or dict / `camera.json` with optional `camera_pose` (4x4 camera->world) for world outputs |

## Call
```python
from spatula_sim import SpatulaGripSim, SpatulaGripper
sim = SpatulaGripSim()                                  # gripper defaults below
res = sim.grasp(target, obstacles, depth, K)            # out_dir="runs/x" to save meshes/csv/glb
# union mask only: accept_multi_depth=True (default) splits it where depth jumps by >= depth_jump
# (default min_height = 2 mm); False = one prism per connected blob, at its median height
g = res.target
g.status          # 'valid' | 'tight' | 'collides' | 'too_wide'
g.yaw_deg         # best yaw, image plane, 0-180, from image +x (right) toward +y (down)
g.best_yaw_world_deg, g.center_world   # only if K has camera_pose
g.center_cam      # grasp point (x, y, plate-tip z), camera frame, metres
g.best.score      # max over yaws: clearance mm if free, -overlap % if colliding, -101 if too wide
g.best.clearance, g.best.overlap, g.best.opening, g.best.hits
g.valid_yaws      # every acceptable yaw
g.to_dict()       # JSON-ready, includes all yaw rows
```
Shell: `python -m spatula_sim depth.npy camera.json --target-mask t.png --obstacle o.png --json`

## Status -> what to do
- `valid`: collision-free, clearance >= margin. Use `yaw_deg`.
- `tight`: collision-free but < margin (2 mm). Usable with care, or pick another object.
- `collides`: every yaw hits something; `yaw_deg` is the least overlap. Pick another object first.
- `too_wide`: object wider than `max_opening` at every yaw. Not graspable with this gripper.

## Gripper (metres) — `SpatulaGripSim(gripper=SpatulaGripper(...))`
`width=0.020 thickness=0.004 length=0.030 max_opening=0.080 gap=0.003 grasp_frac=0.6 margin=0.002`; yaw step `step_deg=5`.

## Limits
Camera must look roughly straight down. Objects are extruded prisms (no overhangs). Only masked
things are obstacles: a loose union mask around the target is fine, it is split by depth. Static check of the open gripper; no physics, no closing simulation.
