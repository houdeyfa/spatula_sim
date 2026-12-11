"""Command line.

  One target, the rest obstacles (prints JSON with --json):
    python -m spatula_sim depth.npy camera.json --target-mask gear.png --obstacle ring.png --obstacle sun.png --json
  Several labelled masks (file name = label), sweep some or all:
    python -m spatula_sim depth.npy camera.json --mask gear.png --mask ring.png --target gear --out runs/x
  Agent cheatsheet:
    python -m spatula_sim cheatsheet

CAMERA is a camera.json ({fx, fy, cx, cy[, camera_pose]}) or "fx,fy,cx,cy". Depth in metres (see --depth-scale).
"""
import argparse
import json
import sys

from . import SpatulaGripSim, SpatulaGripper, cheatsheet


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["cheatsheet"]:
        cheatsheet()
        return
    p = argparse.ArgumentParser(prog="python -m spatula_sim", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("depth"); p.add_argument("camera")
    p.add_argument("--target-mask", help="mask PNG of the one object to grasp")
    p.add_argument("--obstacle", action="append", help="obstacle mask PNG (repeatable; one union PNG is fine)")
    p.add_argument("--no-multi-depth", action="store_true",
                   help="one union --obstacle PNG: one prism per blob instead of splitting it by depth")
    p.add_argument("--depth-jump", type=float, help="depth step (m) that splits a union mask; default min height")
    p.add_argument("--mask", action="append", help="labelled mask PNG, one per object (repeatable)")
    p.add_argument("--target", action="append", help="with --mask: part(s) to sweep; default all")
    p.add_argument("--image", help="RGB image, only for the saved overlay")
    p.add_argument("--step", type=float, default=5.0, help="yaw step, degrees")
    p.add_argument("--depth-scale", type=float, default=1.0, help="multiply depth by this (0.001 for mm)")
    p.add_argument("--finger", type=float, nargs=3, metavar=("W", "T", "L"), default=[0.020, 0.004, 0.030])
    p.add_argument("--max-opening", type=float, default=0.080)
    p.add_argument("--gap", type=float, default=0.003)
    p.add_argument("--margin", type=float, default=0.002)
    p.add_argument("--grasp-frac", type=float, default=0.6)
    p.add_argument("--out", help="save everything here")
    p.add_argument("--json", action="store_true", help="print the grasp result(s) as JSON only")
    a = p.parse_args(argv)
    if bool(a.target_mask) == bool(a.mask):
        p.error("give either --target-mask (+ --obstacle) or --mask")
    cam = a.camera if a.camera.endswith(".json") else [float(v) for v in a.camera.split(",")]
    g = SpatulaGripper(width=a.finger[0], thickness=a.finger[1], length=a.finger[2], max_opening=a.max_opening,
                       gap=a.gap, margin=a.margin, grasp_frac=a.grasp_frac)
    sim = SpatulaGripSim(gripper=g, step_deg=a.step, depth_scale=a.depth_scale, verbose=not a.json)
    if a.target_mask:
        obs = a.obstacle[0] if a.obstacle and len(a.obstacle) == 1 else a.obstacle   # one PNG = a union mask
        res = sim.grasp(a.target_mask, obs, a.depth, cam, rgb=a.image, out_dir=a.out,
                        accept_multi_depth=not a.no_multi_depth, depth_jump=a.depth_jump)
    else:
        res = sim.run(a.mask, a.depth, cam, rgb=a.image, targets=a.target, out_dir=a.out)
    if a.json:
        out = {k: {kk: vv for kk, vv in v.to_dict().items() if kk not in ("rows", "best")} | {
            "clearance_m": None if v.best is None else round(v.best.clearance, 5),
            "overlap_frac": None if v.best is None else round(v.best.overlap, 4),
            "opening_m": None if v.best is None else round(v.best.opening, 5),
            "hits": [] if v.best is None else v.best.hits} for k, v in res.grasps.items()}
        print(json.dumps(out, indent=2))
    else:
        print(res.report())
        if a.out:
            print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
