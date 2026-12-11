"""spatula_sim: masks (from your segmenter) + depth from a top camera -> extruded 3D parts ->
double-spatula gripper yaw sweep -> least-collision yaw per object. Collision geometry only.

    from spatula_sim import SpatulaGripSim
    sim = SpatulaGripSim()
    res = sim.grasp(target_mask, obstacle_masks, depth, K)      # one target, the rest obstacles
    res.target.yaw_deg
    # or several labelled objects at once:
    res = sim.run(masks={"gear": m1, "white ring": m2}, depth=depth, camera=K, targets="gear")
    print(res.report())
    yaw = res.grasps["gear"].yaw_deg
"""
from .masks import as_detections, clean_detections, load_mask, target_and_obstacles
from .sim import SimResult, SpatulaGripSim, load_depth, load_rgb
from .types import Camera, Detection, GraspResult, Part, SpatulaGripper, YawRow

__all__ = ["SpatulaGripSim", "SimResult", "SpatulaGripper", "Camera", "Detection", "Part", "GraspResult",
           "YawRow", "cheatsheet", "as_detections", "target_and_obstacles", "clean_detections", "load_rgb", "load_depth", "load_mask"]
__version__ = "0.3.0"


def cheatsheet() -> None:
    """Print the agent cheatsheet."""
    from pathlib import Path
    print((Path(__file__).with_name("CHEATSHEET.md")).read_text())
