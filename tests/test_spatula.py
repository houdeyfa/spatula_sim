"""Synthetic tests. Run from the repo root:  python -m pytest -q tests"""
import numpy as np
import pytest

from spatula_sim import SpatulaGripSim, SpatulaGripper
from spatula_sim.masks import split_by_depth

K = (900.0, 900.0, 320.0, 240.0)
H, W = 480, 640
vv, uu = np.mgrid[0:H, 0:W]
dist = np.hypot(uu - 320, vv - 240)
TARGET = dist <= 14


def base_depth():
    d = np.full((H, W), 1.50, np.float32)       # table
    d[dist <= 120] = 1.46                       # floor disc
    d[TARGET] = 1.40                            # target top
    return d


def crop_minus_target():
    ys, xs = np.nonzero(TARGET)
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    a = np.zeros((H, W), bool)
    a[ys.min() - bh:ys.max() + bh + 1, xs.min() - bw:xs.max() + bw + 1] = True
    return a & ~TARGET


NEIGHBOUR = (uu >= 337) & (uu < 367) & (np.abs(vv - 240) <= 30)
WALL = (dist > 17) & (dist < 120) & (np.abs(uu - 320) > 12)


def scene(obj):
    d = base_depth()
    d[obj] = 1.36
    return d


def sweep(obstacles, depth, **kw):
    return SpatulaGripSim().grasp(TARGET, obstacles, depth, K, **kw).target


def summary(g):
    return g.valid_yaws, g.yaw_deg, g.status, [round(r.score, 6) for r in g.rows]


# ---------------------------------------------------------------- multi-depth union mask
def test_neighbour_union_flag_false_unchanged():
    g = sweep(crop_minus_target(), scene(NEIGHBOUR), accept_multi_depth=False)
    assert len(g.valid_yaws) == 36


def test_neighbour_union_flag_true():
    g = sweep(crop_minus_target(), scene(NEIGHBOUR), accept_multi_depth=True)
    assert 0.0 not in g.valid_yaws
    assert len(g.valid_yaws) == 11
    assert g.yaw_deg == 90.0


def test_wall_union():
    d = scene(WALL)
    g = sweep(crop_minus_target(), d, accept_multi_depth=True)
    assert 0.0 not in g.valid_yaws
    assert len(g.valid_yaws) == 5
    assert g.yaw_deg == 90.0
    assert len(sweep(crop_minus_target(), d, accept_multi_depth=False).valid_yaws) == 36


@pytest.mark.parametrize("obj", [NEIGHBOUR, WALL], ids=["neighbour", "wall"])
def test_union_matches_separate_mask(obj):
    d = scene(obj)
    union = sweep(crop_minus_target(), d, accept_multi_depth=True)
    sep = sweep([obj], d)
    assert union.valid_yaws == sep.valid_yaws
    assert union.yaw_deg == sep.yaw_deg
    assert union.status == sep.status


# ---------------------------------------------------------------- flag has no effect elsewhere
def test_lists_stacks_and_uniform_union_unaffected():
    d = scene(NEIGHBOUR)
    other = (np.hypot(uu - 250, vv - 240) <= 12)          # second, uniform-height object
    d[other] = 1.36
    for obs in ([NEIGHBOUR, other], np.stack([NEIGHBOUR, other]), NEIGHBOUR | other, None):
        assert summary(sweep(obs, d, accept_multi_depth=True)) == summary(sweep(obs, d, accept_multi_depth=False))


def test_split_by_depth_generic():
    d = scene(NEIGHBOUR)
    pieces = split_by_depth(crop_minus_target(), d, jump=0.002, min_area_px=30)
    tops = sorted(round(float(np.median(d[p.mask])), 3) for p in pieces)
    assert tops == [1.36, 1.46]
    assert all(p.group is None for p in pieces)


# ---------------------------------------------------------------- basics
def test_mask_formats_agree():
    d = scene(NEIGHBOUR)
    a = summary(sweep([NEIGHBOUR], d))
    assert summary(sweep(NEIGHBOUR[None], d)) == a
    assert summary(sweep(NEIGHBOUR.astype(np.uint8) * 255, d)) == a


def test_no_obstacles_all_valid_and_score_max():
    g = sweep(None, base_depth())
    assert len(g.valid_yaws) == 36
    assert g.best.score == max(r.score for r in g.rows)


def test_too_wide():
    sim = SpatulaGripSim(gripper=SpatulaGripper(max_opening=0.010))
    g = sim.grasp(TARGET, None, base_depth(), K).target
    assert g.status == "too_wide"


def test_cli_single_union_png(tmp_path):
    from PIL import Image
    from spatula_sim.__main__ import main
    import json, contextlib, io
    d = scene(NEIGHBOUR)
    np.save(tmp_path / "depth.npy", d)
    Image.fromarray(TARGET.astype(np.uint8) * 255).save(tmp_path / "t.png")
    Image.fromarray(crop_minus_target().astype(np.uint8) * 255).save(tmp_path / "o.png")
    out = {}
    for flag in ([], ["--no-multi-depth"]):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main([str(tmp_path / "depth.npy"), ",".join(map(str, K)), "--target-mask", str(tmp_path / "t.png"),
                  "--obstacle", str(tmp_path / "o.png"), "--json", *flag])
        out[bool(flag)] = json.loads(buf.getvalue())["target"]
    assert out[False]["best_yaw_deg"] == 90.0 and len(out[False]["valid_yaws_deg"]) == 11
    assert len(out[True]["valid_yaws_deg"]) == 36
