"""Masks from your own segmenter -> tidy Detections (one non-overlapping mask per object).

Accepted mask inputs (all the size of the depth image):
    {"gear": mask, "white ring": mask}           label -> mask (array, PIL image or PNG path)
    [mask, mask, ...]                            labels become object0, object1 ... (or the PNG stem)
    [("gear", mask), ("gear", mask), ...]        repeated labels are fine (gear_0, gear_1 ...)
    [Detection(label, mask, score), ...]
    label image  HxW int array: 0 = background, each other id = one object
    mask stack   NxHxW bool/uint8 array
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from .types import Detection


def load_mask(x) -> np.ndarray:
    if isinstance(x, (str, Path)):
        x = Image.open(x).convert("L")
    a = np.asarray(x)
    return a > (127 if a.dtype == np.uint8 else 0.5) if a.dtype != bool else a


def as_detections(masks) -> list[Detection]:
    if isinstance(masks, dict):
        return [Detection(str(k), load_mask(v)) for k, v in masks.items()]
    if isinstance(masks, np.ndarray):
        if masks.ndim == 2 and masks.dtype != bool and len(np.unique(masks)) > 2:      # label image
            return [Detection(f"object{int(i)}", masks == i) for i in np.unique(masks) if i != 0]
        if masks.ndim == 2:
            masks = masks[None]
        return [Detection(f"object{i}", load_mask(m)) for i, m in enumerate(masks)]
    out = []
    for i, m in enumerate(masks):
        if isinstance(m, Detection):
            out.append(m)
        elif isinstance(m, tuple) and len(m) == 2 and isinstance(m[0], str):
            out.append(Detection(m[0], load_mask(m[1])))
        else:
            out.append(Detection(Path(m).stem if isinstance(m, (str, Path)) else f"object{i}", load_mask(m)))
    return out


def clean_mask(mask: np.ndarray, min_component_frac=0.1, max_hole_frac=0.02) -> np.ndarray:
    """Drop specks and fill only *small* holes: a ring gear's bore is real geometry and stays."""
    m = mask.astype(np.uint8)          # no morphological opening: it would shave off gear teeth
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m.astype(bool)
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= min_component_frac * areas.max())
    m = np.isin(lab, keep)
    inv = (~m).astype(np.uint8)                    # holes = background components not touching the border
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    H, W = m.shape
    for i in range(1, n):
        x, y, w, h, a = st[i]
        inner = x > 0 and y > 0 and x + w < W and y + h < H
        if inner and a < max_hole_frac * m.sum():
            m[lab == i] = True
    return m


def _iou(a, b):
    return float((a & b).sum()) / float((a | b).sum() + 1e-9)


def clean_detections(dets: list[Detection], min_area_px: int = 30, dedup_iou: float = 0.7,
                     exclusive: bool = True) -> list[Detection]:
    """Clean every mask, drop duplicates (same object from two prompts), make masks
    non-overlapping (shared pixels go to the *smaller* mask, i.e. the more specific object,
    so a gear sitting in a ring is cut out of the ring), drop tiny ones."""
    dets = [Detection(d.label, clean_mask(np.asarray(d.mask, bool)), d.score) for d in dets]
    dets.sort(key=lambda d: d.score, reverse=True)
    kept = []
    for d in dets:
        if d.mask.sum() and all(_iou(d.mask, k.mask) < dedup_iou for k in kept):
            kept.append(d)
    if exclusive:
        kept.sort(key=lambda d: int(d.mask.sum()))
        taken = np.zeros_like(kept[0].mask) if kept else None
        for d in kept:
            d.mask = d.mask & ~taken
            taken |= d.mask
    kept = [d for d in kept if d.mask.sum() >= min_area_px]
    kept.sort(key=lambda d: int(d.mask.sum()), reverse=True)
    return kept


def split_components(mask: np.ndarray, label: str = "obstacle", min_area_px: int = 30) -> list[Detection]:
    """One union mask -> one Detection per connected blob (each blob gets its own height)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(np.asarray(mask, np.uint8), connectivity=8)
    return [Detection(label, lab == i) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area_px]


def split_by_depth(mask: np.ndarray, depth: np.ndarray, jump: float, min_area_px: int = 30,
                   label: str = "obstacle", group: Optional[int] = None) -> list[Detection]:
    """Cut one mask into pieces of consistent height: union-find over 4-neighbours inside the
    mask, joining two pixels when both have valid depth and their depth differs by less than
    `jump` (metres). Pieces under min_area_px are dropped. No labels or fixed sizes involved."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = np.asarray(mask, bool) & np.isfinite(depth) & (depth > 0)
    idx = np.full(m.shape, -1, np.int64)
    n = int(m.sum())
    if n == 0:
        return []
    idx[m] = np.arange(n)
    rows, cols = [], []
    for a, b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),     # right neighbour
                 ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):    # down neighbour
        ok = m[a] & m[b] & (np.abs(depth[a] - depth[b]) < jump)
        rows.append(idx[a][ok]); cols.append(idx[b][ok])
    r, c = np.concatenate(rows), np.concatenate(cols)
    _, lab = connected_components(coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n)), directed=False)
    labels = np.full(m.shape, -1, np.int64)
    labels[m] = lab
    sizes = np.bincount(lab)
    return [Detection(label, labels == i, 1.0, group) for i in np.flatnonzero(sizes >= min_area_px)]


def _is_single_mask(x) -> bool:
    if isinstance(x, (str, Path, Image.Image)):
        return True
    return isinstance(x, np.ndarray) and x.ndim == 2 and (x.dtype == bool or len(np.unique(x)) <= 2)


def target_and_obstacles(target, obstacles, min_area_px: int = 30, dedup_iou: float = 0.7,
                         clean: bool = True, depth: Optional[np.ndarray] = None,
                         depth_jump: Optional[float] = None) -> list[Detection]:
    """[target, obstacle_0, obstacle_1, ...]. The target keeps every pixel it claims; obstacles
    lose their overlap with it (and with each other: smaller wins). A single 2D obstacle mask
    is split into its connected blobs, since separate objects have separate heights. If `depth`
    and `depth_jump` are given, each blob is split again by depth (split_by_depth), so a union
    mask covering several heights becomes one piece per height, all in group 0. Lists, stacks
    and paths are never split."""
    t = load_mask(target)
    t = clean_mask(t) if clean else t
    if obstacles is None:
        obs = []
    elif _is_single_mask(obstacles):
        obs = split_components(load_mask(obstacles), min_area_px=min_area_px)
    else:
        obs = as_detections(obstacles)
    if clean:
        obs = [Detection(d.label, clean_mask(d.mask), d.score) for d in obs]
    if depth is not None and depth_jump is not None and obstacles is not None and _is_single_mask(obstacles):
        d_ = np.asarray(depth, np.float32)
        obs = [p for d in obs for p in split_by_depth(d.mask & ~t, d_, depth_jump, min_area_px, group=0)]
    obs = [d for d in obs if _iou(d.mask, t) < dedup_iou]          # the target given twice
    obs.sort(key=lambda d: int(d.mask.sum()))
    taken = t.copy()
    for d in obs:
        d.mask = d.mask & ~taken
        taken |= d.mask
    obs = [d for d in obs if d.mask.sum() >= min_area_px]
    for i, d in enumerate(obs):
        d.label = f"obstacle_{i}" if d.label.startswith("object") or d.label == "obstacle" else d.label
    return [Detection("target", t)] + obs
