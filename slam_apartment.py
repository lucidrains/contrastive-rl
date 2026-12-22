#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "contrastive-rl-pytorch",
#     "einops>=0.8.2",
#     "ema-pytorch>=0.8.3",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "matplotlib",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.2.0",
#     "numpy",
#     "supermimic-pytorch>=0.2.0",
#     "torch>=2.5",
#     "torch-einops-utils>=0.2.10",
#     "tqdm",
#     "vit-pytorch>=1.27.4",
#     "x-mlps-pytorch>=0.7.2",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# ///

"""
Real2Sim2Real phone-SLAM to structured apartment layout for generalized robot navigation
(Unitree Go2 quadruped, MicroDuck biped, or custom MJCF via `apartment_robots.py`).

  1. Streaming `TTTWrapper(SemanticVGGT)` (`vit-pytorch>=1.27.4`) processes 48x64 wide-angle
     phone walkthroughs as overlapping local submaps (`chunk_size = 5, overlap = 2`), adapting
     fast weights online via overlap depth, semantic, and relative-motion consistency.
  2. Coarse-to-fine 3D RGB-D + semantic direct alignment, cross-room `place_emb` loop closures,
     Manhattan yaw stabilization, and Huber-IRLS SE(2) pose-graph optimization support both
     `vision_only` (camera + IMU gravity) and `vio` modes — scale-normalized internally so a
     single trained SLAM checkpoint scans apartments zero-shot at any `WorldConfig.scale` (e.g.
     1.0x MicroDuck or 3.5x Unitree Go2).
  3. A geometry-only `BEVLayoutNet` denoises the splatted BEV, and a rectilinear vectorizer
     recovers airtight walls, furniture, doorways, and calibrated room colors into `layout.json` + `.py`.
  4. `train_apartment.py --robot <name> --layout_path <json> --vision_only` trains a pure-pixel
     policy strictly inside the scanned layout, then evaluates zero-shot in the unseen real apartment.
"""

from __future__ import annotations

import colorsys
import copy
import json
import math
import multiprocessing as mp
import os
import time
import warnings
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import NamedTuple

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')
warnings.filterwarnings('ignore', message = r'.*ARB_clip_control.*')

import fire
import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np

matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import einsum, rearrange, repeat
from torch_einops_utils import cast_tensor
from torch_einops_utils.shape import default, exists
from tqdm import tqdm

from vit_pytorch.ttt_wrapper import TTTWrapper
from vit_pytorch.vggt import VGGT, identity, l2norm

import train_apartment as tma
from apartment_robots import (
    DEFAULT_WORLD,
    WorldConfig,
    get_robot,
)
from train_apartment import (
    CLUTTER_RANGE,
    GRID_NX,
    GRID_NY,
    GRID_RES,
    HALF_H,
    HALF_W,
    POOL_CAP,
    POOL_SPECS,
    PROC_PAL,
    ROBOT_RADIUS,
    WALL_HEIGHT,
    WALL_THICK,
    ApartmentEnv,
    Doorway,
    Geom,
    Layout,
    LearnedCommandWalker,
    StereoVisionApartmentActor,
    StereoVisualLocalizer,
    clamp,
    flood_fill,
    free_space_grid,
    geom_bounds,
    grid_xy,
    in_box,
    largest_component,
    layout_from_spec,
    load_layout_json,
    make_scene_xml,
    pack_obstacles,
    populate_procedural_clutter,
    resolve_layout,
    room_center,
    scale_doorway,
    scale_geom,
    select_device,
    set_geom_bounds,
    xy_to_grid,
    yaw_quat,
)

# constants

PHONE_H, PHONE_W = 48, 64
PHONE_FOVY = 72.0
PHONE_FY = 0.5 * PHONE_H / math.tan(0.5 * math.radians(PHONE_FOVY))
PHONE_FX = PHONE_FY
PHONE_CX, PHONE_CY = 0.5 * (PHONE_W - 1), 0.5 * (PHONE_H - 1)
MAX_DEPTH = 4.5

# semantic classes: 0=empty/outside, 1=floor/rug, 2=wall, 3=static_furniture, 4=transient_clutter
NUM_SEM = 5
BEV_IN_CH = 18

# empirically measured MuJoCo SCENE_XML oblique-view shading-to-albedo multipliers (floor, wall, furniture)
K_FLOOR_RGB = np.array([1.13, 1.13, 1.13], np.float32)
K_WALL_RGB = np.array([0.56, 0.55, 0.53], np.float32)
K_FURN_RGB = np.array([0.85, 0.84, 0.82], np.float32)

CHUNK_SIZE, CHUNK_OVERLAP = 5, 2
CHUNK_STRIDE = CHUNK_SIZE - CHUNK_OVERLAP


# geometry & camera utilities

def wrap_angle(a: float | np.ndarray):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def phone_cam_rot(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Camera-to-world 3x3 rotation (MuJoCo convention: +X right, +Y up, -Z forward)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    fwd = np.array([cy * cp, sy * cp, sp], np.float64)
    right0 = np.array([sy, -cy, 0.0], np.float64)
    up0 = np.cross(right0, fwd)
    right = cr * right0 + sr * up0
    up = -sr * right0 + cr * up0
    return np.column_stack((right, up, -fwd))


def _make_cam_ray_grid() -> np.ndarray:
    u = (np.arange(PHONE_W, dtype = np.float32) - PHONE_CX) / PHONE_FX
    v = (PHONE_CY - np.arange(PHONE_H, dtype = np.float32)) / PHONE_FY
    uu, vv = np.meshgrid(u, v)
    return np.stack((uu, vv, -np.ones_like(uu)), axis = -1)


_CAM_RAY_GRID = _make_cam_ray_grid()


def gravity_ray_map(pitch: float, roll: float) -> np.ndarray:
    """Unit camera rays in gravity-aligned local frame (yaw=0): (3, H, W)."""
    rot = phone_cam_rot(0.0, pitch, roll).astype(np.float32)
    rays = np.einsum('ij,hwj->ihw', rot, _CAM_RAY_GRID)
    return rays / np.linalg.norm(rays, axis = 0, keepdims = True).clip(1e-6)


def gravity_ray_maps_batch(pitch_roll: np.ndarray) -> np.ndarray:
    return np.stack([gravity_ray_map(float(p), float(r)) for p, r in pitch_roll], axis = 0)


def backproject_local(depth: np.ndarray, pitch: float, roll: float) -> np.ndarray:
    """Backproject z-buffer depth (H, W) into gravity-aligned yaw=0 camera frame (H, W, 3)."""
    rot = phone_cam_rot(0.0, pitch, roll).astype(np.float32)
    pts_cam = _CAM_RAY_GRID * depth[..., None]
    return np.einsum('ij,hwj->hwi', rot, pts_cam)


def _rel_se2(p_a: np.ndarray, p_b: np.ndarray) -> tuple[float, float, float]:
    ca, sa = math.cos(float(p_a[2])), math.sin(float(p_a[2]))
    dxw, dyw = float(p_b[0] - p_a[0]), float(p_b[1] - p_a[1])
    return ca * dxw + sa * dyw, -sa * dxw + ca * dyw, float(wrap_angle(float(p_b[2] - p_a[2])))


def _inv_se2(dx: float, dy: float, th: float) -> tuple[float, float, float]:
    c, s = math.cos(th), math.sin(th)
    return -(c * dx + s * dy), -(-s * dx + c * dy), float(wrap_angle(-th))


def _compose_se2(p: np.ndarray, dx: float, dy: float, dth: float) -> np.ndarray:
    c, s = math.cos(float(p[2])), math.sin(float(p[2]))
    return np.array([float(p[0]) + c * dx - s * dy, float(p[1]) + s * dx + c * dy, float(wrap_angle(float(p[2]) + dth))], np.float32)


def _morph_dilate(mask: np.ndarray, r: int = 1, pad_val: bool = False) -> np.ndarray:
    out = mask.copy()
    for _ in range(r):
        p = np.pad(out, 1, constant_values = pad_val)
        out = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[1:-1, 1:-1]
    return out


def _morph_dilate_sq(mask: np.ndarray, r: int = 1, pad_val: bool = False) -> np.ndarray:
    out = mask.copy()
    for _ in range(r):
        p = np.pad(out, 1, constant_values = pad_val)
        out = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, 1:-1]
        p = np.pad(out, 1, constant_values = pad_val)
        out = p[1:-1, :-2] | p[1:-1, 2:] | p[1:-1, 1:-1]
    return out


def _morph_erode_sq(mask: np.ndarray, r: int = 1) -> np.ndarray:
    return ~_morph_dilate_sq(~mask, r, pad_val = True)


def _morph_erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    return ~_morph_dilate(~mask, r, pad_val = True)


def _connected_components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    visited, comps = np.zeros_like(mask, bool), []
    for ix, iy in np.argwhere(mask):
        if not visited[ix, iy]:
            comps.append(flood_fill(mask, (int(ix), int(iy)), visited))
    return comps


def _is_graph_connected(nodes: list, edges: list[tuple]) -> bool:
    if len(nodes) <= 1:
        return True
    adj = {u: [] for u in nodes}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    visited, q = {nodes[0]}, deque([nodes[0]])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)
    return len(visited) == len(nodes)


# diverse random apartment generator (3-7 rooms, L/T/alcove/BSP, multi-part furniture & rugs)

_FLOOR_PALETTE = (
    (0.84, 0.75, 0.62, 1.0), (0.86, 0.84, 0.78, 1.0), (0.64, 0.74, 0.64, 1.0),
    (0.46, 0.44, 0.42, 1.0), (0.66, 0.78, 0.84, 1.0), (0.58, 0.43, 0.30, 1.0),
    (0.78, 0.64, 0.56, 1.0), (0.68, 0.62, 0.78, 1.0), (0.76, 0.78, 0.56, 1.0),
    (0.56, 0.68, 0.76, 1.0), (0.82, 0.70, 0.50, 1.0), (0.60, 0.54, 0.48, 1.0),
)


def _rand_rgb(rng: np.random.Generator, h: tuple[float, float], s: tuple[float, float], v: tuple[float, float]) -> tuple[float, float, float, float]:
    r, g, b = colorsys.hsv_to_rgb(float(rng.uniform(*h)) % 1.0, float(rng.uniform(*s)), float(rng.uniform(*v)))
    return (round(r, 3), round(g, 3), round(b, 3), 1.0)


class RandomApartmentGenerator:
    """
    Generates diverse, realistic 3-7 room apartments across 4 architectural families:
      - Rectangular BSP partitions (with narrow 0.54m+ closets/baths),
      - Main body + protruding alcove/closet (varied side & size),
      - L-shaped / corner-cutout floorplans,
      - 2x3 / hallway-spine multi-room layouts,
    complete with multi-part furniture (tables with legs, sofas, beds, cabinets, stools/plants),
    distinct room floors, colorful rugs, and procedural clutter.
    """
    def __init__(self, seed: int, world: WorldConfig = DEFAULT_WORLD):
        self.rng = np.random.default_rng(seed)
        self.world = world

    def _split_bsp(self, rect: tuple[float, float, float, float], target_n: int, min_dim: float = 0.56) -> list[tuple[float, float, float, float]]:
        rects = [rect]
        for _ in range(target_n * 4):
            if len(rects) >= target_n:
                break
            cands = []
            for idx, (x0, x1, y0, y1) in enumerate(rects):
                w, h = x1 - x0, y1 - y0
                if max(w, h) >= 2.0 * min_dim + 0.08:
                    cands.append((w * h, idx))
            if not cands:
                break
            cands.sort(reverse = True)
            _, idx = cands[0 if self.rng.random() < 0.72 else int(self.rng.integers(0, min(2, len(cands))))]
            x0, x1, y0, y1 = rects.pop(idx)
            w, h = x1 - x0, y1 - y0
            split_x = (w >= 2.0 * min_dim + 0.08) and (h < 2.0 * min_dim + 0.08 or (w / max(h, 1e-3) > float(self.rng.uniform(0.82, 1.25))))
            if split_x:
                lo, hi = x0 + min_dim, x1 - min_dim
                sx = round(float(self.rng.uniform(lo, hi)) / GRID_RES) * GRID_RES
                rects.extend([(x0, sx, y0, y1), (sx, x1, y0, y1)])
            else:
                lo, hi = y0 + min_dim, y1 - min_dim
                sy = round(float(self.rng.uniform(lo, hi)) / GRID_RES) * GRID_RES
                rects.extend([(x0, x1, y0, sy), (x0, x1, sy, y1)])
        return rects

    def _make_rects(self) -> list[tuple[float, float, float, float]]:
        rng = self.rng
        kind = int(rng.choice([0, 1, 2, 3], p = [0.35, 0.30, 0.20, 0.15]))
        snap = lambda v: round(float(v) / GRID_RES) * GRID_RES

        if kind == 1:
            # Main rectangle + protruding closet/alcove (like ProceduralApartment, random side & flip!)
            hw = snap(rng.uniform(1.32, 1.66))
            hh = snap(rng.uniform(1.00, 1.22))
            pro_w = snap(rng.uniform(0.56, 0.74))
            pro_h = snap(rng.uniform(0.84, min(1.24, 2.0 * hh - 0.16)))
            x_off = snap(-0.5 * pro_w)
            main = (x_off - hw, x_off + hw, -hh, hh)
            rects = self._split_bsp(main, int(rng.integers(4, 6)), min_dim = 0.58)
            y_base = snap(rng.uniform(-hh, hh - pro_h))
            rects.append((x_off + hw, x_off + hw + pro_w, y_base, y_base + pro_h))
            if rng.random() < 0.5:
                rects = [(-x1, -x0, y0, y1) for x0, x1, y0, y1 in rects]
            if rng.random() < 0.5:
                rects = [(x0, x1, -y1, -y0) for x0, x1, y0, y1 in rects]
            return rects

        hw, hh = snap(rng.uniform(1.48, 1.96)), snap(rng.uniform(0.96, 1.22))
        n_rooms = int(rng.integers(4, 7))
        rects = self._split_bsp((-hw, hw, -hh, hh), n_rooms + (1 if kind == 2 else 0), min_dim = 0.56)

        if kind == 2 and len(rects) >= 5:
            # Drop one corner room to create clean concave L-shaped floorplan
            corners = [i for i, (x0, x1, y0, y1) in enumerate(rects)
                       if (abs(x0 + hw) < 0.05 or abs(x1 - hw) < 0.05) and (abs(y0 + hh) < 0.05 or abs(y1 - hh) < 0.05)]
            if corners:
                rng.shuffle(corners)
                for ci in corners:
                    cand = [r for k, r in enumerate(rects) if k != ci]
                    if self._is_connected(cand):
                        rects = cand
                        break
        elif kind == 3:
            # 2-row asymmetric grid (5-6 rooms)
            y_mid = snap(rng.uniform(-0.18, 0.18))
            nx_top, nx_bot = int(rng.integers(2, 4)), int(rng.integers(2, 4))
            rects = []
            for y0, y1, nx in ((-hh, y_mid, nx_bot), (y_mid, hh, nx_top)):
                cuts = [-hw]
                for k in range(1, nx):
                    frac = (k + float(rng.uniform(-0.16, 0.16))) / nx
                    cuts.append(snap(-hw + frac * 2.0 * hw))
                cuts.append(hw)
                if all(cuts[k + 1] - cuts[k] >= 0.56 for k in range(nx)):
                    rects.extend((cuts[k], cuts[k + 1], y0, y1) for k in range(nx))
            if len(rects) < 4:
                rects = self._split_bsp((-hw, hw, -hh, hh), 5, min_dim = 0.58)
        return rects

    @staticmethod
    def _shared_edges(rects: list[tuple[float, float, float, float]]) -> list[tuple[int, int, str, float, float, float]]:
        edges = []
        for i in range(len(rects)):
            ax0, ax1, ay0, ay1 = rects[i]
            for j in range(i + 1, len(rects)):
                bx0, bx1, by0, by1 = rects[j]
                if abs(ax1 - bx0) < 0.03 or abs(bx1 - ax0) < 0.03:
                    x = ax1 if abs(ax1 - bx0) < 0.03 else bx1
                    lo, hi = max(ay0, by0), min(ay1, by1)
                    if hi - lo >= 0.56:
                        edges.append((i, j, 'y', x, lo, hi))
                elif abs(ay1 - by0) < 0.03 or abs(by1 - ay0) < 0.03:
                    y = ay1 if abs(ay1 - by0) < 0.03 else by1
                    lo, hi = max(ax0, bx0), min(ax1, bx1)
                    if hi - lo >= 0.56:
                        edges.append((i, j, 'x', y, lo, hi))
        return edges

    def _is_connected(self, rects: list[tuple[float, float, float, float]]) -> bool:
        return _is_graph_connected(list(range(len(rects))), [(i, j) for i, j, *_ in self._shared_edges(rects)])

    def build(
        self, clutter_range: tuple[int, int] = CLUTTER_RANGE, clutter_seed: int | None = None,
        *, block_doorways: bool = False, door_block_prob: float = 0.0,
    ) -> Layout:
        rng, ht, hh = self.rng, 0.5 * WALL_THICK, 0.5 * WALL_HEIGHT
        rects = self._make_rects()
        # Center inside [-HALF_W + 0.08, HALF_W - 0.08]
        xs_all = [v for r in rects for v in r[:2]]
        ys_all = [v for r in rects for v in r[2:]]
        cx0, cy0 = 0.5 * (min(xs_all) + max(xs_all)), 0.5 * (min(ys_all) + max(ys_all))
        cx0 = round(cx0 / GRID_RES) * GRID_RES
        cy0 = round(cy0 / GRID_RES) * GRID_RES
        rects = [(x0 - cx0, x1 - cx0, y0 - cy0, y1 - cy0) for x0, x1, y0, y1 in rects]

        n = len(rects)
        rnames = [f'room_{i}' for i in range(n)]
        rooms = {rnames[i]: (r[0] + ht, r[1] - ht, r[2] + ht, r[3] - ht) for i, r in enumerate(rects)}
        pools: dict[str, list[Geom]] = {k: [] for k in POOL_CAP}

        wall_c = _rand_rgb(rng, (0.06, 0.14), (0.08, 0.24), (0.74, 0.88))
        out_c = (round(wall_c[0] * 0.94, 3), round(wall_c[1] * 0.94, 3), round(wall_c[2] * 0.93, 3), 1.0)
        wood_c = PROC_PAL['wood'][int(rng.integers(0, len(PROC_PAL['wood'])))]
        dwood_c = (*[round(c * 0.68, 3) for c in wood_c[:3]], 1.0)
        sofa_c = PROC_PAL['sofa'][int(rng.integers(0, len(PROC_PAL['sofa'])))]
        duvet_c = PROC_PAL['duvet'][int(rng.integers(0, len(PROC_PAL['duvet'])))]

        # Spanning tree + extra loop doorways
        shared = self._shared_edges(rects)
        rng.shuffle(shared)
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        open_edges, closed_edges = [], []
        for e in shared:
            ra, rb = find(e[0]), find(e[1])
            if ra != rb:
                parent[ra] = rb
                open_edges.append(e)
            elif rng.random() < 0.62:
                open_edges.append(e)
            else:
                closed_edges.append(e)

        wx = lambda y, a, b, rgba, kind: Geom('box', 0.5 * (a + b), y, hh, (0.5 * (b - a), ht, hh), 0.0, rgba, kind)
        wy = lambda x, a, b, rgba, kind: Geom('box', x, 0.5 * (a + b), hh, (ht, 0.5 * (b - a), hh), 0.0, rgba, kind)

        # Exact outer walls by subtracting shared interior intervals from each room's 4 sides
        def subtract_intervals(lo: float, hi: float, cuts: list[tuple[float, float]]) -> list[tuple[float, float]]:
            segs = [(lo, hi)]
            for c0, c1 in cuts:
                nxt = []
                for a, b in segs:
                    if c1 <= a + 0.02 or c0 >= b - 0.02:
                        nxt.append((a, b))
                    else:
                        if c0 > a + 0.02: nxt.append((a, c0))
                        if c1 < b - 0.02: nxt.append((c1, b))
                segs = nxt
            return segs

        walls: list[Geom] = []
        for i, (x0, x1, y0, y1) in enumerate(rects):
            for axis, coord, lo, hi in (('y', x0, y0, y1), ('y', x1, y0, y1), ('x', y0, x0, x1), ('x', y1, x0, x1)):
                cuts = [(elo, ehi) for a, b, ax, c, elo, ehi in shared if (a == i or b == i) and ax == axis and abs(c - coord) < 0.03]
                for a, b in subtract_intervals(lo, hi, cuts):
                    if b - a > 0.05:
                        walls.append((wx if axis == 'x' else wy)(coord, a - ht, b + ht, out_c, 'outer_wall'))

        for _, _, axis, coord, lo, hi in closed_edges:
            if hi - lo > 0.05:
                walls.append((wx if axis == 'x' else wy)(coord, lo - ht, hi + ht, wall_c, 'wall'))

        doors, door_pts, adj_set = [], [], {rn: set() for rn in rnames}
        for i, j, axis, coord, lo, hi in open_edges:
            span = hi - lo
            dw = min(span - 0.14, float(rng.uniform(0.52, 0.68)))
            dw = max(0.46, dw)
            margin = max(0.06, 0.5 * dw + 0.06)
            dc = 0.5 * (lo + hi) if (hi - lo <= 2.0 * margin + 0.04) else float(rng.uniform(lo + margin, hi - margin))
            d0, d1 = max(lo + 0.05, dc - 0.5 * dw), min(hi - 0.05, dc + 0.5 * dw)
            mk = wx if axis == 'x' else wy
            for a, b in ((lo, d0), (d1, hi)):
                if b - a > 0.05:
                    walls.append(mk(coord, a, b, wall_c, 'wall'))
            px, py = (0.5 * (d0 + d1), coord) if axis == 'x' else (coord, 0.5 * (d0 + d1))
            door_pts.append(np.array([px, py], np.float32))
            ra, rb = rnames[i], rnames[j]
            adj_set[ra].add(rb)
            adj_set[rb].add(ra)
            doors.append(Doorway(axis, float(px), float(py), float(d1 - d0), (ra, rb), True))

        # mark bridge doors non-blockable
        final_doors = [
            Doorway(
                d.axis, d.cx, d.cy, d.width, d.rooms,
                _is_graph_connected(rnames, [d2.rooms for m, d2 in enumerate(doors) if m != k]),
            )
            for k, d in enumerate(doors)
        ]
        pools['walls'] = walls[:POOL_CAP['walls']]

        # Distinct vivid floor colors + rugs
        pal_idx = list(rng.permutation(len(_FLOOR_PALETTE)))
        room_cols = {}
        for i, rn in enumerate(rnames):
            base = _FLOOR_PALETTE[pal_idx[i % len(pal_idx)]]
            jitter = rng.uniform(-0.04, 0.04, size = 3)
            col = tuple(round(clamp(base[c] + float(jitter[c]), 0.22, 0.90), 3) for c in range(3)) + (1.0,)
            room_cols[rn] = col
            x0, x1, y0, y1 = rooms[rn]
            pools['floor_patches'].append(Geom('box', 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0015, (0.5 * (x1 - x0) + 0.012, 0.5 * (y1 - y0) + 0.012, 0.0015), 0.0, col))

        # Place multi-part realistic furniture + rugs in each room
        def can_place(cx, cy, sx, sy, door_pad = 0.24, gap = 0.05) -> bool:
            if any(abs(cx - float(d[0])) < sx + door_pad and abs(cy - float(d[1])) < sy + door_pad for d in door_pts):
                return False
            if any(abs(cx - g.cx) < sx + g.size[0] + gap and abs(cy - g.cy) < sy + (g.size[1] if g.shape == 'box' else g.size[0]) + gap for g in (*pools['col_boxes'], *pools['col_cyls'])):
                return False
            return True

        vb, vc = pools['vis_boxes'], pools['vis_cyls']
        for rn, (x0, x1, y0, y1) in rooms.items():
            w, h = x1 - x0, y1 - y0
            # Optional contrasting rug
            if len(pools['floor_patches']) < POOL_CAP['floor_patches'] and w > 0.72 and h > 0.72 and rng.random() < 0.55:
                rug_c = PROC_PAL['rug'][int(rng.integers(0, len(PROC_PAL['rug'])))]
                if float(np.linalg.norm(np.array(rug_c[:3]) - np.array(room_cols[rn][:3]))) < 0.16:
                    rug_c = _rand_rgb(rng, (0.0, 1.0), (0.35, 0.65), (0.55, 0.85))
                rsx, rsy = clamp(w * float(rng.uniform(0.22, 0.34)), 0.14, 0.40), clamp(h * float(rng.uniform(0.22, 0.34)), 0.14, 0.34)
                rcx = clamp(0.5 * (x0 + x1) + float(rng.uniform(-0.10, 0.10)), x0 + rsx + 0.08, x1 - rsx - 0.08)
                rcy = clamp(0.5 * (y0 + y1) + float(rng.uniform(-0.10, 0.10)), y0 + rsy + 0.08, y1 - rsy - 0.08)
                pools['floor_patches'].append(Geom('box', rcx, rcy, 0.004, (rsx, rsy, 0.002), 0.0, rug_c))

            n_items = int(rng.integers(1, 4)) if (w * h > 0.95) else int(rng.integers(1, 3))
            for k_it in range(n_items):
                style = int(rng.integers(0, 5))
                if style == 4 and len(pools['col_cyls']) < POOL_CAP['col_cyls'] - 2:
                    r = float(rng.uniform(0.065, 0.095))
                    for _ in range(12):
                        cx, cy = float(rng.uniform(x0 + r + 0.06, x1 - r - 0.06)), float(rng.uniform(y0 + r + 0.06, y1 - r - 0.06))
                        if can_place(cx, cy, r, r, door_pad = 0.22):
                            pools['col_cyls'].append(Geom('cyl', cx, cy, 0.13, (r, 0.13, 0.0), 0.0, (0.0,) * 4, 'furniture'))
                            vc.append(Geom('cyl', cx, cy, 0.06, (r * 0.82, 0.06, 0.0), 0.0, (0.68, 0.36, 0.22, 1.0)))
                            vc.append(Geom('cyl', cx, cy, 0.16, (r * 1.02, 0.065, 0.0), 0.0, (0.22, 0.54, 0.26, 1.0) if rng.random() < 0.6 else sofa_c))
                            break
                    continue

                if len(pools['col_boxes']) >= POOL_CAP['col_boxes'] - 4:
                    continue
                su = lambda lo, hi: float(rng.uniform(min(lo, hi), max(lo, hi)))
                wall_hug = (style in (0, 1, 2))
                if style == 0:  # table with legs
                    sx, sy, fh = su(0.08, min(0.22, max(0.09, 0.26 * w))), su(0.08, min(0.22, max(0.09, 0.26 * h))), su(0.14, 0.19)
                elif style == 1:  # cabinet / counter against wall
                    horiz = (w >= h) if rng.random() < 0.7 else (h > w)
                    sx = su(0.12, min(0.34, max(0.13, 0.36 * w))) if horiz else su(0.075, 0.115)
                    sy = su(0.075, 0.115) if horiz else su(0.12, min(0.34, max(0.13, 0.36 * h)))
                    fh = su(0.15, 0.25)
                elif style == 2 and w > 0.95 and h > 0.95:  # bed or sofa
                    sx, sy, fh = su(0.15, 0.25), su(0.20, 0.32), su(0.13, 0.18)
                else:  # freestanding coffee table / dresser
                    sx, sy, fh = su(0.08, min(0.18, max(0.09, 0.24 * w))), su(0.08, min(0.18, max(0.09, 0.24 * h))), su(0.13, 0.22)

                if x1 - x0 < 2.0 * sx + 0.18 or y1 - y0 < 2.0 * sy + 0.18:
                    continue
                px_m, py_m = min(0.12, 0.45 * (x1 - x0 - 2.0 * sx)), min(0.12, 0.45 * (y1 - y0 - 2.0 * sy))
                for _ in range(14):
                    if wall_hug and rng.random() < 0.75:
                        side = int(rng.integers(0, 4))
                        cx = x0 + sx + 0.03 if side == 0 else (x1 - sx - 0.03 if side == 1 else float(rng.uniform(x0 + sx + px_m, x1 - sx - px_m)))
                        cy = y0 + sy + 0.03 if side == 2 else (y1 - sy - 0.03 if side == 3 else float(rng.uniform(y0 + sy + py_m, y1 - sy - py_m)))
                    else:
                        cx, cy = float(rng.uniform(x0 + sx + px_m, x1 - sx - px_m)), float(rng.uniform(y0 + sy + py_m, y1 - sy - py_m))
                    if not can_place(cx, cy, sx, sy):
                        continue
                    pools['col_boxes'].append(Geom('box', cx, cy, 0.13, (sx, sy, 0.13), 0.0, (0.0,) * 4, 'furniture'))
                    if style == 0 and len(vc) + 4 <= POOL_CAP['vis_cyls']:
                        vb.append(Geom('box', cx, cy, fh, (sx, sy, 0.015), 0.0, wood_c))
                        lhh = 0.5 * (fh - 0.015)
                        vc.extend(Geom('cyl', cx + lx * (sx - 0.022), cy + ly * (sy - 0.022), lhh, (0.014, lhh, 0.0), 0.0, dwood_c) for lx in (-1., 1.) for ly in (-1., 1.))
                    elif style == 2:
                        vb.append(Geom('box', cx, cy, 0.5 * fh, (sx, sy, 0.5 * fh), 0.0, dwood_c))
                        vb.append(Geom('box', cx, cy, fh + 0.01, (sx * 0.92, sy * 0.85, 0.016), 0.0, duvet_c if rng.random() < 0.5 else sofa_c))
                    else:
                        col = (0.86, 0.84, 0.78, 1.0) if rng.random() < 0.35 else (wood_c if rng.random() < 0.55 else sofa_c)
                        vb.append(Geom('box', cx, cy, 0.5 * fh, (sx, sy, 0.5 * fh), 0.0, col))
                        vb.append(Geom('box', cx, cy, fh + 0.006, (sx + 0.005, sy + 0.005, 0.009), 0.0, dwood_c if col[0] > 0.75 else (0.92, 0.90, 0.86, 1.0)))
                    break

        crng = np.random.default_rng(clutter_seed) if exists(clutter_seed) else rng
        s = self.world.scale
        if s != 1.0:
            rooms = {k: tuple(v * s for v in box) for k, box in rooms.items()}
            pools = {k: [scale_geom(g, s) for g in gs] for k, gs in pools.items()}
            final_doors = [scale_doorway(d, s) for d in final_doors]
            door_pts = [p * s for p in door_pts]
        fgrid = populate_procedural_clutter(rooms, pools, door_pts, crng, clutter_range, world = self.world)
        adj = {rn: tuple(sorted(adj_set[rn])) for rn in rnames}
        return Layout(rooms = rooms, pools = pools, adj = adj, free_grid = fgrid, doors = tuple(final_doors), world = self.world)


# ground-truth BEV rasterization (for training geometry-only BEVLayoutNet & evaluation)

def rasterize_gt_bev(lay: Layout) -> dict[str, np.ndarray]:
    w = lay.world
    s = w.scale
    xs, ys = grid_xy(np.arange(GRID_NX, dtype = np.float32), np.arange(GRID_NY, dtype = np.float32), w)
    gx, gy = np.meshgrid(xs, ys, indexing = 'ij')
    pts = np.stack((gx.ravel(), gy.ravel()), axis = -1)

    floor = np.zeros((GRID_NX, GRID_NY), np.float32)
    wall = np.zeros((GRID_NX, GRID_NY), np.float32)
    door = np.zeros((GRID_NX, GRID_NY), np.float32)
    furn = np.zeros((GRID_NX, GRID_NY), np.float32)
    furn_h = np.zeros((GRID_NX, GRID_NY), np.float32)
    floor_rgb = np.zeros((3, GRID_NX, GRID_NY), np.float32)
    obs_rgb = np.zeros((3, GRID_NX, GRID_NY), np.float32)

    for box in lay.rooms.values():
        floor = np.maximum(floor, in_box(gx, gy, box, 0.5 * w.wall_thick + 0.015 * s).astype(np.float32))
    for g in sorted(lay.pools['floor_patches'], key = lambda g: g.cz):
        m = (np.abs(gx - g.cx) <= g.size[0] + 0.01 * s) & (np.abs(gy - g.cy) <= g.size[1] + 0.01 * s)
        floor_rgb[:, m] = np.array(g.rgba[:3], np.float32)[:, None]

    if lay.pools['walls']:
        wd = tma.obstacle_clearance(pts, pack_obstacles(lay.pools['walls'])).reshape(GRID_NX, GRID_NY)
        wall = (wd <= 0.012 * s).astype(np.float32)
        wc = np.median([g.rgba[:3] for g in lay.pools['walls']], axis = 0).astype(np.float32)
        obs_rgb[:, wall > 0.5] = wc[:, None]

    for d in lay.doors:
        hw, hd = 0.5 * d.width + 0.02 * s, 0.09 * s
        m = (np.abs(gx - d.cx) <= (hw if d.axis == 'x' else hd)) & (np.abs(gy - d.cy) <= (hd if d.axis == 'x' else hw))
        door = np.maximum(door, m.astype(np.float32))

    # Static furniture only (excludes transient floor clutter!)
    for g in (*lay.pools['col_boxes'], *lay.pools['col_cyls']):
        if g.kind.startswith('door_blocker_'):
            continue
        if g.shape == 'box':
            c, sn = math.cos(g.yaw), math.sin(g.yaw)
            rx, ry = gx - g.cx, gy - g.cy
            m = (np.abs(rx * c + ry * sn) <= g.size[0] + 0.008 * s) & (np.abs(-rx * sn + ry * c) <= g.size[1] + 0.008 * s)
        else:
            m = np.hypot(gx - g.cx, gy - g.cy) <= g.size[0] + 0.008 * s
        furn = np.maximum(furn, m.astype(np.float32))

    # Furniture height (normalized to canonical unit scale) & visual color from vis_boxes / vis_cyls
    for g in (*lay.pools['vis_boxes'], *lay.pools['vis_cyls']):
        if g.kind.startswith('door_blocker_'):
            continue
        top_z = (g.cz + (g.size[2] if g.shape == 'box' else g.size[1])) / s
        if g.shape == 'box':
            c, sn = math.cos(g.yaw), math.sin(g.yaw)
            rx, ry = gx - g.cx, gy - g.cy
            m = (np.abs(rx * c + ry * sn) <= g.size[0] + 0.01 * s) & (np.abs(-rx * sn + ry * c) <= g.size[1] + 0.01 * s)
        else:
            m = np.hypot(gx - g.cx, gy - g.cy) <= g.size[0] + 0.01 * s
        higher = m & (top_z >= furn_h)
        furn_h = np.where(m, np.maximum(furn_h, top_z), furn_h)
        obs_rgb[:, higher] = np.array(g.rgba[:3], np.float32)[:, None]

    furn_h = np.where((furn > 0.5) & (furn_h < 0.05), 0.16, furn_h)
    return dict(floor = floor, wall = wall, door = door, furn = furn, furn_h = furn_h, floor_rgb = floor_rgb, obs_rgb = obs_rgb)


# MuJoCo 48x64 wide-angle phone walkthrough scanner (exact RGB, depth, 5-class sem, VIO)

def build_phone_scan_model(world: WorldConfig = DEFAULT_WORLD) -> tuple[mujoco.MjModel, dict]:
    root = ET.Element('mujoco', model = 'phone_apartment_scan')
    for child in ET.fromstring(make_scene_xml(world)):
        root.append(child)
    wb = root.find('worldbody')
    wb.find("geom[@name='floor']").set('rgba', '0.16 0.17 0.19 1')

    # Mocap handheld phone camera (fovy=72 deg -> 90 deg horizontal FOV at 48x64)
    cam_b = ET.SubElement(wb, 'body', name = 'phone_cam_body', mocap = 'true', pos = f'0 0 {0.26 * world.scale:.4f}')
    ET.SubElement(cam_b, 'camera', name = 'phone_cam', mode = 'fixed', fovy = str(PHONE_FOVY))

    for key, cap, pfx, gtype, sz, mode, extra in POOL_SPECS:
        for i in range(cap):
            nm = f'{pfx}_{i}'
            attrs = dict(name = nm, type = gtype, size = sz, rgba = '0.8 0.8 0.8 1', contype = '0', conaffinity = '0')
            if key in ('col_boxes', 'col_cyls'):
                attrs['group'] = '4'
            if mode == 'static':
                ET.SubElement(wb, 'geom', pos = '0 0 -25', **attrs)
            else:
                b = ET.SubElement(wb, 'body', name = f'{nm}_b', mocap = 'true', pos = '0 0 -25')
                ET.SubElement(b, 'geom', **attrs)

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding = 'unicode'))
    pool_ids = {'phone_cam_mocap': int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'phone_cam_body')]), 'world_scale': world.scale}
    for key, cap, pfx, _, _, mode, _ in POOL_SPECS:
        gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{pfx}_{i}') for i in range(cap)]
        mids = [int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{pfx}_{i}_b')]) for i in range(cap)] if mode != 'static' else None
        pool_ids[key] = (gids, mids)

    # Precompute geom-id -> 5-class semantic lookup (0=empty, 1=floor, 2=wall, 3=furniture, 4=clutter)
    sem_lut = np.zeros(model.ngeom + 1, np.uint8)
    for gid in pool_ids['floor_patches'][0]:
        sem_lut[gid] = 1
    for gid in pool_ids['walls'][0]:
        sem_lut[gid] = 2
    for key in ('vis_boxes', 'vis_cyls'):
        for gid in pool_ids[key][0]:
            sem_lut[gid] = 3
    for key in ('clutter_boxes', 'clutter_cyls', 'clutter_spheres'):
        for gid in pool_ids[key][0]:
            sem_lut[gid] = 4
    pool_ids['sem_lut'] = sem_lut
    return model, pool_ids


def apply_layout_to_scan_model(model: mujoco.MjModel, data: mujoco.MjData, pool_ids: dict, lay: Layout):
    for key, cap, _, _, _, mode, _ in POOL_SPECS:
        if key in ('col_boxes', 'col_cyls'):
            continue
        gids, mids = pool_ids[key]
        items = lay.pools[key]
        for i in range(cap):
            gid = gids[i]
            if i < len(items):
                g = items[i]
                pos, quat = [g.cx, g.cy, g.cz], yaw_quat(g.yaw)
                size, rbound, aabb = geom_bounds(g)
                set_geom_bounds(model, gid, size, rbound, aabb)
                model.geom_rgba[gid] = g.rgba
                if mode == 'static':
                    model.geom_pos[gid], model.geom_quat[gid] = pos, quat
                else:
                    data.mocap_pos[mids[i]], data.mocap_quat[mids[i]] = pos, quat
            else:
                if mode == 'static':
                    model.geom_pos[gid] = [0.0, 0.0, -25.0]
                else:
                    data.mocap_pos[mids[i]] = [0.0, 0.0, -25.0]
    mujoco.mj_kinematics(model, data)


def _bfs_path(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    if start == goal:
        return [start]
    prev, q = {start: None}, deque([start])
    while q:
        cx, cy = q.popleft()
        if (cx, cy) == goal:
            path = []
            cur = goal
            while exists(cur):
                path.append(cur)
                cur = prev[cur]
            return path[::-1]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < GRID_NX and 0 <= ny < GRID_NY and grid[nx, ny] and (nx, ny) not in prev:
                prev[(nx, ny)] = (cx, cy)
                q.append((nx, ny))
    return [start, goal]


def plan_phone_walkthrough(lay: Layout, rng: np.random.Generator, target_frames: int = 185) -> tuple[np.ndarray, np.ndarray]:
    """
    Plans a smooth handheld phone scan visiting every room with a full 360-deg room pan
    (16 steps x 22.5 deg) and returning to the starting room for strong multi-room loop closures.
    Scales cleanly with `lay.world.scale` so perspective projections remain scale-invariant.
    Returns: gt_pose (T, 6) [x, y, z, yaw, pitch, roll], imu_pr (T, 2) [pitch, roll].
    """
    w = lay.world
    s = w.scale
    _, _, fgrid = free_space_grid(lay.rooms, lay.packed, world = w)
    if not fgrid.any():
        fgrid = free_space_grid(lay.rooms, pack_obstacles(lay.pools['walls']), world = w)[2]

    rnames = list(lay.rooms)
    anchors = {}
    for rn in rnames:
        pts = lay.room_free_points[rn]
        c = room_center(lay.rooms[rn])
        best = pts[int(np.argmin(((pts - c[None]) ** 2).sum(-1)))]
        anchors[rn] = xy_to_grid(float(best[0]), float(best[1]), w)

    # Nearest-neighbor tour visiting all rooms + returning to start room
    start_rn = rnames[int(rng.integers(0, len(rnames)))]
    unvisited, order = set(rnames) - {start_rn}, [start_rn]
    while unvisited:
        cur = np.array(grid_xy(*anchors[order[-1]], w), np.float32)
        nxt = min(unvisited, key = lambda r: float(np.linalg.norm(np.array(grid_xy(*anchors[r], w), np.float32) - cur)))
        order.append(nxt)
        unvisited.remove(nxt)
    order.append(start_rn)

    poses: list[list[float]] = []
    cur_yaw = float(rng.uniform(-math.pi, math.pi))
    base_z = float(rng.uniform(0.24, 0.28)) * s
    base_pitch = float(rng.uniform(-0.48, -0.40))  # ~-25 deg looking slightly down

    def add_pose(x: float, y: float, yaw: float, step_i: int):
        z = clamp(base_z + (0.015 * math.sin(0.35 * step_i) + float(rng.normal(0.0, 0.004))) * s, 0.20 * s, 0.32 * s)
        pitch = clamp(base_pitch + 0.04 * math.sin(0.23 * step_i) + float(rng.normal(0.0, 0.010)), -0.58, -0.30)
        roll = clamp(0.03 * math.sin(0.31 * step_i) + float(rng.normal(0.0, 0.008)), -0.08, 0.08)
        poses.append([float(x), float(y), z, float(wrap_angle(yaw)), pitch, roll])

    # Smooth 360-deg pan at each room (16 steps x 22.5 deg = smooth overlap, never subsampled!) + smooth walk between rooms
    pan_steps = 16
    for idx, rn in enumerate(order):
        gx, gy = grid_xy(*anchors[rn], w)
        if idx == 0:
            add_pose(gx, gy, cur_yaw, len(poses))
        if idx < len(order) - 1:
            turn_dir = 1.0 if (idx % 2 == 0) else -1.0
            for k in range(1, pan_steps + 2):
                cur_yaw = float(wrap_angle(cur_yaw + turn_dir * (2.0 * math.pi / pan_steps)))
                add_pose(gx + float(rng.normal(0.0, 0.004 * s)), gy + float(rng.normal(0.0, 0.004 * s)), cur_yaw, len(poses))

            # Walk to next room along BFS path (~11cm * scale steps, smooth <=18 deg turns)
            nxt_rn = order[idx + 1]
            cell_path = _bfs_path(fgrid, anchors[rn], anchors[nxt_rn])
            pts_w = np.array([grid_xy(ix, iy, w) for ix, iy in cell_path], np.float32)
            kept = [pts_w[0]]
            for pt in pts_w[1:]:
                if float(np.linalg.norm(pt - kept[-1])) >= 0.11 * s:
                    kept.append(pt)
            if float(np.linalg.norm(pts_w[-1] - kept[-1])) > 0.04 * s:
                kept.append(pts_w[-1])

            for p0, p1 in zip(kept[:-1], kept[1:]):
                seg_yaw = math.atan2(float(p1[1] - p0[1]), float(p1[0] - p0[0]))
                dyaw = float(wrap_angle(seg_yaw - cur_yaw))
                n_turn = max(0, int(abs(dyaw) / math.radians(18.0)))
                for t_i in range(1, n_turn + 1):
                    add_pose(float(p0[0]), float(p0[1]), cur_yaw + dyaw * (t_i / (n_turn + 1)), len(poses))
                cur_yaw = seg_yaw
                add_pose(float(p1[0]), float(p1[1]), cur_yaw, len(poses))
        else:
            # 180-deg revisit sweep in start room guarantees strong multi-room loop closures
            for _ in range(9):
                cur_yaw = float(wrap_angle(cur_yaw + math.radians(20.0)))
                add_pose(gx, gy, cur_yaw, len(poses))

    arr = np.asarray(poses, np.float32)
    imu_pr = arr[:, 4:6] + rng.normal(0.0, [0.008, 0.008], size = (len(arr), 2)).astype(np.float32)
    return arr, imu_pr


def simulate_phone_vio(gt_pose: np.ndarray, rng: np.random.Generator, *, world_scale: float = 1.0) -> np.ndarray:
    """Simulates realistic drifting handheld phone ARKit/ARCore VIO (scale bias + gyro drift)."""
    t_len = len(gt_pose)
    vio = np.zeros_like(gt_pose)
    vio[0] = gt_pose[0]
    scale_bias = float(rng.uniform(0.95, 1.05))
    yaw_bias = float(rng.normal(0.0, 0.0032))
    cur = np.array([gt_pose[0, 0], gt_pose[0, 1], gt_pose[0, 3]], np.float32)
    for t in range(1, t_len):
        dx, dy, dth = _rel_se2(gt_pose[t - 1, [0, 1, 3]], gt_pose[t, [0, 1, 3]])
        dx_n = dx * scale_bias + float(rng.normal(0.0, 0.006 * world_scale))
        dy_n = dy * scale_bias + float(rng.normal(0.0, 0.006 * world_scale))
        dth_n = dth + yaw_bias + float(rng.normal(0.0, 0.008))
        cur = _compose_se2(cur, dx_n, dy_n, dth_n)
        vio[t] = [cur[0], cur[1], gt_pose[t, 2] + float(rng.normal(0.0, 0.005 * world_scale)), cur[2], gt_pose[t, 4], gt_pose[t, 5]]
    return vio


def render_phone_scan(
    lay: Layout, rng: np.random.Generator, target_frames: int = 185,
    *, model: mujoco.MjModel | None = None, pool_ids: dict | None = None, renderer: mujoco.Renderer | None = None,
) -> dict[str, np.ndarray]:
    w = lay.world
    s = w.scale
    own = not exists(model)
    if own:
        model, pool_ids = build_phone_scan_model(w)
        renderer = mujoco.Renderer(model, height = PHONE_H, width = PHONE_W)
    data = mujoco.MjData(model)
    apply_layout_to_scan_model(model, data, pool_ids, lay)

    gt_pose, imu_pr = plan_phone_walkthrough(lay, rng, target_frames = target_frames)
    vio_pose = simulate_phone_vio(gt_pose, rng, world_scale = s)
    t_len = len(gt_pose)
    rgb = np.empty((t_len, PHONE_H, PHONE_W, 3), np.uint8)
    depth = np.empty((t_len, PHONE_H, PHONE_W), np.float32)
    sem = np.empty((t_len, PHONE_H, PHONE_W), np.uint8)
    cam_mid, sem_lut = pool_ids['phone_cam_mocap'], pool_ids['sem_lut']

    for t in range(t_len):
        x, y, z, yaw, pitch, roll = map(float, gt_pose[t])
        rot = phone_cam_rot(yaw, pitch, roll)
        quat = np.empty(4, np.float64)
        mujoco.mju_mat2Quat(quat, rot.ravel())
        data.mocap_pos[cam_mid] = [x, y, z]
        data.mocap_quat[cam_mid] = quat
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)

        renderer.update_scene(data, camera = 'phone_cam')
        rgb[t] = renderer.render()

        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera = 'phone_cam')
        depth[t] = np.clip(renderer.render(), 0.05 * s, MAX_DEPTH * s)
        renderer.disable_depth_rendering()

        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera = 'phone_cam')
        seg_raw = renderer.render()[..., 0]
        renderer.disable_segmentation_rendering()
        sem[t] = sem_lut[np.clip(seg_raw, 0, len(sem_lut) - 1)]

    if own:
        tma.close_renderer(renderer)

    return dict(
        rgb = rgb, depth = depth, sem = sem, gt_pose = gt_pose, vio_pose = vio_pose,
        imu_pr = imu_pr, grav_rays = gravity_ray_maps_batch(imu_pr), world_scale = np.float32(s),
    )


# streaming SemanticVGGT + TTTWrapper (public vit-pytorch>=1.27.4)

class SemanticVGGTOutput(NamedTuple):
    pose_enc: Tensor        # (B, T, 5) chunk-local [dx, dy, z, cos, sin] relative to chunk Frame 0
    pose_iters: Tensor      # (B, T, I, 5) all CameraHead iterations
    rel_pose: Tensor        # (B, T, 4) consecutive step (t-1 -> t) [dx, dy, cos, sin]
    depth: Tensor           # (B, T, H, W, 1) metric depth in meters
    depth_conf: Tensor      # (B, T, H, W) depth confidence in (0, 1)
    sem_logits: Tensor      # (B, T, H, W, NUM_SEM) 5-class semantic logits
    place_emb: Tensor       # (B, T, 64) L2-normalized place descriptor for cross-room loop retrieval
    overlap_logit: Tensor   # (B, T, 1) visual overlap logit of frame t with chunk Frame 0


class SemanticVGGT(nn.Module):
    """
    Lightweight streaming multi-view 3D frontend built directly on public `vit_pytorch.vggt.VGGT`.
    Adds explicit 12x16 all-pairs spatial correlation feeding `VGGT.camera_head` + `rel_head`,
    5-class semantic segmentation, pairwise overlap detection, and cross-room `place_emb`.
    """
    def __init__(self, dim: int = 128, depth: int = 4, heads: int = 4, dense_dim: int = 48, camera_iters: int = 3, permutation_equivariant: bool = True):
        super().__init__()
        self.dim, self.depth_layers, self.heads, self.dense_dim, self.camera_iters = dim, depth, heads, dense_dim, camera_iters
        self.permutation_equivariant = permutation_equivariant
        cam_dim = 2 * dim
        self.vggt = VGGT(
            dim = dim, depth = depth, heads = heads, dim_head = dim // heads,
            patch_size = 8, channels = 6,
            num_register_tokens = 2, dense_dim = dense_dim, attn_res = False,
            permutation_equivariant = permutation_equivariant,
            enable_camera = True, enable_depth = True, enable_point = False, enable_track = False,
            pose_spec = ((3, identity), (2, l2norm)), camera_depth = 2, camera_iters = camera_iters,
        )
        # Identity-centered CameraHead delta init prevents l2norm (cos, sin) 180-deg saddle trap
        to_delta = self.vggt.camera_head.to_delta[-1]
        with torch.no_grad():
            to_delta.weight.mul_(0.10)
            to_delta.bias.copy_(torch.tensor([0.0, 0.0, 0.26 / camera_iters, 1.0 / camera_iters, 0.0]))

        # Multi-scale spatial encoder: 48x64 -> 12x16 (for place pooling) -> 6x8 (for full 48x6x8 all-pairs correlation!)
        self.corr_enc = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride = 2, padding = 1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride = 2, padding = 1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding = 1),
        )
        self.corr_down = nn.Sequential(nn.Conv2d(48, 48, 3, stride = 2, padding = 1), nn.GroupNorm(6, 48), nn.SiLU())
        # Full 6x8 all-pairs correlation volume (48, 6, 8) -> preserves exact left/right spatial shift (no avgpool collapse!)
        self.corr_net = nn.Sequential(
            nn.Conv2d(48, 64, 3, padding = 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride = 2, padding = 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Flatten(), nn.Linear(64 * 3 * 4, cam_dim), nn.LayerNorm(cam_dim), nn.SiLU(),
        )

        self.cam_fuse = nn.Sequential(nn.Linear(cam_dim * 2, cam_dim), nn.LayerNorm(cam_dim), nn.SiLU(), nn.Linear(cam_dim, cam_dim))
        self.rel_head = nn.Sequential(nn.Linear(cam_dim * 3, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, 4))
        self.overlap_head = nn.Sequential(nn.Linear(cam_dim * 3, 128), nn.SiLU(), nn.Linear(128, 1))
        # 2x4 spatial-zone pooling (8 zones x 48 ch = 384) preserves left/center/right & floor/wall appearance for place retrieval
        self.place_head = nn.Sequential(nn.Linear(cam_dim + 48 * 8, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 64))
        self.sem_proj = nn.Conv2d(cam_dim, dense_dim, 1)
        self.sem_head = nn.Sequential(
            nn.Conv2d(dense_dim + 6, 48, 3, padding = 1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding = 1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.Conv2d(48, NUM_SEM, 1),
        )

    def _pair_corr_feat(self, f_a: Tensor, f_b: Tensor) -> Tensor:
        """Full 6x8 all-pairs cosine correlation cost volume (N, 48, 6, 8) -> spatial motion feature (N, 2*dim)."""
        _, _, gh, gw = f_a.shape
        fa = F.normalize(rearrange(f_a, 'n c h w -> n c (h w)'), dim = 1)
        fb = F.normalize(rearrange(f_b, 'n c h w -> n c (h w)'), dim = 1)
        corr = einsum(fb, fa, 'n c i, n c j -> n i j')
        corr = rearrange(corr, 'n i (h w) -> n i h w', h = gh, w = gw)
        return self.corr_net(corr)

    def forward(self, video: Tensor) -> SemanticVGGTOutput:
        b, t, c, h, w = video.shape
        multi_scale, cam_tok = self.vggt.aggregator(video)  # [(B, T, P, 2D)], (B, T, 2D)

        # Correlation features: frame t vs chunk anchor 0, and consecutive (t-1 vs t) at 6x8
        flat_v = rearrange(video, 'b t c h w -> (b t) c h w')
        cfeat12 = self.corr_enc(flat_v)  # ((b t), 48, 12, 16)
        cfeat = rearrange(self.corr_down(cfeat12), '(b t) c gh gw -> b t c gh gw', b = b, t = t)  # (b, t, 48, 6, 8)
        c0 = repeat(cfeat[:, 0], 'b c gh gw -> (b t) c gh gw', t = t)
        ct = rearrange(cfeat, 'b t c gh gw -> (b t) c gh gw')
        corr_0t = rearrange(self._pair_corr_feat(c0, ct), '(b t) d -> b t d', b = b, t = t)

        cprev = torch.cat((cfeat[:, :1], cfeat[:, :-1]), dim = 1)
        corr_step = rearrange(
            self._pair_corr_feat(rearrange(cprev, 'b t c gh gw -> (b t) c gh gw'), ct),
            '(b t) d -> b t d', b = b, t = t,
        )

        # Chunk-local camera poses anchored at Frame 0 via VGGT.camera_head
        fused_cam = cam_tok + self.cam_fuse(torch.cat((cam_tok, corr_0t), dim = -1))
        pose_list = self.vggt.camera_head(fused_cam)  # list of I tensors (B, T, 5)
        raw_iters = torch.stack(pose_list, dim = 2)   # (B, T, I, 5)
        pose_iters = torch.cat((raw_iters[..., :2], raw_iters[..., 2:3].clamp(0.14, 0.38), raw_iters[..., 3:5]), dim = -1)
        pose_enc = pose_iters[:, :, -1]

        # Consecutive relative SE(2) (t-1 -> t) & pairwise overlap with Frame 0
        cam_prev = torch.cat((cam_tok[:, :1], cam_tok[:, :-1]), dim = 1)
        rel_raw = self.rel_head(torch.cat((cam_prev, cam_tok, corr_step), dim = -1))
        rel_pose = torch.cat((rel_raw[..., :2], F.normalize(rel_raw[..., 2:4], dim = -1, eps = 1e-6)), dim = -1)

        cam0 = repeat(cam_tok[:, 0], 'b d -> b t d', t = t)
        overlap_logit = self.overlap_head(torch.cat((cam0, cam_tok, corr_0t), dim = -1))

        # Depth & 5-class semantics (depth_head returns conf = 1 + exp(raw), so 1 - 1/conf == sigmoid(raw))
        depth_raw, conf_raw = self.vggt.depth_head(multi_scale, (h, w))
        depth = depth_raw.clamp(0.05, MAX_DEPTH)
        depth_conf = (1.0 - 1.0 / conf_raw.clamp_min(1.0 + 1e-4)).clamp(0.01, 0.999)

        feat_d = rearrange(multi_scale[-1], 'b t (ph pw) d -> (b t) d ph pw', ph = h // 8, pw = w // 8)
        feat_up = F.interpolate(self.sem_proj(feat_d), size = (h, w), mode = 'bilinear', align_corners = False)
        sem_logits = rearrange(self.sem_head(torch.cat((feat_up, flat_v), dim = 1)), '(b t) k h w -> b t h w k', b = b, t = t)

        c_zones = rearrange(F.avg_pool2d(cfeat12, (6, 4)), '(b t) c zh zw -> b t (c zh zw)', b = b, t = t)
        place_emb = F.normalize(self.place_head(torch.cat((cam_tok, c_zones), dim = -1)), dim = -1, eps = 1e-6)

        return SemanticVGGTOutput(pose_enc, pose_iters, rel_pose, depth, depth_conf, sem_logits, place_emb, overlap_logit)


def _overlap_ttt_inner_loss(out: SemanticVGGTOutput, _chunk: Tensor, prev_out: SemanticVGGTOutput | None) -> Tensor | None:
    """
    Self-supervised test-time training objective on the `CHUNK_OVERLAP` shared frames between
    adjacent sliding submaps: returns per-batch `(B,)` loss aligning depth, semantics & motion.
    """
    if not exists(prev_out):
        return None
    ov = min(CHUNK_OVERLAP, out.depth.shape[1], prev_out.depth.shape[1])
    w = (out.depth_conf[:, :ov] * prev_out.depth_conf[:, -ov:].detach()).clamp(0.1, 1.0)
    d_loss = (w * (out.depth[:, :ov, ..., 0] - prev_out.depth[:, -ov:, ..., 0].detach()).abs()).mean(dim = (1, 2, 3))
    s_loss = (out.sem_logits[:, :ov].softmax(dim = -1) - prev_out.sem_logits[:, -ov:].detach().softmax(dim = -1)).pow(2).mean(dim = (1, 2, 3, 4))
    r_loss = (out.rel_pose[:, 1:ov] - prev_out.rel_pose[:, -ov + 1:].detach()).pow(2).mean(dim = (1, 2)) if ov >= 2 else d_loss.new_zeros(d_loss.shape)
    return d_loss + 1.5 * s_loss + 0.8 * r_loss


def build_streaming_vggt_ttt(
    dim: int = 128, depth: int = 4, heads: int = 4, dense_dim: int = 48,
    permutation_equivariant: bool = True,
    chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP, tbptt_steps: int = 3,
) -> TTTWrapper:
    net = SemanticVGGT(dim = dim, depth = depth, heads = heads, dense_dim = dense_dim, permutation_equivariant = permutation_equivariant)
    return TTTWrapper(
        net,
        ttt_modules = (net.vggt.aggregator.layers[-1][1][3],),
        inner_loss_fn = _overlap_ttt_inner_loss,
        seq_dim = 1,
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        pin_first_frame = False,
        tbptt_steps = tbptt_steps,
    )


# geometry-only BEVLayoutNet (vivid RGB sampled directly from calibrated raw_bev)

class ResConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        g = min(8, c_out)
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding = 1), nn.GroupNorm(g, c_out), nn.SiLU(),
            nn.Conv2d(c_out, c_out, 3, padding = 1), nn.GroupNorm(g, c_out),
        )
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.net(x) + self.skip(x))


class BEVLayoutNet(nn.Module):
    """Geometry-only 2D U-Net: denoises raw splatted BEV into crisp [floor, wall, door, furn, furn_h]."""
    def __init__(self, c_in: int = BEV_IN_CH, c_base: int = 40):
        super().__init__()
        self.c_in, self.c_base = c_in, c_base
        self.enc1 = ResConvBlock(c_in, c_base)
        self.enc2 = ResConvBlock(c_base, c_base * 2)
        self.enc3 = ResConvBlock(c_base * 2, c_base * 4)
        self.mid = ResConvBlock(c_base * 4, c_base * 4)
        self.dec2 = ResConvBlock(c_base * 6, c_base * 2)
        self.dec1 = ResConvBlock(c_base * 3, c_base)
        self.head = nn.Conv2d(c_base, 5, 1)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        m = self.mid(e3)
        d2 = self.dec2(torch.cat((F.interpolate(m, size = e2.shape[-2:], mode = 'bilinear', align_corners = False), e2), dim = 1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, size = e1.shape[-2:], mode = 'bilinear', align_corners = False), e1), dim = 1))
        out = self.head(d1)
        return dict(
            floor_logit = out[:, 0], wall_logit = out[:, 1], door_logit = out[:, 2],
            furn_logit = out[:, 3], furn_h = F.softplus(out[:, 4]).clamp(0.0, 0.45),
        )


# SE(2) pose graph (Huber-IRLS Gauss-Newton), Manhattan alignment & RGB-D direct matcher

def align_se2_umeyama(est_xy_yaw: np.ndarray, gt_xy_yaw: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    est_xy, gt_xy = est_xy_yaw[:, :2].astype(np.float64), gt_xy_yaw[:, :2].astype(np.float64)
    mu_e, mu_g = est_xy.mean(0), gt_xy.mean(0)
    pe, pg = est_xy - mu_e, gt_xy - mu_g
    s_sin = float((pe[:, 0] * pg[:, 1] - pe[:, 1] * pg[:, 0]).sum())
    s_cos = float((pe[:, 0] * pg[:, 0] + pe[:, 1] * pg[:, 1]).sum())
    th = math.atan2(s_sin, s_cos)
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s], [s, c]], np.float64)
    t_xy = (mu_g - mu_e @ rot.T).astype(np.float32)
    return float(th), t_xy, apply_se2_to_poses(est_xy_yaw, th, t_xy)


def apply_se2_to_poses(poses: np.ndarray, theta: float, t_xy: np.ndarray) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], np.float32)
    out = poses.copy().astype(np.float32)
    out[:, :2] = out[:, :2] @ rot.T + np.asarray(t_xy, np.float32)[None]
    out[:, 2] = wrap_angle(out[:, 2] + theta)
    return out


def optimize_pose_graph_se2(
    init_poses: np.ndarray,
    edges: list[tuple[int, int, float, float, float, float, float, bool]],
    n_iters: int = 24,
) -> np.ndarray:
    """Huber-IRLS Gauss-Newton SE(2) pose graph optimizer (pose 0 pinned)."""
    n = len(init_poses)
    poses = init_poses.astype(np.float64).copy()
    if n <= 1 or not edges:
        return poses.astype(np.float32)

    for it in range(n_iters):
        H = np.zeros((3 * n, 3 * n), np.float64)
        b = np.zeros(3 * n, np.float64)
        H[0:3, 0:3] += np.diag([1e7, 1e7, 1e7])

        for i, j, dx_m, dy_m, dth_m, w_xy, w_th, is_loop in edges:
            xi, yi, ti = poses[i]
            xj, yj, tj = poses[j]
            ci, si = math.cos(ti), math.sin(ti)
            dxw, dyw = xj - xi, yj - yi
            ex = (ci * dxw + si * dyw) - dx_m
            ey = (-si * dxw + ci * dyw) - dy_m
            eth = float(wrap_angle((tj - ti) - dth_m))

            # Robust Huber reweighting on loop closures rejects any inconsistent outlier loop
            scale = 1.0
            if is_loop:
                r = math.sqrt(w_xy * (ex * ex + ey * ey) + w_th * eth * eth)
                if r > 1.0:
                    scale = 1.0 / r
            wx_e, wt_e = w_xy * scale, w_th * scale

            Ji = np.array([[-ci, -si, -si * dxw + ci * dyw], [si, -ci, -ci * dxw - si * dyw], [0.0, 0.0, -1.0]])
            Jj = np.array([[ci, si, 0.0], [-si, ci, 0.0], [0.0, 0.0, 1.0]])
            W = np.diag([wx_e, wx_e, wt_e])
            e = np.array([ex, ey, eth])

            si3, sj3 = 3 * i, 3 * j
            H[si3:si3 + 3, si3:si3 + 3] += Ji.T @ W @ Ji
            H[sj3:sj3 + 3, sj3:sj3 + 3] += Jj.T @ W @ Jj
            Hij = Ji.T @ W @ Jj
            H[si3:si3 + 3, sj3:sj3 + 3] += Hij
            H[sj3:sj3 + 3, si3:si3 + 3] += Hij.T
            b[si3:si3 + 3] -= Ji.T @ W @ e
            b[sj3:sj3 + 3] -= Jj.T @ W @ e

        H[np.arange(3 * n), np.arange(3 * n)] += 1e-4
        try:
            step = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            break
        step = np.clip(step, -0.35, 0.35)
        poses[:, 0] += step[0::3]
        poses[:, 1] += step[1::3]
        poses[:, 2] = wrap_angle(poses[:, 2] + step[2::3])
        if float(np.max(np.abs(step))) < 1e-4:
            break
    return poses.astype(np.float32)


def _per_frame_wall_manhattan_angle(
    depth: np.ndarray, depth_conf: np.ndarray, sem_probs: np.ndarray, imu_pr: np.ndarray, cam_z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extracts per-frame dominant wall-tangent angle (mod 90 deg) in camera frame for drift-free yaw."""
    t_len = len(depth)
    phis, confs = np.zeros(t_len, np.float32), np.zeros(t_len, np.float32)
    for t in range(t_len):
        pts = backproject_local(depth[t], float(imu_pr[t, 0]), float(imu_pr[t, 1]))
        z_w = pts[..., 2] + float(cam_z[t])
        wall_m = (sem_probs[t, 2] > 0.55) & (depth_conf[t] > 0.35) & (depth[t] < 3.0) & (z_w > 0.06) & (z_w < 0.30)
        if wall_m.sum() < 28:
            continue
        # Horizontal scanline wall tangents (d_xy along columns)
        m_pair = wall_m[:, :-2] & wall_m[:, 2:]
        if m_pair.sum() < 18:
            continue
        dxy = pts[:, 2:, :2][m_pair] - pts[:, :-2, :2][m_pair]
        dist = np.hypot(dxy[:, 0], dxy[:, 1])
        ok = (dist > 0.012) & (dist < 0.22)
        if ok.sum() < 14:
            continue
        ang = np.arctan2(dxy[ok, 1], dxy[ok, 0])
        c4, s4 = float(np.cos(4.0 * ang).mean()), float(np.sin(4.0 * ang).mean())
        r = math.hypot(c4, s4)
        phis[t] = 0.25 * math.atan2(s4, c4)
        confs[t] = float(r)
    return phis, confs


def estimate_canonical_manhattan_se2(
    poses: np.ndarray, depth: np.ndarray, depth_conf: np.ndarray, sem_probs: np.ndarray, imu_pr: np.ndarray, cam_z: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Rotates reconstructed map to Manhattan X/Y axes and centers footprint inside [-HALF_W, HALF_W] x [-HALF_H, HALF_H]."""
    phis, confs = _per_frame_wall_manhattan_angle(depth, depth_conf, sem_probs, imu_pr, cam_z)
    good = confs > 0.50
    if good.sum() >= 4:
        w_ang = poses[good, 2] + phis[good]
        th = -0.25 * math.atan2(float((confs[good] * np.sin(4.0 * w_ang)).sum()), float((confs[good] * np.cos(4.0 * w_ang)).sum()))
    else:
        th = 0.0

    # Collect rotated 2D footprint points (floor + wall) and choose landscape orientation (wider along X)
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s], [s, c]], np.float32)
    pts_all = []
    for t in range(0, len(poses), 2):
        p_loc = backproject_local(depth[t], float(imu_pr[t, 0]), float(imu_pr[t, 1]))
        valid = ((sem_probs[t, 1] + sem_probs[t, 2]) > 0.50) & (depth_conf[t] > 0.30) & (depth[t] < 3.4)
        if valid.sum() < 10:
            continue
        xy_l = p_loc[valid, :2][::3]
        cy, sy = math.cos(float(poses[t, 2])), math.sin(float(poses[t, 2]))
        rw = np.array([[cy, -sy], [sy, cy]], np.float32)
        pts_all.append(xy_l @ rw.T + poses[t, :2])
    if not pts_all:
        return float(th), -poses[:, :2].mean(0).astype(np.float32)

    pts_w = np.concatenate(pts_all, axis = 0) @ rot.T
    lo, hi = np.percentile(pts_w, [1.5, 98.5], axis = 0)
    span = hi - lo
    if span[1] > span[0] * 1.06:
        th = float(wrap_angle(th + 0.5 * math.pi))
        c, s = math.cos(th), math.sin(th)
        rot90 = np.array([[0.0, -1.0], [1.0, 0.0]], np.float32)
        pts_w = pts_w @ rot90.T
        lo, hi = np.percentile(pts_w, [1.5, 98.5], axis = 0)
    t_xy = (-0.5 * (lo + hi)).astype(np.float32)
    return float(th), t_xy


@torch.no_grad()
def align_pairs_rgbd(
    pairs: list[tuple[int, int]], init_rel: np.ndarray,
    rgb_u8: np.ndarray, depth: np.ndarray, depth_conf: np.ndarray, sem_probs: np.ndarray,
    imu_pr: np.ndarray, cam_z: np.ndarray, *, mode: str = 'consec', device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast batched multi-stage 3D RGB-D + semantic direct SE(2) alignment on MPS/GPU.
    Masks out sky/outside (`sem == 0`) & clutter (`sem == 4`), uses truncated overlap-normalized
    residual with a hard overlap floor (`min_ov`) so it neither slides off-screen nor inflates overlap.
    """
    n_pairs = len(pairs)
    if n_pairs == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)

    t_len = len(rgb_u8)
    rgb_f = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).to(device)
    dep_t = torch.from_numpy(depth.astype(np.float32)).to(device)
    sem_t = rearrange(torch.from_numpy(sem_probs.astype(np.float32)).to(device), 't k h w -> t h w k')
    rot_w2c_t = torch.from_numpy(
        np.stack([phone_cam_rot(0.0, float(p), float(r)).T for p, r in imu_pr], axis = 0).astype(np.float32)
    ).to(device)

    n_pts = 280
    src_pts = np.zeros((t_len, n_pts, 3), np.float32)
    src_rgb = np.zeros((t_len, n_pts, 3), np.float32)
    src_sem = np.zeros((t_len, n_pts, NUM_SEM), np.float32)
    src_w = np.zeros((t_len, n_pts), np.float32)
    for t in range(t_len):
        p_loc = backproject_local(depth[t], float(imu_pr[t, 0]), float(imu_pr[t, 1]))
        interior = (sem_probs[t, 1] + sem_probs[t, 2] + sem_probs[t, 3]) > 0.65
        geo_w = depth_conf[t] * (0.7 * sem_probs[t, 1] + 2.5 * sem_probs[t, 2] + 2.0 * sem_probs[t, 3])
        valid = interior & (depth[t] > 0.14) & (depth[t] < 3.2) & (geo_w > 0.25)
        ys, xs = np.where(valid)
        if len(xs) == 0:
            continue
        if len(xs) > n_pts:
            sel = np.linspace(0, len(xs) - 1, n_pts).astype(np.int64)
            ys, xs = ys[sel], xs[sel]
        k = len(xs)
        src_pts[t, :k] = p_loc[ys, xs]
        src_pts[t, :k, 2] += float(cam_z[t])
        src_rgb[t, :k] = rgb_u8[t, ys, xs].astype(np.float32) / 255.0
        src_sem[t, :k] = sem_probs[t, :, ys, xs]
        src_w[t, :k] = np.clip(geo_w[ys, xs], 0.1, 2.5)

    pts_t = torch.from_numpy(src_pts).to(device)
    srgb_t = torch.from_numpy(src_rgb).to(device)
    ssem_t = torch.from_numpy(src_sem).to(device)
    sw_t = torch.from_numpy(src_w).to(device)
    cz_t = torch.from_numpy(cam_z.astype(np.float32)).to(device)

    if mode == 'consec':
        stages = ((0.08, 7, math.radians(10.0), 9), (0.020, 5, math.radians(2.2), 5))
        min_ov, prior_xy, prior_th = 0.50, 0.20, 0.08
    elif mode == 'skip':
        stages = ((0.14, 7, math.radians(14.0), 9), (0.030, 5, math.radians(2.8), 5))
        min_ov, prior_xy, prior_th = 0.45, 0.08, 0.04
    else:  # 'loop'
        stages = ((0.36, 9, math.radians(30.0), 11), (0.075, 7, math.radians(6.0), 7), (0.018, 5, math.radians(1.5), 5))
        min_ov, prior_xy, prior_th = 0.48, 0.0, 0.0

    best_rel = init_rel.astype(np.float32).copy()
    init_t_all = torch.from_numpy(init_rel.astype(np.float32)).to(device)
    best_cost = np.full(n_pairs, 1.0, np.float32)
    best_ov = np.zeros(n_pairs, np.float32)
    a_pack_all = rearrange(torch.cat((dep_t[..., None], rgb_f, sem_t), dim = -1), 't h w c -> t (h w) c')
    C_p = 4 + NUM_SEM

    for st_i, (r_xy, n_xy, r_th, n_th) in enumerate(stages):
        g_xy = torch.linspace(-r_xy, r_xy, n_xy, device = device)
        g_th = torch.linspace(-r_th, r_th, n_th, device = device)
        ox, oy, oth = [a.reshape(1, -1) for a in torch.meshgrid(g_xy, g_xy, g_th, indexing = 'ij')]
        K = ox.shape[1]

        for b0 in range(0, n_pairs, 48):
            b1 = min(n_pairs, b0 + 48)
            B = b1 - b0
            ia = torch.tensor([pairs[k][0] for k in range(b0, b1)], dtype = torch.long, device = device)
            ib = torch.tensor([pairs[k][1] for k in range(b0, b1)], dtype = torch.long, device = device)

            base = torch.from_numpy(best_rel[b0:b1]).to(device)
            orig = init_t_all[b0:b1]
            cand_dx, cand_dy, cand_th = base[:, 0:1] + ox, base[:, 1:2] + oy, base[:, 2:3] + oth
            ct, st_sin = torch.cos(cand_th), torch.sin(cand_th)

            pb = pts_t[ib]
            px, py, pz = pb[:, None, :, 0], pb[:, None, :, 1], pb[:, None, :, 2] - cz_t[ia, None, None]
            tx = ct[:, :, None] * px - st_sin[:, :, None] * py + cand_dx[:, :, None]
            ty = st_sin[:, :, None] * px + ct[:, :, None] * py + cand_dy[:, :, None]
            R = rot_w2c_t[ia]
            cx = R[:, 0, 0:1, None] * tx + R[:, 0, 1:2, None] * ty + R[:, 0, 2:3, None] * pz
            cy = R[:, 1, 0:1, None] * tx + R[:, 1, 1:2, None] * ty + R[:, 1, 2:3, None] * pz
            cz_cam = -(R[:, 2, 0:1, None] * tx + R[:, 2, 1:2, None] * ty + R[:, 2, 2:3, None] * pz)

            in_z = (cz_cam > 0.12) & (cz_cam < 3.5)
            u = PHONE_FX * cx / cz_cam.clamp_min(0.10) + PHONE_CX
            v = PHONE_CY - PHONE_FY * cy / cz_cam.clamp_min(0.10)
            in_fov = in_z & (u >= 0.5) & (u <= PHONE_W - 1.5) & (v >= 0.5) & (v <= PHONE_H - 1.5)

            fi = (v.round().long().clamp(0, PHONE_H - 1) * PHONE_W + u.round().long().clamp(0, PHONE_W - 1)).reshape(B, K * n_pts)
            tp = rearrange(a_pack_all[ia].gather(1, repeat(fi, 'b m -> b m c', c = C_p)), 'b (k n) c -> b k n c', k = K, n = n_pts)

            d_err = (cz_cam - tp[..., 0]).abs().clamp_max(0.22)
            c_err = (tp[..., 1:4] - srgb_t[ib, None]).abs().mean(dim = -1)
            s_err = 0.5 * (tp[..., 4:] - ssem_t[ib, None]).abs().sum(dim = -1)
            pt_res = (0.50 * d_err + 0.35 * c_err + 0.25 * s_err).clamp_max(0.16)

            w_in = sw_t[ib, None] * in_fov.float()
            ov = w_in.sum(dim = -1) / sw_t[ib, None].sum(dim = -1).clamp_min(1e-4)
            mean_res = (w_in * pt_res).sum(dim = -1) / w_in.sum(dim = -1).clamp_min(1e-4)
            dth_p = torch.atan2(torch.sin(cand_th - orig[:, 2:3]), torch.cos(cand_th - orig[:, 2:3]))
            prior = prior_xy * ((cand_dx - orig[:, 0:1]).square() + (cand_dy - orig[:, 1:2]).square()) + prior_th * dth_p.square()
            cost = mean_res + torch.where(ov < min_ov, (min_ov - ov) * 1.5, torch.zeros_like(ov)) + prior

            min_c, min_k = cost.min(dim = -1)
            idx_b = torch.arange(B, device = device)
            best_rel[b0:b1, 0] = cand_dx[idx_b, min_k].cpu().numpy()
            best_rel[b0:b1, 1] = cand_dy[idx_b, min_k].cpu().numpy()
            best_rel[b0:b1, 2] = wrap_angle(cand_th[idx_b, min_k].cpu().numpy())
            if st_i == len(stages) - 1:
                best_cost[b0:b1] = mean_res[idx_b, min_k].cpu().numpy()
                best_ov[b0:b1] = ov[idx_b, min_k].cpu().numpy()

    return best_rel, best_cost, best_ov


# splatting to BEV (18 channels, preserving vivid raw floor / wall / furniture RGB)

def splat_scan_to_bev(
    poses: np.ndarray, rgb_u8: np.ndarray, depth: np.ndarray, depth_conf: np.ndarray,
    sem_probs: np.ndarray, imu_pr: np.ndarray, cam_z: np.ndarray,
) -> np.ndarray:
    """
    Splat 3D points into 18 x 105 x 65 BEV:
      0..4  : log-density counts [obs, floor, wall, furn, clutter]
      5..7  : [max_obs_z, mean_furn_z, mean_conf]
      8..10 : vivid raw floor RGB (confidence-weighted)
      11..13: vivid raw wall RGB
      14..16: vivid raw static furniture RGB
      17    : floor RGB observation confidence (0..1)
    """
    cnt = np.zeros((5, GRID_NX, GRID_NY), np.float32)
    z_max = np.zeros((GRID_NX, GRID_NY), np.float32)
    fz_sum = np.zeros((GRID_NX, GRID_NY), np.float32)
    conf_sum = np.zeros((GRID_NX, GRID_NY), np.float32)
    fl_rgb, fl_w = np.zeros((3, GRID_NX, GRID_NY), np.float32), np.zeros((GRID_NX, GRID_NY), np.float32)
    wa_rgb, wa_w = np.zeros((3, GRID_NX, GRID_NY), np.float32), np.zeros((GRID_NX, GRID_NY), np.float32)
    fu_rgb, fu_w = np.zeros((3, GRID_NX, GRID_NY), np.float32), np.zeros((GRID_NX, GRID_NY), np.float32)

    for t in range(len(poses)):
        p_loc = backproject_local(depth[t], float(imu_pr[t, 0]), float(imu_pr[t, 1]))
        x0, y0, yaw = float(poses[t, 0]), float(poses[t, 1]), float(poses[t, 2])
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x0 + c * p_loc[..., 0] - s * p_loc[..., 1]
        wy = y0 + s * p_loc[..., 0] + c * p_loc[..., 1]
        wz = float(cam_z[t]) + p_loc[..., 2]

        ix = np.floor((wx + HALF_W) / GRID_RES).astype(np.int32)
        iy = np.floor((wy + HALF_H) / GRID_RES).astype(np.int32)
        valid = (depth[t] > 0.12) & (depth[t] < 3.4) & (depth_conf[t] > 0.22) & (wz > -0.05) & (wz < 0.44) & (ix >= 0) & (ix < GRID_NX) & (iy >= 0) & (iy < GRID_NY)
        if not valid.any():
            continue

        ix_v, iy_v = ix[valid], iy[valid]
        w_v = (depth_conf[t][valid] / (0.35 + depth[t][valid])).astype(np.float32)  # closer pixels are sharper
        z_v = wz[valid].astype(np.float32)
        rgb_v = (rgb_u8[t][valid].astype(np.float32) / 255.0)
        sp_v = sem_probs[t][:, valid]  # (5, N)
        cls_v = np.argmax(sp_v, axis = 0)  # hard dominant-class gating eliminates cross-class RGB & wall bleed!

        np.add.at(cnt[0], (ix_v, iy_v), w_v)
        np.add.at(conf_sum, (ix_v, iy_v), depth_conf[t][valid] * w_v)

        w_fl = w_v * sp_v[1] * (cls_v == 1) * (z_v < 0.055)
        w_wa = w_v * sp_v[2] * (cls_v == 2) * (z_v > 0.045) * (z_v < 0.34)
        w_fu = w_v * sp_v[3] * (cls_v == 3) * (z_v > 0.035) * (z_v < 0.38)
        w_cl = w_v * sp_v[4] * (cls_v == 4) * (z_v > 0.025) * (z_v < 0.20)

        np.add.at(cnt[1], (ix_v, iy_v), w_fl)
        np.add.at(cnt[2], (ix_v, iy_v), w_wa)
        np.add.at(cnt[3], (ix_v, iy_v), w_fu)
        np.add.at(cnt[4], (ix_v, iy_v), w_cl)
        np.add.at(fz_sum, (ix_v, iy_v), w_fu * np.clip(z_v, 0.0, 0.42))

        hi_m = (sp_v[2] + sp_v[3]) > 0.45
        if hi_m.any():
            np.maximum.at(z_max, (ix_v[hi_m], iy_v[hi_m]), np.clip(z_v[hi_m], 0.0, 0.42))

        for ch in range(3):
            np.add.at(fl_rgb[ch], (ix_v, iy_v), w_fl * rgb_v[:, ch])
            np.add.at(wa_rgb[ch], (ix_v, iy_v), w_wa * rgb_v[:, ch])
            np.add.at(fu_rgb[ch], (ix_v, iy_v), w_fu * rgb_v[:, ch])
        np.add.at(fl_w, (ix_v, iy_v), w_fl)
        np.add.at(wa_w, (ix_v, iy_v), w_wa)
        np.add.at(fu_w, (ix_v, iy_v), w_fu)

    bev = np.zeros((BEV_IN_CH, GRID_NX, GRID_NY), np.float32)
    bev[0:5] = np.log1p(cnt) / 3.0
    bev[5] = z_max / 0.40
    bev[6] = np.where(cnt[3] > 0.05, fz_sum / np.maximum(cnt[3], 1e-4), 0.0) / 0.40
    bev[7] = np.where(cnt[0] > 0.05, conf_sum / np.maximum(cnt[0], 1e-4), 0.0)
    bev[8:11] = np.where(fl_w[None] > 0.05, fl_rgb / np.maximum(fl_w[None], 1e-4), 0.0)
    bev[11:14] = np.where(wa_w[None] > 0.05, wa_rgb / np.maximum(wa_w[None], 1e-4), 0.0)
    bev[14:17] = np.where(fu_w[None] > 0.05, fu_rgb / np.maximum(fu_w[None], 1e-4), 0.0)
    bev[17] = np.clip(fl_w / 1.5, 0.0, 1.0)
    return bev


# full streaming neural SLAM inference (`submap_direct`, `vision_only`, `vio`, `oracle_pose`)

def _pack_vggt_video(rgb_u8: np.ndarray, grav_rays: np.ndarray, device: torch.device) -> Tensor:
    rgb_f = rearrange(cast_tensor(rgb_u8, dtype = torch.float32, device = device), 't h w c -> t c h w') / 127.5 - 1.0
    rays_t = cast_tensor(grav_rays, dtype = torch.float32, device = device)
    return torch.cat((rgb_f, rays_t), dim = 1)


def _chain_submap_poses(pose_enc: np.ndarray, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> np.ndarray:
    """Chains overlapping local submap poses from `TTTWrapper(SemanticVGGT)` into one global trajectory."""
    t_len = len(pose_enc)
    stride = chunk_size - overlap
    out = np.zeros((t_len, 3), np.float32)
    yaws = np.arctan2(pose_enc[:, 4], pose_enc[:, 3])
    # Chunk 0 (frames 0..chunk_size-1) anchored at frame 0
    end0 = min(t_len, chunk_size)
    out[:end0, 0] = pose_enc[:end0, 0]
    out[:end0, 1] = pose_enc[:end0, 1]
    out[:end0, 2] = yaws[:end0]
    # Chunk k (output frames stride*k + overlap .. stride*k + chunk_size - 1) anchored at frame stride*k
    k = 1
    while True:
        anchor = k * stride
        start = anchor + overlap
        if start >= t_len:
            break
        end = min(t_len, anchor + chunk_size)
        base = out[anchor]
        for t in range(start, end):
            out[t] = _compose_se2(base, float(pose_enc[t, 0]), float(pose_enc[t, 1]), float(yaws[t]))
        k += 1
    return out


def run_neural_slam(
    vggt_ttt: TTTWrapper, bev_net: BEVLayoutNet,
    scan: dict[str, np.ndarray], device: torch.device,
    *, slam_mode: str = 'vision_only', align_to_gt_for_train: bool = False, world_scale: float | None = None,
) -> dict:
    assert slam_mode in ('submap_direct', 'vision_only', 'vio', 'oracle_pose')
    s = float(world_scale) if exists(world_scale) else float(scan.get('world_scale', 1.0))
    rgb_u8, imu_pr = scan['rgb'], scan['imu_pr']
    grav_np = scan['grav_rays'] if 'grav_rays' in scan else gravity_ray_maps_batch(imu_pr)
    t_len = len(rgb_u8)
    video = _pack_vggt_video(rgb_u8, grav_np, device)[None]  # (1, T, 6, H, W)

    # Scale-normalized ground-truth / VIO poses (in canonical unit scale so VGGT+TTT + BEVLayoutNet transfer zero-shot!)
    gt_xyy_u = None
    if 'gt_pose' in scan:
        gt_xyy_u = scan['gt_pose'][:, [0, 1, 3]].copy()
        gt_xyy_u[:, :2] /= s
    vio_xyy_u = None
    if 'vio_pose' in scan:
        vio_xyy_u = scan['vio_pose'][:, [0, 1, 3]].copy()
        vio_xyy_u[:, :2] /= s

    # 1. Streaming VGGT + e2e-TTT forward pass (fast weights adapt online across overlapping chunks!)
    vggt_ttt.eval()
    bev_net.eval()
    out = vggt_ttt(video)
    vggt_ttt.reset()

    with torch.no_grad():
        pose_enc = out.pose_enc[0].detach().cpu().numpy()
        rel_pose = out.rel_pose[0].detach().cpu().numpy()
        depth = out.depth[0, ..., 0].detach().cpu().numpy()
        depth_conf = out.depth_conf[0].detach().cpu().numpy()
        sem_probs = rearrange(out.sem_logits[0].detach().softmax(dim = -1), 't h w k -> t k h w').cpu().numpy()
        place_emb = out.place_emb[0].detach().cpu().numpy()

    cam_z = np.clip(pose_enc[:, 2], 0.16, 0.34).astype(np.float32)
    submap_poses = _chain_submap_poses(pose_enc)

    # 2. Trajectory estimation & loop-closure pose graph (canonical unit scale)
    n_loops = 0
    if slam_mode == 'oracle_pose':
        poses_raw = gt_xyy_u.copy()
    elif slam_mode == 'submap_direct':
        poses_raw = submap_poses.copy()
    else:
        base_net: SemanticVGGT = vggt_ttt.net
        base_net.eval()
        phis, m_confs = _per_frame_wall_manhattan_angle(depth, depth_conf, sem_probs, imu_pr, cam_z)
        edges: list[tuple[int, int, float, float, float, float, float, bool]] = []

        if slam_mode == 'vio':
            vio = vio_xyy_u
            c_pairs = [(t, t + 1) for t in range(t_len - 1)]
            vio_rel = np.array([_rel_se2(vio[t], vio[t + 1]) for t in range(t_len - 1)], np.float32)
            ref_c, cost_c, ov_c = align_pairs_rgbd(c_pairs, vio_rel, rgb_u8, depth, depth_conf, sem_probs, imu_pr, cam_z, mode = 'consec', device = device)

            # Online VIO gyro-bias & scale-bias calibration from high-overlap RGB-D consecutive alignments
            good_c = (ov_c > 0.55) & (cost_c < 0.075)
            if good_c.sum() >= 15:
                yaw_bias_est = clamp(float(np.median(wrap_angle(vio_rel[good_c, 2] - ref_c[good_c, 2]))), -0.015, 0.015)
                vio_rel[:, 2] = wrap_angle(vio_rel[:, 2] - yaw_bias_est)
                sv = np.hypot(vio_rel[:, 0], vio_rel[:, 1])
                sr = np.hypot(ref_c[:, 0], ref_c[:, 1])
                move_m = good_c & (sv > 0.05) & (sr > 0.03)
                if move_m.sum() >= 10:
                    scale_est = clamp(float(np.median(sr[move_m] / sv[move_m])), 0.90, 1.12)
                    vio_rel[:, :2] *= scale_est

            init_poses = np.zeros((t_len, 3), np.float32)
            init_poses[0] = vio[0]
            for t in range(t_len - 1):
                dx_v, dy_v, dth_v = map(float, vio_rel[t])
                init_poses[t + 1] = _compose_se2(init_poses[t], dx_v, dy_v, dth_v)
                edges.append((t, t + 1, dx_v, dy_v, dth_v, 110.0, 140.0, False))
                if ov_c[t] > 0.55 and cost_c[t] < 0.075:
                    dx_r, dy_r, dth_r = map(float, ref_c[t])
                    if math.hypot(dx_r - dx_v, dy_r - dy_v) < 0.08 and abs(float(wrap_angle(dth_r - dth_v))) < math.radians(8.0):
                        edges.append((t, t + 1, dx_r, dy_r, dth_r, 95.0, 190.0, False))

            # Add skip-2 direct RGB-D constraints to further suppress VIO random-walk drift
            s2_pairs = [(t, t + 2) for t in range(0, t_len - 2, 2)]
            init_s2 = np.array([_rel_se2(init_poses[i], init_poses[j]) for i, j in s2_pairs], np.float32)
            ref_s2, cost_s2, ov_s2 = align_pairs_rgbd(s2_pairs, init_s2, rgb_u8, depth, depth_conf, sem_probs, imu_pr, cam_z, mode = 'skip', device = device)
            for k, (i, j) in enumerate(s2_pairs):
                if ov_s2[k] > 0.48 and cost_s2[k] < 0.072:
                    edges.append((i, j, float(ref_s2[k, 0]), float(ref_s2[k, 1]), float(ref_s2[k, 2]), 55.0, 95.0, False))

            init_poses = optimize_pose_graph_se2(init_poses, edges, n_iters = 14)
        else:
            # Pure vision_only: streaming VGGT rel_pose prior + M-estimator 3D RGB-D odometry (consec + skip-2 + skip-4)
            c_pairs = [(t, t + 1) for t in range(t_len - 1)]
            init_c = np.column_stack((rel_pose[1:, :2], np.arctan2(rel_pose[1:, 3], rel_pose[1:, 2]))).astype(np.float32)
            ref_c, cost_c, ov_c = align_pairs_rgbd(c_pairs, init_c, rgb_u8, depth, depth_conf, sem_probs, imu_pr, cam_z, mode = 'consec', device = device)

            # Forward integrate consecutive RGB-D edges (no biased Frame-0 Manhattan twist!)
            init_poses = np.zeros((t_len, 3), np.float32)
            for k, (i, j) in enumerate(c_pairs):
                # Fall back smoothly to VGGT rel_pose if RGB-D overlap drops
                if ov_c[k] > 0.45 and cost_c[k] < 0.095:
                    dx, dy, dth = map(float, ref_c[k])
                    w_c = 130.0 if cost_c[k] < 0.068 else 75.0
                else:
                    dx, dy, dth = map(float, init_c[k])
                    w_c = 35.0
                edges.append((i, j, dx, dy, dth, w_c, w_c * 1.6, False))
                init_poses[j] = _compose_se2(init_poses[i], dx, dy, dth)

            # Skip-2 & skip-4 direct RGB-D constraints cut cumulative integration drift dramatically
            for step_k, w_sk in ((2, 65.0), (4, 38.0)):
                s_pairs = [(t, t + step_k) for t in range(0, t_len - step_k, 1 if step_k == 2 else 2)]
                init_s = np.array([_rel_se2(init_poses[i], init_poses[j]) for i, j in s_pairs], np.float32)
                ref_s, cost_s, ov_s = align_pairs_rgbd(s_pairs, init_s, rgb_u8, depth, depth_conf, sem_probs, imu_pr, cam_z, mode = 'skip', device = device)
                for k, (i, j) in enumerate(s_pairs):
                    if ov_s[k] > 0.45 and cost_s[k] < 0.078:
                        edges.append((i, j, float(ref_s[k, 0]), float(ref_s[k, 1]), float(ref_s[k, 2]), w_sk, w_sk * 1.5, False))

            init_poses = optimize_pose_graph_se2(init_poses, edges, n_iters = 16)

        # Appearance-based (`place_emb`) + spatial loop-closure candidates (works even under open-loop drift!)
        sim_mat = place_emb @ place_emb.T
        cand_set: dict[tuple[int, int], float] = {}
        # (a) Top appearance matches from `place_emb` (both local >=12 AND guaranteed long-range >=50!)
        for i in range(t_len):
            for min_gap, thr in ((12, 0.72), (50, 0.64)):
                if i + min_gap >= t_len:
                    continue
                row = sim_mat[i].copy()
                row[:i + min_gap] = -1.0
                for j in np.argsort(row)[-3:][::-1]:
                    if row[j] > thr:
                        cand_set[(i, int(j))] = max(cand_set.get((i, int(j)), -1.0), float(row[j]))

        # (b) Spatial proximity candidates
        max_d = 1.15 if slam_mode == 'vio' else 1.25
        max_a = math.radians(55.0)
        for i in range(t_len):
            for j in range(i + 12, t_len):
                d = float(np.linalg.norm(init_poses[j, :2] - init_poses[i, :2]))
                da = abs(float(wrap_angle(float(init_poses[j, 2] - init_poses[i, 2]))))
                if d < max_d and da < max_a:
                    score = float(sim_mat[i, j]) + 0.35 * (1.0 - d / max_d)
                    cand_set[(i, j)] = max(cand_set.get((i, j), -1.0), score)

        # Prioritize long-range multi-room return loop closures (j - i >= 50) first so short intra-room pans never crowd them out!
        long_cands = sorted([(k, float(sim_mat[k[0], k[1]])) for k in cand_set if k[1] - k[0] >= 50], key = lambda kv: kv[1], reverse = True)
        short_cands = sorted([(k, v) for k, v in cand_set.items() if k[1] - k[0] < 50], key = lambda kv: kv[1], reverse = True)
        per_i: dict[int, int] = {}
        loop_pairs: list[tuple[int, int]] = []
        for cands_sub, cap in ((long_cands, 80), (short_cands, 150)):
            for (i, j), _ in cands_sub:
                if per_i.get(i, 0) < 3 and len(loop_pairs) < cap:
                    loop_pairs.append((i, j))
                    per_i[i] = per_i.get(i, 0) + 1

        if loop_pairs:
            # Verify visual overlap & get initial relative SE(2) via SemanticVGGT
            l_ov_list, l_rel_list = [], []
            with torch.no_grad():
                frames_t = video[0]
                for k in range(0, len(loop_pairs), 64):
                    ch = loop_pairs[k:k + 64]
                    ia = torch.tensor([p[0] for p in ch], dtype = torch.long, device = device)
                    ib = torch.tensor([p[1] for p in ch], dtype = torch.long, device = device)
                    po = base_net(torch.stack((frames_t[ia], frames_t[ib]), dim = 1))
                    l_ov_list.append(po.overlap_logit[:, 1, 0].sigmoid().cpu().numpy())
                    l_rel_list.append(po.rel_pose[:, 1].cpu().numpy())
            l_ov = np.concatenate(l_ov_list, axis = 0)
            l_rel = np.concatenate(l_rel_list, axis = 0)

            keep = [k for k in range(len(loop_pairs)) if l_ov[k] > 0.70]
            if keep:
                filt_pairs = [loop_pairs[k] for k in keep]
                # Use VGGT's predicted relative pose if open-loop spatial guess drifted far, else spatial guess
                init_l = []
                for k in keep:
                    i, j = loop_pairs[k]
                    sp_rel = _rel_se2(init_poses[i], init_poses[j])
                    vg_rel = (float(l_rel[k, 0]), float(l_rel[k, 1]), math.atan2(float(l_rel[k, 3]), float(l_rel[k, 2])))
                    use_vg = (math.hypot(sp_rel[0], sp_rel[1]) > 0.55 or abs(sp_rel[2]) > math.radians(32.0))
                    init_l.append(vg_rel if use_vg else sp_rel)
                init_l = np.asarray(init_l, np.float32)

                ref_l, cost_l, ov_l = align_pairs_rgbd(filt_pairs, init_l, rgb_u8, depth, depth_conf, sem_probs, imu_pr, cam_z, mode = 'loop', device = device)
                good_idx = [k for k in range(len(filt_pairs)) if cost_l[k] < 0.072 and ov_l[k] > 0.44]
                if good_idx:
                    rev_pairs = [(filt_pairs[k][1], filt_pairs[k][0]) for k in good_idx]
                    init_rev = np.asarray([_inv_se2(*map(float, ref_l[k])) for k in good_idx], np.float32)
                    ref_r, cost_r, ov_r = align_pairs_rgbd(rev_pairs, init_rev, rgb_u8, depth, depth_conf, sem_probs, imu_pr, cam_z, mode = 'loop', device = device)
                    for m_idx, k in enumerate(good_idx):
                        if cost_r[m_idx] > 0.078 or ov_r[m_idx] < 0.44:
                            continue
                        dx1, dy1, th1 = map(float, ref_l[k])
                        dx2, dy2, th2 = map(float, ref_r[m_idx])
                        c1, s1 = math.cos(th1), math.sin(th1)
                        cyc_d = math.hypot(dx1 + c1 * dx2 - s1 * dy2, dy1 + s1 * dx2 + c1 * dy2)
                        cyc_a = abs(float(wrap_angle(th1 + th2)))
                        if cyc_d < 0.065 and cyc_a < math.radians(5.5):
                            idx_x, idx_y, idx_t = _inv_se2(dx2, dy2, th2)
                            ax, ay, ath = 0.5 * (dx1 + idx_x), 0.5 * (dy1 + idx_y), float(wrap_angle(th1 + 0.5 * wrap_angle(idx_t - th1)))
                            i, j = filt_pairs[k]
                            if slam_mode == 'vio':
                                sp_dx, sp_dy, sp_th = _rel_se2(init_poses[i], init_poses[j])
                                if math.hypot(ax - sp_dx, ay - sp_dy) > 0.95 or abs(float(wrap_angle(ath - sp_th))) > math.radians(55.0):
                                    continue
                                edges.append((i, j, ax, ay, ath, 130.0, 200.0, True))
                            else:
                                edges.append((i, j, ax, ay, ath, 110.0, 170.0, True))
                            n_loops += 1

        poses_raw = optimize_pose_graph_se2(init_poses, edges, n_iters = 26)

    # 3. Canonical Manhattan self-alignment -> raw BEV splat -> Geometry-only BEVLayoutNet (unit scale)
    if align_to_gt_for_train and exists(gt_xyy_u):
        th_align, t_align, poses_canon = align_se2_umeyama(poses_raw, gt_xyy_u)
    elif slam_mode == 'oracle_pose':
        th_align, t_align, poses_canon = 0.0, np.zeros(2, np.float32), poses_raw.copy()
    else:
        th_align, t_align = estimate_canonical_manhattan_se2(poses_raw, depth, depth_conf, sem_probs, imu_pr, cam_z)
        poses_canon = apply_se2_to_poses(poses_raw, th_align, t_align)

    raw_bev = splat_scan_to_bev(poses_canon, rgb_u8, depth, depth_conf, sem_probs, imu_pr, cam_z)
    with torch.no_grad():
        b_out = bev_net(cast_tensor(raw_bev[None], dtype = torch.float32, device = device))

    pred_bev = dict(
        floor_prob = b_out['floor_logit'][0].sigmoid().cpu().numpy(),
        wall_prob = b_out['wall_logit'][0].sigmoid().cpu().numpy(),
        door_prob = b_out['door_logit'][0].sigmoid().cpu().numpy(),
        furn_prob = b_out['furn_logit'][0].sigmoid().cpu().numpy(),
        furn_h = b_out['furn_h'][0].cpu().numpy(),
        raw_bev = raw_bev,
        world_scale = s,
    )

    # Scale geometric outputs back from canonical unit scale to world meters
    poses_raw_w, poses_canon_w, submap_poses_w = poses_raw.copy(), poses_canon.copy(), submap_poses.copy()
    if s != 1.0:
        poses_raw_w[:, :2] *= s
        poses_canon_w[:, :2] *= s
        submap_poses_w[:, :2] *= s

    res = dict(
        poses_raw = poses_raw_w, poses_canon = poses_canon_w, submap_poses = submap_poses_w,
        canon_se2 = (float(th_align), (t_align * s).tolist()),
        raw_bev = raw_bev, pred_bev = pred_bev, depth = depth * s, depth_conf = depth_conf, sem_probs = sem_probs, cam_z = cam_z * s, n_loops = n_loops, world_scale = s,
    )
    if exists(gt_xyy_u):
        th_c2g, t_c2g, poses_on_gt = align_se2_umeyama(poses_canon, gt_xyy_u)
        poses_on_gt_w = poses_on_gt.copy()
        poses_on_gt_w[:, :2] *= s
        gt_xyy_w = scan['gt_pose'][:, [0, 1, 3]]
        ate_cm = float(np.linalg.norm(poses_on_gt_w[:, :2] - gt_xyy_w[:, :2], axis = -1).mean()) * 100.0
        yaw_err_deg = float(np.abs(wrap_angle(poses_on_gt_w[:, 2] - gt_xyy_w[:, 2])).mean()) * (180.0 / math.pi)
        res.update(
            map_to_gt_se2 = (float(th_c2g), [float(t_c2g[0] * s), float(t_c2g[1] * s)]),
            poses_on_gt = poses_on_gt_w, ate_cm = ate_cm, ate_canon_cm = ate_cm / s, yaw_err_deg = yaw_err_deg,
        )
    return res


# rectilinear + vivid-albedo vectorizer (pred_bev + raw_bev -> layout.json)

def _clean_rectilinear_footprint(floor_prob: np.ndarray, door_prob: np.ndarray | None = None) -> np.ndarray:
    """Produces a clean, hole-free, rectilinear apartment footprint without 1-2 cell staircase jags."""
    seed_m = (floor_prob > 0.45) | ((door_prob > 0.40) if exists(door_prob) else False)
    fm = largest_component(seed_m)
    if fm.sum() < 100:
        fm = largest_component(floor_prob > 0.25)

    # Fill interior holes via exterior border flood fill
    inv_ext, inv_f, q = np.zeros_like(fm, bool), ~fm, deque()
    for ix in range(GRID_NX):
        for iy in (0, GRID_NY - 1):
            if inv_f[ix, iy] and not inv_ext[ix, iy]:
                inv_ext[ix, iy] = True
                q.append((ix, iy))
    for iy in range(GRID_NY):
        for ix in (0, GRID_NX - 1):
            if inv_f[ix, iy] and not inv_ext[ix, iy]:
                inv_ext[ix, iy] = True
                q.append((ix, iy))
    while q:
        cx, cy = q.popleft()
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < GRID_NX and 0 <= ny < GRID_NY and inv_f[nx, ny] and not inv_ext[nx, ny]:
                inv_ext[nx, ny] = True
                q.append((nx, ny))
    fm = ~inv_ext

    # Square close(1) -> open(1) preserves exact 90-deg rectilinear corners while removing 1-cell jitter dents
    fm = _morph_erode_sq(_morph_dilate_sq(fm, 1), 1)
    fm = _morph_dilate_sq(_morph_erode_sq(fm, 1), 1)
    for _ in range(3):
        p = np.pad(fm.astype(np.int32), 1, constant_values = 0)
        nbrs = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
        fm = np.where(nbrs >= 3, True, np.where(nbrs <= 1, False, fm))
    return largest_component(fm)


def _extract_outer_walls(floor_mask: np.ndarray, wall_prob: np.ndarray) -> tuple[list[tuple[str, float, int, int, int]], np.ndarray]:
    """
    Traces the exact airtight rectilinear perimeter of `floor_mask` (zero corner gaps, exact L/T/alcove notches!)
    and snaps each outer edge coordinate slightly toward the local `wall_prob` peak.
    Returns list of (axis, p_world, sa, sb, p_grid) and boolean grid `outer_grid`.
    """
    outer_runs: list[tuple[str, float, int, int, int]] = []
    outer_grid = np.zeros((GRID_NX, GRID_NY), bool)

    def _trace_runs(edge_mask: np.ndarray, axis: str, grid_shift: int, edge_offset: float):
        # For axis='x': edge runs along ix at fixed iy; for axis='y': runs along iy at fixed ix
        m = edge_mask if axis == 'x' else edge_mask.T
        n_along, n_perp = m.shape
        for p in range(n_perp):
            col, i = m[:, p], 0
            while i < n_along:
                if not col[i]:
                    i += 1
                    continue
                j = i
                while j < n_along and col[j]:
                    j += 1
                if j - i >= 2:
                    sa, sb = i, j - 1
                    p_g = int(np.clip(p + grid_shift, 0, n_perp - 1))
                    # Fine sub-cell alignment to wall_prob within ±1 cell of the floor boundary
                    q0, q1 = max(0, p_g - 1), min(n_perp, p_g + 2)
                    wp = (wall_prob[sa:sb + 1, q0:q1].sum(axis = 0) if axis == 'x' else wall_prob[q0:q1, sa:sb + 1].sum(axis = 1))
                    if float(wp.sum()) > 0.4 * (sb - sa + 1):
                        p_sub = float((np.arange(q0, q1) * wp).sum() / float(wp.sum()))
                        coord = (-HALF_H if axis == 'x' else -HALF_W) + (p_sub + 0.5) * GRID_RES
                    else:
                        coord = (-HALF_H if axis == 'x' else -HALF_W) + (p + edge_offset) * GRID_RES
                    outer_runs.append((axis, coord, sa, sb, p_g))
                    if axis == 'x':
                        outer_grid[sa:sb + 1, p_g] = True
                    else:
                        outer_grid[p_g, sa:sb + 1] = True
                i = j

    pad = np.pad(floor_mask, 1, constant_values = False)
    _trace_runs(floor_mask & ~pad[1:-1, :-2], 'x', 0, 0.5)   # bottom edges
    _trace_runs(floor_mask & ~pad[1:-1, 2:],  'x', 0, 0.5)   # top edges
    _trace_runs(floor_mask & ~pad[:-2, 1:-1], 'y', 0, 0.5)   # left edges
    _trace_runs(floor_mask & ~pad[2:, 1:-1],  'y', 0, 0.5)   # right edges

    # Merge collinear outer segments separated by <= 2 cells (smooths tiny boundary bumps)
    merged: list[tuple[str, float, int, int, int]] = []
    for axis in ('x', 'y'):
        sub = sorted([r for r in outer_runs if r[0] == axis], key = lambda r: (r[1], r[2]))
        used = [False] * len(sub)
        for idx, r in enumerate(sub):
            if used[idx]:
                continue
            _, coord, sa, sb, pg = r
            ws = [(coord, sb - sa + 1)]
            used[idx] = True
            changed = True
            while changed:
                changed = False
                for k, r2 in enumerate(sub):
                    if not used[k] and abs(r2[1] - coord) <= 2.6 * GRID_RES and r2[2] <= sb + 3 and r2[3] >= sa - 3:
                        sa, sb = min(sa, r2[2]), max(sb, r2[3])
                        ws.append((r2[1], r2[3] - r2[2] + 1))
                        coord = sum(c * w for c, w in ws) / sum(w for _, w in ws)
                        used[k] = True
                        changed = True
            if sb - sa + 1 >= 3:
                merged.append((axis, coord, sa, sb, pg))
    return merged, outer_grid


def _extract_all_walls(
    wall_prob: np.ndarray, door_prob: np.ndarray, floor_mask: np.ndarray, wall_rgba_in: list[float], wall_rgba_out: list[float],
) -> tuple[list[dict], np.ndarray]:
    """
    Airtight outer perimeter + comb-free interior partitions with collinear alignment & T-junction snapping.
    Blocks parallel interior walls within ±3 cells of outer walls (zero double outer walls!) while
    preserving perpendicular interior doorway jambs right up to the outer perimeter.
    """
    outer_runs, outer_grid = _extract_outer_walls(floor_mask, wall_prob)
    outer_x_block = np.zeros((GRID_NX, GRID_NY), bool)
    outer_y_block = np.zeros((GRID_NX, GRID_NY), bool)
    for axis, _, sa, sb, pg in outer_runs:
        if axis == 'x':
            outer_x_block[sa:sb + 1, max(0, pg - 3):min(GRID_NY, pg + 4)] = True
        else:
            outer_y_block[max(0, pg - 3):min(GRID_NX, pg + 4), sa:sb + 1] = True

    outer_band = _morph_dilate(outer_grid, 1)
    # Interior wall probabilities strictly inside footprint & outside doorways
    w_int = np.where(floor_mask & ~outer_band, wall_prob, 0.0)
    w_int = np.where(door_prob > 0.45, w_int * 0.15, w_int)
    w_bin = w_int > 0.42

    cands = []
    for axis in ('x', 'y'):
        gp = np.where(outer_x_block if axis == 'x' else outer_y_block, 0.0, w_int)
        gb = (gp > 0.42)
        if axis == 'y':
            gp, gb = gp.T, gb.T
        n_along, n_perp = gp.shape
        for p in range(n_perp):
            col, i = gb[:, p], 0
            while i < n_along:
                if not col[i]:
                    i += 1
                    continue
                j = i
                while j < n_along and (col[j] or (j + 1 < n_along and col[j + 1] and gp[j, p] > 0.28)):
                    j += 1
                if j - i >= 3:
                    cands.append((j - i, float(gp[i:j, p].sum()), axis, p, i, j - 1))
                i = j

    cands.sort(key = lambda r: (r[0], r[1]), reverse = True)
    used_x, used_y = np.zeros((GRID_NX, GRID_NY), bool), np.zeros((GRID_NX, GRID_NY), bool)
    band_x, band_y = np.zeros((GRID_NX, GRID_NY), bool), np.zeros((GRID_NX, GRID_NY), bool)
    int_runs: list[tuple[str, float, int, int, int]] = []

    for _, _, axis, p, a, b in cands:
        if axis == 'x':
            p0, p1 = max(0, p - 3), min(GRID_NY, p + 4)
            blocked = used_x[a:b + 1, p0:p1].any(axis = 1) | band_y[a:b + 1, p]
        else:
            p0, p1 = max(0, p - 3), min(GRID_NX, p + 4)
            blocked = used_y[p0:p1, a:b + 1].any(axis = 0) | band_x[p, a:b + 1]

        i, seg_len = 0, b - a + 1
        while i < seg_len:
            if blocked[i]:
                i += 1
                continue
            j = i
            while j < seg_len and not blocked[j]:
                j += 1
            if j - i >= 3:
                sa, sb = a + i, a + j - 1
                q0, q1 = max(0, p - 1), min(GRID_NY if axis == 'x' else GRID_NX, p + 2)
                b0, b1 = max(0, p - 1), min(GRID_NY if axis == 'x' else GRID_NX, p + 2)
                if axis == 'x':
                    wt = w_int[sa:sb + 1, q0:q1].sum(axis = 0)
                    p_sub = float((np.arange(q0, q1) * wt).sum() / max(float(wt.sum()), 1e-6))
                    coord = -HALF_H + (p_sub + 0.5) * GRID_RES
                    used_x[sa:sb + 1, max(0, p - 2):min(GRID_NY, p + 3)] = True
                    band_x[sa:sb + 1, b0:b1] = True
                else:
                    wt = w_int[q0:q1, sa:sb + 1].sum(axis = 1)
                    p_sub = float((np.arange(q0, q1) * wt).sum() / max(float(wt.sum()), 1e-6))
                    coord = -HALF_W + (p_sub + 0.5) * GRID_RES
                    used_y[max(0, p - 2):min(GRID_NX, p + 3), sa:sb + 1] = True
                    band_y[b0:b1, sa:sb + 1] = True
                int_runs.append((axis, coord, sa, sb, int(round(p_sub))))
            i = j

    # Collinear axis alignment: snap interior segments within 7 cm onto their shared partition line
    aligned_int: list[tuple[str, float, int, int, int]] = []
    for axis in ('x', 'y'):
        sub = sorted([r for r in int_runs if r[0] == axis], key = lambda r: r[1])
        groups: list[list[tuple[str, float, int, int, int]]] = []
        for r in sub:
            if groups and abs(r[1] - groups[-1][0][1]) <= 0.075:
                groups[-1].append(r)
            else:
                groups.append([r])
        for grp in groups:
            mean_c = sum(r[1] * (r[3] - r[2] + 1) for r in grp) / sum(r[3] - r[2] + 1 for r in grp)
            pg = int(np.clip(round(((mean_c + (HALF_H if axis == 'x' else HALF_W)) / GRID_RES) - 0.5), 0, (GRID_NY if axis == 'x' else GRID_NX) - 1))
            for _, _, sa, sb, _ in grp:
                aligned_int.append((axis, mean_c, sa, sb, pg))

    # Build crisp MuJoCo wall boxes + snapped wall occupancy grid, with T-junction endpoint snapping
    ht, walls, snapped = 0.5 * WALL_THICK, [], outer_grid.copy()
    perp_x_coords = [r[1] for r in (*outer_runs, *aligned_int) if r[0] == 'y']
    perp_y_coords = [r[1] for r in (*outer_runs, *aligned_int) if r[0] == 'x']

    def snap_endpoint(val: float, perp_coords: list[float], axis: str, fixed_pg: int, direction: int) -> float:
        best_c, best_d = val, 0.20
        for pc in perp_coords:
            d = (pc - val) * direction
            if -0.02 <= d <= best_d:
                # Never extend across a doorway
                g0 = int(np.clip(math.floor(((min(val, pc) + (HALF_W if axis == 'x' else HALF_H)) / GRID_RES)), 0, (GRID_NX if axis == 'x' else GRID_NY) - 1))
                g1 = int(np.clip(math.floor(((max(val, pc) + (HALF_W if axis == 'x' else HALF_H)) / GRID_RES)), 0, (GRID_NX if axis == 'x' else GRID_NY) - 1))
                dp = door_prob[g0:g1 + 1, fixed_pg] if axis == 'x' else door_prob[fixed_pg, g0:g1 + 1]
                if len(dp) == 0 or float(dp.max()) < 0.42:
                    best_d, best_c = d, pc
        return best_c

    for is_outer, runs in ((True, outer_runs), (False, aligned_int)):
        rgba = wall_rgba_out if is_outer else wall_rgba_in
        for axis, coord, sa, sb, pg in runs:
            if axis == 'x':
                a_w, b_w = -HALF_W + sa * GRID_RES, -HALF_W + (sb + 1) * GRID_RES
                if is_outer:
                    a_w, b_w = a_w - ht, b_w + ht
                else:
                    a_w = snap_endpoint(a_w, perp_x_coords, 'x', pg, -1)
                    b_w = snap_endpoint(b_w, perp_x_coords, 'x', pg, +1)
                sx = 0.5 * (b_w - a_w)
                if sx >= 0.055:
                    walls.append(dict(cx = round(0.5 * (a_w + b_w), 4), cy = round(coord, 4), sx = round(sx, 4), sy = round(ht, 4), height = WALL_HEIGHT, yaw = 0.0, rgba = rgba, outer = is_outer))
                    ga = int(np.clip(math.floor((a_w + HALF_W) / GRID_RES), 0, GRID_NX - 1))
                    gb = int(np.clip(math.floor((b_w + HALF_W) / GRID_RES), 0, GRID_NX - 1))
                    snapped[ga:gb + 1, pg] = True
            else:
                a_w, b_w = -HALF_H + sa * GRID_RES, -HALF_H + (sb + 1) * GRID_RES
                if is_outer:
                    a_w, b_w = a_w - ht, b_w + ht
                else:
                    a_w = snap_endpoint(a_w, perp_y_coords, 'y', pg, -1)
                    b_w = snap_endpoint(b_w, perp_y_coords, 'y', pg, +1)
                sy = 0.5 * (b_w - a_w)
                if sy >= 0.055:
                    walls.append(dict(cx = round(coord, 4), cy = round(0.5 * (a_w + b_w), 4), sx = round(ht, 4), sy = round(sy, 4), height = WALL_HEIGHT, yaw = 0.0, rgba = rgba, outer = is_outer))
                    ga = int(np.clip(math.floor((a_w + HALF_H) / GRID_RES), 0, GRID_NY - 1))
                    gb = int(np.clip(math.floor((b_w + HALF_H) / GRID_RES), 0, GRID_NY - 1))
                    snapped[pg, ga:gb + 1] = True

    walls.sort(key = lambda w: (1 if w['outer'] else 0, max(w['sx'], w['sy'])), reverse = True)
    return walls[:min(52, POOL_CAP['walls'])], snapped


def _split_nonrect_comp(comp: list[tuple[int, int]], depth: int = 0) -> list[list[tuple[int, int]]]:
    """Splits L-shaped / merged furniture components into crisp compact axis-aligned sub-pieces."""
    if len(comp) < 14 or depth >= 2:
        return [comp]
    arr = np.asarray(comp, np.int32)
    x0, x1 = int(arr[:, 0].min()), int(arr[:, 0].max())
    y0, y1 = int(arr[:, 1].min()), int(arr[:, 1].max())
    bbox = (x1 - x0 + 1) * (y1 - y0 + 1)
    if len(comp) / max(bbox, 1) >= 0.64:
        return [comp]

    best_area, best_split = bbox, None
    for axis, lo, hi in ((0, x0 + 1, x1), (1, y0 + 1, y1)):
        for cut in range(lo, hi):
            m = arr[:, axis] < cut
            n1, n2 = int(m.sum()), int((~m).sum())
            if n1 < 5 or n2 < 5:
                continue
            a1, a2 = arr[m], arr[~m]
            b1 = (int(a1[:, 0].max() - a1[:, 0].min()) + 1) * (int(a1[:, 1].max() - a1[:, 1].min()) + 1)
            b2 = (int(a2[:, 0].max() - a2[:, 0].min()) + 1) * (int(a2[:, 1].max() - a2[:, 1].min()) + 1)
            if b1 + b2 < best_area * 0.88:
                best_area = b1 + b2
                best_split = ([tuple(p) for p in a1.tolist()], [tuple(p) for p in a2.tolist()])
    if not exists(best_split):
        return [comp]
    return [*_split_nonrect_comp(best_split[0], depth + 1), *_split_nonrect_comp(best_split[1], depth + 1)]


def _mask_to_rects(mask: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Represents a room mask cleanly as 1 rect (if tight) or 2 non-overlapping rects (if L-shaped), trimming whiskers."""
    # Trim 1-2 cell thin whiskers so floor patches NEVER spill past outer walls
    clean = _morph_dilate(_morph_erode(mask, 1), 1) & mask
    if clean.sum() >= 30:
        mask = clean
    xs, ys = np.where(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bbox = (x1 - x0 + 1) * (y1 - y0 + 1)
    to_w = lambda ax0, ax1, ay0, ay1: (-HALF_W + ax0 * GRID_RES, -HALF_W + (ax1 + 1) * GRID_RES, -HALF_H + ay0 * GRID_RES, -HALF_H + (ay1 + 1) * GRID_RES)
    if mask.sum() / max(bbox, 1) >= 0.94:
        return [to_w(x0, x1, y0, y1)]

    best_waste, best_pair = 1e9, None
    for axis, lo, hi in ((0, x0 + 2, x1 - 1), (1, y0 + 2, y1 - 1)):
        for cut in range(lo, hi):
            m1 = mask.copy()
            m2 = mask.copy()
            if axis == 0:
                m1[cut:, :] = False
                m2[:cut, :] = False
            else:
                m1[:, cut:] = False
                m2[:, :cut] = False
            if m1.sum() < 20 or m2.sum() < 20:
                continue
            r1 = np.where(m1)
            r2 = np.where(m2)
            b1 = (int(r1[0].max() - r1[0].min()) + 1) * (int(r1[1].max() - r1[1].min()) + 1)
            b2 = (int(r2[0].max() - r2[0].min()) + 1) * (int(r2[1].max() - r2[1].min()) + 1)
            waste = (b1 - int(m1.sum())) + (b2 - int(m2.sum()))
            if waste < best_waste:
                best_waste = waste
                best_pair = [to_w(int(r1[0].min()), int(r1[0].max()), int(r1[1].min()), int(r1[1].max())),
                             to_w(int(r2[0].min()), int(r2[0].max()), int(r2[1].min()), int(r2[1].max()))]
    return best_pair or [to_w(x0, x1, y0, y1)]


def _dominant_color(rgb_cols: np.ndarray) -> np.ndarray:
    """Robust room floor color ignoring contrasting rugs (tight cluster median)."""
    if rgb_cols.shape[1] == 0:
        return np.array([0.62, 0.58, 0.52], np.float32)
    med = np.median(rgb_cols, axis = 1)
    d = np.linalg.norm(rgb_cols - med[:, None], axis = 0)
    keep = d <= np.percentile(d, 65) + 0.02
    return np.median(rgb_cols[:, keep], axis = 1)


def _scale_fields(d: dict, keys: tuple[str, ...], s: float) -> dict:
    return {**d, **{k: round(float(d[k]) * s, 4) for k in keys if k in d}}


def _scale_layout_spec(spec: dict, world: WorldConfig) -> dict:
    s = world.scale
    out = dict(spec, world_scale = round(float(s), 4), robot_radius = round(float(world.robot_radius), 4))
    if math.isclose(s, 1.0):
        return out

    out['rooms'] = {rn: [round(float(v) * s, 4) for v in box] for rn, box in spec['rooms'].items()}
    out['walls'] = [_scale_fields(w, ('cx', 'cy', 'sx', 'sy', 'height'), s) for w in spec['walls']]
    out['doors'] = [_scale_fields(d, ('cx', 'cy', 'width'), s) for d in spec['doors']]
    out['furniture'] = [_scale_fields(f, ('cx', 'cy', 'sx', 'sy', 'radius', 'height'), s) for f in spec['furniture']]
    out['floor_patches'] = [_scale_fields(p, ('cx', 'cy', 'cz', 'sx', 'sy', 'sz'), s) for p in spec['floor_patches']]
    return out


def bev_to_layout_json(pred_bev: dict[str, np.ndarray], *, procedural_clutter: bool = True, world: WorldConfig | None = None) -> dict:
    """
    Converts neural geometry BEV + raw splatted RGB into a crisp, vivid, airtight Real2Sim `layout.json`.
    Supports both live SLAM (`raw_bev` present -> calibrated albedo recovery) and GT round-trip (`floor_rgb`/`obs_rgb`).
    Scales output geometry cleanly to `world.scale` and validates navigability at `world.robot_radius`.
    """
    if not exists(world):
        s_in = float(pred_bev.get('world_scale', 1.0))
        world = DEFAULT_WORLD if s_in == 1.0 else WorldConfig(scale = s_in, robot_radius = ROBOT_RADIUS * s_in)
    floor_prob, wall_prob, door_prob = pred_bev['floor_prob'], pred_bev['wall_prob'], pred_bev['door_prob']
    furn_prob, furn_h = pred_bev['furn_prob'], pred_bev['furn_h']

    if 'raw_bev' in pred_bev:
        rb = pred_bev['raw_bev']
        fl_rgb = np.clip(rb[8:11] / K_FLOOR_RGB[:, None, None], 0.14, 0.96)
        wa_rgb = np.clip(rb[11:14] / K_WALL_RGB[:, None, None], 0.22, 0.94)
        fu_rgb = np.clip(rb[14:17] / K_FURN_RGB[:, None, None], 0.12, 0.95)
        fl_obs = rb[17] > 0.25
        wa_obs = rb[2] > 0.10
        fu_obs = rb[3] > 0.10
    else:
        # GT round-trip path (already true material albedo!)
        fl_rgb = pred_bev['floor_rgb']
        wa_rgb = pred_bev['obs_rgb']
        fu_rgb = pred_bev['obs_rgb']
        fl_obs = floor_prob > 0.5
        wa_obs = wall_prob > 0.5
        fu_obs = furn_prob > 0.5

    floor_mask = _clean_rectilinear_footprint(floor_prob, door_prob)

    # Calibrated wall color
    wc_m = (wall_prob > 0.50) & wa_obs
    w_col = np.median(wa_rgb[:, wc_m], axis = 1).clip(0.32, 0.92) if wc_m.sum() >= 8 else np.array([0.80, 0.75, 0.68], np.float32)
    in_rgba = [round(float(w_col[0]), 3), round(float(w_col[1]), 3), round(float(w_col[2]), 3), 1.0]
    out_rgba = [round(float(w_col[0] * 0.94), 3), round(float(w_col[1] * 0.94), 3), round(float(w_col[2] * 0.93), 3), 1.0]

    walls, snapped_wall = _extract_all_walls(wall_prob, door_prob, floor_mask, in_rgba, out_rgba)

    # Room segmentation (8-connected doorway sealing + minimum real-room size filter)
    dense_wall = snapped_wall | (wall_prob > 0.48)
    door_mask = (door_prob > 0.32) & floor_mask & ~snapped_wall
    room_sep = dense_wall | _morph_dilate_sq(door_mask, 1)

    def _valid_room_seed(c: list[tuple[int, int]]) -> bool:
        if len(c) < 60:
            return False
        arr = np.asarray(c, np.int32)
        return min(int(arr[:, 0].max() - arr[:, 0].min()) + 1, int(arr[:, 1].max() - arr[:, 1].min()) + 1) >= 7

    seed_comps = [c for c in _connected_components(floor_mask & ~room_sep) if _valid_room_seed(c)]
    if not seed_comps:
        seed_comps = [c for c in _connected_components(floor_mask & ~dense_wall) if len(c) >= 45]
    if not seed_comps:
        seed_comps = [list(map(tuple, np.argwhere(floor_mask)))]

    room_id, bfs_q = np.full((GRID_NX, GRID_NY), -1, np.int32), deque()
    for rid, comp in enumerate(seed_comps):
        for ix, iy in comp:
            room_id[ix, iy] = rid
            bfs_q.append((ix, iy, rid))
    while bfs_q:
        cx, cy, rid = bfs_q.popleft()
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < GRID_NX and 0 <= ny < GRID_NY and floor_mask[nx, ny] and not snapped_wall[nx, ny] and room_id[nx, ny] < 0:
                room_id[nx, ny] = rid
                bfs_q.append((nx, ny, rid))

    rooms, room_masks = {}, {}
    for rid in range(len(seed_comps)):
        m = room_id == rid
        if m.sum() < 75:
            continue
        xs_i, ys_i = np.where(m)
        rx0, rx1 = round(-HALF_W + int(xs_i.min()) * GRID_RES, 4), round(-HALF_W + (int(xs_i.max()) + 1) * GRID_RES, 4)
        ry0, ry1 = round(-HALF_H + int(ys_i.min()) * GRID_RES, 4), round(-HALF_H + (int(ys_i.max()) + 1) * GRID_RES, 4)
        if min(rx1 - rx0, ry1 - ry0) < 0.36:
            continue
        rn = f'room_{len(rooms)}'
        rooms[rn] = [rx0, rx1, ry0, ry1]
        room_masks[rn] = m
    if not rooms:
        xs_i, ys_i = np.where(floor_mask)
        rooms['room_0'] = [round(-HALF_W + int(xs_i.min()) * GRID_RES, 4), round(-HALF_W + (int(xs_i.max()) + 1) * GRID_RES, 4),
                           round(-HALF_H + int(ys_i.min()) * GRID_RES, 4), round(-HALF_H + (int(ys_i.max()) + 1) * GRID_RES, 4)]
        room_masks['room_0'] = floor_mask.copy()

    rnames = list(rooms)
    clean_rid = np.full((GRID_NX, GRID_NY), -1, np.int32)
    for k, rn in enumerate(rnames):
        clean_rid[room_masks[rn]] = k

    # Doorway detection across room interfaces
    pair_cells: dict[tuple[int, int], list[tuple[int, int, str]]] = {}
    for ix in range(GRID_NX):
        for iy in range(GRID_NY):
            a = int(clean_rid[ix, iy])
            if a < 0:
                continue
            if ix + 1 < GRID_NX and (b := int(clean_rid[ix + 1, iy])) >= 0 and b != a:
                pair_cells.setdefault((min(a, b), max(a, b)), []).append((ix, iy, 'y'))
            if iy + 1 < GRID_NY and (b := int(clean_rid[ix, iy + 1])) >= 0 and b != a:
                pair_cells.setdefault((min(a, b), max(a, b)), []).append((ix, iy, 'x'))

    doors_raw, adj_set = [], {rn: set() for rn in rnames}
    for (a, b), cells in sorted(pair_cells.items()):
        if len(cells) < 4:
            continue
        nx_c = sum(1 for _, _, ax in cells if ax == 'x')
        axis = 'x' if nx_c >= len(cells) - nx_c else 'y'
        ax_cells = [(ix, iy) for ix, iy, ax in cells if ax == axis]
        pts_w = np.array([grid_xy(ix, iy) for ix, iy in ax_cells], np.float32)
        cx = float(pts_w[:, 0].mean()) + (0.0 if axis == 'x' else 0.5 * GRID_RES)
        cy = float(pts_w[:, 1].mean()) + (0.5 * GRID_RES if axis == 'x' else 0.0)
        span = float(pts_w[:, 0].max() - pts_w[:, 0].min()) if axis == 'x' else float(pts_w[:, 1].max() - pts_w[:, 1].min())
        ra, rb = rnames[a], rnames[b]
        adj_set[ra].add(rb)
        adj_set[rb].add(ra)
        doors_raw.append(dict(axis = axis, cx = round(cx, 4), cy = round(cy, 4), width = round(clamp(span + GRID_RES, 0.44, 0.78), 4), rooms = [ra, rb], blockable = True))

    for k, d in enumerate(doors_raw):
        d['blockable'] = _is_graph_connected(rnames, [tuple(d2['rooms']) for m, d2 in enumerate(doors_raw) if m != k])

    # Vivid room floors (L-shape safe!) + vivid rugs (sampled directly from calibrated raw_bev)
    wall_dil = _morph_dilate(snapped_wall, 1)
    floor_patches, rug_patches = [], []
    for rn in rnames:
        m = room_masks[rn]
        obs_m = m & fl_obs & (furn_prob < 0.30) & ~wall_dil
        if obs_m.sum() < 10:
            obs_m = m & fl_obs
        col = _dominant_color(fl_rgb[:, obs_m]).clip(0.18, 0.92) if obs_m.any() else np.array([0.66, 0.62, 0.56], np.float32)
        rgba = [round(float(col[0]), 3), round(float(col[1]), 3), round(float(col[2]), 3), 1.0]
        for rx0, rx1, ry0, ry1 in _mask_to_rects(m):
            floor_patches.append(dict(
                cx = round(0.5 * (rx0 + rx1), 4), cy = round(0.5 * (ry0 + ry1), 4), cz = 0.0015,
                sx = round(0.5 * (rx1 - rx0) + 0.015, 4), sy = round(0.5 * (ry1 - ry0) + 0.015, 4), sz = 0.0015, rgba = rgba,
            ))

        # Contrasting rugs inside observed floor region (handles large rugs up to ~450 cells!)
        diff = np.linalg.norm(fl_rgb - col[:, None, None], axis = 0)
        rug_m = obs_m & (diff > 0.11)
        for comp in sorted(_connected_components(rug_m), key = len, reverse = True):
            if len(comp) < 20 or len(comp) > 450:
                continue
            arr = np.asarray(comp, np.int32)
            rx0, rx1 = -HALF_W + int(arr[:, 0].min()) * GRID_RES, -HALF_W + (int(arr[:, 0].max()) + 1) * GRID_RES
            ry0, ry1 = -HALF_H + int(arr[:, 1].min()) * GRID_RES, -HALF_H + (int(arr[:, 1].max()) + 1) * GRID_RES
            fill = len(comp) / max((int(arr[:, 0].max() - arr[:, 0].min()) + 1) * (int(arr[:, 1].max() - arr[:, 1].min()) + 1), 1)
            if fill < 0.42:
                continue
            rc = np.median(fl_rgb[:, arr[:, 0], arr[:, 1]], axis = 1).clip(0.14, 0.95)
            rug_patches.append((len(comp), dict(
                cx = round(0.5 * (rx0 + rx1), 4), cy = round(0.5 * (ry0 + ry1), 4), cz = 0.004,
                sx = round(0.5 * (rx1 - rx0), 4), sy = round(0.5 * (ry1 - ry0), 4), sz = 0.002,
                rgba = [round(float(rc[0]), 3), round(float(rc[1]), 3), round(float(rc[2]), 3), 1.0],
            )))
    rug_patches.sort(key = lambda r: r[0], reverse = True)
    all_patches = floor_patches[:POOL_CAP['floor_patches']]
    for _, rp in rug_patches:
        if len(all_patches) < POOL_CAP['floor_patches']:
            all_patches.append(rp)

    # Crisp split-enabled axis-aligned furniture + vivid calibrated RGB
    f_mask = (furn_prob > 0.50) & floor_mask & ~snapped_wall
    xs_g, ys_g = grid_xy(np.arange(GRID_NX, dtype = np.float32), np.arange(GRID_NY, dtype = np.float32))
    gx, gy = np.meshgrid(xs_g, ys_g, indexing = 'ij')
    for d in doors_raw:
        f_mask &= np.hypot(gx - d['cx'], gy - d['cy']) > 0.20

    pieces: list[list[tuple[int, int]]] = []
    for comp in sorted(_connected_components(f_mask), key = len, reverse = True):
        if len(comp) >= 4:
            pieces.extend(_split_nonrect_comp(comp))

    furniture, n_box, n_cyl = [], 0, 0
    for comp in sorted(pieces, key = len, reverse = True):
        if len(comp) < 4:
            continue
        arr = np.asarray(comp, np.int32)
        fx0, fx1 = -HALF_W + int(arr[:, 0].min()) * GRID_RES, -HALF_W + (int(arr[:, 0].max()) + 1) * GRID_RES
        fy0, fy1 = -HALF_H + int(arr[:, 1].min()) * GRID_RES, -HALF_H + (int(arr[:, 1].max()) + 1) * GRID_RES
        cx, cy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
        sx, sy = max(0.045, 0.5 * (fx1 - fx0) - 0.010), max(0.045, 0.5 * (fy1 - fy0) - 0.010)
        height = clamp(float(np.percentile(furn_h[arr[:, 0], arr[:, 1]], 75)), 0.10, 0.34)

        obs_c = fu_obs[arr[:, 0], arr[:, 1]]
        if obs_c.any():
            col = np.median(fu_rgb[:, arr[obs_c, 0], arr[obs_c, 1]], axis = 1).clip(0.14, 0.94)
        else:
            col = np.array([0.56, 0.42, 0.28], np.float32)
        rgba = [round(float(col[0]), 3), round(float(col[1]), 3), round(float(col[2]), 3), 1.0]

        area_cells = len(comp) * (GRID_RES ** 2)
        if area_cells < 0.052 and max(sx, sy) / max(min(sx, sy), 1e-3) < 1.32 and max(sx, sy) < 0.13 and n_cyl < POOL_CAP['col_cyls'] - 2:
            furniture.append(dict(shape = 'cyl', cx = round(cx, 4), cy = round(cy, 4), radius = round(clamp(math.sqrt(area_cells / math.pi), 0.05, 0.115), 4), height = round(height, 4), yaw = 0.0, rgba = rgba))
            n_cyl += 1
        elif n_box < POOL_CAP['col_boxes'] - 4:
            furniture.append(dict(shape = 'box', cx = round(cx, 4), cy = round(cy, 4), sx = round(clamp(sx, 0.045, 0.52), 4), sy = round(clamp(sy, 0.045, 0.52), 4), height = round(height, 4), yaw = 0.0, rgba = rgba))
            n_box += 1

    adj = {rn: sorted(adj_set[rn]) if adj_set[rn] else [o for o in rnames if o != rn] for rn in rnames}
    spec = _scale_layout_spec(
        dict(rooms = rooms, adj = adj, walls = walls, doors = doors_raw, furniture = furniture, floor_patches = all_patches, clutter = [], procedural_clutter = bool(procedural_clutter), sim2real_dr = ('raw_bev' in pred_bev)),
        world,
    )

    # connectivity safeguard: prune un-navigable slivers first, then keep every room open for `world.robot_radius`
    s = world.scale
    min_dim = 0.045 * s
    base_chk = layout_from_spec({**spec, 'furniture': [], 'sim2real_dr': False}, clutter_seed = 0, world = world)
    base_pf = base_chk.free_points
    base_cnt = {rn: int(in_box(base_pf[:, 0], base_pf[:, 1], box).sum()) if len(base_pf) else 0 for rn, box in base_chk.rooms.items()}
    base_nav = [rn for rn, cnt in base_cnt.items() if cnt >= 12]
    if base_nav and len(base_nav) < len(spec['rooms']):
        keep_set = set(base_nav)
        spec['rooms'] = {rn: box for rn, box in spec['rooms'].items() if rn in keep_set}
        spec['doors'] = [d for d in spec['doors'] if d['rooms'][0] in keep_set and d['rooms'][1] in keep_set]
        spec['adj'] = {rn: ([v for v in spec['adj'].get(rn, []) if v in keep_set] or [o for o in base_nav if o != rn]) for rn in spec['rooms']}

    def _rooms_open(lay_c: Layout) -> bool:
        pf_c = lay_c.free_points
        if not len(pf_c):
            return False
        for rn in base_nav:
            min_pts = min(base_cnt[rn], max(14, int(0.22 * base_cnt[rn])))
            if int(in_box(pf_c[:, 0], pf_c[:, 1], lay_c.rooms[rn]).sum()) < min_pts:
                return False
        return True

    if len(base_nav) > 1 and spec['furniture']:
        lay_chk = layout_from_spec({**spec, 'sim2real_dr': False}, clutter_seed = 0, world = world)
        if not _rooms_open(lay_chk):
            kept = []
            for fn in sorted(spec['furniture'], key = lambda f: min((math.hypot(f['cx'] - d['cx'], f['cy'] - d['cy']) for d in spec['doors']), default = 9.0 * s), reverse = True):
                for shrink in (1.0, 0.80):
                    cand = dict(fn)
                    if shrink < 1.0:
                        if cand.get('shape', 'box') == 'box':
                            cand['sx'], cand['sy'] = round(max(min_dim, cand['sx'] * shrink), 4), round(max(min_dim, cand['sy'] * shrink), 4)
                        else:
                            cand['radius'] = round(max(min_dim, cand['radius'] * shrink), 4)
                    lc = layout_from_spec({**spec, 'furniture': [*kept, cand], 'sim2real_dr': False}, clutter_seed = 0, world = world)
                    if _rooms_open(lc):
                        kept.append(cand)
                        break
            spec['furniture'] = kept
    return spec


def format_layout_as_python(spec: dict) -> str:
    return '\n'.join([
        '# auto-generated apartment layout from streaming VGGT + TTT phone-SLAM',
        'import json',
        'from pathlib import Path',
        '',
        f'APARTMENT_LAYOUT = {json.dumps(spec, indent = 2)}',
        '',
        'def write_layout_json(path: str | Path = "slam_layout.json") -> Path:',
        '    path = Path(path)',
        '    path.write_text(json.dumps(APARTMENT_LAYOUT, indent = 2))',
        '    return path',
        '',
    ])


# parallel data collection & training (Stage 1: VGGT+TTT, Stage 2: geometry BEVLayoutNet)

def _slam_data_worker(args: tuple) -> list[dict]:
    seeds, target_frames = args
    model, pool_ids = build_phone_scan_model()
    renderer = mujoco.Renderer(model, height = PHONE_H, width = PHONE_W)
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed * 997 + 13)
        lay = RandomApartmentGenerator(seed).build(clutter_range = CLUTTER_RANGE, clutter_seed = seed * 31 + 7)
        scan = render_phone_scan(lay, rng, target_frames = target_frames, model = model, pool_ids = pool_ids, renderer = renderer)
        gt_bev = rasterize_gt_bev(lay)
        out.append(dict(seed = seed, scan = scan, gt_bev = gt_bev))
    tma.close_renderer(renderer)
    return out


def collect_slam_dataset(seeds: list[int], target_frames: int = 165, num_workers: int = 6) -> list[dict]:
    t0 = time.perf_counter()
    nw = min(num_workers, max(1, len(seeds)))
    chunks = [seeds[i::nw] for i in range(nw)]
    if nw == 1:
        items = _slam_data_worker((chunks[0], target_frames))
    else:
        ctx = mp.get_context('spawn')
        with ctx.Pool(nw) as pool:
            items = [it for sub in pool.map(_slam_data_worker, [(c, target_frames) for c in chunks]) for it in sub]
    items.sort(key = lambda d: d['seed'])
    mean_f = float(np.mean([len(d['scan']['rgb']) for d in items]))
    print(f'[Data] Rendered {len(items)} random apartments (avg {mean_f:.0f} frames @ {PHONE_H}x{PHONE_W}) in {time.perf_counter() - t0:.1f}s', flush = True)
    return items


def _augment_video_rgb(rgb_f: Tensor, noise_std: float = 0.025) -> Tensor:
    # Per-clip per-channel photometric jitter so VGGT+TTT generalizes across lighting/palettes
    b = rgb_f.shape[0]
    s = torch.empty((b, 1, 3, 1, 1), device = rgb_f.device).uniform_(0.88, 1.12)
    t = torch.empty((b, 1, 3, 1, 1), device = rgb_f.device).uniform_(-0.07, 0.07)
    out = rgb_f * s + t
    if noise_std > 0.0:
        out = out + torch.randn_like(out) * noise_std
    return out.clamp(-1.0, 1.0)


def _chunk_anchor_indices(seq_len: int) -> list[int]:
    """For each frame t in 0..seq_len-1, returns the chunk-0 anchor index used by `TTTWrapper`."""
    anchors = [0] * seq_len
    k = 1
    while True:
        anchor = k * CHUNK_STRIDE
        start = anchor + CHUNK_OVERLAP
        if start >= seq_len:
            break
        for t in range(start, min(seq_len, anchor + CHUNK_SIZE)):
            anchors[t] = anchor
        k += 1
    return anchors


def _build_batch(ds: list[dict], indices: list[tuple[int, np.ndarray]], device: torch.device, *, augment: bool, is_pair: bool = False) -> dict[str, Tensor]:
    B, T = len(indices), len(indices[0][1])
    rgb = np.stack([ds[ai]['scan']['rgb'][fi] for ai, fi in indices], axis = 0)
    rays = np.stack([ds[ai]['scan']['grav_rays'][fi] for ai, fi in indices], axis = 0)
    dep = np.stack([ds[ai]['scan']['depth'][fi] for ai, fi in indices], axis = 0)
    sem = np.stack([ds[ai]['scan']['sem'][fi] for ai, fi in indices], axis = 0)
    gt_p = np.stack([ds[ai]['scan']['gt_pose'][fi] for ai, fi in indices], axis = 0)  # (B, T, 6)
    apt_ids = np.array([ai for ai, _ in indices], np.int64)

    rgb_f = rearrange(torch.from_numpy(rgb).to(device = device, dtype = torch.float32), 'b t h w c -> b t c h w') / 127.5 - 1.0
    if augment:
        rgb_f = _augment_video_rgb(rgb_f)
    rays_t = torch.from_numpy(rays).to(device = device, dtype = torch.float32)
    video = torch.cat((rgb_f, rays_t), dim = 2)

    # Chunk-local target poses relative to each frame's chunk anchor (or Frame 0 for pairs)
    anc = [0] * T if is_pair else _chunk_anchor_indices(T)
    p_anc = gt_p[:, anc]  # (B, T, 6)
    ca, sa = np.cos(p_anc[..., 3]), np.sin(p_anc[..., 3])
    dxw, dyw = gt_p[..., 0] - p_anc[..., 0], gt_p[..., 1] - p_anc[..., 1]
    loc_dx, loc_dy = ca * dxw + sa * dyw, -sa * dxw + ca * dyw
    loc_dth = wrap_angle(gt_p[..., 3] - p_anc[..., 3])
    pose_tgt = np.stack((loc_dx, loc_dy, gt_p[..., 2], np.cos(loc_dth), np.sin(loc_dth)), axis = -1).astype(np.float32)

    # Consecutive relative SE(2) target (t-1 -> t)
    p_prev = np.concatenate((gt_p[:, :1], gt_p[:, :-1]), axis = 1)
    cp, sp = np.cos(p_prev[..., 3]), np.sin(p_prev[..., 3])
    rdxw, rdyw = gt_p[..., 0] - p_prev[..., 0], gt_p[..., 1] - p_prev[..., 1]
    rdx, rdy = cp * rdxw + sp * rdyw, -sp * rdxw + cp * rdyw
    rdth = wrap_angle(gt_p[..., 3] - p_prev[..., 3])
    rel_tgt = np.stack((rdx, rdy, np.cos(rdth), np.sin(rdth)), axis = -1).astype(np.float32)

    # Overlap with Frame 0 (used for pair overlap supervision)
    d0 = np.hypot(gt_p[..., 0] - gt_p[:, :1, 0], gt_p[..., 1] - gt_p[:, :1, 1])
    a0 = np.abs(wrap_angle(gt_p[..., 3] - gt_p[:, :1, 3]))
    ov_tgt = ((d0 < 0.62) & (a0 < math.radians(42.0))).astype(np.float32)

    return dict(
        video = video,
        depth = torch.from_numpy(dep).to(device = device, dtype = torch.float32),
        sem = torch.from_numpy(sem).to(device = device, dtype = torch.long),
        pose_tgt = torch.from_numpy(pose_tgt).to(device = device, dtype = torch.float32),
        rel_tgt = torch.from_numpy(rel_tgt).to(device = device, dtype = torch.float32),
        ov_tgt = torch.from_numpy(ov_tgt).to(device = device, dtype = torch.float32),
        gt_xyy = torch.from_numpy(gt_p[..., [0, 1, 3]].astype(np.float32)).to(device),
        apt_ids = torch.from_numpy(apt_ids).to(device),
    )


def _place_infonce_loss(emb: Tensor, gt_xyy: Tensor, apt_ids: Tensor, tau: float = 0.08) -> Tensor:
    """
    Cross-room & cross-apartment multi-positive InfoNCE so `place_emb` NEVER collapses.
    Positives: same apartment, dist < 0.48m & |dyaw| < 34 deg (excluding self).
    Hard negatives: same apartment with dist > 0.85m or |dyaw| > 60 deg, PLUS all other apartments!
    """
    b, t, d = emb.shape
    e = rearrange(emb, 'b t d -> (b t) d')
    xyy = rearrange(gt_xyy, 'b t c -> (b t) c')
    aids = repeat(apt_ids, 'b -> (b t)', t = t)

    same_apt = aids[:, None] == aids[None, :]
    dist = torch.cdist(xyy[:, :2], xyy[:, :2])
    dyaw = torch.atan2(torch.sin(xyy[:, 2:3] - xyy[None, :, 2]), torch.cos(xyy[:, 2:3] - xyy[None, :, 2])).abs()
    eye = torch.eye(b * t, dtype = torch.bool, device = emb.device)

    pos_m = same_apt & (dist < 0.48) & (dyaw < math.radians(34.0)) & ~eye
    neg_m = (~same_apt) | (same_apt & ((dist > 0.85) | (dyaw > math.radians(60.0))))
    has_pos = pos_m.any(dim = -1)
    if not has_pos.any():
        return emb.new_zeros(())

    sim = (e @ e.T) / tau
    # Exclude ambiguous near-boundary frames & self from denominator
    valid_denom = pos_m | neg_m
    logits = sim.masked_fill(~valid_denom, -1e4)
    log_z = torch.logsumexp(logits, dim = -1, keepdim = True)
    log_p = logits - log_z
    loss_i = -(log_p.masked_fill(~pos_m, 0.0).sum(dim = -1) / pos_m.float().sum(dim = -1).clamp_min(1.0))
    return loss_i[has_pos].mean()


def _vggt_loss(out: SemanticVGGTOutput, batch: dict[str, Tensor], sem_w: Tensor, *, is_pair: bool = False) -> tuple[Tensor, dict]:
    d_pred, d_gt, d_conf = out.depth[..., 0], batch['depth'], out.depth_conf
    valid = (d_gt > 0.06) & (d_gt < MAX_DEPTH - 0.05)
    d_abs = (d_pred - d_gt).abs()
    d_loss = (d_abs[valid].mean() if valid.any() else d_abs.mean())
    c_tgt = (-3.0 * d_abs.detach()).exp().clamp(0.05, 1.0)
    c_loss = F.binary_cross_entropy(d_conf.clamp(1e-4, 1.0 - 1e-4), c_tgt)

    s_loss = F.cross_entropy(rearrange(out.sem_logits, 'b t h w c -> (b t h w) c'), rearrange(batch['sem'], 'b t h w -> (b t h w)'), weight = sem_w)

    # Supervise ALL CameraHead iterations (contiguously for MPS smooth_l1 compatibility!)
    ptgt = batch['pose_tgt']
    n_it = out.pose_iters.shape[2]
    p_loss = d_loss.new_zeros(())
    for k in range(n_it):
        wt = 0.75 ** (n_it - 1 - k)
        pk = out.pose_iters[:, :, k]
        l_xy = F.smooth_l1_loss(pk[..., :2].contiguous(), ptgt[..., :2].contiguous(), beta = 0.05)
        l_z = F.smooth_l1_loss(pk[..., 2:3].contiguous(), ptgt[..., 2:3].contiguous(), beta = 0.03)
        l_cs = F.smooth_l1_loss(pk[..., 3:5].contiguous(), ptgt[..., 3:5].contiguous(), beta = 0.05)
        p_loss = p_loss + wt * (1.8 * l_xy + 1.0 * l_z + 2.2 * l_cs)

    # Consecutive relative SE(2) (only on overlapping/valid steps; for pairs mask to positive overlaps)
    rtgt = batch['rel_tgt']
    if is_pair:
        m_rel = batch['ov_tgt'][:, 1] > 0.5
        if m_rel.any():
            r_xy = F.smooth_l1_loss(out.rel_pose[m_rel, 1, :2].contiguous(), rtgt[m_rel, 1, :2].contiguous(), beta = 0.05)
            r_cs = F.smooth_l1_loss(out.rel_pose[m_rel, 1, 2:4].contiguous(), rtgt[m_rel, 1, 2:4].contiguous(), beta = 0.05)
            r_loss = 2.0 * r_xy + 2.5 * r_cs
        else:
            r_loss = d_loss.new_zeros(())
        ov_loss = F.binary_cross_entropy_with_logits(out.overlap_logit[:, 1, 0], batch['ov_tgt'][:, 1])
        pl_loss = _place_infonce_loss(out.place_emb, batch['gt_xyy'], batch['apt_ids'])
        total = 1.6 * d_loss + 0.25 * c_loss + 0.8 * s_loss + 0.6 * r_loss + 1.2 * ov_loss + 0.8 * pl_loss
    else:
        r_xy = F.smooth_l1_loss(out.rel_pose[:, 1:, :2].contiguous(), rtgt[:, 1:, :2].contiguous(), beta = 0.05)
        r_cs = F.smooth_l1_loss(out.rel_pose[:, 1:, 2:4].contiguous(), rtgt[:, 1:, 2:4].contiguous(), beta = 0.04)
        r_loss = 2.0 * r_xy + 4.0 * r_cs
        ov_loss = F.binary_cross_entropy_with_logits(out.overlap_logit[..., 0], batch['ov_tgt'])
        pl_loss = _place_infonce_loss(out.place_emb, batch['gt_xyy'], batch['apt_ids'])
        total = 2.0 * d_loss + 0.25 * c_loss + 1.0 * s_loss + 1.4 * p_loss + 1.8 * r_loss + 0.50 * ov_loss + 0.90 * pl_loss

    with torch.no_grad():
        yaw_p = torch.atan2(out.rel_pose[:, 1:, 3], out.rel_pose[:, 1:, 2])
        yaw_g = torch.atan2(rtgt[:, 1:, 3], rtgt[:, 1:, 2])
        yaw_deg = torch.atan2(torch.sin(yaw_p - yaw_g), torch.cos(yaw_p - yaw_g)).abs().mean().item() * (180.0 / math.pi)
    return total, dict(d_cm = float(d_loss.item()) * 100.0, yaw_deg = yaw_deg, pl = float(pl_loss.item()))


def _sample_seq_indices(ds: list[dict], rng: np.random.Generator, batch: int, seq_len: int) -> list[tuple[int, np.ndarray]]:
    # Distinct apartments per batch guarantees strong cross-apartment negatives for place_emb
    aids = rng.choice(len(ds), size = min(batch, len(ds)), replace = False).tolist()
    while len(aids) < batch:
        aids.append(int(rng.integers(0, len(ds))))
    out = []
    for ai in aids:
        t_len = len(ds[ai]['scan']['rgb'])
        t0 = int(rng.integers(0, max(1, t_len - seq_len)))
        out.append((ai, np.arange(t0, min(t_len, t0 + seq_len))))
    return out


def _sample_pair_indices(ds: list[dict], rng: np.random.Generator, batch: int) -> list[tuple[int, np.ndarray]]:
    """Balanced mix of: (50%) distant revisits/positives, (25%) hard same-apt negatives, (25%) skip-1/2/4."""
    out = []
    for k in range(batch):
        ai = int(rng.integers(0, len(ds)))
        gt_p = ds[ai]['scan']['gt_pose']
        t_len = len(gt_p)
        mode = k % 4
        if mode in (0, 1):
            # Revisit / pan loop positive
            i = int(rng.integers(0, t_len))
            d = np.hypot(gt_p[:, 0] - gt_p[i, 0], gt_p[:, 1] - gt_p[i, 1])
            da = np.abs(wrap_angle(gt_p[:, 3] - gt_p[i, 3]))
            cands = np.where((np.abs(np.arange(t_len) - i) >= 10) & (d < 0.55) & (da < math.radians(38.0)))[0]
            j = int(cands[int(rng.integers(0, len(cands)))]) if len(cands) else min(t_len - 1, i + int(rng.integers(1, 4)))
            out.append((ai, np.array([i, j])))
        elif mode == 2:
            # Hard same-apartment negative (different room or opposite heading!)
            i = int(rng.integers(0, t_len))
            d = np.hypot(gt_p[:, 0] - gt_p[i, 0], gt_p[:, 1] - gt_p[i, 1])
            da = np.abs(wrap_angle(gt_p[:, 3] - gt_p[i, 3]))
            negs = np.where((d > 0.90) | (da > math.radians(70.0)))[0]
            j = int(negs[int(rng.integers(0, len(negs)))]) if len(negs) else (i + t_len // 2) % t_len
            out.append((ai, np.array([i, j])))
        else:
            dt = int(rng.choice([1, 2, 4]))
            i = int(rng.integers(0, max(1, t_len - dt)))
            out.append((ai, np.array([i, min(t_len - 1, i + dt)])))
    return out


def eval_vggt_ttt(vggt_ttt: TTTWrapper, va: list[dict], device: torch.device) -> dict:
    vggt_ttt.eval()
    d_errs, sem_ok, step_yaws, ov_accs, p1_hits = [], [], [], [], []
    for item in va:
        sc = item['scan']
        video = _pack_vggt_video(sc['rgb'], sc['grav_rays'], device)[None]
        out = vggt_ttt(video)
        vggt_ttt.reset()
        with torch.no_grad():
            dep = out.depth[0, ..., 0].cpu().numpy()
            gt_d = sc['depth']
            v = (gt_d > 0.06) & (gt_d < MAX_DEPTH - 0.05)
            d_errs.append(float(np.abs(dep[v] - gt_d[v]).mean()) * 100.0)
            sem_ok.append(float((out.sem_logits[0].argmax(-1).cpu().numpy() == sc['sem']).mean()) * 100.0)

            rp = out.rel_pose[0, 1:].cpu().numpy()
            pyaw = np.arctan2(rp[:, 3], rp[:, 2])
            gyaw = wrap_angle(sc['gt_pose'][1:, 3] - sc['gt_pose'][:-1, 3])
            step_yaws.append(float(np.abs(wrap_angle(pyaw - gyaw)).mean()) * (180.0 / math.pi))

            # Place retrieval Top-1 precision on true distant revisits (|i-j| >= 12)
            emb = out.place_emb[0].cpu().numpy()
            sim = emb @ emb.T
            gt_p = sc['gt_pose']
            t_len = len(gt_p)
            dmat = np.hypot(gt_p[:, None, 0] - gt_p[None, :, 0], gt_p[:, None, 1] - gt_p[None, :, 1])
            amat = np.abs(wrap_angle(gt_p[:, None, 3] - gt_p[None, :, 3]))
            far = np.abs(np.arange(t_len)[:, None] - np.arange(t_len)[None, :]) >= 12
            true_loop = far & (dmat < 0.65) & (amat < math.radians(45.0))
            for i in range(t_len):
                if true_loop[i].any():
                    row = np.where(far[i], sim[i], -2.0)
                    j_top = int(np.argmax(row))
                    p1_hits.append(1.0 if true_loop[i, j_top] else 0.0)

    # Also test overlap classifier on balanced validation pairs
    rng_v = np.random.default_rng(777)
    pb = _build_batch(va, _sample_pair_indices(va, rng_v, 32), device, augment = False, is_pair = True)
    with torch.no_grad():
        po = vggt_ttt.net(pb['video'])
        ov_acc = float(((po.overlap_logit[:, 1, 0] > 0.0).float() == pb['ov_tgt'][:, 1]).float().mean().item()) * 100.0

    return dict(
        depth_cm = float(np.mean(d_errs)), sem_acc = float(np.mean(sem_ok)),
        step_yaw_deg = float(np.mean(step_yaws)), place_p1 = float(np.mean(p1_hits)) * 100.0 if p1_hits else 0.0,
        ov_acc = ov_acc,
    )


def train_vggt_ttt(
    tr: list[dict], va: list[dict], device: torch.device,
    *, iters: int = 1000, batch_size: int = 4, seq_len: int = 11, lr: float = 5e-4, eval_every: int = 200,
) -> TTTWrapper:
    vggt_ttt = build_streaming_vggt_ttt().to(device)
    opt = AdamW(vggt_ttt.parameters(), lr = lr, weight_decay = 1e-4)
    sched = CosineAnnealingLR(opt, T_max = max(1, iters), eta_min = 3e-5)
    sem_w = torch.tensor([0.5, 1.0, 1.6, 1.8, 1.5], device = device)
    rng = np.random.default_rng(42)
    best_score, best_sd = 1e9, None
    t0 = time.perf_counter()

    with tqdm(range(1, iters + 1), desc = '[Stage 1: VGGT+TTT]', unit = 'st') as pbar:
        for step in pbar:
            vggt_ttt.train()
            sb = _build_batch(tr, _sample_seq_indices(tr, rng, batch_size, seq_len), device, augment = True)
            out_s = vggt_ttt(sb['video'])
            vggt_ttt.reset()
            loss_s, st_s = _vggt_loss(out_s, sb, sem_w, is_pair = False)

            pb = _build_batch(tr, _sample_pair_indices(tr, rng, 12), device, augment = True, is_pair = True)
            out_p = vggt_ttt.net(pb['video'])
            loss_p, _ = _vggt_loss(out_p, pb, sem_w, is_pair = True)

            loss = loss_s + 0.55 * loss_p
            opt.zero_grad(set_to_none = True)
            loss.backward()
            clip_grad_norm_(vggt_ttt.parameters(), 1.0)
            opt.step()
            sched.step()
            pbar.set_postfix(d_cm = f'{st_s["d_cm"]:.1f}', yaw = f'{st_s["yaw_deg"]:.1f}°', pl = f'{st_s["pl"]:.2f}')

            if step % eval_every == 0 or step == iters:
                ev = eval_vggt_ttt(vggt_ttt, va, device)
                score = ev['depth_cm'] + 0.8 * ev['step_yaw_deg'] + 0.15 * (100.0 - ev['place_p1'])
                if score < best_score:
                    best_score, best_sd = score, copy.deepcopy(vggt_ttt.state_dict())
                tqdm.write(
                    f'  [VGGT+TTT] st {step:4d}/{iters} | depth={ev["depth_cm"]:.2f}cm | sem={ev["sem_acc"]:.1f}% '
                    f'| yaw={ev["step_yaw_deg"]:.2f}° | place@1={ev["place_p1"]:.1f}% | ov={ev["ov_acc"]:.1f}% | {time.perf_counter() - t0:.0f}s'
                )

    vggt_ttt.load_state_dict(default(best_sd, vggt_ttt.state_dict()))
    return vggt_ttt


def _build_training_bevs(vggt_ttt: TTTWrapper, ds: list[dict], device: torch.device, *, jitter_ratio: float = 0.5) -> np.ndarray:
    """Splats streaming VGGT+TTT depth/semantics into 18-ch BEVs (mix of clean & realistic ~3cm drifted poses)."""
    vggt_ttt.eval()
    rng = np.random.default_rng(1234)
    bevs = np.empty((len(ds), BEV_IN_CH, GRID_NX, GRID_NY), np.float32)
    for idx, item in enumerate(tqdm(ds, desc = '[Splatting BEVs]', leave = False)):
        sc = item['scan']
        video = _pack_vggt_video(sc['rgb'], sc['grav_rays'], device)[None]
        out = vggt_ttt(video)
        vggt_ttt.reset()
        with torch.no_grad():
            dep = out.depth[0, ..., 0].cpu().numpy()
            dc = out.depth_conf[0].cpu().numpy()
            sp = rearrange(out.sem_logits[0].softmax(dim = -1), 't h w k -> t k h w').cpu().numpy()
            cz = np.clip(out.pose_enc[0, :, 2].cpu().numpy(), 0.16, 0.34)
        poses = sc['gt_pose'][:, [0, 1, 3]].copy()
        if rng.random() < jitter_ratio:
            # Smooth random-walk pose perturbation (~1.5-2.2 cm, ~1 deg) matches real v2 SLAM residual without blurring thin walls
            n_f = len(poses)
            t_grid = np.linspace(0.0, 1.0, n_f, dtype = np.float32)
            dx = float(rng.uniform(-0.022, 0.022)) * np.sin(2.0 * math.pi * t_grid + float(rng.uniform(0, 6.28)))
            dy = float(rng.uniform(-0.022, 0.022)) * np.cos(2.0 * math.pi * t_grid + float(rng.uniform(0, 6.28)))
            dyaw = float(rng.uniform(-0.018, 0.018)) * np.sin(math.pi * t_grid)
            poses[:, 0] += dx
            poses[:, 1] += dy
            poses[:, 2] = wrap_angle(poses[:, 2] + dyaw)
        bevs[idx] = splat_scan_to_bev(poses, sc['rgb'], dep, dc, sp, sc['imu_pr'], cz)
    return bevs


def _dice_loss(logits: Tensor, target: Tensor, eps: float = 1.0) -> Tensor:
    p = logits.sigmoid()
    inter = (p * target).sum(dim = (-2, -1))
    return (1.0 - (2.0 * inter + eps) / (p.sum(dim = (-2, -1)) + target.sum(dim = (-2, -1)) + eps)).mean()


def _pack_gt_bevs(ds: list[dict]) -> dict[str, np.ndarray]:
    keys = ('floor', 'wall', 'door', 'furn', 'furn_h')
    return {k: np.stack([d['gt_bev'][k] for d in ds], axis = 0) for k in keys}


def eval_bev_net(model: BEVLayoutNet, bevs: np.ndarray, gt: dict[str, np.ndarray], device: torch.device) -> dict:
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(bevs).to(device))
    res = {}
    for k, lk in (('floor', 'floor_logit'), ('wall', 'wall_logit'), ('door', 'door_logit'), ('furn', 'furn_logit')):
        p = (out[lk].sigmoid().cpu().numpy() > 0.5)
        g = (gt[k] > 0.5)
        res[f'{k}_iou'] = float((p & g).sum()) / max(float((p | g).sum()), 1.0) * 100.0
    return res


def train_bev_net(
    tr_bevs: np.ndarray, tr_ds: list[dict], va_bevs: np.ndarray, va_ds: list[dict],
    device: torch.device, *, iters: int = 1200, batch_size: int = 16, lr: float = 9e-4, eval_every: int = 200,
) -> BEVLayoutNet:
    tr_gt, va_gt = _pack_gt_bevs(tr_ds), _pack_gt_bevs(va_ds)
    model = BEVLayoutNet().to(device)
    opt = AdamW(model.parameters(), lr = lr, weight_decay = 1e-4)
    sched = CosineAnnealingLR(opt, T_max = max(1, iters), eta_min = 4e-5)
    rng = np.random.default_rng(7)
    best_score, best_sd = -1.0, None

    with tqdm(range(1, iters + 1), desc = '[Stage 2: BEVLayoutNet]', unit = 'st') as pbar:
        for step in pbar:
            model.train()
            idx = rng.integers(0, len(tr_bevs), size = batch_size)
            bx = tr_bevs[idx].copy()
            bf, bw, bd, bfn, bfh = (tr_gt[k][idx].copy() for k in ('floor', 'wall', 'door', 'furn', 'furn_h'))

            # Translation- & flip-invariant augmentation (crucial for OOD generalization!)
            for k in range(batch_size):
                if rng.random() < 0.5:
                    bx[k] = bx[k, :, ::-1, :]
                    bf[k], bw[k], bd[k], bfn[k], bfh[k] = bf[k, ::-1], bw[k, ::-1], bd[k, ::-1], bfn[k, ::-1], bfh[k, ::-1]
                if rng.random() < 0.5:
                    bx[k] = bx[k, :, :, ::-1]
                    bf[k], bw[k], bd[k], bfn[k], bfh[k] = bf[k, :, ::-1], bw[k, :, ::-1], bd[k, :, ::-1], bfn[k, :, ::-1], bfh[k, :, ::-1]
                sx, sy = int(rng.integers(-6, 7)), int(rng.integers(-5, 6))
                if sx != 0 or sy != 0:
                    bx[k] = np.roll(bx[k], (sx, sy), axis = (1, 2))
                    bf[k] = np.roll(bf[k], (sx, sy), axis = (0, 1))
                    bw[k] = np.roll(bw[k], (sx, sy), axis = (0, 1))
                    bd[k] = np.roll(bd[k], (sx, sy), axis = (0, 1))
                    bfn[k] = np.roll(bfn[k], (sx, sy), axis = (0, 1))
                    bfh[k] = np.roll(bfh[k], (sx, sy), axis = (0, 1))
                # Mild RGB jitter on raw_bev input channels
                bx[k, 8:17] = np.clip(bx[k, 8:17] * float(rng.uniform(0.90, 1.10)), 0.0, 1.0)

            out = model(torch.from_numpy(bx).to(device))
            tf, tw, td, tfn, tfh = (torch.from_numpy(a).to(device) for a in (bf, bw, bd, bfn, bfh))
            l_fl = F.binary_cross_entropy_with_logits(out['floor_logit'], tf) + _dice_loss(out['floor_logit'], tf)
            l_wa = F.binary_cross_entropy_with_logits(out['wall_logit'], tw, pos_weight = tw.new_tensor(2.5)) + 1.4 * _dice_loss(out['wall_logit'], tw)
            l_do = F.binary_cross_entropy_with_logits(out['door_logit'], td, pos_weight = td.new_tensor(4.0)) + 1.2 * _dice_loss(out['door_logit'], td)
            l_fn = F.binary_cross_entropy_with_logits(out['furn_logit'], tfn, pos_weight = tfn.new_tensor(2.2)) + 1.3 * _dice_loss(out['furn_logit'], tfn)
            fm = tfn > 0.5
            l_fh = F.l1_loss(out['furn_h'][fm], tfh[fm]) if fm.any() else l_fl.new_zeros(())
            loss = l_fl + 1.5 * l_wa + 1.1 * l_do + 1.3 * l_fn + 0.8 * l_fh

            opt.zero_grad(set_to_none = True)
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            pbar.set_postfix(loss = f'{loss.item():.3f}')

            if step % eval_every == 0 or step == iters:
                ev = eval_bev_net(model, va_bevs, va_gt, device)
                score = ev['wall_iou'] + ev['furn_iou'] + 0.6 * ev['door_iou'] + 0.5 * ev['floor_iou']
                if score > best_score:
                    best_score, best_sd = score, copy.deepcopy(model.state_dict())
                tqdm.write(
                    f'  [BEVNet] st {step:4d}/{iters} | floor={ev["floor_iou"]:.1f}% wall={ev["wall_iou"]:.1f}% '
                    f'door={ev["door_iou"]:.1f}% furn={ev["furn_iou"]:.1f}%'
                )

    model.load_state_dict(default(best_sd, model.state_dict()))
    return model


def save_slam_checkpoint(path: Path, vggt_ttt: TTTWrapper, bev_net: BEVLayoutNet, meta: dict):
    path.parent.mkdir(parents = True, exist_ok = True)
    net: SemanticVGGT = vggt_ttt.net
    torch.save(dict(
        version = 2,
        vggt_cfg = dict(dim = net.dim, depth = net.depth_layers, heads = net.heads, dense_dim = net.dense_dim, permutation_equivariant = net.permutation_equivariant),
        bev_cfg = dict(c_in = bev_net.c_in, c_base = bev_net.c_base),
        vggt_ttt = vggt_ttt.state_dict(),
        bev_net = bev_net.state_dict(),
        meta = meta,
    ), path)


def load_slam_checkpoint(path: Path, device: torch.device) -> tuple[TTTWrapper, BEVLayoutNet, dict]:
    saved = torch.load(path, map_location = device, weights_only = False)
    vggt_cfg = {'permutation_equivariant': False, **saved['vggt_cfg']}
    vggt_ttt = build_streaming_vggt_ttt(**vggt_cfg).to(device)
    vggt_ttt.load_state_dict(saved['vggt_ttt'])
    vggt_ttt.eval()
    bev_net = BEVLayoutNet(**saved['bev_cfg']).to(device)
    bev_net.load_state_dict(saved['bev_net'])
    bev_net.eval()
    return vggt_ttt, bev_net, saved.get('meta', {})


# evaluation, diagnostic visualization & zero-shot Real2Sim2Real transfer

def eval_reconstructed_layout(gt_lay: Layout, recon_lay: Layout, map_to_gt_se2: tuple[float, list[float]]) -> dict:
    """Computes alignment-aware Wall Chamfer, Wall F1@(4.5cm*scale), Furniture IoU, Free-Space IoU, and Floor RGB MAE."""
    w = gt_lay.world
    sc = w.scale
    th, t_xy = float(map_to_gt_se2[0]), np.array(map_to_gt_se2[1], np.float32)
    c, s = math.cos(th), math.sin(th)
    rot_m2g = np.array([[c, -s], [s, c]], np.float32)
    rot_g2m = rot_m2g.T

    gt_bev = rasterize_gt_bev(gt_lay)
    xs, ys = grid_xy(np.arange(GRID_NX, dtype = np.float32), np.arange(GRID_NY, dtype = np.float32), w)
    gx, gy = np.meshgrid(xs, ys, indexing = 'ij')
    pts_gt = np.stack((gx.ravel(), gy.ravel()), axis = -1)
    pts_map = (pts_gt - t_xy[None]) @ rot_g2m.T

    rec_wall = (tma.obstacle_clearance(pts_map, pack_obstacles(recon_lay.pools['walls'])).reshape(GRID_NX, GRID_NY) <= 0.012 * sc) if recon_lay.pools['walls'] else np.zeros((GRID_NX, GRID_NY), bool)
    rec_furn_geoms = [g for g in (*recon_lay.pools['col_boxes'], *recon_lay.pools['col_cyls']) if not g.kind.startswith('door_blocker_')]
    rec_furn = (tma.obstacle_clearance(pts_map, pack_obstacles(rec_furn_geoms)).reshape(GRID_NX, GRID_NY) <= 0.012 * sc) if rec_furn_geoms else np.zeros((GRID_NX, GRID_NY), bool)

    gt_w_pts = np.stack(grid_xy(*np.where(gt_bev['wall'] > 0.5), w), axis = -1) if (gt_bev['wall'] > 0.5).any() else np.zeros((0, 2))
    rc_w_pts = np.stack(grid_xy(*np.where(rec_wall), w), axis = -1) if rec_wall.any() else np.zeros((0, 2))
    if len(gt_w_pts) and len(rc_w_pts):
        dmat = np.hypot(gt_w_pts[:, None, 0] - rc_w_pts[None, :, 0], gt_w_pts[:, None, 1] - rc_w_pts[None, :, 1])
        d_g2r, d_r2g = dmat.min(axis = 1), dmat.min(axis = 0)
        chamfer = 0.5 * (float(d_g2r.mean()) + float(d_r2g.mean())) * 100.0
        prec, rec = float((d_r2g <= 0.045 * sc).mean()), float((d_g2r <= 0.045 * sc).mean())
        wall_f1 = 200.0 * prec * rec / max(prec + rec, 1e-6)
    else:
        chamfer, wall_f1 = 99.0 * sc, 0.0

    gt_furn = gt_bev['furn'] > 0.5
    furn_iou = float((gt_furn & rec_furn).sum()) / max(float((gt_furn | rec_furn).sum()), 1.0) * 100.0

    # Free-space IoU
    gt_free = free_space_grid(gt_lay.rooms, pack_obstacles([*gt_lay.pools['walls'], *gt_lay.pools['col_boxes'], *gt_lay.pools['col_cyls']]), world = w)[2]
    rec_in = np.zeros((GRID_NX, GRID_NY), bool)
    for box in recon_lay.rooms.values():
        rec_in |= in_box(pts_map[:, 0], pts_map[:, 1], box, 0.03 * sc).reshape(GRID_NX, GRID_NY)
    rec_clr = tma.obstacle_clearance(pts_map, pack_obstacles([*recon_lay.pools['walls'], *rec_furn_geoms])).reshape(GRID_NX, GRID_NY)
    rec_free = largest_component(rec_in & (rec_clr >= w.robot_radius + 0.045 * sc))
    free_iou = float((gt_free & rec_free).sum()) / max(float((gt_free | rec_free).sum()), 1.0) * 100.0

    # Vivid floor color fidelity MAE over shared interior floor
    rec_fl_rgb = np.zeros((3, GRID_NX, GRID_NY), np.float32)
    pmx, pmy = pts_map[:, 0].reshape(GRID_NX, GRID_NY), pts_map[:, 1].reshape(GRID_NX, GRID_NY)
    for g in sorted(recon_lay.pools['floor_patches'], key = lambda g: g.cz):
        m = (np.abs(pmx - g.cx) <= g.size[0] + 0.01 * sc) & (np.abs(pmy - g.cy) <= g.size[1] + 0.01 * sc)
        rec_fl_rgb[:, m] = np.array(g.rgba[:3], np.float32)[:, None]
    fl_both = (gt_bev['floor'] > 0.5) & rec_in & ~rec_wall & (gt_bev['wall'] < 0.5)
    floor_rgb_mae = float(np.abs(gt_bev['floor_rgb'][:, fl_both] - rec_fl_rgb[:, fl_both]).mean()) if fl_both.any() else 1.0

    return dict(
        wall_chamfer_cm = chamfer, wall_chamfer_canon_cm = chamfer / sc, wall_f1_4cm = wall_f1, furn_iou = furn_iou, free_iou = free_iou,
        floor_rgb_mae = floor_rgb_mae,
        gt_rooms = len(gt_lay.rooms), rec_rooms = len(recon_lay.rooms),
        gt_doors = len(gt_lay.doors), rec_doors = len(recon_lay.doors),
    )


def draw_vivid_layout(ax, lay: Layout, *, show_labels: bool = False):
    """Draws a layout with its TRUE vivid floor patches, rugs, walls, doorways, and colored furniture."""
    ax.set_facecolor('#e8e4dc')
    for g in sorted(lay.pools['floor_patches'], key = lambda g: g.cz):
        ax.add_patch(patches.Rectangle((g.cx - g.size[0], g.cy - g.size[1]), 2 * g.size[0], 2 * g.size[1], facecolor = g.rgba[:3], edgecolor = 'none', zorder = 1))
    # Draw visual furniture (or collision furniture with true color)
    for g in lay.pools['vis_boxes']:
        c, s = math.cos(g.yaw), math.sin(g.yaw)
        corners = np.array([[-g.size[0], -g.size[1]], [g.size[0], -g.size[1]], [g.size[0], g.size[1]], [-g.size[0], g.size[1]]]) @ np.array([[c, s], [-s, c]]) + [g.cx, g.cy]
        ax.add_patch(patches.Polygon(corners, facecolor = g.rgba[:3], edgecolor = '#2a241f', linewidth = 0.65, zorder = 3))
    for g in lay.pools['vis_cyls']:
        ax.add_patch(patches.Circle((g.cx, g.cy), g.size[0], facecolor = g.rgba[:3], edgecolor = '#2a241f', linewidth = 0.65, zorder = 3))
    for g in (*lay.pools['clutter_boxes'], *lay.pools['clutter_cyls'], *lay.pools['clutter_spheres']):
        r = max(g.size[0], g.size[1]) if g.shape == 'box' else g.size[0]
        ax.add_patch(patches.Circle((g.cx, g.cy), r * 0.85, facecolor = g.rgba[:3], edgecolor = '#4a2a18', linewidth = 0.5, alpha = 0.85, zorder = 4))
    for g in lay.pools['walls']:
        ax.add_patch(patches.Rectangle((g.cx - g.size[0], g.cy - g.size[1]), 2 * g.size[0], 2 * g.size[1], facecolor = '#2b2723', edgecolor = '#141210', linewidth = 0.4, zorder = 5))
    for d in lay.doors:
        col = '#1db954' if d.blockable else '#f59e0b'
        if d.axis == 'x':
            ax.plot([d.cx - 0.5 * d.width, d.cx + 0.5 * d.width], [d.cy, d.cy], color = col, lw = 2.6, zorder = 6, alpha = 0.9)
        else:
            ax.plot([d.cx, d.cx], [d.cy - 0.5 * d.width, d.cy + 0.5 * d.width], color = col, lw = 2.6, zorder = 6, alpha = 0.9)
    if show_labels:
        for rn, box in lay.rooms.items():
            rc = room_center(box)
            ax.text(rc[0], rc[1], rn, ha = 'center', va = 'center', fontsize = 7.5, fontweight = 'bold', color = '#111',
                    bbox = dict(boxstyle = 'round,pad=0.18', fc = 'white', ec = '#333', alpha = 0.82), zorder = 7)


def save_slam_diagnostic_plot(gt_lay: Layout, recon_lay: Layout, scan: dict, slam_out: dict, metrics: dict, out_path: Path, title: str):
    w = gt_lay.world
    fig, axes = plt.subplots(2, 2, figsize = (13.4, 8.2), dpi = 140)

    # Panel 1: Ground-truth "Real" apartment with TRUE vivid floor/rug/furniture colors + phone scan trajectory
    ax0 = axes[0, 0]
    draw_vivid_layout(ax0, gt_lay, show_labels = True)
    gt_p = scan['gt_pose']
    ax0.plot(gt_p[:, 0], gt_p[:, 1], color = '#16a34a', lw = 2.1, label = 'True phone path', zorder = 8)
    if 'poses_on_gt' in slam_out:
        ep = slam_out['poses_on_gt']
        ax0.plot(ep[:, 0], ep[:, 1], '--', color = '#0284c7', lw = 1.9, label = f'VGGT+TTT SLAM ({slam_out["ate_cm"]:.1f}cm, {slam_out["yaw_err_deg"]:.1f}°)', zorder = 9)
    ax0.scatter([gt_p[0, 0]], [gt_p[0, 1]], c = '#0284c7', edgecolors = '#111', s = 45, zorder = 10)
    ax0.legend(loc = 'lower right', fontsize = 7.8, framealpha = 0.92)
    tma._finish_apt_ax(ax0, f'1. Ground-Truth "Real" Apartment ({len(gt_p)} frames, {slam_out["n_loops"]} loops)', world = w)

    # Panel 2: Raw splatted calibrated vivid BEV (dominant class wins so walls don't paint over floors!)
    rb = slam_out['raw_bev']
    vis_raw = np.full((GRID_NX, GRID_NY, 3), 0.14, np.float32)
    fl_m = rb[17] > 0.12
    fu_m = (rb[3] > 0.12) & (rb[3] >= rb[2] * 0.8)
    wa_m = (rb[2] > 0.16) & (rb[2] > rb[1] * 0.45)
    vis_raw[fl_m] = np.clip(rb[8:11, fl_m].T / K_FLOOR_RGB[None], 0.0, 1.0)
    vis_raw[fu_m] = np.clip(rb[14:17, fu_m].T / K_FURN_RGB[None], 0.0, 1.0)
    vis_raw[wa_m] = 0.20
    axes[0, 1].imshow(vis_raw.transpose(1, 0, 2), origin = 'lower', extent = [-w.half_w, w.half_w, -w.half_h, w.half_h], aspect = 'equal')
    axes[0, 1].set_title('2. Calibrated Raw VGGT+TTT BEV Splat (Canonical Frame)', fontsize = 9.5)
    axes[0, 1].set_xticks([])
    axes[0, 1].set_yticks([])

    # Panel 3: Geometry-only BEVLayoutNet output
    pb = slam_out['pred_bev']
    vis_b = np.full((GRID_NX, GRID_NY, 3), 0.14, np.float32)
    vis_b[pb['floor_prob'] > 0.45] = [0.82, 0.80, 0.75]
    vis_b[pb['furn_prob'] > 0.50] = [0.64, 0.44, 0.26]
    vis_b[pb['wall_prob'] > 0.45] = [0.16, 0.14, 0.13]
    vis_b[(pb['door_prob'] > 0.42) & (pb['wall_prob'] < 0.50)] = [0.14, 0.78, 0.45]
    axes[1, 0].imshow(vis_b.transpose(1, 0, 2), origin = 'lower', extent = [-w.half_w, w.half_w, -w.half_h, w.half_h], aspect = 'equal')
    axes[1, 0].set_title('3. Geometry-Only BEVLayoutNet (Walls=Dark, Doors=Green, Furn=Brown)', fontsize = 9.5)
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks([])

    # Panel 4: Crisp Vivid Reconstructed Layout JSON
    ax3 = axes[1, 1]
    draw_vivid_layout(ax3, recon_lay, show_labels = True)
    tma._finish_apt_ax(
        ax3,
        f'4. Reconstructed Layout ({metrics["rec_rooms"]}rm/{metrics["rec_doors"]}dr) | Wall={metrics["wall_chamfer_cm"]:.1f}cm (F1={metrics["wall_f1_4cm"]:.0f}%) Furn={metrics["furn_iou"]:.0f}% RGB={metrics["floor_rgb_mae"]:.2f}',
        world = w,
    )

    fig.suptitle(title, fontsize = 11.5, fontweight = 'bold', y = 0.992)
    tma._save_fig(out_path, tight = True)


@torch.no_grad()
def eval_sim_to_real_transfer(
    policy_ckpt: Path, gt_lay_spec_or_seed: str | int, map_to_gt_se2: tuple[float, list[float]],
    device: torch.device, out_dir: Path, *, num_routes: int = 16, max_steps: int = 160,
    phase1_ckpt: str | None = None, render_video: bool = True,
) -> dict:
    saved = torch.load(policy_ckpt, map_location = device, weights_only = False)
    robot = get_robot(saved.get('robot', 'microduck'))
    w = robot.world
    is_pixel = bool(saved.get('pixel_only', False))
    assert is_pixel or bool(saved.get('vision_only', False)), 'Sim-to-real transfer requires a pixel_only or vision_only checkpoint'
    walker_p = Path(default(phase1_ckpt, saved['walker_ckpt']))
    actor = StereoVisionApartmentActor.from_checkpoint(saved, device).eval()
    localizer = None if is_pixel else StereoVisualLocalizer.from_checkpoint(saved, device).eval()

    th, t_xy = float(map_to_gt_se2[0]), np.array(map_to_gt_se2[1], np.float32)
    c, s = math.cos(th), math.sin(th)
    rot_m2g = np.array([[c, -s], [s, c]], np.float32)
    rot_g2m = rot_m2g.T
    gt_to_map_xy = lambda xy_gt: (xy_gt - t_xy) @ rot_g2m.T
    map_to_gt_xy = lambda xy_map: xy_map @ rot_m2g.T + t_xy

    def make_gt_layout(cseed: int) -> Layout:
        if isinstance(gt_lay_spec_or_seed, str) and gt_lay_spec_or_seed.startswith('random:'):
            return RandomApartmentGenerator(int(gt_lay_spec_or_seed.split(':')[1]), world = w).build(clutter_range = CLUTTER_RANGE, clutter_seed = cseed)
        if isinstance(gt_lay_spec_or_seed, str) and Path(gt_lay_spec_or_seed).exists():
            return load_layout_json(Path(gt_lay_spec_or_seed), clutter_seed = cseed, world = w)
        return resolve_layout(int(gt_lay_spec_or_seed), clutter_seed = cseed, world = w)

    env = ApartmentEnv(
        LearnedCommandWalker(walker_p, robot = robot), layout_seed = 10_000, horizon = max_steps, seed = 4242,
        robot = robot, render_stereo = True, vision_size = int(saved.get('vision_shape', tma.VISION_SHAPE)[-1]),
    )
    erng, scale_np, results = np.random.default_rng(77_777), np.array(w.pos_scale, np.float32), []

    for i in range(num_routes):
        cseed = 800_000 + i * 137
        lay_real = make_gt_layout(cseed)
        env.apply_layout(lay_real)
        rnames = list(lay_real.rooms)
        sr = rnames[i % len(rnames)]
        others = [r for r in rnames if r != sr] or [sr]
        gr = others[int(erng.integers(0, len(others)))]
        s_xy, g_xy_gt, s_yaw = env.sample_point_in_room(sr, erng), env.sample_point_in_room(gr, erng), float(erng.uniform(-math.pi, math.pi))

        mujoco.mj_resetData(env.model, env.data)
        env.data.qpos[:len(env.home_qpos)], env.data.qpos[len(env.home_qpos):] = env.home_qpos, env._clutter_qpos
        env.data.qpos[:2], env.data.qpos[3:7] = s_xy, yaw_quat(s_yaw)
        env.data.qvel[:], env.data.ctrl[:], env.step_count = 0.0, env.home_ctrl, 0
        mujoco.mj_forward(env.model, env.data)
        env.walker.reset()
        env.kin = tma.trunk_kinematics(env.model, env.data, env.home_qpos, env.vel_buf, robot = robot, trunk_body = env.trunk_bid)
        obs, pose, stereo = env._observe()

        goal_n = tma.norm_xy(cast_tensor(gt_to_map_xy(g_xy_gt), device = device)[None], w)
        prev_act, h_state, loc_h = torch.zeros((1, tma.DIM_CMD), device = device), None, None
        dwell, fell, collided, reached, first_reach = 0, False, False, False, max_steps
        loc_errs, loc_yaws, true_traj, pred_traj_gt, pred_stds, frames = [], [], [], [], [], []
        do_render = render_video and i < 4
        renderer = mujoco.Renderer(env.model, height = 540, width = 720) if do_render else None
        cam = mujoco.MjvCamera()
        cam.type, cam.distance, cam.azimuth, cam.elevation, cam.lookat[:] = mujoco.mjtCamera.mjCAMERA_FREE, 5.10 * w.scale, 128.0, -54.0, [0.05 * w.scale, 0.0, 0.05 * w.scale]
        env.model.geom_pos[env.pool_ids['goal_marker']] = [float(g_xy_gt[0]), float(g_xy_gt[1]), 0.008 * w.scale] if do_render else [0.0, 0.0, -25.0]

        for st in range(1, max_steps + 1):
            stereo_f = tma.stereo_to_float(cast_tensor(stereo, dtype = torch.uint8, device = device)[None])
            if is_pixel:
                obs_t = cast_tensor(obs, device = device)[None]
                state_in = tma.pixel_only_state(prev_act, obs_t, use_imu = bool(getattr(actor, 'use_imu', False)))
                act_t, h_state, _ = actor.step_recurrent(state_in, stereo_f, goal_n, h_prev = h_state)
                prev_act = act_t
                true_traj.append(pose[:2].copy())
            else:
                loc_pred, loc_h = localizer.step(stereo_f, prev_act, h_prev = loc_h)
                state_in, loc_feat = tma.vision_only_state(loc_pred, prev_act, w)
                act_t, h_state, _ = actor.step_recurrent(state_in, stereo_f, goal_n, h_prev = h_state, loc_feat = loc_feat)
                prev_act = act_t

                pred_xy_gt = map_to_gt_xy(loc_pred.xy[0].cpu().numpy() * scale_np)
                pred_yaw_gt = math.atan2(float(loc_pred.cs[0, 1]), float(loc_pred.cs[0, 0])) + th
                true_yaw_gt = math.atan2(float(pose[3]), float(pose[2]))
                loc_errs.append(float(np.linalg.norm(pred_xy_gt - pose[:2])))
                loc_yaws.append(abs(float(wrap_angle(pred_yaw_gt - true_yaw_gt))) * (180.0 / math.pi))
                true_traj.append(pose[:2].copy())
                pred_traj_gt.append(pred_xy_gt.copy())
                pred_stds.append(loc_pred.std_xy[0].cpu().numpy().copy())
                if do_render:
                    env.model.geom_pos[env.pool_ids['loc_marker']] = [float(pred_xy_gt[0]), float(pred_xy_gt[1]), 0.005 * w.scale]

            obs, pose, stereo, term, _, hit = env.step(
                act_t[0].cpu().numpy(), renderer = renderer, camera = cam,
                frames = frames if do_render else None, pip_stereo = stereo if do_render else None, fail_on_collision = True,
            )
            if hit or term:
                collided, fell = hit, (term and not hit)
                break
            if float(np.linalg.norm(pose[:2] - g_xy_gt)) <= w.goal_radius:
                first_reach, reached, dwell = (st if not reached else first_reach), True, dwell + 1
                if dwell >= 6:
                    break

        env.model.geom_pos[env.pool_ids['loc_marker']] = [0.0, 0.0, -25.0]
        if exists(renderer):
            tma.close_renderer(renderer)
            tma.bind_gl_ctx(env._stereo_renderer)

        results.append(dict(
            route = f'{sr}->{gr}', cseed = cseed, reached = reached, first_reach = first_reach,
            collided = collided, fell = fell, dist = float(np.linalg.norm(pose[:2] - g_xy_gt)),
            loc_err_cm = float(np.median(loc_errs)) * 100.0 if loc_errs else 0.0, loc_yaw_deg = float(np.median(loc_yaws)) if loc_yaws else 0.0,
            goal_xy = g_xy_gt, true_traj = np.asarray(true_traj, np.float32),
            pred_traj = np.asarray(pred_traj_gt, np.float32) if pred_traj_gt else None,
            pred_stds = np.asarray(pred_stds, np.float32) if pred_stds else None, frames = frames,
        ))
    env.close()

    out_dir.mkdir(parents = True, exist_ok = True)
    all_frames = [f for r in results for f in r['frames']]
    if all_frames:
        imageio.mimsave(str(out_dir / 'sim2real_zero_shot_transfer.mp4'), all_frames, fps = 20, codec = 'libx264', quality = 8, macro_block_size = 1)

    picks = ([r for r in results if r['reached']][:4] + [r for r in results if not r['reached']][:2])[:4]
    if picks:
        fig, axes = plt.subplots(2, 2, figsize = (12.6, 7.8), dpi = 140)
        for idx, (ax, r) in enumerate(zip(axes.flat, picks)):
            draw_vivid_layout(ax, make_gt_layout(r['cseed']), show_labels = False)
            if exists(r['pred_traj']):
                tma._plot_traj_ellipses(ax, r['true_traj'], r['pred_traj'], r['pred_stds'], true_color = '#16a34a' if r['reached'] else '#dc2626', stride = max(1, len(r['pred_traj']) // 16), label = idx == 0)
            else:
                ax.plot(r['true_traj'][:, 0], r['true_traj'][:, 1], '-', color = '#16a34a' if r['reached'] else '#dc2626', lw = 2.3, zorder = 7, label = 'True path' if idx == 0 else None)
                ax.scatter([r['true_traj'][0, 0]], [r['true_traj'][0, 1]], c = '#1f77b4', s = 34, edgecolors = '#111', zorder = 9, label = 'Start' if idx == 0 else None)
            ax.scatter([r['goal_xy'][0]], [r['goal_xy'][1]], c = '#ffb703', edgecolors = '#111', s = 120, marker = '*', zorder = 10, label = 'Goal' if idx == 0 else None)
            tag = f'OK {r["first_reach"]}st' if r['reached'] else ('COL' if r['collided'] else ('FELL' if r['fell'] else 'TO'))
            loc_lbl = f' | loc={r["loc_err_cm"]:.1f}cm, {r["loc_yaw_deg"]:.1f}°' if exists(r['pred_traj']) else ' | pure-pixel'
            tma._finish_apt_ax(ax, f'{r["route"]} | {tag}{loc_lbl}', world = w)
        axes.flat[0].legend(loc = 'lower right', fontsize = 7.5, framealpha = 0.92)
        fig.suptitle(f'Zero-Shot Real2Sim2Real Transfer — {robot.display_name} (Trained ONLY on VGGT+TTT SLAM Layout -> GT "Real" Apartment)', fontsize = 11, fontweight = 'bold', y = 0.992)
        tma._save_fig(out_dir / 'sim2real_transfer_trajectories.png', tight = True)

    reach, col, falls = 100.0 * float(np.mean([r['reached'] for r in results])), 100.0 * float(np.mean([r['collided'] for r in results])), 100.0 * float(np.mean([r['fell'] for r in results]))
    ok_st = [r['first_reach'] for r in results if r['reached']]
    loc_cm, loc_yaw = float(np.mean([r['loc_err_cm'] for r in results])), float(np.mean([r['loc_yaw_deg'] for r in results]))
    summary = dict(
        robot = robot.name, reach = reach, col = col, falls = falls, steps = float(np.mean(ok_st)) if ok_st else float(max_steps),
        loc_cm = loc_cm, loc_yaw = loc_yaw,
        routes = [(r['route'], r['reached'], r['collided'], r['fell'], round(r['loc_err_cm'], 1)) for r in results],
    )
    print(f'\n[Zero-Shot Real2Sim2Real Eval ({robot.display_name})] reach={reach:.1f}% ({summary["steps"]:.1f}st) col={col:.1f}% falls={falls:.1f}% | loc={loc_cm:.1f}cm ({loc_yaw:.1f}°)', flush = True)
    for rt, ok, co, fe, lcm in summary['routes']:
        print(f'    {rt:20s}: {("ZERO-COL OK" if ok else ("COLLIDED" if co else ("FELL" if fe else "TIMEOUT"))):12s} (loc={lcm:.1f}cm)', flush = True)
    return summary


# CLI: train, scan, e2e

def _resolve_target_layout(target: str, apt_seed: int, clutter_seed: int, world: WorldConfig = DEFAULT_WORLD) -> tuple[Layout, str]:
    if target in ('procedural_10000', 'procedural'):
        s = 10_000 if target == 'procedural_10000' else apt_seed
        return resolve_layout(s, clutter_seed = clutter_seed, world = world), f'ProceduralApartment(seed={s}, scale={world.scale:.1f}x)'
    if target == 'random':
        return RandomApartmentGenerator(apt_seed, world = world).build(clutter_range = CLUTTER_RANGE, clutter_seed = clutter_seed), f'RandomApartment(seed={apt_seed}, scale={world.scale:.1f}x)'
    return load_layout_json(Path(target), clutter_seed = clutter_seed, world = world), Path(target).name


def _find_slam_ckpt(ckpt: str | None) -> Path:
    if exists(ckpt) and Path(ckpt).exists():
        return Path(ckpt)
    for p in (Path('videos/apartment_slam/apartment_slam.pt'), Path('videos/microduck_apartment_slam/apartment_slam.pt')):
        if p.exists():
            return p
    return Path(default(ckpt, 'videos/microduck_apartment_slam/apartment_slam.pt'))


class ApartmentSLAMCLI:
    def __init__(self, default_robot: str = 'unitree_go2'):
        self._default_robot = default_robot

    def train(
        self,
        num_train: int = 140,
        num_val: int = 16,
        target_frames: int = 165,
        vggt_iters: int = 1000,
        bev_iters: int = 1200,
        num_workers: int = 6,
        out_dir: str = 'videos/apartment_slam',
        device: str | None = None,
    ):
        """Train scale-normalized streaming VGGT+TTT (Stage 1) and geometry-only BEVLayoutNet (Stage 2) on random apartments."""
        dev = select_device(device)
        out_p = Path(out_dir)
        out_p.mkdir(parents = True, exist_ok = True)
        tr_seeds = [1000 + i for i in range(num_train)]
        va_seeds = [5000 + i for i in range(num_val)]
        print(f'[SLAM Train] device={dev} train={num_train} val={num_val} @ {PHONE_H}x{PHONE_W} (fovy={PHONE_FOVY}°)', flush = True)

        tr_ds = collect_slam_dataset(tr_seeds, target_frames = target_frames, num_workers = num_workers)
        va_ds = collect_slam_dataset(va_seeds, target_frames = target_frames, num_workers = min(4, num_workers))

        vggt_ttt = train_vggt_ttt(tr_ds, va_ds, dev, iters = vggt_iters, eval_every = max(100, vggt_iters // 6))
        ev_v = eval_vggt_ttt(vggt_ttt, va_ds, dev)
        print(f'[Stage 1 Best] depth={ev_v["depth_cm"]:.2f}cm | sem={ev_v["sem_acc"]:.1f}% | yaw={ev_v["step_yaw_deg"]:.2f}° | place@1={ev_v["place_p1"]:.1f}% | ov={ev_v["ov_acc"]:.1f}%', flush = True)
        torch.save(dict(vggt_cfg = dict(dim = vggt_ttt.net.dim, depth = vggt_ttt.net.depth_layers, heads = vggt_ttt.net.heads, dense_dim = vggt_ttt.net.dense_dim, permutation_equivariant = vggt_ttt.net.permutation_equivariant), vggt_ttt = vggt_ttt.state_dict(), stage1 = ev_v), out_p / 'vggt_ttt_stage1.pt')

        tr_bevs = _build_training_bevs(vggt_ttt, tr_ds, dev, jitter_ratio = 0.55)
        va_bevs = _build_training_bevs(vggt_ttt, va_ds, dev, jitter_ratio = 0.25)
        bev_net = train_bev_net(tr_bevs, tr_ds, va_bevs, va_ds, dev, iters = bev_iters, eval_every = max(100, bev_iters // 6))
        ev_b = eval_bev_net(bev_net, va_bevs, _pack_gt_bevs(va_ds), dev)

        ckpt = out_p / 'apartment_slam.pt'
        meta = dict(stage1 = ev_v, stage2 = ev_b, num_train = num_train, num_val = num_val)
        save_slam_checkpoint(ckpt, vggt_ttt, bev_net, meta)
        print(f'[Saved] {ckpt} ({ckpt.stat().st_size / 1e6:.1f} MB) | BEV: wall={ev_b["wall_iou"]:.1f}% door={ev_b["door_iou"]:.1f}% furn={ev_b["furn_iou"]:.1f}%', flush = True)

        self.eval_heldout(ckpt = str(ckpt), out_dir = str(out_p), device = str(dev))
        return dict(ckpt = str(ckpt), stage1 = ev_v, stage2 = ev_b)

    def eval_heldout(
        self,
        robot: str | None = None,
        ckpt: str | None = None,
        out_dir: str | None = None,
        modes: tuple[str, ...] = ('submap_direct', 'vision_only', 'vio', 'oracle_pose'),
        device: str | None = None,
    ):
        """Benchmark a trained SLAM checkpoint zero-shot on 3 unseen random apartments + OOD ProceduralApartment(10_000)."""
        spec = get_robot(default(robot, self._default_robot))
        dev = select_device(device)
        out_p = Path(default(out_dir, f'videos/{spec.name}_apartment_slam'))
        out_p.mkdir(parents = True, exist_ok = True)
        vggt_ttt, bev_net, _ = load_slam_checkpoint(_find_slam_ckpt(ckpt), dev)
        bench = [('unseen_random_1', 'random', 90001), ('unseen_random_2', 'random', 90002), ('unseen_random_3', 'random', 90003), ('ood_procedural_10000', 'procedural_10000', 10000)]
        summary = {}
        for tag, tgt, seed in bench:
            gt_lay, lbl = _resolve_target_layout(tgt, seed, clutter_seed = 700 + seed % 97, world = spec.world)
            scan = render_phone_scan(gt_lay, np.random.default_rng(seed * 17 + 3), target_frames = 185)
            summary[tag] = {}
            for mode in modes:
                so = run_neural_slam(vggt_ttt, bev_net, scan, dev, slam_mode = mode, world_scale = spec.world.scale)
                spec_json = bev_to_layout_json(so['pred_bev'], procedural_clutter = True, world = spec.world)
                rec_lay = layout_from_spec(spec_json, clutter_seed = 0, world = spec.world)
                m = eval_reconstructed_layout(gt_lay, rec_lay, so['map_to_gt_se2'])
                summary[tag][mode] = dict(ate_cm = so['ate_cm'], yaw_err_deg = so['yaw_err_deg'], n_loops = so['n_loops'], **m)
                print(
                    f'  [{tag:20s} | {mode:13s}] ATE={so["ate_cm"]:5.1f}cm ({so["yaw_err_deg"]:4.1f}°, loops={so["n_loops"]:2d}) '
                    f'| Wall={m["wall_chamfer_cm"]:4.1f}cm (F1={m["wall_f1_4cm"]:5.1f}%) Furn={m["furn_iou"]:4.1f}% Free={m["free_iou"]:4.1f}% '
                    f'RGB={m["floor_rgb_mae"]:.3f} | {m["rec_rooms"]}/{m["gt_rooms"]}rm {m["rec_doors"]}/{m["gt_doors"]}dr',
                    flush = True,
                )
                if mode in ('vision_only', 'vio'):
                    save_slam_diagnostic_plot(gt_lay, rec_lay, scan, so, m, out_p / f'heldout_{tag}_{mode}.png', f'VGGT+TTT Phone-SLAM ({mode}, {spec.display_name}) on {lbl}')
        return summary

    def scan(
        self,
        robot: str | None = None,
        ckpt: str | None = None,
        target: str = 'procedural_10000',
        apt_seed: int = 90003,
        clutter_seed: int = 701,
        slam_mode: str = 'vio',
        target_frames: int = 185,
        out_dir: str | None = None,
        device: str | None = None,
    ):
        """Scan an unseen apartment with a handheld phone and export `slam_layout.json` + `.py` + diagnostic figure."""
        spec = get_robot(default(robot, self._default_robot))
        dev = select_device(device)
        out_p = Path(default(out_dir, f'videos/{spec.name}_apartment_slam/scan_out'))
        out_p.mkdir(parents = True, exist_ok = True)
        vggt_ttt, bev_net, _ = load_slam_checkpoint(_find_slam_ckpt(ckpt), dev)
        gt_lay, lbl = _resolve_target_layout(target, apt_seed, clutter_seed, world = spec.world)
        scan = render_phone_scan(gt_lay, np.random.default_rng(apt_seed * 17 + 3), target_frames = target_frames)

        t0 = time.perf_counter()
        so = run_neural_slam(vggt_ttt, bev_net, scan, dev, slam_mode = slam_mode, world_scale = spec.world.scale)
        layout_spec = bev_to_layout_json(so['pred_bev'], procedural_clutter = True, world = spec.world)
        elapsed = time.perf_counter() - t0

        json_p, py_p = out_p / 'slam_layout.json', out_p / 'slam_layout.py'
        json_p.write_text(json.dumps(layout_spec, indent = 2))
        py_p.write_text(format_layout_as_python(layout_spec))
        rec_lay = load_layout_json(json_p, clutter_seed = 0, world = spec.world)
        m = eval_reconstructed_layout(gt_lay, rec_lay, so['map_to_gt_se2'])
        save_slam_diagnostic_plot(gt_lay, rec_lay, scan, so, m, out_p / 'slam_reconstruction.png', f'VGGT+TTT Phone-SLAM ({slam_mode}, {spec.display_name}) -> Layout on {lbl}')

        (out_p / 'slam_meta.json').write_text(json.dumps(dict(
            robot = spec.name, world_scale = spec.world.scale,
            target = target, apt_seed = apt_seed, slam_mode = slam_mode, map_to_gt_se2 = list(so['map_to_gt_se2']),
            ate_cm = so['ate_cm'], yaw_err_deg = so['yaw_err_deg'], n_loops = so['n_loops'], metrics = m, elapsed_s = elapsed,
        ), indent = 2))
        print(
            f'[Scan {spec.display_name} | {lbl} ({slam_mode})] {elapsed:.2f}s | ATE={so["ate_cm"]:.1f}cm ({so["yaw_err_deg"]:.1f}°, loops={so["n_loops"]}) '
            f'| Wall={m["wall_chamfer_cm"]:.1f}cm (F1={m["wall_f1_4cm"]:.1f}%) Furn={m["furn_iou"]:.1f}% Free={m["free_iou"]:.1f}% RGB={m["floor_rgb_mae"]:.3f} '
            f'| {m["rec_rooms"]}/{m["gt_rooms"]}rm {m["rec_doors"]}/{m["gt_doors"]}dr -> {json_p}',
            flush = True,
        )
        return dict(json_path = str(json_p), py_path = str(py_p), map_to_gt_se2 = so['map_to_gt_se2'], ate_cm = so['ate_cm'], metrics = m)

    def e2e(
        self,
        robot: str | None = None,
        ckpt: str | None = None,
        target: str = 'procedural_10000',
        apt_seed: int = 10000,
        slam_mode: str = 'vio',
        use_localizer: bool = False,
        localizer_iters: int = 1600,
        phase2_iters: int = 90,
        stage2a_iters: int = 70,
        stage2b_iters: int = 85,
        strict_col_start: int = 30,
        num_eval_routes: int = 16,
        phase1_ckpt: str | None = None,
        out_dir: str | None = None,
        device: str | None = None,
    ):
        """End-to-end Real2Sim2Real: Phone-SLAM -> Layout JSON -> Pure-Pixel Robot Sim Training -> Zero-Shot Real Transfer."""
        spec = get_robot(default(robot, self._default_robot))
        dev = select_device(device)
        out_p = Path(default(out_dir, f'videos/{spec.name}_apartment_e2e_real2sim2real'))
        out_p.mkdir(parents = True, exist_ok = True)
        scan_res = self.scan(robot = spec.name, ckpt = ckpt, target = target, apt_seed = apt_seed, slam_mode = slam_mode, out_dir = str(out_p / 'slam_scan'), device = str(dev))

        sim_dir = out_p / 'sim_policy'
        print(f'\n[E2E Step 2] Training {"Vision-Only (+Localizer)" if use_localizer else "Pure-Pixel (No Localizer)"} {spec.display_name} strictly inside SLAM Layout ({scan_res["json_path"]})...', flush = True)
        tma.main(
            robot = spec.name,
            layout_path = scan_res['json_path'],
            vision_only = True,
            use_localizer = use_localizer,
            localizer_iters = localizer_iters,
            phase2_iters = phase2_iters,
            stage2a_iters = stage2a_iters,
            stage2b_iters = stage2b_iters,
            strict_col_start = strict_col_start,
            eval_every = 30,
            phase1_ckpt = phase1_ckpt,
            video_dir = str(sim_dir),
            device = str(dev),
        )

        print(f'\n[E2E Step 3] Zero-Shot Transfer of SLAM-Trained {spec.display_name} Policy into Ground-Truth "Real" Apartment...', flush = True)
        gt_spec = f'random:{apt_seed}' if target == 'random' else (10_000 if target == 'procedural_10000' else apt_seed)
        policy_ckpt = sim_dir / f'{spec.name}_apartment.pt'
        tr_sum = eval_sim_to_real_transfer(
            policy_ckpt, gt_spec, scan_res['map_to_gt_se2'], dev, out_p / 'real_transfer', num_routes = num_eval_routes, phase1_ckpt = phase1_ckpt,
        )
        (out_p / 'e2e_summary.json').write_text(json.dumps(dict(
            robot = spec.name, world_scale = spec.world.scale,
            target = target, apt_seed = apt_seed, slam_mode = slam_mode,
            slam_ate_cm = scan_res['ate_cm'], slam_metrics = scan_res['metrics'],
            map_to_gt_se2 = list(scan_res['map_to_gt_se2']),
            policy_ckpt = str(policy_ckpt), transfer = tr_sum,
        ), indent = 2))
        return tr_sum


if __name__ == '__main__':
    fire.Fire(ApartmentSLAMCLI)
