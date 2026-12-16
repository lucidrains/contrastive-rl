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
#     "x-mlps-pytorch>=0.7.2",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# ///

"""
Hyperbolic Geodesic Contrastive RL for MicroDuck Stereo-Vision Apartment Navigation.

  - Contrastive RL:  Eysenbach et al. (2022), https://arxiv.org/abs/2206.07568
  - Hyperbolic GCRL: Klein et al. (2026), https://arxiv.org/abs/2610.20009
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import os
import subprocess
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')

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

from einops import einsum, rearrange, reduce, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import ReplayBuffer
from torch_einops_utils import cast_tensor, frozen, safe_cat, temp_eval, tree_map_tensor_to_device, z_score
from torch_einops_utils.shape import default, divisible_by, exists
from tqdm import tqdm
from x_mlps_pytorch import MLP, VisionSimba
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from contrastive_rl_pytorch import (
    LatentRolloutContrastiveRL,
    SurvivalPredictor,
    calc_survival_targets,
    sample_truncated_geometric,
    survival_bce_loss,
    survival_distance_penalty,
)
from contrastive_rl_pytorch.contrastive_rl import sample_action_candidates
from contrastive_rl_pytorch.latent_world_model import NormedResidualMLP, calc_step_weights

# constants

PHYSICS_DT, N_SUBSTEPS, LOW_STEPS_PER_HIGH = 1. / 250., 5, 25
ACTION_SCALE, KP_MULT, KV = 0.5, 3., 0.1
NUM_JOINTS, TRUNK_BODY, DIM_PROPRIO, DIM_CMD = 14, 1, 34, 2
VX_MAX, W_MAX = 0.16, 0.85
WORLD_UP = np.array([0., 0., 1.], np.float64)

HALF_W, HALF_H = 2.10, 1.30
POS_SCALE = (HALF_W, HALF_H)
WALL_THICK, WALL_HEIGHT = 0.06, 0.28
ROBOT_RADIUS, GOAL_RADIUS, GOAL_SCALE = 0.088, 0.20, 1.60
CLUTTER_RANGE = (10, 16)
DOOR_VIS_RANGE, DOOR_VIS_FOV_TAN = 1.15, math.tan(math.radians(44.))
VIS_RAY_GROUPS = np.array([1, 0, 0, 0, 0, 0], np.uint8)

N_RAYS, LIDAR_MAX_RANGE = 36, 2.00
DIM_POSE, DIM_ONBOARD, DIM_EVENT = 4, 9, 7
DIM_CRITIC_OBS = DIM_ONBOARD + N_RAYS
DIM_CRITIC_AUG = DIM_CRITIC_OBS + N_RAYS
DIM_GOAL_FOURIER = 14

VISION_VIEWS, VISION_C, VISION_H, VISION_W = 2, 3, 24, 24
VISION_SHAPE = (VISION_VIEWS, VISION_C, VISION_H, VISION_W)
STEREO_BASELINE, CAM_FWD_OFFSET, CAM_HEIGHT, CAM_FOVY, CAM_ELEV_DEG = 0.07, 0.05, 0.21, 100., -25.

GRID_RES, GRID_NX, GRID_NY = 0.04, 105, 65
RAY_ANGLES = np.linspace(0., 2. * math.pi, N_RAYS, endpoint = False, dtype = np.float64)
RAY_COS, RAY_SIN = np.cos(RAY_ANGLES), np.sin(RAY_ANGLES)
RAY_GROUPS = np.array([1, 0, 0, 0, 1, 0], np.uint8)

POOL_SPECS = (
    ('walls',           28,  'wall', 'box',      '0.05 0.05 0.05',  'mocap',  {}),
    ('floor_patches',   16,  'fp',   'box',      '0.05 0.05 0.002', 'static', {}),
    ('vis_boxes',       112, 'vb',   'box',      '0.05 0.05 0.05',  'static', {}),
    ('vis_cyls',        36,  'vc',   'cylinder', '0.05 0.05',       'static', {}),
    ('col_boxes',       36,  'cb',   'box',      '0.05 0.05 0.05',  'mocap',  dict(grp = '4')),
    ('col_cyls',        14,  'cc',   'cylinder', '0.05 0.05',       'mocap',  dict(grp = '4')),
    ('clutter_boxes',   18,  'lb',   'box',      '0.06 0.06 0.06',  'free',   dict(mass = '0.07', fric = '0.35 0.01 0.005')),
    ('clutter_cyls',    10,  'lc',   'cylinder', '0.06 0.06',       'free',   dict(mass = '0.06', fric = '0.30 0.01 0.005')),
    ('clutter_spheres', 6,   'ls',   'sphere',   '0.06',            'free',   dict(mass = '0.035', fric = '0.20 0.005 0.005')),
)
POOL_CAP = {k: cap for k, cap, *_ in POOL_SPECS}
STATIC_KEYS = ('walls', 'floor_patches', 'vis_boxes', 'vis_cyls', 'col_boxes', 'col_cyls')
CLUTTER_KEYS = ('clutter_boxes', 'clutter_cyls', 'clutter_spheres')
COLLIDE_KEYS = ('walls', 'col_boxes', 'col_cyls', *CLUTTER_KEYS)
DISTANCE_TYPES = ('hyperbolic', 'euclidean', 'cosine', 'hyperbolic_minkowski')

# helpers

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def clamp(v: float, lo: float, hi: float) -> float:
    return float(np.clip(v, lo, hi))

def select_device(device: str | None = None) -> torch.device:
    return torch.device(device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'))

def make_ema(model: nn.Module, beta: float, device: torch.device) -> EMA:
    return EMA(model, beta = beta, include_online_model = False, update_after_step = 0, update_every = 1).to(device)

def step_opt(opt, loss: Tensor, params, max_norm: float = 1.):
    opt.zero_grad(set_to_none = True)
    loss.backward()
    clip_grad_norm_(params, max_norm)
    opt.step()

def yaw_quat(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0., 0., math.sin(0.5 * yaw)]

def norm_xy(xy: Tensor) -> Tensor:
    return xy / xy.new_tensor(POS_SCALE)

def goal_fourier(g_norm: Tensor) -> Tensor:
    feats = [g_norm, *(fn(f * g_norm) for f in (math.pi, 2. * math.pi, 4. * math.pi) for fn in (torch.sin, torch.cos))]
    return safe_cat(tuple(feats), dim = -1)

def augment_critic_obs(obs: Tensor) -> Tensor:
    clr = obs[..., DIM_ONBOARD:] * (LIDAR_MAX_RANGE - ROBOT_RADIUS)
    return safe_cat((obs, torch.exp(-clr / 0.25)), dim = -1)

def surv_penalty(prob: Tensor, tol: float | None = None, eps: float = 1e-3) -> Tensor:
    pen = survival_distance_penalty(prob, eps = eps)
    return F.relu(pen - (-math.log(tol))) if exists(tol) else pen

def world_goal_to_event(pose: Tensor, goal_xy: Tensor, scale: float = GOAL_SCALE) -> Tensor:
    xy, cy, sy = pose[..., :2], pose[..., 2:3], pose[..., 3:4]
    rot = rearrange(safe_cat((cy, sy, -sy, cy), dim = -1), '... (i j) -> ... i j', i = 2, j = 2)
    dxy_b = einsum(rot, goal_xy - xy, '... i j, ... j -> ... i')
    dist = (reduce(dxy_b.square(), '... d -> ... 1', 'sum') + 1e-8).sqrt()
    return safe_cat((norm_xy(goal_xy), (dxy_b / scale).tanh(), (dist / scale).tanh(), dxy_b / (dist + 1e-4)), dim = -1)

def resolve_event(state: Tensor, event: Tensor) -> Tensor:
    if event.shape[-1] != 2:
        return event
    scale = state.new_tensor(POS_SCALE)
    return world_goal_to_event(safe_cat((state[..., :2] * scale, state[..., 2:4]), dim = -1), event * scale)

def bind_gl_ctx(renderer):
    if exists(gl_ctx := getattr(renderer, '_gl_context', None)):
        gl_ctx.make_current()

def close_renderer(renderer):
    if exists(renderer):
        bind_gl_ctx(renderer)  # bind own GL context before freeing mjrContext so another Renderer's FBO stays intact
        renderer.close()

def microduck_dir() -> Path:
    rel, here = Path('microduck_rl/src/mjlab_microduck/robot/microduck'), Path(__file__).resolve().parent
    for root in (Path.home() / 'dl', here.parent, here):
        if (root / rel).exists():
            return root / rel
    target = here.parent / 'microduck_rl'
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(target)], check = True)
    return target / 'src/mjlab_microduck/robot/microduck'

def find_walker(out_dir: Path) -> Path:
    here = Path(__file__).resolve().parent
    paths = (
        out_dir / 'supermimic_cmd_walker.pt',
        here / 'videos/microduck_apartment/supermimic_cmd_walker.pt',
        here.parent / 'survival-rl/videos/microduck_umaze_e2e/supermimic_cmd_walker.pt',
        Path.home() / 'dl/survival-rl/videos/microduck_umaze_e2e/supermimic_cmd_walker.pt',
    )
    return next((p for p in paths if p.exists()), paths[0])

def trunk_kinematics(model, data, home_qpos: np.ndarray, vel_buf: np.ndarray) -> dict:
    g = -np.einsum('ji,j->i', data.xmat[TRUNK_BODY].reshape(3, 3), WORLD_UP)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, vel_buf, 1)
    ang = vel_buf[:3].copy()
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, vel_buf, 0)
    lin_w = vel_buf[3:6].copy()

    qw, qx, qy, qz = data.qpos[3:7]
    yaw = math.atan2(2. * (qw * qz + qx * qy), 1. - 2. * (qy * qy + qz * qz))
    cy, sy = math.cos(yaw), math.sin(yaw)
    lin_b = np.array([cy * lin_w[0] + sy * lin_w[1], -sy * lin_w[0] + cy * lin_w[1], lin_w[2]])
    proprio = np.concatenate((g, ang, data.qpos[7:7 + NUM_JOINTS] - home_qpos[7:], data.qvel[6:6 + NUM_JOINTS])).astype(np.float32)
    return dict(
        x = float(data.qpos[0]), y = float(data.qpos[1]), cy = cy, sy = sy,
        upright = float(-g[2]), trunk_h = float(data.xpos[TRUNK_BODY, 2]),
        ang_local = ang, lin_b = lin_b, proprio = proprio,
    )

# layout interface (shared by procedural generator & real2sim JSON)

class Geom(NamedTuple):
    shape: str          # 'box' | 'cyl' | 'sphere'
    cx: float
    cy: float
    cz: float
    size: tuple[float, float, float]
    yaw: float = 0.
    rgba: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.)
    kind: str = ''      # 'outer_wall' | 'wall' | 'furniture' | 'clutter' | 'door_blocker_<idx>'

class Doorway(NamedTuple):
    axis: str                  # 'x' (wall along x, pass along y) | 'y' (wall along y, pass along x)
    cx: float
    cy: float
    width: float
    rooms: tuple[str, str]
    blockable: bool = True

def room_center(box: tuple[float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1 = box
    return np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], np.float32)

def in_box(x, y, box: tuple[float, float, float, float], pad: float = 0.):
    x0, x1, y0, y1 = box
    return (x >= x0 - pad) & (x <= x1 + pad) & (y >= y0 - pad) & (y <= y1 + pad)

def grid_xy(ix, iy):
    return (-HALF_W + (ix + 0.5) * GRID_RES, -HALF_H + (iy + 0.5) * GRID_RES)

def xy_to_grid(x: float, y: float) -> tuple[int, int]:
    return int(np.clip(math.floor((x + HALF_W) / GRID_RES), 0, GRID_NX - 1)), int(np.clip(math.floor((y + HALF_H) / GRID_RES), 0, GRID_NY - 1))

def pack_obstacles(geoms: list[Geom]) -> tuple:
    boxes, cyls = [g for g in geoms if g.shape == 'box'], [g for g in geoms if g.shape != 'box']
    z2 = np.zeros((0, 2), np.float32)
    if boxes:
        yaws = np.array([b.yaw for b in boxes], np.float32)
        bc = np.array([[b.cx, b.cy] for b in boxes], np.float32)
        bs = np.array([[b.size[0], b.size[1]] for b in boxes], np.float32)
        bcs = np.stack((np.cos(yaws), np.sin(yaws)), -1)
    else:
        bc = bs = bcs = z2
    cc = np.array([[c.cx, c.cy] for c in cyls], np.float32) if cyls else z2
    cr = np.array([c.size[0] for c in cyls], np.float32) if cyls else np.zeros((0,), np.float32)
    return bc, bs, bcs, cc, cr

def obstacle_clearance(pts: np.ndarray, packed: tuple) -> np.ndarray:
    bc, bs, bcs, cc, cr = packed
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    min_d = np.full(len(pts), 10., np.float32)
    if len(bc):
        rel, c, s = pts[:, None] - bc[None], bcs[None, :, 0], bcs[None, :, 1]
        qx = np.abs(rel[..., 0] * c + rel[..., 1] * s) - bs[None, :, 0]
        qy = np.abs(-rel[..., 0] * s + rel[..., 1] * c) - bs[None, :, 1]
        min_d = np.minimum(min_d, (np.hypot(np.maximum(qx, 0.), np.maximum(qy, 0.)) + np.minimum(np.maximum(qx, qy), 0.)).min(-1))
    if len(cc):
        rel = pts[:, None] - cc[None]
        min_d = np.minimum(min_d, (np.hypot(rel[..., 0], rel[..., 1]) - cr[None]).min(-1))
    return min_d

def flood_fill(grid: np.ndarray, start: tuple[int, int], visited: np.ndarray) -> list[tuple[int, int]]:
    comp, queue = [], deque([start])
    visited[start] = True
    while queue:
        cx, cy = queue.popleft()
        comp.append((cx, cy))
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < GRID_NX and 0 <= ny < GRID_NY and grid[nx, ny] and not visited[nx, ny]:
                visited[nx, ny] = True
                queue.append((nx, ny))
    return comp

def largest_component(grid: np.ndarray) -> np.ndarray:
    visited, best = np.zeros_like(grid, bool), []
    for ix, iy in np.argwhere(grid):
        if not visited[ix, iy]:
            best = max(best, flood_fill(grid, (int(ix), int(iy)), visited), key = len)
    out = np.zeros_like(grid, bool)
    if best:
        out[tuple(zip(*best))] = True
    return out

def grid_points(grid: np.ndarray) -> np.ndarray:
    return np.stack(grid_xy(*np.argwhere(grid).T), -1).astype(np.float32) if grid.any() else np.zeros((0, 2), np.float32)

def nearest_free(grid: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    pts = grid_points(grid)
    return pts[int(np.argmin(((pts - target_xy[None]) ** 2).sum(-1)))]

def free_space_grid(rooms: dict[str, tuple[float, float, float, float]], packed: tuple):
    xs, ys = grid_xy(np.arange(GRID_NX, dtype = np.float32), np.arange(GRID_NY, dtype = np.float32))
    gx, gy = np.meshgrid(xs, ys, indexing = 'ij')
    in_fp = np.logical_or.reduce([in_box(gx, gy, box, 0.5 * WALL_THICK + 0.015) for box in rooms.values()])
    clear = obstacle_clearance(np.stack((gx.ravel(), gy.ravel()), -1), packed).reshape(GRID_NX, GRID_NY)
    return gx, gy, largest_component(in_fp & (clear >= ROBOT_RADIUS + 0.045))

@dataclass
class Layout:
    """Navigable apartment scene: supply rooms + geom pools (procedural or real2sim); free space is derived."""
    rooms: dict[str, tuple[float, float, float, float]]
    pools: dict[str, list[Geom]]
    adj: dict[str, tuple[str, ...]] | None = None
    free_grid: np.ndarray | None = field(default = None, repr = False)
    doors: tuple[Doorway, ...] = ()
    blocked_doors: tuple[int, ...] = ()
    door_mask: np.ndarray = field(default_factory = lambda: np.zeros(0, np.float32))

    obstacles: list[Geom] = field(init = False)
    packed: tuple = field(init = False)
    free_points: np.ndarray = field(init = False)
    room_free_points: dict[str, np.ndarray] = field(init = False)

    def __post_init__(self):
        self.pools = {k: list(self.pools.get(k, ()))[:POOL_CAP[k]] for k in POOL_CAP}
        self.obstacles = [g for k in COLLIDE_KEYS for g in self.pools[k]]
        self.packed = pack_obstacles(self.obstacles)

        grid = largest_component(self.free_grid) if exists(self.free_grid) else free_space_grid(self.rooms, self.packed)[2]
        self.free_points = grid_points(grid)
        self.room_free_points = {}
        for rn, box in self.rooms.items():
            pts = self.free_points[in_box(self.free_points[:, 0], self.free_points[:, 1], box)]
            self.room_free_points[rn] = pts if len(pts) else nearest_free(grid, room_center(box))[None]
        if not exists(self.adj):
            names = tuple(self.rooms)
            self.adj = {rn: tuple(n for n in names if n != rn) or (rn,) for rn in names}

    @property
    def blockable_doors(self) -> tuple[int, ...]:
        return tuple(i for i, d in enumerate(self.doors) if d.blockable)

def _add_door_blocker(pools: dict[str, list[Geom]], door: Doorway, door_idx: int, rng: np.random.Generator) -> bool:
    if len(pools['col_boxes']) >= POOL_CAP['col_boxes']:
        return False

    kind, hw, hd = f'door_blocker_{door_idx}', 0.5 * door.width, float(rng.uniform(0.080, 0.105))
    u = lambda lo, hi: float(rng.uniform(lo, hi))
    def dgeom(shape, x, y, cz, sx, sy, sz, yaw = 0., rgba = (0., 0., 0., 0.)):
        if door.axis == 'x':
            return Geom(shape, door.cx + x, door.cy + y, cz, (sx, sy, sz), yaw, rgba, kind)
        return Geom(shape, door.cx + y, door.cy + x, cz, (sy, sx, sz) if shape == 'box' else (sx, sy, sz), -yaw, rgba, kind)

    dbox = lambda *a: dgeom('box', *a)
    dcyl = lambda x, y, cz, r, hh, rgba: dgeom('cyl', x, y, cz, r, hh, 0., 0., rgba)
    pools['col_boxes'].append(dbox(0., 0., 0.14, max(hw - 0.005, 0.05), hd, 0.14))
    vb, vc, pal = pools['vis_boxes'], pools['vis_cyls'], PROC_PAL['blocker']
    c1, c2, c3 = (pal[int(rng.integers(0, len(pal)))] for _ in range(3))
    style = int(rng.integers(0, 5))

    if style == 0:
        n_base, top_h = int(rng.integers(2, 4)), 0.
        seg = (door.width - 0.01) / n_base
        for j in range(n_base):
            px, h, sv = -hw + 0.005 + (j + 0.5) * seg, u(0.17, 0.22), u(0.072, hd)
            top_h = max(top_h, h)
            vb.extend([
                dbox(px, u(-0.012, 0.012), 0.5 * h, 0.48 * seg, sv, 0.5 * h, u(-0.08, 0.08), (c1, c2, c3)[j % 3]),
                dbox(px, 0., h + 0.004, 0.46 * seg, 0.014, 0.005, 0., (0.90, 0.84, 0.68, 1.)),
            ])
        th = u(0.065, 0.090)
        vb.append(dbox(u(-0.06, 0.06), 0., top_h + 0.5 * th, min(0.11, 0.34 * hw), 0.068, 0.5 * th, u(-0.22, 0.22), c3))
    elif style == 1:
        bh = u(0.17, 0.21)
        vb.extend([
            dbox(0., 0., 0.5 * bh + 0.015, hw - 0.012, hd - 0.008, 0.5 * bh - 0.015, 0., c1),
            dbox(0., 0., bh + 0.014, hw - 0.006, hd, 0.022, 0., c2),
            dbox(u(-0.10, 0.10), 0., bh + 0.060, 0.085, 0.058, 0.032, u(-0.25, 0.25), c3),
        ])
    elif style == 2 and len(vc) + 6 <= POOL_CAP['vis_cyls']:
        r = (door.width - 0.01) / 6.
        for j in range(3):
            px, h = -hw + 0.005 + (2 * j + 1) * r, u(0.20, 0.25)
            vc.extend([dcyl(px, 0., 0.5 * h, r * 0.96, 0.5 * h, c1 if j != 1 else c2), dcyl(px, 0., h + 0.008, r, 0.010, c3)])
    elif style == 3:
        gh = u(0.22, 0.26)
        vb.extend([
            dbox(0., 0., 0.060, hw - 0.008, 0.040, 0.060, 0., c1),
            dbox(0., 0., gh - 0.018, hw - 0.006, 0.032, 0.020, 0., c1),
            dbox(0., 0., 0.170, hw - 0.008, 0.038, 0.024, 0., c2),
            *[dbox(lerp(-hw + 0.04, hw - 0.04, j / 4.), 0., 0.5 * gh, 0.018, 0.026, 0.5 * gh, 0., c3 if j % 2 else c1) for j in range(5)],
        ])
    else:
        su1, su2, h1, h2 = 0.55 * (hw - 0.01), 0.43 * (hw - 0.01), u(0.20, 0.25), u(0.17, 0.22)
        u1, u2 = -hw + 0.01 + su1, hw - 0.01 - su2
        vb.extend([
            dbox(u1, 0., 0.5 * h1, su1, hd - 0.010, 0.5 * h1, 0., c1),
            dbox(u1, 0., 0.5 * h1, 0.018, hd - 0.003, 0.5 * h1 + 0.004, 0., c3),
            dbox(u1, 0., h1 + 0.016, 0.045, 0.016, 0.016, 0., (0.18, 0.18, 0.20, 1.)),
            dbox(u2, 0., 0.5 * h2, su2, hd - 0.006, 0.5 * h2, 0., c2),
            dbox(u2, 0., h2 + 0.012, su2 + 0.006, hd, 0.014, 0., c3),
        ])
    return True

def _select_and_apply_door_blocks(
    rooms: dict, pools: dict, doors: tuple[Doorway, ...], rng: np.random.Generator,
    *, block_doorways: bool, door_block_prob: float, forced_block_door: int | None,
) -> tuple[tuple[int, ...], np.ndarray]:
    blockable = tuple(i for i, d in enumerate(doors) if d.blockable) if block_doorways else ()
    door_mask = np.zeros(len(blockable), np.float32)
    if not blockable:
        return (), door_mask

    if exists(forced_block_door):
        chosen = int(forced_block_door) if int(forced_block_door) >= 0 else None
        if exists(chosen) and chosen not in blockable:
            chosen = blockable[chosen % len(blockable)]
    else:
        chosen = int(blockable[int(rng.integers(0, len(blockable)))]) if float(rng.random()) < door_block_prob else None
    if not exists(chosen):
        return (), door_mask

    # ensure blocking preserves room connectivity
    door, base_obs = doors[chosen], [g for k in ('walls', 'col_boxes', 'col_cyls') for g in pools[k]]
    sz = (0.5 * door.width - 0.005, 0.105, 0.14) if door.axis == 'x' else (0.105, 0.5 * door.width - 0.005, 0.14)
    pts = grid_points(free_space_grid(rooms, pack_obstacles([*base_obs, Geom('box', door.cx, door.cy, 0.14, sz, 0., (0.,) * 4, f'door_blocker_{chosen}')]))[2])
    if len(pts) and all(in_box(pts[:, 0], pts[:, 1], box).any() for box in rooms.values()) and _add_door_blocker(pools, door, chosen, rng):
        door_mask[blockable.index(chosen)] = 1.
        return (chosen,), door_mask
    return (), door_mask

def load_layout_json(
    path: Path, *, clutter_seed: int | None = None, block_doorways: bool = False,
    door_block_prob: float = 0.8, forced_block_door: int | None = None,
) -> Layout:
    """Load a real2sim JSON layout: {rooms, adj?, walls, doors?, furniture?, clutter?, floor_patches?}."""
    spec = json.loads(Path(path).read_text())
    rooms = {k: (*sorted((float(b[0]), float(b[1]))), *sorted((float(b[2]), float(b[3])))) for k, b in spec['rooms'].items()}
    pools: dict[str, list[Geom]] = {k: [] for k in POOL_CAP}
    f = lambda d, k, dv = 0.: float(d.get(k, dv))

    def add_item(d: dict, default_h: float, default_r: float, default_rgba: tuple, kind: str, *, with_col: bool = False):
        shape, cx, cy, yaw = d.get('shape', 'box'), f(d, 'cx'), f(d, 'cy'), f(d, 'yaw')
        hh, rgba = 0.5 * f(d, 'height', default_h), tuple(d.get('rgba', default_rgba))
        if shape == 'sphere':
            r = f(d, 'radius', f(d, 'sx', default_r))
            pools['clutter_spheres'].append(Geom('sphere', cx, cy, r, (r, 0., 0.), 0., rgba, kind))
        elif shape in ('cyl', 'circle'):
            r = f(d, 'radius', f(d, 'sx', default_r))
            pools['vis_cyls' if with_col else 'clutter_cyls'].append(Geom('cyl', cx, cy, hh, (r, hh, 0.), 0., rgba, '' if with_col else kind))
            if with_col:
                pools['col_cyls'].append(Geom('cyl', cx, cy, 0.13, (r, 0.13, 0.), 0., (0.,) * 4, kind))
        else:
            sx, sy = f(d, 'sx'), f(d, 'sy')
            pools['vis_boxes' if with_col else 'clutter_boxes'].append(Geom('box', cx, cy, hh, (sx, sy, hh), yaw, rgba, '' if with_col else kind))
            if with_col:
                pools['col_boxes'].append(Geom('box', cx, cy, 0.13, (sx, sy, 0.13), yaw, (0.,) * 4, kind))

    for w in spec.get('walls', ()):
        hh, rgba = 0.5 * f(w, 'height', WALL_HEIGHT), tuple(w.get('rgba', (0.78, 0.74, 0.68, 1.)))
        pools['walls'].append(Geom('box', f(w, 'cx'), f(w, 'cy'), hh, (f(w, 'sx'), f(w, 'sy'), hh), f(w, 'yaw'), rgba, 'outer_wall' if w.get('outer') else 'wall'))
    doors = tuple(Doorway(str(d['axis']), f(d, 'cx'), f(d, 'cy'), f(d, 'width'), tuple(d.get('rooms', ('', ''))), bool(d.get('blockable', True))) for d in spec.get('doors', ()))
    for fn in spec.get('furniture', ()):
        add_item(fn, 0.22, 0.1, (0.55, 0.42, 0.28, 1.), 'furniture', with_col = True)
    for c in spec.get('clutter', ()):
        add_item(c, 0.12, 0.06, (0.72, 0.45, 0.28, 1.), 'clutter')

    fps = spec.get('floor_patches', ())
    pools['floor_patches'] = [
        Geom('box', f(p, 'cx'), f(p, 'cy'), 0.0015, (f(p, 'sx'), f(p, 'sy'), 0.0015), 0., tuple(p.get('rgba', (0.52, 0.48, 0.44, 1.))))
        for p in fps
    ] if fps else [
        Geom('box', 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0015, (0.5 * (x1 - x0) + 0.01, 0.5 * (y1 - y0) + 0.01, 0.0015), 0., (0.52, 0.48, 0.44, 1.))
        for x0, x1, y0, y1 in rooms.values()
    ]
    blocked_doors, door_mask = _select_and_apply_door_blocks(
        rooms, pools, doors, np.random.default_rng(default(clutter_seed, 0)),
        block_doorways = block_doorways, door_block_prob = door_block_prob, forced_block_door = forced_block_door,
    )
    adj = {k: tuple(v) for k, v in spec['adj'].items()} if 'adj' in spec else None
    return Layout(rooms = rooms, pools = pools, adj = adj, doors = doors, blocked_doors = blocked_doors, door_mask = door_mask)

def resolve_layout(layout_seed: int, layout_path: str | None = None, clutter_seed: int | None = None, **kw) -> Layout:
    if exists(layout_path):
        return load_layout_json(Path(layout_path), clutter_seed = clutter_seed, **kw)
    return _ProceduralApartment(layout_seed).build(CLUTTER_RANGE, clutter_seed, **kw)

# procedural 6-room apartment generator (exact layout & RNG parity with survival-rl)

PROC_ADJ = dict(
    living = ('kitchen', 'study'), kitchen = ('living', 'bedroom'),
    bedroom = ('kitchen', 'study', 'closet'), study = ('living', 'bedroom', 'bathroom'),
    bathroom = ('study',), closet = ('bedroom',),
)
PROC_PAL = dict(
    sofa = ((0.28, 0.42, 0.56, 1.), (0.36, 0.48, 0.38, 1.), (0.62, 0.36, 0.28, 1.), (0.45, 0.42, 0.40, 1.), (0.68, 0.54, 0.30, 1.)),
    wood = ((0.56, 0.39, 0.23, 1.), (0.42, 0.28, 0.17, 1.), (0.66, 0.50, 0.33, 1.)),
    duvet = ((0.44, 0.56, 0.74, 1.), (0.58, 0.46, 0.62, 1.), (0.44, 0.62, 0.54, 1.), (0.74, 0.48, 0.40, 1.)),
    rug = ((0.66, 0.34, 0.26, 1.), (0.30, 0.46, 0.52, 1.), (0.68, 0.58, 0.38, 1.), (0.48, 0.56, 0.42, 1.)),
    floor = dict(
        living = (0.52, 0.39, 0.26, 1.), kitchen = (0.60, 0.58, 0.52, 1.), bedroom = (0.48, 0.45, 0.55, 1.),
        study = (0.44, 0.42, 0.40, 1.), bathroom = (0.66, 0.78, 0.84, 1.), closet = (0.58, 0.43, 0.30, 1.),
    ),
    clutter = (
        ((0.70, 0.52, 0.32, 1.), (0.58, 0.42, 0.26, 1.), (0.84, 0.64, 0.20, 1.), (0.24, 0.44, 0.64, 1.), (0.74, 0.30, 0.24, 1.), (0.32, 0.54, 0.38, 1.), (0.84, 0.78, 0.68, 1.)),
        ((0.52, 0.55, 0.60, 1.), (0.74, 0.48, 0.28, 1.), (0.22, 0.58, 0.54, 1.), (0.80, 0.38, 0.32, 1.), (0.46, 0.34, 0.54, 1.)),
        ((0.92, 0.44, 0.12, 1.), (0.18, 0.72, 0.46, 1.), (0.92, 0.76, 0.16, 1.), (0.86, 0.28, 0.50, 1.)),
    ),
    blocker = (
        (0.84, 0.42, 0.16, 1.), (0.18, 0.48, 0.76, 1.), (0.78, 0.22, 0.24, 1.), (0.20, 0.60, 0.42, 1.),
        (0.88, 0.68, 0.16, 1.), (0.66, 0.46, 0.24, 1.), (0.52, 0.30, 0.62, 1.), (0.22, 0.64, 0.66, 1.),
    ),
)

class _ProceduralApartment:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.fx = 1. if seed == 10_000 else (-1. if self.rng.random() < 0.5 else 1.)
        self.fy = 1. if seed == 10_000 else (-1. if self.rng.random() < 0.5 else 1.)
        self.pools: dict[str, list[Geom]] = {k: [] for k in POOL_CAP}
        self.door_pts: list[np.ndarray] = []
        self.doors: list[Doorway] = []

    def box(self, cx, cy, cz, sx, sy, sz, yaw = 0., rgba = (0.8, 0.8, 0.8, 1.), kind = '') -> Geom:
        y = (math.pi - yaw) if self.fx < 0 else yaw
        return Geom('box', self.fx * cx, self.fy * cy, cz, (sx, sy, sz), -y if self.fy < 0 else y, rgba, kind)

    def cyl(self, cx, cy, cz, r, hh, rgba = (0.6, 0.6, 0.6, 1.), kind = '') -> Geom:
        return Geom('cyl', self.fx * cx, self.fy * cy, cz, (r, hh, 0.), 0., rgba, kind)

    def place(self, shape: str, cx, cy, sx, sy, door_pad = 0.24, gap = 0.04) -> bool:
        fcx, fcy = self.fx * cx, self.fy * cy
        if any(abs(fcx - float(d[0])) < sx + door_pad and abs(fcy - float(d[1])) < sy + door_pad for d in self.door_pts):
            return False
        if any(abs(fcx - g.cx) < sx + g.size[0] + gap and abs(fcy - g.cy) < sy + (g.size[1] if g.shape == 'box' else g.size[0]) + gap for g in (*self.pools['col_boxes'], *self.pools['col_cyls'])):
            return False
        key, size = ('col_boxes', (sx, sy, 0.13)) if shape == 'box' else ('col_cyls', (sx, 0.13, 0.))
        if len(self.pools[key]) >= POOL_CAP[key]:
            return False
        self.pools[key].append(Geom(shape, fcx, fcy, 0.13, size, 0., (0.,) * 4, 'furniture'))
        return True

    def add_table(self, cx, cy, sx, sy, h, color, accent = True) -> bool:
        if not self.place('box', cx, cy, sx, sy, door_pad = 0.26, gap = 0.08):
            return False
        self.pools['vis_boxes'].append(self.box(cx, cy, h, sx, sy, 0.015, 0., color))
        leg_hh = 0.5 * (h - 0.015)
        self.pools['vis_cyls'].extend(self.cyl(cx + lx * (sx - 0.025), cy + ly * (sy - 0.025), leg_hh, 0.014, leg_hh, self.dwood_c) for lx in (-1., 1.) for ly in (-1., 1.))
        if accent:
            self.pools['vis_boxes'].append(self.box(cx + 0.02, cy - 0.02, h + 0.022, min(0.06, sx * 0.4), min(0.045, sy * 0.4), 0.008, 0.2, (0.86, 0.82, 0.72, 1.)))
        return True

    def add_cabinet(self, cx, cy, sx, sy, h, color, top_c = None, accent = None) -> bool:
        if not self.place('box', cx, cy, sx, sy):
            return False
        vb = self.pools['vis_boxes']
        vb.append(self.box(cx, cy, 0.5 * h, sx, sy, 0.5 * h, 0., color))
        if exists(top_c):
            vb.append(self.box(cx, cy, h + 0.006, sx + 0.006, sy + 0.006, 0.01, 0., top_c))
        if exists(accent):
            vb.append(self.box(cx, cy, h + 0.042, sx * 0.72, sy * 0.24, 0.042, 0., accent))
        return True

    def _build_shell(self):
        rng, ht, hh = self.rng, 0.5 * WALL_THICK, 0.5 * WALL_HEIGHT
        mx0, mx1, my0, my1 = -1.95, 1.35, -1.24, 1.24
        x_sp, y_sw, y_se, x_ba = float(rng.uniform(-0.30, -0.18)), float(rng.uniform(-0.04, 0.08)), float(rng.uniform(-0.08, 0.04)), float(rng.uniform(0.54, 0.64))
        cl_x1, cl_y0, cl_y1 = float(rng.uniform(2.00, 2.06)), y_se, float(rng.uniform(1.00, 1.10))

        wall_c = (float(rng.uniform(0.77, 0.84)), float(rng.uniform(0.72, 0.79)), float(rng.uniform(0.65, 0.72)), 1.)
        out_c = (wall_c[0] * 0.94, wall_c[1] * 0.94, wall_c[2] * 0.93, 1.)
        self.sofa_c = PROC_PAL['sofa'][int(rng.integers(0, len(PROC_PAL['sofa'])))]
        self.sofa_d = (*[c * 0.82 for c in self.sofa_c[:3]], 1.)
        self.wood_c = PROC_PAL['wood'][int(rng.integers(0, len(PROC_PAL['wood'])))]
        self.dwood_c = (*[c * 0.68 for c in self.wood_c[:3]], 1.)
        self.duvet_c = PROC_PAL['duvet'][int(rng.integers(0, len(PROC_PAL['duvet'])))]
        self.rug_c = PROC_PAL['rug'][int(rng.integers(0, len(PROC_PAL['rug'])))]

        self.canon = dict(
            living = (mx0 + ht, x_sp - ht, my0 + ht, y_sw - ht), kitchen = (mx0 + ht, x_sp - ht, y_sw + ht, my1 - ht),
            bedroom = (x_sp + ht, mx1 - ht, y_se + ht, my1 - ht), study = (x_sp + ht, x_ba - ht, my0 + ht, y_se - ht),
            bathroom = (x_ba + ht, mx1 - ht, my0 + ht, y_se - ht), closet = (mx1 + ht, cl_x1 - ht, cl_y0 + ht, cl_y1 - ht),
        )
        wx = lambda y, a, b, rgba, kind: self.box(0.5 * (a + b), y, hh, 0.5 * (b - a), ht, hh, 0., rgba, kind)
        wy = lambda x, a, b, rgba, kind: self.box(x, 0.5 * (a + b), hh, ht, 0.5 * (b - a), hh, 0., rgba, kind)
        walls = [
            wy(mx0, my0 - ht, my1 + ht, out_c, 'outer_wall'), wx(my1, mx0 - ht, mx1 + ht, out_c, 'outer_wall'),
            wx(my0, mx0 - ht, mx1 + ht, out_c, 'outer_wall'), wy(mx1, my0 - ht, cl_y0 + ht, out_c, 'outer_wall'),
            wx(cl_y1, mx1 - ht, cl_x1 + ht, out_c, 'outer_wall'), wx(cl_y0, mx1 - ht, cl_x1 + ht, out_c, 'outer_wall'),
            wy(cl_x1, cl_y0 - ht, cl_y1 + ht, out_c, 'outer_wall'),
            *([wy(mx1, cl_y1 - ht, my1 + ht, out_c, 'outer_wall')] if my1 - cl_y1 > 0.04 else []),
            wx(y_se, x_ba - ht, mx1 + ht, wall_c, 'wall'),
        ]
        y_mid = 0.5 * (y_sw + y_se)
        door_specs = (
            ('x', y_sw, mx0,   x_sp,  rng.uniform(mx0 + 0.56, x_sp - 0.50),            rng.uniform(0.60, 0.72), ('living', 'kitchen'), True),
            ('y', x_sp, my0,   y_mid, rng.uniform(my0 + 0.44, min(y_sw, y_se) - 0.42), rng.uniform(0.56, 0.64), ('living', 'study'),   True),
            ('y', x_sp, y_mid, my1,   rng.uniform(max(y_sw, y_se) + 0.42, my1 - 0.44), rng.uniform(0.56, 0.64), ('kitchen', 'bedroom'), True),
            ('x', y_se, x_sp,  x_ba,  rng.uniform(x_sp + 0.34, x_ba - 0.34),           0.54,                    ('study', 'bedroom'),  True),
            ('y', x_ba, my0,   y_se,  rng.uniform(my0 + 0.44, y_se - 0.44),            0.54,                    ('study', 'bathroom'), False),
            ('y', mx1,  cl_y0, cl_y1, rng.uniform(cl_y0 + 0.38, cl_y1 - 0.38),         0.54,                    ('bedroom', 'closet'), False),
        )
        for axis, coord, lo, hi, dc, dw, drooms, blockable in door_specs:
            d0, d1 = max(lo + 0.08, float(dc) - 0.5 * float(dw)), min(hi - 0.08, float(dc) + 0.5 * float(dw))
            mk = wx if axis == 'x' else wy
            walls.extend(mk(coord, a, b, wall_c, 'wall') for a, b in ((lo, d0), (d1, hi)) if b - a > 0.06)
            px, py = (0.5 * (d0 + d1), coord) if axis == 'x' else (coord, 0.5 * (d0 + d1))
            self.door_pts.append(np.array([self.fx * px, self.fy * py], np.float32))
            self.doors.append(Doorway(axis, float(self.fx * px), float(self.fy * py), float(d1 - d0), drooms, blockable))
        self.pools['walls'] = walls

        self.rooms = {rn: (*sorted((self.fx * x0, self.fx * x1)), *sorted((self.fy * y0, self.fy * y1))) for rn, (x0, x1, y0, y1) in self.canon.items()}
        self.pools['floor_patches'] = [
            Geom('box', 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0015, (0.5 * (x1 - x0) + 0.01, 0.5 * (y1 - y0) + 0.01, 0.0015), 0., PROC_PAL['floor'][rn])
            for rn, (x0, x1, y0, y1) in self.rooms.items()
        ]

    def _furnish(self):
        vb, vc, fp = self.pools['vis_boxes'], self.pools['vis_cyls'], self.pools['floor_patches']

        # living
        lx0, lx1, ly0, ly1 = self.canon['living']
        scx, scy = lx0 + 0.16, clamp(0.5 * (ly0 + ly1) + self.rng.uniform(-0.08, 0.08), ly0 + 0.42, ly1 - 0.42)
        ssx, ssy = 0.14, 0.5 * float(self.rng.uniform(0.66, 0.76))
        if self.place('box', scx, scy, ssx, ssy, door_pad = 0.26):
            vb.extend([self.box(scx, scy, 0.065, ssx, ssy, 0.065, 0., self.sofa_c), self.box(scx - ssx + 0.045, scy, 0.145, 0.045, ssy, 0.10, 0., self.sofa_d)])
            for s in (-1., 1.):
                vb.append(self.box(scx, scy + s * (ssy - 0.045), 0.11, ssx, 0.045, 0.065, 0., self.sofa_d))
                vb.append(self.box(scx - ssx + 0.105, scy + s * ssy * 0.45, 0.155, 0.04, 0.075, 0.04, 0., (0.92, 0.84, 0.66, 1.)))
        fp.append(self.box(0.5 * (lx0 + lx1) + 0.05, 0.5 * (ly0 + ly1), 0.004, 0.40, 0.30, 0.002, 0., self.rug_c))
        self.add_table(clamp(scx + 0.56, lx0 + 0.54, lx1 - 0.44), clamp(scy, ly0 + 0.36, ly1 - 0.36), 0.15, 0.23, 0.13, self.wood_c)
        self.add_cabinet(clamp(0.5 * (lx0 + lx1), lx0 + 0.42, lx1 - 0.42), ly0 + 0.095, 0.25, 0.08, 0.14, self.dwood_c, accent = (0.10, 0.11, 0.14, 1.))
        px, py = lx0 + 0.13, ly0 + 0.13
        if self.place('cyl', px, py, 0.075, 0.075):
            vc.extend([self.cyl(px, py, 0.06, 0.06, 0.06, (0.68, 0.36, 0.22, 1.)), self.cyl(px, py, 0.165, 0.079, 0.065, (0.22, 0.52, 0.26, 1.))])

        # kitchen
        kx0, kx1, ky0, ky1 = self.canon['kitchen']
        self.add_cabinet(clamp(0.5 * (kx0 + kx1) + 0.08, kx0 + 0.58, kx1 - 0.46), ky1 - 0.11, 0.34, 0.10, 0.21, (0.86, 0.83, 0.76, 1.), top_c = (0.34, 0.36, 0.38, 1.))
        self.add_cabinet(kx0 + 0.13, ky1 - 0.13, 0.115, 0.115, 0.33, (0.86, 0.89, 0.92, 1.))
        dtx, dty = clamp(0.5 * (kx0 + kx1) - 0.04, kx0 + 0.44, kx1 - 0.46), clamp(0.5 * (ky0 + ky1) - 0.06, ky0 + 0.34, ky1 - 0.44)
        if self.add_table(dtx, dty, 0.19, 0.16, 0.17, self.wood_c):
            for s in (-1., 1.):
                cx_c = dtx + s * 0.29
                if self.place('cyl', cx_c, dty, 0.09, 0.09, door_pad = 0.24, gap = 0.05):
                    vc.extend([self.cyl(cx_c, dty, 0.05, 0.015, 0.05, (0.28, 0.28, 0.30, 1.)), self.cyl(cx_c, dty, 0.105, 0.081, 0.016, self.sofa_c)])
                    vb.append(self.box(dtx + s * 0.36, dty, 0.165, 0.02, 0.065, 0.055, 0., self.sofa_c))

        # bedroom
        bx0, bx1, by0, by1 = self.canon['bedroom']
        bcx, bcy = clamp(0.5 * (bx0 + bx1) + 0.04, bx0 + 0.42, bx1 - 0.38), by1 - 0.31
        if self.place('box', bcx, bcy, 0.24, 0.28):
            vb.extend([
                self.box(bcx, bcy, 0.055, 0.24, 0.28, 0.055, 0., self.dwood_c),
                self.box(bcx, bcy, 0.11, 0.226, 0.263, 0.032, 0., (0.94, 0.94, 0.92, 1.)),
                self.box(bcx, bcy - 0.055, 0.146, 0.221, 0.185, 0.012, 0., self.duvet_c),
                self.box(bcx, bcy + 0.255, 0.17, 0.24, 0.025, 0.11, 0., self.dwood_c),
                *[self.box(bcx + s * 0.11, bcy + 0.18, 0.152, 0.08, 0.055, 0.018, 0., (0.98, 0.98, 0.97, 1.)) for s in (-1., 1.)],
            ])
            self.add_cabinet(bcx - 0.38, by1 - 0.10, 0.085, 0.085, 0.15, self.wood_c, accent = (0.96, 0.91, 0.72, 1.))
        fp.append(self.box(bcx, bcy - 0.36, 0.004, 0.30, 0.16, 0.002, 0., (0.78, 0.75, 0.70, 1.)))

        # study
        sx0, sx1, sy0, sy1 = self.canon['study']
        smx = 0.5 * (sx0 + sx1)
        if self.add_table(smx, sy0 + 0.14, 0.22, 0.11, 0.18, self.wood_c, accent = False):
            vb.append(self.box(smx, sy0 + 0.09, 0.235, 0.09, 0.014, 0.045, 0., (0.14, 0.16, 0.20, 1.)))
        fp.append(self.box(smx, 0.5 * (sy0 + sy1) + 0.06, 0.004, 0.22, 0.30, 0.002, 0., (0.40, 0.45, 0.52, 1.)))

        # bathroom
        rx0, rx1, ry0, ry1 = self.canon['bathroom']
        tbx, tby = rx1 - 0.135, ry1 - 0.34
        if self.place('box', tbx, tby, 0.12, 0.28, door_pad = 0.20):
            vb.extend([self.box(tbx, tby, 0.075, 0.12, 0.28, 0.075, 0., (0.94, 0.96, 0.98, 1.)), self.box(tbx, tby, 0.152, 0.086, 0.224, 0.008, 0., (0.36, 0.76, 0.88, 1.))])
            vc.append(self.cyl(tbx, ry1 - 0.10, 0.175, 0.015, 0.025, (0.76, 0.80, 0.84, 1.)))
        if self.add_cabinet(rx0 + 0.20, ry1 - 0.11, 0.14, 0.09, 0.19, (0.86, 0.84, 0.80, 1.), top_c = (0.96, 0.97, 0.98, 1.)):
            vc.append(self.cyl(rx0 + 0.20, ry1 - 0.11, 0.206, 0.048, 0.006, (0.72, 0.84, 0.90, 1.)))
        if self.place('box', rx1 - 0.15, ry0 + 0.12, 0.085, 0.095, door_pad = 0.20):
            vb.append(self.box(rx1 - 0.15, ry0 + 0.065, 0.12, 0.075, 0.038, 0.12, 0., (0.95, 0.96, 0.98, 1.)))
            vc.append(self.cyl(rx1 - 0.15, ry0 + 0.145, 0.065, 0.068, 0.065, (0.96, 0.97, 0.99, 1.)))
        fp.append(self.box(0.5 * (rx0 + rx1) - 0.04, 0.5 * (ry0 + ry1) - 0.04, 0.004, 0.14, 0.20, 0.002, 0., (0.92, 0.94, 0.96, 1.)))

        # closet
        cx0, cx1, cy0, cy1 = self.canon['closet']
        sh_cx, sh_cy = cx1 - 0.10, 0.5 * (cy0 + cy1)
        if self.add_cabinet(sh_cx, sh_cy, 0.085, min(0.36, 0.5 * (cy1 - cy0) - 0.12), 0.22, self.dwood_c):
            for dy_s, col in ((-0.14, (0.28, 0.48, 0.68, 1.)), (0.02, (0.82, 0.44, 0.28, 1.)), (0.16, (0.88, 0.82, 0.68, 1.))):
                vb.append(self.box(sh_cx, sh_cy + dy_s, 0.245, 0.065, 0.075, 0.025, 0., col))
        self.add_cabinet(cx0 + 0.14, cy1 - 0.10, 0.11, 0.075, 0.13, (0.68, 0.52, 0.34, 1.))

    def _populate_clutter(self, crng: np.random.Generator, num_clutter_range: tuple[int, int]) -> np.ndarray:
        obs = [g for k in ('walls', 'col_boxes', 'col_cyls') for g in self.pools[k]]
        base_obs = [g for g in obs if not g.kind.startswith('door_blocker_')]
        packed, clr_bfs = pack_obstacles(obs), ROBOT_RADIUS + 0.045
        gx, gy, cur_grid = free_space_grid(self.rooms, packed)
        anchors = [xy_to_grid(*nearest_free(cur_grid, room_center(box))) for box in self.rooms.values()]
        base_grid = cur_grid if len(base_obs) == len(obs) else free_space_grid(self.rooms, pack_obstacles(base_obs))[2]
        base_pts = grid_points(base_grid)

        n_target = int(crng.integers(num_clutter_range[0], num_clutter_range[1] + 1)) if num_clutter_range[1] > 0 else 0
        clut_b, clut_c, clut_s = self.pools['clutter_boxes'], self.pools['clutter_cyls'], self.pools['clutter_spheres']
        box_pal, cyl_pal, sph_pal = PROC_PAL['clutter']

        for _ in range(n_target * 14):
            if len(clut_b) + len(clut_c) + len(clut_s) >= n_target:
                break
            pt = base_pts[int(crng.integers(0, len(base_pts)))]
            cx, cy = float(pt[0]), float(pt[1])
            if any(math.hypot(cx - float(d[0]), cy - float(d[1])) < 0.30 for d in self.door_pts):
                continue

            u = float(crng.random())
            if u < 0.56 and len(clut_b) < POOL_CAP['clutter_boxes']:
                sx, sy, sz, yaw = float(crng.uniform(0.052, 0.092)), float(crng.uniform(0.045, 0.080)), float(crng.uniform(0.048, 0.072)), float(crng.uniform(-math.pi, math.pi))
                rad, dst = math.hypot(sx, sy), clut_b
                geom = Geom('box', cx, cy, sz, (sx, sy, sz), yaw, box_pal[int(crng.integers(0, len(box_pal)))], 'clutter')
            elif u < 0.82 and len(clut_c) < POOL_CAP['clutter_cyls']:
                r, hc = float(crng.uniform(0.048, 0.078)), float(crng.uniform(0.048, 0.072))
                rad, dst = r, clut_c
                geom = Geom('cyl', cx, cy, hc, (r, hc, 0.), 0., cyl_pal[int(crng.integers(0, len(cyl_pal)))], 'clutter')
            elif len(clut_s) < POOL_CAP['clutter_spheres']:
                r = float(crng.uniform(0.052, 0.072))
                rad, dst = r, clut_s
                geom = Geom('sphere', cx, cy, r, (r, 0., 0.), 0., sph_pal[int(crng.integers(0, len(sph_pal)))], 'clutter')
            else:
                continue

            if float(obstacle_clearance(np.array([[cx, cy]], np.float32), packed)[0]) < rad + 0.055:
                continue

            r_pad = rad + clr_bfs + GRID_RES
            ix0, ix1 = max(0, int(math.floor((cx - r_pad + HALF_W) / GRID_RES))), min(GRID_NX - 1, int(math.ceil((cx + r_pad + HALF_W) / GRID_RES)))
            iy0, iy1 = max(0, int(math.floor((cy - r_pad + HALF_H) / GRID_RES))), min(GRID_NY - 1, int(math.ceil((cy + r_pad + HALF_H) / GRID_RES)))

            test_grid = cur_grid.copy()
            px_g, py_g = gx[ix0:ix1 + 1, iy0:iy1 + 1], gy[ix0:ix1 + 1, iy0:iy1 + 1]
            test_grid[ix0:ix1 + 1, iy0:iy1 + 1] &= obstacle_clearance(np.stack((px_g.ravel(), py_g.ravel()), -1), pack_obstacles([geom])).reshape(px_g.shape) >= clr_bfs

            if any(not test_grid[a] for a in anchors):
                continue
            visited = np.zeros_like(test_grid, bool)
            flood_fill(test_grid, anchors[0], visited)
            if not all(visited[a] for a in anchors[1:]):
                continue

            obs.append(geom)
            dst.append(geom)
            cur_grid, packed = test_grid, pack_obstacles(obs)

        return cur_grid

    def build(
        self, num_clutter_range: tuple[int, int], clutter_seed: int | None,
        *, block_doorways: bool = False, door_block_prob: float = 0.8, forced_block_door: int | None = None,
    ) -> Layout:
        self._build_shell()
        self._furnish()
        crng, doors = (np.random.default_rng(clutter_seed) if exists(clutter_seed) else self.rng), tuple(self.doors)
        brng = np.random.default_rng(int(clutter_seed) + 1_000_003 if exists(clutter_seed) else int(self.rng.integers(0, 2**31 - 1))) if block_doorways else self.rng
        blocked_doors, door_mask = _select_and_apply_door_blocks(
            self.rooms, self.pools, doors, brng,
            block_doorways = block_doorways, door_block_prob = door_block_prob, forced_block_door = forced_block_door,
        )
        return Layout(
            rooms = self.rooms, pools = self.pools, adj = PROC_ADJ, free_grid = self._populate_clutter(crng, num_clutter_range),
            doors = doors, blocked_doors = blocked_doors, door_mask = door_mask,
        )

# phase 1 command-conditioned bipedal walker

class LearnedCommandWalker(nn.Module):
    def __init__(self, ckpt_path: Path):
        super().__init__()
        ckpt = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
        self.obs_w, self.act_w = int(ckpt.get('obs_window', 6)), int(ckpt.get('action_window', 3))
        self.proprio_enc = NormedMLP(self.obs_w * DIM_PROPRIO + self.act_w * NUM_JOINTS, 256, 256, activation = nn.SiLU())
        self.cmd_enc = MLP(DIM_CMD, 64, 64, activation = nn.SiLU())
        self.head = NormedMLP(320, 256, 256, NUM_JOINTS, activation = nn.SiLU())
        self.load_state_dict(ckpt['actor'])
        self.eval()

        norm = ckpt['obs_normalizer']
        self.obs_mean = norm['mean'].float()
        std = (norm['m2'].float() / norm['count'].float().clamp_min(1.) + 1e-8).sqrt()
        self.obs_std = std.maximum(norm['min_std'].float()) if 'min_std' in norm else std
        self.cmd_scale = torch.tensor([VX_MAX, W_MAX], dtype = torch.float32)
        self.reset()

    def reset(self):
        self.obs_buf, self.act_buf = None, torch.zeros((self.act_w, NUM_JOINTS))

    @torch.no_grad()
    def step(self, proprio: np.ndarray, cmd: np.ndarray) -> np.ndarray:
        obs = rearrange((torch.from_numpy(proprio).float() - self.obs_mean) / self.obs_std, 'd -> 1 d')
        self.obs_buf = repeat(obs, '1 d -> w d', w = self.obs_w) if not exists(self.obs_buf) else torch.cat((self.obs_buf[1:], obs))
        hist = rearrange(safe_cat((self.obs_buf.reshape(-1), self.act_buf.reshape(-1))), 'd -> 1 d')
        cmd_norm = rearrange(torch.from_numpy(cmd).float() / self.cmd_scale, 'd -> 1 d')
        action = self.head(safe_cat((self.proprio_enc(hist), self.cmd_enc(cmd_norm)), dim = -1)).tanh()[0]
        self.act_buf = torch.cat((self.act_buf[1:], rearrange(action, 'd -> 1 d')))
        return action.numpy()

# mujoco environment & vectorized workers

SCENE_XML = """
<scene>
  <visual>
    <headlight diffuse="0.45 0.44 0.42" ambient="0.25 0.24 0.23" specular="0.06 0.06 0.06"/>
    <global azimuth="130" elevation="-52" fovy="45" offwidth="800" offheight="600"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.78 0.82 0.84" rgb2="0.68 0.72 0.74" width="64" height="64"/>
    <texture type="2d" name="fl_tex" builtin="checker" mark="edge" rgb1="0.22 0.24 0.27" rgb2="0.19 0.21 0.24" markrgb="0.29 0.31 0.35" width="256" height="256"/>
    <material name="fl_mat" texture="fl_tex" texuniform="true" texrepeat="3 3"/>
  </asset>
  <worldbody>
    <light pos="0 0 3.8" dir="0 0 -1" directional="true" diffuse="0.52 0.50 0.46"/>
    <light pos="-1.8 -1.4 2.5" dir="0.5 0.4 -1" directional="true" diffuse="0.22 0.22 0.24"/>
    <geom name="floor" type="plane" pos="0 0 0" size="0 0 0.05" material="fl_mat" contype="1" conaffinity="1"/>
    <geom name="park_floor" type="plane" pos="0 0 -5" size="0 0 0.05" contype="1" conaffinity="1" group="4"/>
    <geom name="goal_marker" type="cylinder" pos="0 0 -5" size="0.124 0.006" rgba="1 0.78 0.1 0.94" contype="0" conaffinity="0" group="1"/>
  </worldbody>
</scene>
"""

def geom_bounds(g: Geom):
    sx, sy, sz = g.size
    if g.shape == 'box':
        return g.size, math.sqrt(sx * sx + sy * sy + sz * sz), (sx, sy, sz)
    return (g.size, math.hypot(sx, sy), (sx, sx, sy)) if g.shape == 'cyl' else (g.size, sx, (sx, sx, sx))

def set_geom_bounds(model: mujoco.MjModel, gid: int, size, rbound: float, aabb):
    model.geom_size[gid], model.geom_rbound[gid], model.geom_aabb[gid] = size, rbound, [0., 0., 0., *aabb]
    bid = int(model.geom_bodyid[gid])
    if bid > 0 and model.body_bvhnum[bid] == 1 and int(model.body_bvhadr[bid]) >= 0:
        model.bvh_aabb[int(model.body_bvhadr[bid])] = [0., 0., 0., *aabb]

def build_apartment_model() -> tuple[mujoco.MjModel, dict, np.ndarray, np.ndarray]:
    add, dd = ET.SubElement, microduck_dir()
    root = ET.parse(str(dd / 'robot_groundcontact.xml')).getroot()
    if exists(comp := root.find('compiler')):
        comp.set('meshdir', str((dd / 'assets').resolve()))

    sc = ET.fromstring(SCENE_XML)
    root.append(sc.find('visual'))
    default(root.find('asset'), lambda: add(root, 'asset')).extend(sc.find('asset'))
    wb = root.find('worldbody')
    assert exists(wb)
    wb.extend(sc.find('worldbody'))

    pools = {}
    for key, cap, prefix, gtype, sz, mode, kw in POOL_SPECS:
        pools[key] = [f'{prefix}_{k}' for k in range(cap)]
        for k, nm in enumerate(pools[key]):
            attrs = dict(name = nm, type = gtype, size = sz, rgba = '0.7 0.7 0.7 1', group = kw.get('grp', '0'))
            if mode == 'static':
                attrs.update(pos = '0 0 -5', contype = '0', conaffinity = '0', **({'euler': '0 0 0.001'} if gtype == 'box' else {}))
                add(wb, 'geom', **attrs)
            elif mode == 'mocap':
                body = add(wb, 'body', name = f'{nm}_b', mocap = 'true', pos = '0 0 -5', quat = '1 0 0 0')
                add(body, 'geom', pos = '0 0 0', contype = '1', conaffinity = '1', **attrs)
            else:
                body = add(wb, 'body', name = f'{nm}_b', pos = f'{0.35 * k:.2f} -10 -4.94', quat = '1 0 0 0')
                add(body, 'freejoint', name = f'{nm}_j')
                add(body, 'geom', pos = '0 0 0', mass = kw['mass'], friction = kw['fric'], solref = '0.008 0.6', contype = '1', conaffinity = '1', **attrs)

    pitch = math.radians(-CAM_ELEV_DEG)
    xyaxes = f'0 -1 0 {math.sin(pitch):.6f} 0 {math.cos(pitch):.6f}'
    rig = add(wb, 'body', name = 'stereo_rig', mocap = 'true', pos = f'0 0 {CAM_HEIGHT:.4f}', quat = '1 0 0 0')
    for cam_name, dy in (('stereo_left', 0.5 * STEREO_BASELINE), ('stereo_right', -0.5 * STEREO_BASELINE)):
        add(rig, 'camera', name = cam_name, pos = f'{CAM_FWD_OFFSET:.4f} {dy:.4f} 0', xyaxes = xyaxes, fovy = f'{CAM_FOVY:.1f}')

    stand_el = ET.parse(str(dd / 'scene.xml')).find(".//key[@name='STAND']")
    home_qpos = np.fromstring(stand_el.attrib['qpos'], sep = ' ', dtype = np.float64)
    home_ctrl = np.fromstring(stand_el.attrib['ctrl'], sep = ' ', dtype = np.float64)

    with tempfile.NamedTemporaryFile(mode = 'w', suffix = '.xml', delete = True) as f:
        f.write(ET.tostring(root, encoding = 'unicode'))
        f.flush()
        model = mujoco.MjModel.from_xml_path(f.name)

    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1], model.actuator_biasprm[:, 2] = -model.actuator_gainprm[:, 0], -KV

    id_of = lambda obj, nm: mujoco.mj_name2id(model, obj, nm)
    pool_ids = {k: [id_of(mujoco.mjtObj.mjOBJ_GEOM, n) for n in ns] for k, ns in pools.items()}
    stereo_bid = id_of(mujoco.mjtObj.mjOBJ_BODY, 'stereo_rig')
    obs_gids = {g for k in COLLIDE_KEYS for g in pool_ids[k]}
    non_duck = {0, stereo_bid} | {int(model.geom_bodyid[g]) for g in obs_gids}
    pool_ids.update(
        stereo_rig_mid = int(model.body_mocapid[stereo_bid]),
        stereo_cams = (id_of(mujoco.mjtObj.mjOBJ_CAMERA, 'stereo_left'), id_of(mujoco.mjtObj.mjOBJ_CAMERA, 'stereo_right')),
        goal_marker = id_of(mujoco.mjtObj.mjOBJ_GEOM, 'goal_marker'),
        obs_gids = obs_gids,
        duck_bodies = {b for b in range(1, model.nbody) if b not in non_duck},
    )
    return model, pool_ids, home_qpos, home_ctrl

class MicroDuckApartmentEnv:
    def __init__(
        self, walker: LearnedCommandWalker, layout_seed: int = 10_000, layout_path: str | None = None, horizon: int = 110, seed: int = 0,
        *, block_doorways: bool = False, door_block_prob: float = 0.8, render_stereo: bool = True,
    ):
        self.walker, self.layout_seed, self.layout_path, self.horizon = walker, layout_seed, layout_path, horizon
        self.block_doorways, self.door_block_prob, self.render_stereo = block_doorways, door_block_prob, render_stereo
        self.rng = np.random.default_rng(seed)

        self.model, self.pool_ids, self.home_qpos, self.home_ctrl = build_apartment_model()
        self.data, self.vel_buf = mujoco.MjData(self.model), np.zeros(6, np.float64)
        self._ray_gid, self._ray_dist, self._multiray_has_normal = np.full(N_RAYS, -1, np.int32), np.full(N_RAYS, -1., np.float64), True
        self._clutter_qpos = self.data.qpos[len(self.home_qpos):].copy()

        self._stereo_opt, self._view_opt = mujoco.MjvOption(), mujoco.MjvOption()
        self._stereo_opt.geomgroup[1:5], self._view_opt.geomgroup[3:5] = 0, 0
        self._stereo_renderer = mujoco.Renderer(self.model, height = VISION_H, width = VISION_W) if render_stereo else None
        if exists(self._stereo_renderer):
            self._stereo_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self._stereo_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

        self.layout: Layout | None = None
        self._blocker_gids: dict[int, set[int]] = {}
        self.seen_blocked, self.step_count, self.kin = np.zeros(0, np.float32), 0, {}

    def close(self):
        close_renderer(self._stereo_renderer)
        self._stereo_renderer = None

    def apply_layout(self, lay: Layout) -> Layout:
        self.layout, self._blocker_gids = lay, {}
        for key in STATIC_KEYS:
            items = lay.pools[key]
            for i, gid in enumerate(self.pool_ids[key]):
                item, bid = items[i] if i < len(items) else None, int(self.model.geom_bodyid[gid])
                mid = int(self.model.body_mocapid[bid]) if bid > 0 else -1
                if exists(item):
                    pos, quat, (sz, rb, bb) = [item.cx, item.cy, item.cz], yaw_quat(item.yaw), geom_bounds(item)
                    # Keep group-4 collision envelopes opaque (alpha=1) so mj_multiRay hits them; group 4 is hidden in all renderers.
                    self.model.geom_rgba[gid] = (*item.rgba[:3], 1.) if int(self.model.geom_group[gid]) == 4 else item.rgba
                    if item.kind.startswith('door_blocker_'):
                        self._blocker_gids.setdefault(int(item.kind.rsplit('_', 1)[-1]), set()).add(gid)
                else:
                    pos, quat, sz, rb, bb = [0., 0., -5.], [1., 0., 0., 0.], (0.005,) * 3, 0.01, (0.005,) * 3
                if mid >= 0:
                    self.model.body_pos[bid], self.model.body_quat[bid] = pos, quat
                    self.data.mocap_pos[mid], self.data.mocap_quat[mid] = pos, quat
                else:
                    self.model.geom_sameframe[gid] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
                    self.model.geom_pos[gid], self.model.geom_quat[gid] = pos, quat
                set_geom_bounds(self.model, gid, sz, rb, bb)

        park_sz, slot = dict(clutter_boxes = (0.04, 0.04, 0.04), clutter_cyls = (0.04, 0.04, 0.), clutter_spheres = (0.04, 0., 0.)), 0
        for key in CLUTTER_KEYS:
            items = lay.pools[key]
            for i, gid in enumerate(self.pool_ids[key]):
                qadr = int(self.model.jnt_qposadr[int(self.model.body_jntadr[int(self.model.geom_bodyid[gid])])])
                if i < len(items):
                    it = items[i]
                    self.model.geom_rgba[gid], (sz, rb, bb) = it.rgba, geom_bounds(it)
                    q7 = [it.cx, it.cy, it.cz, *yaw_quat(it.yaw)]
                else:
                    sz, rb, bb, q7 = park_sz[key], 0.07, (0.04,) * 3, [0.35 * slot, -10., -4.96, 1., 0., 0., 0.]
                self.data.qpos[qadr:qadr + 7] = q7
                set_geom_bounds(self.model, gid, sz, rb, bb)
                slot += 1

        self._clutter_qpos = self.data.qpos[len(self.home_qpos):].copy()
        self.seen_blocked = np.zeros(len(lay.door_mask), np.float32)
        return lay

    def load_layout(self, clutter_seed: int | None = None, *, forced_block_door: int | None = None) -> Layout:
        return self.apply_layout(resolve_layout(
            self.layout_seed, self.layout_path, clutter_seed,
            block_doorways = self.block_doorways, door_block_prob = self.door_block_prob, forced_block_door = forced_block_door,
        ))

    def _update_seen_blocked(self):
        if not (exists(self.layout) and len(self.seen_blocked) and self.layout.blocked_doors):
            return
        blockable, hit_gid = self.layout.blockable_doors, np.array([-1], np.int32)
        for d in self.layout.blocked_doors:
            slot, gids = blockable.index(d), self._blocker_gids.get(d)
            if self.seen_blocked[slot] > 0.5 or not gids:
                continue
            door, du = self.layout.doors[d], 0.30 * self.layout.doors[d].width
            pts = np.array([[door.cx + o, door.cy, z] if door.axis == 'x' else [door.cx, door.cy + o, z] for o in (-du, 0., du) for z in (0.09, 0.17)], np.float64)
            for cid in self.pool_ids['stereo_cams']:
                cpos, rel = self.data.cam_xpos[cid], pts - self.data.cam_xpos[cid]
                dist, loc = np.linalg.norm(rel, axis = -1), rel @ self.data.cam_xmat[cid].reshape(3, 3)
                lz = -loc[:, 2]
                in_fov = (dist >= 0.08) & (dist <= DOOR_VIS_RANGE) & (lz > 0.06) & (np.abs(loc[:, 0]) <= lz * DOOR_VIS_FOV_TAN) & (np.abs(loc[:, 1]) <= lz * DOOR_VIS_FOV_TAN)
                hits = sum(
                    mujoco.mj_ray(self.model, self.data, cpos, rel[j] / dist[j], VIS_RAY_GROUPS, 1, TRUNK_BODY, hit_gid) >= 0. and int(hit_gid[0]) in gids
                    for j in np.flatnonzero(in_fov)
                )
                if hits >= 2:
                    self.seen_blocked[slot] = 1.
                    break

    def _lidar(self) -> np.ndarray:
        k = self.kin
        origin = np.array([k['x'], k['y'], 0.06], np.float64)
        dirs = np.stack((k['cy'] * RAY_COS - k['sy'] * RAY_SIN, k['sy'] * RAY_COS + k['cy'] * RAY_SIN, np.zeros_like(RAY_COS)), -1).ravel()
        args = (self.model, self.data, origin, dirs, RAY_GROUPS, 1, TRUNK_BODY, self._ray_gid, self._ray_dist)
        try:
            mujoco.mj_multiRay(*args, *((None,) if self._multiray_has_normal else ()), N_RAYS, LIDAR_MAX_RANGE)
        except TypeError:
            self._multiray_has_normal = False
            mujoco.mj_multiRay(*args, N_RAYS, LIDAR_MAX_RANGE)
        dist = np.where(self._ray_dist >= 0., self._ray_dist, LIDAR_MAX_RANGE)
        return np.clip((dist - ROBOT_RADIUS) / (LIDAR_MAX_RANGE - ROBOT_RADIUS), 0., 1.).astype(np.float32)

    def _observe(self):
        k = self.kin
        pose = np.array([k['x'], k['y'], k['cy'], k['sy']], np.float32)
        onboard = [
            k['x'] / POS_SCALE[0], k['y'] / POS_SCALE[1], k['cy'], k['sy'],
            k['lin_b'][0] / 0.25, k['lin_b'][1] / 0.25, float(k['ang_local'][2]) / 1.5, k['upright'], k['trunk_h'] / 0.12,
        ]
        obs = np.concatenate((onboard, self._lidar())).astype(np.float32)

        mid = self.pool_ids['stereo_rig_mid']
        self.data.mocap_pos[mid], self.data.mocap_quat[mid] = [k['x'], k['y'], CAM_HEIGHT], yaw_quat(math.atan2(k['sy'], k['cy']))
        mujoco.mj_kinematics(self.model, self.data)
        self._update_seen_blocked()
        if not exists(self._stereo_renderer):
            return obs, pose, np.zeros((0,), np.uint8)

        mujoco.mj_camlight(self.model, self.data)
        bind_gl_ctx(self._stereo_renderer)
        views = []
        for cam in ('stereo_left', 'stereo_right'):
            self._stereo_renderer.update_scene(self.data, camera = cam, scene_option = self._stereo_opt)
            views.append(self._stereo_renderer.render().transpose(2, 0, 1))
        return obs, pose, np.stack(views).astype(np.uint8, copy = True)

    def room_of(self, x: float, y: float) -> str:
        return next((rn for rn, box in self.layout.rooms.items() if in_box(x, y, box, 0.05)), next(iter(self.layout.rooms)))

    def sample_point_in_room(self, room_name: str, rng = None) -> np.ndarray:
        r, pts = default(rng, self.rng), self.layout.room_free_points[room_name]
        clear = pts[obstacle_clearance(pts, self.layout.packed) >= ROBOT_RADIUS + 0.065]
        pool = clear if len(clear) else pts
        return pool[int(r.integers(0, len(pool)))].copy()

    def sample_cross_room_pair(self, rng = None, start_room = None, goal_room = None, prefer_adj: float = 0.):
        r, rnames = default(rng, self.rng), list(self.layout.rooms)
        sr = default(start_room, lambda: rnames[int(r.integers(0, len(rnames)))])
        if exists(goal_room):
            gr = goal_room
        else:
            cand = self.layout.adj[sr] if (r.random() < prefer_adj and self.layout.adj.get(sr)) else ([n for n in rnames if n != sr] or [sr])
            gr = cand[int(r.integers(0, len(cand)))]
        return sr, self.sample_point_in_room(sr, r), gr, self.sample_point_in_room(gr, r)

    def reset(self, clutter_seed: int | None = None, start_xy = None, start_yaw: float | None = None, *, forced_block_door: int | None = None):
        self.load_layout(clutter_seed = default(clutter_seed, lambda: int(self.rng.integers(0, 2_000_000))), forced_block_door = forced_block_door)
        if not exists(start_xy) and self.block_doorways and self.layout.blocked_doors and self.rng.random() < 0.35:
            drooms = self.layout.doors[self.layout.blocked_doors[0]].rooms
            sr, gr = (drooms[0], drooms[1]) if self.rng.random() < 0.5 else (drooms[1], drooms[0])
            _, sample_start, _, goal = self.sample_cross_room_pair(self.rng, start_room = sr, goal_room = gr)
        else:
            _, sample_start, _, goal = self.sample_cross_room_pair(self.rng, prefer_adj = 0.50)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:len(self.home_qpos)], self.data.qpos[len(self.home_qpos):] = self.home_qpos, self._clutter_qpos
        self.data.qpos[:2] = default(start_xy, sample_start)
        self.data.qpos[3:7] = yaw_quat(float(default(start_yaw, lambda: float(self.rng.uniform(-math.pi, math.pi)))))
        self.data.qvel[:], self.data.ctrl[:], self.step_count = 0., self.home_ctrl, 0
        self.seen_blocked.fill(0.)
        mujoco.mj_forward(self.model, self.data)
        self.walker.reset()
        self.kin = trunk_kinematics(self.model, self.data, self.home_qpos, self.vel_buf)
        return (*self._observe(), goal)

    def _has_contact(self) -> bool:
        obs_gids, duck_bodies = self.pool_ids['obs_gids'], self.pool_ids['duck_bodies']
        return any(
            (int(c.geom1) in obs_gids and int(self.model.geom_bodyid[c.geom2]) in duck_bodies)
            or (int(c.geom2) in obs_gids and int(self.model.geom_bodyid[c.geom1]) in duck_bodies)
            for c in self.data.contact[:self.data.ncon]
        )

    def step(self, action_2d: np.ndarray, renderer = None, camera = None, frames = None, pip_stereo = None, render_stride: int = 5, fail_on_collision: bool = True):
        cmd = np.array([np.clip(0.5 * (float(action_2d[0]) + 1.) * VX_MAX, 0., VX_MAX), np.clip(float(action_2d[1]) * W_MAX, -W_MAX, W_MAX)], np.float32)
        fell, hit_obs, post_hit = False, False, 0
        for sub in range(LOW_STEPS_PER_HIGH):
            self.data.ctrl[:] = self.home_ctrl + ACTION_SCALE * self.walker.step(self.kin['proprio'], cmd).astype(np.float64)
            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(self.model, self.data)
                hit_obs = hit_obs or self._has_contact()
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                fell = True
                break
            self.kin = trunk_kinematics(self.model, self.data, self.home_qpos, self.vel_buf)
            if exists(renderer) and exists(frames) and divisible_by(sub, render_stride):
                bind_gl_ctx(renderer)
                renderer.update_scene(self.data, camera = camera, scene_option = self._view_opt)
                fr = renderer.render().copy()
                if exists(pip_stereo):
                    fr[10:86, 10:162] = 24
                    for v, x0 in enumerate((12, 88)):
                        fr[12:84, x0:x0 + 72] = np.repeat(np.repeat(pip_stereo[v].transpose(1, 2, 0), 3, 0), 3, 1)
                frames.append(fr)
            if self.kin['upright'] < 0.55 or self.kin['trunk_h'] < 0.065:
                fell = True
                break
            if hit_obs and fail_on_collision:
                post_hit += 1
                if not exists(frames) or post_hit >= 12:
                    break

        self.step_count += 1
        trunc = (self.step_count >= self.horizon) and not (fell or (hit_obs and fail_on_collision))
        return (*self._observe(), fell, trunc, hit_obs)

def _apt_worker(conn, ckpt_str: str, layout_seed: int, layout_path: str | None, horizon: int, seed: int, block_doorways: bool, door_block_prob: float, render_stereo: bool):
    torch.set_num_threads(1)
    env = MicroDuckApartmentEnv(
        LearnedCommandWalker(Path(ckpt_str)), layout_seed, layout_path, horizon, seed,
        block_doorways = block_doorways, door_block_prob = door_block_prob, render_stereo = render_stereo,
    )
    conn.send('ready')
    try:
        while (msg := conn.recv())[0] != 'close':
            cmd, payload = msg
            if cmd == 'reset':
                conn.send((*env.reset(), env.seen_blocked.copy(), env.layout.door_mask.copy()))
            elif cmd == 'step':
                conn.send((*env.step(payload[0], fail_on_collision = payload[1]), env.seen_blocked.copy()))
            else:
                conn.send(env.sample_cross_room_pair(start_room = env.room_of(env.kin['x'], env.kin['y']), prefer_adj = 0.60)[3])
    finally:
        env.close()
        conn.close()

class SubprocVecEnv:
    def __init__(
        self, ckpt: Path, layout_seed: int, layout_path: str | None, num_envs: int, horizon: int, seed: int,
        *, block_doorways: bool = False, door_block_prob: float = 0.8, render_stereo: bool = True,
    ):
        ctx, self.conns, self.procs = mp.get_context('spawn'), [], []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            args = (child, str(ckpt), layout_seed, layout_path, horizon, seed + 100 * i, block_doorways, door_block_prob, render_stereo)
            proc = ctx.Process(target = _apt_worker, args = args, daemon = True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)
            if render_stereo and i + 1 < num_envs:
                time.sleep(0.35)
        pending = list(self.conns)
        while pending:
            for conn in mp_conn.wait(pending):
                assert conn.recv() == 'ready'
                pending.remove(conn)

    def call(self, idx: int, cmd: str):
        self.conns[idx].send((cmd, None))
        return self.conns[idx].recv()

    def reset_all(self):
        for conn in self.conns:
            conn.send(('reset', None))
        return tuple(np.stack(x) for x in zip(*(conn.recv() for conn in self.conns)))

    def step(self, actions: np.ndarray, fail_on_collision: bool = True):
        for conn, act in zip(self.conns, actions):
            conn.send(('step', (act, fail_on_collision)))
        obs, poses, stereos, fells, truncs, hits, seens = zip(*(conn.recv() for conn in self.conns))
        return np.stack(obs), np.stack(poses), np.stack(stereos), np.asarray(fells, bool), np.asarray(truncs, bool), np.asarray(hits, bool), np.stack(seens)

    def close(self):
        for conn in self.conns:
            try:
                conn.send(('close', None))
                conn.close()
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout = 2.)

# models

def stereo_to_float(u8: Tensor, augment: bool = False) -> Tensor:
    x = u8.float() * (2. / 255.) - 1.
    if not augment:
        return x
    s = torch.empty((x.shape[0], 1, 1, 1, 1), device = x.device, dtype = x.dtype).uniform_(0.92, 1.08)
    t = torch.empty((x.shape[0], 1, 1, 1, 1), device = x.device, dtype = x.dtype).uniform_(-0.06, 0.06)
    return (x * s + t).clamp(-1., 1.)

class LidarDoorwayTeacher(nn.Module):
    """Training-only Stage 2A privileged teacher (onboard + lidar + topology embedding)."""
    def __init__(self, num_topos: int, dim_hidden: int = 256, depth: int = 5):
        super().__init__()
        self.num_topos, self.topo_emb = num_topos, nn.Embedding(num_topos, 32)
        self.net = NormedResidualMLP(DIM_CRITIC_AUG + DIM_EVENT + 32 + num_topos, dim_hidden, DIM_CMD, depth = depth)

    def forward(self, obs: Tensor, event: Tensor, topo_id: Tensor) -> Tensor:
        obs_aug = augment_critic_obs(obs) if obs.shape[-1] == DIM_CRITIC_OBS else obs
        t_idx = topo_id.long()
        return self.net(safe_cat((obs_aug, resolve_event(obs, event), self.topo_emb(t_idx), F.one_hot(t_idx, self.num_topos).to(obs.dtype)), dim = -1)).tanh()

class StereoVisionApartmentActor(nn.Module):
    def __init__(
        self, dim_state_in: int = DIM_ONBOARD, dim_event: int = DIM_EVENT, dim_hidden: int = 256, num_views: int = VISION_VIEWS,
        *, recurrent: bool = False, dim_mem: int = 128, num_doors: int = 0, dim_vis: int = 32, depth_vis: int = 2, res_head: bool = False,
    ):
        super().__init__()
        self.dim_state_in, self.recurrent, self.dim_mem, self.num_doors = dim_state_in, recurrent, dim_mem, num_doors
        self.num_topos = (num_doors + 1) if (recurrent and num_doors > 0) else 0
        self.vision = VisionSimba(
            dim = dim_vis, channels = VISION_C, dim_out = 64, depth = depth_vis, expansion_factor = 2., dim_proj = 16,
            image_size = (VISION_H, VISION_W), downsample_factor = 4, coord_conv = True,
            num_views = num_views, share_params = True, view_embed_mode = 'add', combine_views = 'concat',
        )
        self.vis_norm = nn.RMSNorm(self.vision.dim_out)
        self.state_enc = nn.Sequential(nn.Linear(dim_state_in + dim_event + self.num_topos, 128), nn.SiLU(), nn.RMSNorm(128))
        if recurrent:
            self.mem_in = nn.Sequential(nn.Linear(self.vision.dim_out + DIM_POSE, dim_mem), nn.SiLU(), nn.RMSNorm(dim_mem))
            self.gru, self.mem_norm = nn.GRU(dim_mem, dim_mem, batch_first = True), nn.RMSNorm(dim_mem)
            self.topo_belief_head = nn.Linear(dim_mem, self.num_topos) if self.num_topos > 0 else None
            net_in = self.vision.dim_out + dim_mem + self.num_topos + 128
            self.net = NormedResidualMLP(net_in, dim_hidden, DIM_CMD, depth = 5) if res_head else MLP(net_in, dim_hidden, dim_hidden, dim_hidden, DIM_CMD, activation = nn.SiLU())
        else:
            self.mem_in = self.gru = self.mem_norm = self.topo_belief_head = None
            self.net = MLP(self.vision.dim_out + 128, dim_hidden, dim_hidden, DIM_CMD, activation = nn.SiLU())

    @classmethod
    def from_checkpoint(cls, saved: dict, device: torch.device) -> StereoVisionApartmentActor:
        actor = cls(
            num_views = int(saved.get('vision_views', VISION_VIEWS)), recurrent = bool(saved.get('recurrent', False)),
            dim_mem = int(saved.get('dim_mem', 128)), num_doors = int(saved.get('num_doors', 0)),
            dim_vis = int(saved.get('dim_vis', 32)), depth_vis = int(saved.get('depth_vis', 2)), res_head = bool(saved.get('res_head', False)),
        ).to(device)
        actor.load_state_dict(saved['actor'])
        return actor

    def act_from_features(self, state_onboard: Tensor, vis: Tensor, event: Tensor, mem: Tensor | None = None, topo_probs: Tensor | None = None) -> Tensor:
        ev = resolve_event(state_onboard, event)
        st = self.state_enc(safe_cat((state_onboard, ev, topo_probs) if (self.recurrent and exists(topo_probs)) else (state_onboard, ev), dim = -1))
        parts = (vis, mem, topo_probs, st) if self.recurrent else (vis, st)
        return self.net(safe_cat(tuple(p for p in parts if exists(p)), dim = -1)).tanh()

    def encode_sequence(self, pose_seq: Tensor, stereo_valid: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        vis_flat = self.vis_norm(self.vision(stereo_valid))
        vis_seq = vis_flat.new_zeros((*valid_mask.shape, self.vision.dim_out))
        vis_seq[valid_mask] = vis_flat
        mem_seq = self.mem_norm(self.gru(self.mem_in(safe_cat((vis_seq, pose_seq), dim = -1)))[0])
        return vis_flat, vis_seq, mem_seq, self.topo_belief_head(mem_seq) if exists(self.topo_belief_head) else None

    def step_recurrent(self, state_onboard: Tensor, stereo_rgb: Tensor, event: Tensor, h_prev: Tensor | None = None) -> tuple[Tensor, Tensor | None, Tensor | None]:
        vis = self.vis_norm(self.vision(stereo_rgb))
        if not self.recurrent:
            return self.act_from_features(state_onboard, vis, event), None, None
        mem_out, h_next = self.gru(rearrange(self.mem_in(safe_cat((vis, state_onboard[..., :DIM_POSE]), dim = -1)), 'b d -> b 1 d'), h_prev)
        mem = self.mem_norm(mem_out[:, 0])
        topo_probs = self.topo_belief_head(mem).softmax(dim = -1) if exists(self.topo_belief_head) else None
        return self.act_from_features(state_onboard, vis, event, mem, topo_probs), h_next, topo_probs

    def forward(self, state_onboard: Tensor, stereo_rgb: Tensor, event: Tensor, h_prev: Tensor | None = None) -> Tensor:
        return self.step_recurrent(state_onboard, stereo_rgb, event, h_prev = h_prev)[0]

class TwinSurvivalCritic(nn.Module):
    def __init__(self, dim_state: int = DIM_CRITIC_OBS, dim_action: int = DIM_CMD, dim_act_embed: int = 64, dim_hidden: int = 192, depth: int = 2):
        super().__init__()
        self.action_encs = nn.ModuleList([MLP(dim_action, dim_act_embed, dim_act_embed, activation = nn.SiLU()) for _ in range(2)])
        self.predictors = nn.ModuleList([SurvivalPredictor(dim_state + dim_act_embed, dim_hidden = dim_hidden, depth = depth) for _ in range(2)])

    def logits(self, state: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        return tuple(p(safe_cat((state, enc(action)), dim = -1)) for enc, p in zip(self.action_encs, self.predictors))

    def min_prob(self, state: Tensor, action: Tensor) -> Tensor:
        l1, l2 = self.logits(state, action)
        return torch.minimum(l1.sigmoid(), l2.sigmoid())

    def loss(self, state: Tensor, action: Tensor, targets) -> Tensor:
        return sum(survival_bce_loss(l, targets.survival_target, weight = targets.survival_weight) for l in self.logits(state, action))

# evaluation & visualization

@torch.no_grad()
def save_distance_map(crls: nn.ModuleList | LatentRolloutContrastiveRL, env: MicroDuckApartmentEnv, device: torch.device, out_path: Path, title: str):
    styles = dict(outer_wall = ('#362e28', 5), wall = ('#55493f', 2), furniture = ('#8b6f56', 3), clutter = ('#d95f36', 4))
    crl_list = crls if isinstance(crls, nn.ModuleList) else nn.ModuleList([crls])
    if env.block_doorways and len(crl_list) > 1:
        base_lay = env.load_layout(clutter_seed = 999_001, forced_block_door = -1)
        blk = base_lay.blockable_doors
        panels = [
            (base_lay.doors[blk[s]].rooms[1], fd, tk, f'{title} -> {base_lay.doors[blk[s]].rooms[1].upper()} ({lbl})')
            for s in (0, min(3, len(blk) - 1)) for fd, tk, lbl in ((-1, 0, 'OPEN'), (blk[s], s + 1, f'D{blk[s]} BLOCKED'))
        ]
    else:
        base_lay = env.load_layout(clutter_seed = 999_001)
        pref = [r for r in ('bathroom', 'closet', 'kitchen', 'living') if r in base_lay.rooms]
        panels = [(gr, None, 0, f'{title} -> {gr.upper()}') for gr in (pref + [r for r in base_lay.rooms if r not in pref])[:4]]

    fig, axes = plt.subplots(2, 2, figsize = (12., 7.2), dpi = 130)
    for ax, (gr, fdoor, topo_k, ptitle) in zip(axes.flat, panels):
        crl_k = crl_list[min(topo_k, len(crl_list) - 1)]
        lay = env.load_layout(clutter_seed = 999_001, forced_block_door = fdoor) if exists(fdoor) else base_lay
        goal_xy = room_center(lay.rooms[gr])
        with temp_eval(crl_k):
            enc_g = lambda xy: crl_k.encode_goal(goal_fourier(norm_xy(xy)) if crl_k.dim_goal > 2 else norm_xy(xy))
            z_pts = enc_g(cast_tensor(lay.free_points, device = device))
            dists = crl_k._pair_distance(z_pts, enc_g(cast_tensor(goal_xy[None], device = device)).expand_as(z_pts)).cpu().numpy()

        ax.set_facecolor('#d4d8da')
        for g in lay.obstacles:
            fc, z = ('#e63946', 6) if g.kind.startswith('door_blocker_') else styles.get(g.kind, ('#55493f', 2))
            if g.shape != 'box':
                patch = patches.Circle((g.cx, g.cy), g.size[0], facecolor = fc, edgecolor = '#222', lw = 0.5, zorder = z)
            else:
                sx, sy, c, s = g.size[0], g.size[1], math.cos(g.yaw), math.sin(g.yaw)
                verts = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) @ np.array([[c, s], [-s, c]]) + [g.cx, g.cy]
                patch = patches.Polygon(verts, closed = True, facecolor = fc, edgecolor = '#222', lw = 0.5, zorder = z)
            ax.add_patch(patch)
        ax.scatter(lay.free_points[:, 0], lay.free_points[:, 1], c = dists, cmap = 'viridis_r', s = 14, alpha = 0.85, zorder = 1)
        ax.scatter([goal_xy[0]], [goal_xy[1]], c = '#1db954', edgecolors = '#111', s = 80, marker = '*', zorder = 7)
        ax.set(xlim = (-HALF_W - 0.08, HALF_W + 0.08), ylim = (-HALF_H - 0.08, HALF_H + 0.08), aspect = 'equal', xticks = [], yticks = [], title = ptitle)
    for ax in axes.flat[len(panels):]:
        ax.axis('off')
    plt.tight_layout()
    out_path.parent.mkdir(parents = True, exist_ok = True)
    plt.savefig(str(out_path), bbox_inches = 'tight')
    plt.close()

@torch.no_grad()
def eval_episode(
    env: MicroDuckApartmentEnv, actor: StereoVisionApartmentActor | LidarDoorwayTeacher, device: torch.device,
    ep: dict, max_steps: int, *, render: bool = False, forced_block_door: int | None = None, blind_stereo: bool = False,
) -> dict:
    goal_xy = ep['goal_xy']
    obs, pose, stereo, _ = env.reset(clutter_seed = ep['cseed'], start_xy = ep['start_xy'], start_yaw = ep['start_yaw'], forced_block_door = forced_block_door)
    renderer, cam = mujoco.Renderer(env.model, height = 540, width = 720) if render else None, mujoco.MjvCamera()
    cam.type, cam.distance, cam.azimuth, cam.elevation, cam.lookat[:] = mujoco.mjtCamera.mjCAMERA_FREE, 5.10, 128., -54., [0.05, 0., 0.05]
    env.model.geom_pos[env.pool_ids['goal_marker']] = [float(goal_xy[0]), float(goal_xy[1]), 0.008] if render else [0., 0., -5.]

    is_teacher = isinstance(actor, LidarDoorwayTeacher)
    num_doors = (actor.num_topos - 1) if is_teacher else actor.num_doors
    frames, dwell, fell, collided, reached, first_reach, h_state = [], 0, False, False, False, max_steps, None
    goal_t = cast_tensor(goal_xy, device = device)[None]
    max_door_prob = np.zeros(num_doors, np.float32) if num_doors > 0 else None

    for st in range(1, max_steps + 1):
        ev = world_goal_to_event(cast_tensor(pose, device = device)[None], goal_t)
        if is_teacher:
            act_t = actor(cast_tensor(obs, device = device)[None], ev, torch.tensor([door_mask_to_topo_id(env.seen_blocked)], dtype = torch.long, device = device))
            if exists(max_door_prob) and len(env.seen_blocked):
                max_door_prob = np.maximum(max_door_prob, env.seen_blocked)
        else:
            stereo_f = stereo_to_float(cast_tensor(stereo, dtype = torch.uint8, device = device)[None])
            act_t, h_state, topo_p = actor.step_recurrent(
                cast_tensor(obs[:actor.dim_state_in], device = device)[None],
                torch.zeros_like(stereo_f) if blind_stereo else stereo_f, ev, h_prev = h_state,
            )
            if exists(topo_p) and exists(max_door_prob):
                max_door_prob = np.maximum(max_door_prob, topo_p[0, 1:].cpu().numpy())

        obs, pose, stereo, term, _, hit = env.step(
            act_t[0].cpu().numpy(), renderer = renderer, camera = cam,
            frames = frames if render else None, pip_stereo = stereo if (render and stereo.ndim == 4) else None, fail_on_collision = True,
        )
        if hit or term:
            collided, fell = hit, (term and not hit)
            break
        if float(np.linalg.norm(pose[:2] - goal_xy)) <= GOAL_RADIUS:
            first_reach, reached, dwell = (st if not reached else first_reach), True, dwell + 1
            if dwell >= 6:
                break

    if exists(renderer):
        close_renderer(renderer)
        bind_gl_ctx(env._stereo_renderer)
    return dict(
        **ep, reached = reached, first_reach = first_reach, dist = float(np.linalg.norm(pose[:2] - goal_xy)),
        fell = fell, collided = collided, frames = frames, max_door_prob = max_door_prob,
    )

def door_route_pairs(lay: Layout) -> list[tuple[str, str, int]]:
    return [(a, b, d) for d in lay.blockable_doors for r0, r1 in (lay.doors[d].rooms,) for a, b in ((r0, r1), (r1, r0))]

def ep_door_prob(r: dict) -> float:
    return float(r['max_door_prob'][r['slot']]) if (exists(r['max_door_prob']) and r.get('slot', -1) >= 0) else 0.

def ep_stats(xs: list[dict], max_steps: int) -> dict:
    ok_st = [r['first_reach'] for r in xs if r['reached']]
    return dict(
        reach = 100. * float(np.mean([r['reached'] for r in xs])),
        steps = float(np.mean(ok_st)) if ok_st else float(max_steps),
        col = 100. * float(np.mean([r['collided'] for r in xs])),
        det = 100. * float(np.mean([ep_door_prob(r) > 0.5 for r in xs])) if (xs and exists(xs[0]['max_door_prob'])) else 0.,
    )

def render_episodes(env: MicroDuckApartmentEnv, actor, device: torch.device, items: list[tuple[dict, int | None]], max_steps: int, out_path: Path):
    frames = [f for r, fd in items for f in eval_episode(env, actor, device, r, max_steps, render = True, forced_block_door = fd)['frames']]
    if frames:
        out_path.parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(str(out_path), frames, fps = 20, codec = 'libx264', quality = 8, macro_block_size = 1)

@torch.no_grad()
def eval_paired_doorways(
    env: MicroDuckApartmentEnv, actor, device: torch.device,
    *, num_pairs: int = 8, max_steps: int = 200, video_dir: Path | None = None, video_tag: str | None = None, run_blind_ablation: bool = False,
) -> dict:
    erng = np.random.default_rng(88_888)
    base_lay = env.load_layout(clutter_seed = 600_000, forced_block_door = -1)
    blockable, open_res, blk_res, blind_res = base_lay.blockable_doors, [], [], []

    with temp_eval(actor):
        for i, (sr, gr, d) in enumerate(door_route_pairs(base_lay)[:num_pairs]):
            cseed, slot = 600_000 + i * 193, blockable.index(d)
            lay_open, lay_blk = env.load_layout(clutter_seed = cseed, forced_block_door = -1), env.load_layout(clutter_seed = cseed, forced_block_door = d)
            def sample_clear_both(rn: str) -> np.ndarray:
                pts = lay_blk.room_free_points[rn]
                clr = np.minimum(obstacle_clearance(pts, lay_blk.packed), obstacle_clearance(pts, lay_open.packed))
                pool = next((pts[clr >= ROBOT_RADIUS + pad] for pad in (0.08, 0.04) if (clr >= ROBOT_RADIUS + pad).any()), pts)
                return pool[int(erng.integers(0, len(pool)))].copy()

            ep = dict(
                route = f'{sr}->{gr} (D{d})', door = d, slot = slot, cseed = cseed,
                start_xy = sample_clear_both(sr), goal_xy = sample_clear_both(gr), start_yaw = float(erng.uniform(-math.pi, math.pi)),
            )
            open_res.append(eval_episode(env, actor, device, ep, max_steps, forced_block_door = -1))
            blk_res.append(eval_episode(env, actor, device, ep, max_steps, forced_block_door = d))
            if run_blind_ablation and not isinstance(actor, LidarDoorwayTeacher):
                blind_res.append(eval_episode(env, actor, device, ep, max_steps, forced_block_door = d, blind_stereo = True))

        if exists(video_dir):
            zipped = list(zip(open_res, blk_res))
            picks = [(o, b) for o, b in zipped if o['reached'] and b['reached']][:3] or [(o, b) for o, b in zipped if b['reached']][:2] or zipped[:2]
            pfx = f'{video_tag}_' if exists(video_tag) else ''
            render_episodes(env, actor, device, [(r, fd) for o, b in picks for r, fd in ((o, -1), (b, b['door']))], max_steps, video_dir / f'{pfx}paired_open_vs_blocked.mp4')

    out = dict(
        open = ep_stats(open_res, max_steps), blk = ep_stats(blk_res, max_steps),
        pairs = [(o['route'], o['reached'], o['first_reach'], ep_door_prob(o), b['reached'], b['first_reach'], b['collided'], ep_door_prob(b)) for o, b in zip(open_res, blk_res)],
    )
    if blind_res:
        out['blind'] = ep_stats(blind_res, max_steps)
    return out

@torch.no_grad()
def eval_policy(
    env: MicroDuckApartmentEnv, actor, device: torch.device,
    *, num_routes: int = 12, max_steps: int = 140, video_dir: Path | None = None, video_tag: str | None = None, run_blind_ablation: bool = False,
) -> dict:
    erng, results = np.random.default_rng(77_777), []
    with temp_eval(actor):
        if env.block_doorways:
            base_lay = env.load_layout(clutter_seed = 500_000, forced_block_door = -1)
            blockable = base_lay.blockable_doors
            extra = [(a, b, d) for r0, r1, d in (('bathroom', 'living', 1), ('closet', 'kitchen', 2), ('bathroom', 'closet', 3), ('living', 'bedroom', 0)) for a, b in ((r0, r1), (r1, r0))]
            specs = door_route_pairs(base_lay) + [p for p in extra if p[0] in base_lay.rooms and p[1] in base_lay.rooms and p[2] in blockable]

        for i in range(num_routes):
            cseed = 500_000 + i * 137
            if env.block_doorways:
                sr, gr, d = specs[i % len(specs)]
                env.load_layout(clutter_seed = cseed, forced_block_door = d)
                slot = blockable.index(d)
            else:
                rnames = list(env.load_layout(clutter_seed = cseed).rooms)
                sr = rnames[i % len(rnames)]
                others = [r for r in rnames if r != sr] or [sr]
                gr, d, slot = others[int(erng.integers(0, len(others)))], None, -1

            _, s_xy, _, g_xy = env.sample_cross_room_pair(erng, start_room = sr, goal_room = gr)
            ep = dict(
                route = f'{sr}->{gr} [D{d}]' if exists(d) else f'{sr}->{gr}', door = d, slot = slot,
                cseed = cseed, start_xy = s_xy, start_yaw = float(erng.uniform(-math.pi, math.pi)), goal_xy = g_xy,
            )
            results.append(eval_episode(env, actor, device, ep, max_steps, forced_block_door = d))

        if exists(video_dir):
            pfx, n_clips = (f'{video_tag}_', 2) if exists(video_tag) else ('', 3)
            names = ('blocked_detour_successes.mp4', 'blocked_detour_failures.mp4') if env.block_doorways else ('cross_room_successes.mp4', 'cross_room_failures.mp4')
            for cases, fname in (([r for r in results if r['reached']][:n_clips], names[0]), ([r for r in results if not r['reached']][:n_clips], names[1])):
                render_episodes(env, actor, device, [(r, r['door']) for r in cases], max_steps, video_dir / f'{pfx}{fname}')

    out = dict(
        **ep_stats(results, max_steps),
        dist = float(np.mean([r['dist'] for r in results])),
        falls = 100. * float(np.mean([r['fell'] for r in results])),
        summary = [(r['route'], r['reached'], r['collided'], r['fell']) for r in results],
    )
    if env.block_doorways:
        out['paired'] = eval_paired_doorways(
            env, actor, device, num_pairs = 4 if exists(video_tag) else 8, max_steps = max_steps,
            video_dir = video_dir, video_tag = video_tag, run_blind_ablation = run_blind_ablation,
        )
    return out

def print_eval_report(header: str, res: dict, *, blocked: bool, show_routes: bool = True):
    det_s = f' det={res["det"]:.1f}%' if blocked else ''
    print(f'\n[{header}] reach={res["reach"]:.1f}% ({res["steps"]:.1f}st){det_s} col={res["col"]:.1f}% falls={res["falls"]:.1f}%', flush = True)
    if show_routes:
        ok_lbl, w = ('ZERO-COL DETOUR OK', 26) if blocked else ('ZERO-COL OK', 22)
        for route, ok, collided, fell in res['summary']:
            print(f'    {route:{w}s}: {ok_lbl if ok else ("COLLIDED" if collided else ("FELL" if fell else "TIMEOUT"))}', flush = True)
    if not blocked:
        return
    p = res['paired']
    o, b = p['open'], p['blk']
    print(f'\n[Paired Open vs Blocked A/B + Vision Ablation ({len(p["pairs"])} routes)]', flush = True)
    print(f'    OPEN      : reach={o["reach"]:5.1f}% ({o["steps"]:4.1f}st) col={o["col"]:4.1f}% false_pos={o["det"]:4.1f}%', flush = True)
    print(f'    BLOCKED   : reach={b["reach"]:5.1f}% ({b["steps"]:4.1f}st) col={b["col"]:4.1f}% detected={b["det"]:4.1f}%', flush = True)
    if 'blind' in p:
        bl = p['blind']
        print(f'    BLIND-BLK : reach={bl["reach"]:5.1f}% col={bl["col"]:4.1f}% detected={bl["det"]:4.1f}%', flush = True)
    for route, o_ok, o_st, o_p, b_ok, b_st, b_col, b_p in p['pairs']:
        b_tag = 'OK' if b_ok else ('COL' if b_col else 'TO')
        print(f'    {route:26s} | OPEN: {"OK" if o_ok else "FAIL":4s} ({o_st:3d}st, p={o_p:.2f}) | BLK: {b_tag:4s} ({b_st:3d}st, p={b_p:.2f})', flush = True)

# training - Hyperbolic Geodesic Latent-Rollout Safe-CRL + Stereo VisionSimba

def sample_t(max_excl: Tensor, q: int) -> Tensor:
    return (torch.rand((max_excl.shape[0], q), device = max_excl.device) * rearrange(max_excl.float(), 'b -> b 1')).floor().long()

def sample_future_t(t_idx: Tensor, max_t: Tensor, gamma: float) -> Tensor:
    return (t_idx + sample_truncated_geometric((max_t - t_idx).clamp(min = 1), gamma, device = t_idx.device)).clamp(max = max_t)

def first_hit_steps(hit_b: Tensor, lens: Tensor, t_idx: Tensor) -> tuple[Tensor, Tensor]:
    steps = torch.arange(hit_b.shape[1], device = hit_b.device)
    fut_hit = rearrange(hit_b & (rearrange(steps, 't -> 1 t') < rearrange(lens, 'b -> b 1')), 'b t -> b 1 t') & (rearrange(steps, 't -> 1 1 t') >= rearrange(t_idx, 'b q -> b q 1'))
    has_hit, rem = fut_hit.any(dim = -1), (rearrange(lens, 'b -> b 1') - t_idx).clamp(min = 1)
    return torch.where(has_hit, fut_hit.long().argmax(dim = -1) - t_idx + 1, rem).clamp(min = 1), has_hit

def surv_targets(steps: Tensor, failed: Tensor, discount: float):
    return calc_survival_targets(steps.reshape(-1), failed = failed.reshape(-1), discount = discount, truncated = (~failed).reshape(-1), censor_truncated = True)

def any_fail_targets(hit_b: Tensor, fell_b: Tensor, lens: Tensor, t_idx: Tensor, discount: float):
    col_st, has_hit = first_hit_steps(hit_b, lens, t_idx)
    rem, fell_q = (rearrange(lens, 'b -> b 1') - t_idx).clamp(min = 1), repeat(fell_b, 'b -> b q', q = t_idx.shape[1])
    return surv_targets(torch.where(has_hit & fell_q, torch.minimum(col_st, rem), torch.where(has_hit, col_st, rem)), has_hit | fell_q, discount)

def door_mask_to_topo_id(dm: np.ndarray) -> int:
    return (int(dm.argmax()) + 1) if (len(dm) > 0 and float(dm.max()) > 0.5) else 0

def seen_to_topo_id(seen: Tensor) -> Tensor:
    return torch.where(seen.max(dim = -1).values > 0.5, seen.argmax(dim = -1) + 1, torch.zeros(seen.shape[:-1], dtype = torch.long, device = seen.device))

def gather_valid(x: Tensor, b_idx: Tensor, t_idx: Tensor, valid: Tensor) -> Tensor:
    return rearrange(x[b_idx, t_idx], 'b q d -> (b q) d')[valid]

def make_replay_buffer(horizon: int, max_episodes: int, *, stereo: bool = False, num_doors: int = 0) -> ReplayBuffer:
    fields = dict(obs = ('float', DIM_CRITIC_OBS), pose = ('float', DIM_POSE), action = ('float', DIM_CMD), cmd_goal = ('float', 2), hit_obs = 'bool')
    if stereo:
        fields['stereo'] = ('uint8', VISION_SHAPE)
    if num_doors > 0:
        fields['seen_blocked'] = ('float', num_doors)
    return ReplayBuffer(None, max_episodes = max_episodes, max_timesteps = horizon + 1, circular = True, fields = fields, meta_fields = dict(fell = 'bool', collided = 'bool'))

def mean_episode_len(buffers: list[ReplayBuffer]) -> float:
    lens = [float(b.episode_lens[:b.num_episodes].mean()) - 1. for b in buffers if b.num_episodes > 0]
    return float(np.mean(lens)) if lens else 0.

def fetch_episodes(buffer: ReplayBuffer, n_ep: int, extra: tuple[str, ...], device: torch.device):
    batch = next(iter(buffer.dataloader(batch_size = n_ep, to_named_tuple = ('obs', 'pose', 'fell', 'collided', '_lens', *extra), shuffle = True)))
    obs_b, pose_b, fell_b, col_b, lens = tree_map_tensor_to_device((batch.obs, batch.pose, batch.fell, batch.collided, (batch.lens - 1).long().clamp(min = 1)), device)
    return batch, obs_b, pose_b[..., :2], fell_b, lens, torch.where(col_b | fell_b, (lens - 1).clamp(min = 1), lens)

def fetch_multi(picks: list[tuple[int, ReplayBuffer, int]], extra: tuple[str, ...], device: torch.device) -> dict:
    cols = {k: [] for k in ('obs', 'pos', 'cmd_goal', 'lens', 'safe_max', 'topo', *extra)}
    for k, buf, n_ep in picks:
        batch, ob, po, _, ln, sm = fetch_episodes(buf, n_ep, ('cmd_goal', *extra), device)
        vals = dict(obs = ob, pos = po, cmd_goal = batch.cmd_goal[:, :-1].to(device), lens = ln, safe_max = sm)
        vals['topo'] = torch.full((ob.shape[0],), k, dtype = torch.long, device = device)
        for name, val in vals.items():
            cols[name].append(val)
        for name in extra:
            val = getattr(batch, name)
            cols[name].append(val if name == 'stereo' else val.to(device))
    def cat_t(xs: list[Tensor]) -> Tensor:
        tmax = max(x.shape[1] for x in xs)
        return torch.cat([x if x.shape[1] == tmax else F.pad(x, (0,) * (2 * (x.ndim - 2)) + (0, tmax - x.shape[1])) for x in xs], dim = 0)
    return {k: (torch.cat(v) if k in ('lens', 'safe_max', 'topo') else cat_t(v)) for k, v in cols.items()}

def sample_goal_batch(pos: Tensor, cmd_goal: Tensor, lens: Tensor, safe_max: Tensor, q: int, gamma: float, *, fut_p: float, cmd_p: float, rand_p: float):
    b_sz, dev = pos.shape[0], pos.device
    b_idx = repeat(torch.arange(b_sz, device = dev), 'b -> b q', q = q)
    t_idx = sample_t(lens, q).clamp(max = rearrange(lens - 1, 'b -> b 1'))
    fut_g = pos[b_idx, sample_future_t(t_idx, rearrange(safe_max, 'b -> b 1'), gamma)]
    stay_g, coin = pos[b_idx, t_idx], torch.rand((b_sz, q), device = dev)
    rand_g = torch.where(rearrange(coin < rand_p, 'b q -> b q 1'), fut_g.roll(1, dims = 0), stay_g)
    goal = torch.where(rearrange(coin < fut_p, 'b q -> b q 1'), fut_g, torch.where(rearrange(coin < cmd_p, 'b q -> b q 1'), cmd_goal[b_idx, t_idx], rand_g))
    return b_idx, t_idx, goal, ~(((goal - stay_g).norm(dim = -1) <= GOAL_RADIUS) & (coin < rand_p)).reshape(-1)

class RolloutState:
    def __init__(
        self, vec_env: SubprocVecEnv, num_envs: int, horizon: int, rng: np.random.Generator, device: torch.device,
        *, num_doors: int = 0, collect_steps: int | None = None, store_stereo: bool = True,
    ):
        self.vec_env, self.num_envs, self.horizon, self.rng, self.device = vec_env, num_envs, horizon, rng, device
        self.collect_steps, self.num_doors, self.store_stereo = default(collect_steps, horizon), num_doors, store_stereo
        self.since_goal_limit, self.halo_thresh = (160 if num_doors > 0 else 55), 0.045 / (LIDAR_MAX_RANGE - ROBOT_RADIUS)
        self.obs, self.pose, self.stereo, self.ep_goals, self.seen_blocked, self.door_mask = vec_env.reset_all()
        self.bufs = [self._new_buf(i) for i in range(num_envs)]
        self.stay_cnt, self.since_goal, self.seg_left = np.zeros(num_envs, np.int64), np.zeros(num_envs, np.int64), np.zeros(num_envs, np.int64)
        self.seg_act, self.ou_noise = np.zeros((num_envs, DIM_CMD), np.float32), np.zeros((num_envs, DIM_CMD), np.float32)
        self.use_teacher, self.use_epistemic, self.actor_h = np.ones(num_envs, bool), np.zeros(num_envs, bool), None

    def _new_buf(self, i: int) -> dict:
        return dict(
            o = [self.obs[i].copy()], p = [self.pose[i].copy()], a = [], g = [], h = [],
            s = [self.stereo[i].copy()] if self.store_stereo else [],
            sb = [self.seen_blocked[i].copy()] if self.num_doors > 0 else [], dm = self.door_mask[i].copy(),
        )

    @torch.no_grad()
    def _select_actions(self, actor, teacher, noise_std: float, eps_rand: float) -> np.ndarray:
        goal_n, t_acts, s_acts = norm_xy(cast_tensor(self.ep_goals, device = self.device)), None, None
        if exists(teacher) and self.use_teacher.any():
            src_dm = np.where(self.use_epistemic[:, None], self.seen_blocked, self.door_mask)
            topo_ids = cast_tensor([door_mask_to_topo_id(dm) for dm in src_dm], dtype = torch.long, device = self.device)
            t_acts = teacher(cast_tensor(self.obs, device = self.device), goal_n, topo_ids).cpu().numpy()
        if exists(actor) and (not exists(teacher) or (~self.use_teacher).any()):
            stereo_f = stereo_to_float(cast_tensor(self.stereo, dtype = torch.uint8, device = self.device))
            acts_t, self.actor_h, _ = actor.step_recurrent(cast_tensor(self.obs[:, :DIM_ONBOARD], device = self.device), stereo_f, goal_n, h_prev = self.actor_h)
            s_acts = acts_t.cpu().numpy()
        acts = np.where(self.use_teacher[:, None], t_acts, s_acts) if (exists(t_acts) and exists(s_acts)) else default(t_acts, s_acts)
        self.ou_noise = 0.7 * self.ou_noise + self.rng.normal(0., noise_std, acts.shape).astype(np.float32)
        acts = np.clip(acts + self.ou_noise, -1., 1.)
        rm = self.rng.random(self.num_envs) < eps_rand
        acts[rm] = self.seg_act[rm]
        return acts

    def _flush_episode(self, i: int, buffers: list[ReplayBuffer], fell: bool, term_col: bool, teacher_beta: float, epistemic_prob: float):
        b = self.bufs[i]
        if len(b['a']) >= 2:
            ep = dict(
                obs = np.asarray(b['o'], np.float32), pose = np.asarray(b['p'], np.float32),
                action = np.vstack((b['a'], np.zeros((1, DIM_CMD), np.float32))),
                cmd_goal = np.vstack((b['g'], b['g'][-1:])),
                hit_obs = np.asarray(b['h'] + [False], bool), fell = fell, collided = term_col,
            )
            if self.store_stereo:
                ep['stereo'] = np.asarray(b['s'], np.uint8)
            if self.num_doors > 0:
                ep['seen_blocked'] = np.asarray(b['sb'], np.float32)
            buffers[door_mask_to_topo_id(b['dm']) if self.num_doors > 0 else 0].store_episode(**ep)
        self.obs[i], self.pose[i], self.stereo[i], self.ep_goals[i], self.seen_blocked[i], self.door_mask[i] = self.vec_env.call(i, 'reset')
        if exists(self.actor_h):
            self.actor_h[:, i].zero_()
        self.use_teacher[i], self.use_epistemic[i] = bool(self.rng.random() < teacher_beta), bool(self.rng.random() < epistemic_prob)
        self.bufs[i], self.stay_cnt[i], self.since_goal[i], self.seg_left[i], self.ou_noise[i] = self._new_buf(i), 0, 0, 0, 0.

    def collect(
        self, actor, buffers: list[ReplayBuffer], *, strict: bool, is_warmup: bool,
        noise_std: float, eps_rand: float, teacher = None, teacher_beta: float = 0., epistemic_prob: float = 0.,
    ):
        for m in (actor, teacher):
            if exists(m):
                m.eval()
        if teacher_beta >= 1. or teacher_beta <= 0.:
            self.use_teacher[:] = teacher_beta >= 1.
        if epistemic_prob >= 1. or epistemic_prob <= 0.:
            self.use_epistemic[:] = epistemic_prob >= 1.

        for _ in range(self.collect_steps):
            if (expired := self.seg_left <= 0).any():
                n = int(expired.sum())
                self.seg_left[expired] = self.rng.integers(5, 11, size = n)
                cmd = np.stack((self.rng.uniform(0.10, 1., n), self.rng.uniform(-1., 1., n)), -1)
                self.seg_act[expired] = np.where((self.rng.random(n) < 0.10)[:, None], [-1., 0.], cmd)
            self.seg_left -= 1

            acts = self.seg_act.copy() if is_warmup else self._select_actions(actor, teacher, noise_std, eps_rand)
            next_o, next_p, next_s, fells, truncs, hits, next_sb = self.vec_env.step(acts, fail_on_collision = strict)
            for i, b in enumerate(self.bufs):
                for k, v in (('a', acts[i]), ('g', self.ep_goals[i]), ('o', next_o[i]), ('p', next_p[i])):
                    b[k].append(v.copy())
                if self.store_stereo:
                    b['s'].append(next_s[i].copy())
                if self.num_doors > 0:
                    b['sb'].append(next_sb[i].copy())
                b['h'].append(bool(hits[i]) or (float(next_o[i, DIM_ONBOARD:].min()) < self.halo_thresh))
                self.obs[i], self.pose[i], self.stereo[i], self.seen_blocked[i] = next_o[i], next_p[i], next_s[i], next_sb[i]
                self.since_goal[i] += 1

                term_col = bool(strict and hits[i])
                if fells[i] or term_col or truncs[i] or len(b['a']) >= self.horizon:
                    self._flush_episode(i, buffers, bool(fells[i]), term_col, teacher_beta, epistemic_prob)
                else:
                    near = float(np.linalg.norm(self.pose[i, :2] - self.ep_goals[i])) <= GOAL_RADIUS
                    self.stay_cnt[i] = (self.stay_cnt[i] + 1) if near else 0
                    if self.stay_cnt[i] >= 3 or (not near and self.since_goal[i] >= self.since_goal_limit):
                        self.ep_goals[i], self.stay_cnt[i], self.since_goal[i] = self.vec_env.call(i, 'next_goal'), 0, 0

class SafeCRLCritics:
    """Geodesic latent-rollout CRL ensemble paired with twin collision/fall survival critics."""
    def __init__(
        self, num_topos: int, dim_state: int, dim_goal: int, *, wm_horizon: int, distance_type: str,
        hyperbolic_curvature: float, gamma: float, hazard_gamma: float, t_max: int, device: torch.device,
    ):
        self.dim_state, self.dim_goal, self.wm_horizon, self.gamma, self.hazard_gamma, self.device = dim_state, dim_goal, wm_horizon, gamma, hazard_gamma, device
        self.crls = nn.ModuleList([
            LatentRolloutContrastiveRL(
                dim_state = dim_state, dim_action = DIM_CMD, dim_goal = dim_goal,
                model_based = True, horizon = wm_horizon, dim_hidden = 256, dim_embed = 64, depth = 3,
                distance_type = distance_type, lse_reg_weight = 0.05, hyperbolic_curvature = hyperbolic_curvature,
                wm_loss_weight = 30., rollout_crl_weight = 1., predict_survival = True, survival_loss_weight = 1., survival_depth = 2, detach_survival_hidden = True,
            )
            for _ in range(num_topos)
        ]).to(device)
        self.col_critic, self.fall_critic = TwinSurvivalCritic(dim_state = dim_state).to(device), TwinSurvivalCritic(dim_state = dim_state).to(device)
        self.ema_col, self.ema_fall = make_ema(self.col_critic, 0.985, device), make_ema(self.fall_critic, 0.985, device)
        self.params = [p for p in (*self.crls.parameters(), *self.col_critic.parameters(), *self.fall_critic.parameters()) if p.requires_grad]
        self.opt = AdamW(self.params, lr = 1e-3, weight_decay = 1e-4) if num_topos > 0 else None
        self.sched = CosineAnnealingLR(self.opt, T_max = max(1, t_max), eta_min = 2e-4) if exists(self.opt) else None
        self.roll_weights = calc_step_weights(wm_horizon, mode = 'linear_grow', device = device) if num_topos > 0 else None

    def _obs(self, obs: Tensor) -> Tensor:
        return augment_critic_obs(obs) if self.dim_state > DIM_CRITIC_OBS else obs

    def _goal(self, goal_n: Tensor) -> Tensor:
        return goal_fourier(goal_n) if self.dim_goal > 2 else goal_n

    def sync_ema(self):
        self.ema_col.copy_params_from_model_to_ema()
        self.ema_fall.copy_params_from_model_to_ema()

    def survival_penalty(self, obs: Tensor, act: Tensor, *, hinged: bool = False, weights: tuple[float, float] = (0.03, 0.01)) -> Tensor:
        obs_c, (tc, tf) = self._obs(obs), (0.92, 0.96) if hinged else (None, None)
        with frozen(self.ema_col), frozen(self.ema_fall):
            col_p = surv_penalty(self.ema_col.ema_model.min_prob(obs_c, act), tc).mean()
            fall_p = surv_penalty(self.ema_fall.ema_model.min_prob(obs_c, act), tf).mean()
            return weights[0] * col_p + weights[1] * fall_p

    def update(self, buffer: ReplayBuffer, topo_k: int = 0, *, update_surv_ema: bool = True) -> tuple[float, float, float]:
        crl, q, H, dev = self.crls[topo_k], 2, self.wm_horizon, self.device
        batch, obs_b, pos, fell_b, lens, safe_max = fetch_episodes(buffer, min(128, buffer.num_episodes), ('action', 'hit_obs'), dev)
        act_b, hit_b, col_b = tree_map_tensor_to_device((batch.action[:, :-1], batch.hit_obs[:, :-1], batch.collided), dev)
        b_sz = act_b.shape[0]
        b_idx = repeat(torch.arange(b_sz, device = dev), 'b -> b q', q = q)
        lens_q, safe_q, lens_h, safe_h = rearrange(lens, 'b -> b 1'), rearrange(safe_max, 'b -> b 1'), rearrange(lens, 'b -> b 1 1'), rearrange(safe_max, 'b -> b 1 1')
        safe_last = (safe_q - 1).clamp(min = 0)

        # 1) real-state contrastive pairs + tail-enriched collision/fall survival targets
        t_idx = sample_t(lens, q).clamp(max = lens_q - 1)
        t_safe = t_idx.clamp(max = safe_last)
        fut_pos = pos[b_idx, sample_future_t(t_safe, safe_q, self.gamma)]
        any_t = any_fail_targets(hit_b, fell_b, lens, t_safe, self.hazard_gamma)

        tail_lo = (lens_q - 6).clamp(min = 0)
        t_tail = tail_lo + (torch.rand((b_sz, q), device = dev) * (lens_q - tail_lo).float()).floor().long()
        t_col = torch.where((torch.rand((b_sz, q), device = dev) < 0.30) & rearrange(col_b | hit_b.any(dim = -1), 'b -> b 1'), t_tail, t_idx).clamp(max = lens_q - 1)
        t_fall = torch.where((torch.rand((b_sz, q), device = dev) < 0.30) & rearrange(fell_b, 'b -> b 1'), t_tail, t_idx).clamp(max = lens_q - 1)
        col_t = surv_targets(*first_hit_steps(hit_b, lens, t_col), self.hazard_gamma)
        fall_t = surv_targets((lens_q - t_fall).clamp(min = 1), repeat(fell_b, 'b -> b q', q = q), self.hazard_gamma)

        # 2) H-step latent world-model rollouts + geometric future goals
        t0 = torch.where(torch.rand((b_sz, q), device = dev) < 0.25, sample_t(lens, q).clamp(max = lens_q - 1), sample_t((lens - H).clamp(min = 0) + 1, q)).clamp(max = safe_last)
        offs = rearrange(torch.arange(H + 1, device = dev), 'h -> 1 1 h')
        t_seq_raw = rearrange(t0, 'b q -> b q 1') + offs
        t_seq, t_act = t_seq_raw.minimum(lens_h), (rearrange(t0, 'b q -> b q 1') + offs[..., :-1]).minimum((lens_h - 1).clamp(min = 0))
        seq_fut_t = sample_future_t(t0, safe_q, self.gamma)
        seq_t = any_fail_targets(hit_b, fell_b, lens, rearrange(t_act, 'b q h -> b (q h)'), self.hazard_gamma)

        b_seq, next_t, obs_c = rearrange(b_idx, 'b q -> b q 1'), t_seq_raw[..., 1:], self._obs(obs_b)
        rl = crl.representation_loss(
            obs_c[b_idx, t_safe].reshape(-1, self.dim_state), self._goal(norm_xy(fut_pos)).reshape(-1, self.dim_goal),
            obs_c[b_seq, t_seq].reshape(-1, H + 1, self.dim_state), act_b[b_seq, t_act].reshape(-1, H, DIM_CMD), self._goal(norm_xy(pos[b_idx, seq_fut_t])).reshape(-1, self.dim_goal),
            valid_wm = (next_t <= lens_h).reshape(-1, H), valid_crl = ((next_t < rearrange(seq_fut_t, 'b q -> b q 1')) & (next_t <= safe_h)).reshape(-1, H),
            survival_target = any_t.survival_target, survival_weight = any_t.survival_weight,
            seq_survival_target = seq_t.survival_target.reshape(-1, H), seq_survival_weight = seq_t.survival_weight.reshape(-1, H),
        )
        col_loss = self.col_critic.loss(obs_c[b_idx, t_col].reshape(-1, self.dim_state), act_b[b_idx, t_col].reshape(-1, DIM_CMD), col_t)
        fall_loss = self.fall_critic.loss(obs_c[b_idx, t_fall].reshape(-1, self.dim_state), act_b[b_idx, t_fall].reshape(-1, DIM_CMD), fall_t)
        step_opt(self.opt, rl.total + col_loss + fall_loss, self.params)
        crl.update_ema()
        if update_surv_ema:
            self.ema_col.update()
            self.ema_fall.update()
        return rl.crl.item(), rl.wm.item(), 0.5 * col_loss.item()

    @torch.no_grad()
    def score(self, crl, obs: Tensor, cands: Tensor, goal: Tensor, *, col_weight: float = 2.0, fall_weight: float = 1.0, hinged: bool = False) -> Tensor:
        b_sz, k, _ = cands.shape
        obs_c = self._obs(obs)
        h, a_flat = repeat(crl.encode_state(obs_c), 'b d -> (b k) d', k = k), rearrange(cands, 'b k d -> (b k) d')
        zg_flat = repeat(crl.encode_goal(self._goal(goal)), 'b d -> (b k) 1 d', k = k)
        latents = [h := crl.encoder.step(h, a_flat) for _ in range(self.wm_horizon)]
        all_h = torch.stack(latents, dim = 1)

        goal_score = rearrange(-einsum(crl.goal_distance(all_h, zg_flat), self.roll_weights, 'n h, h -> n'), '(b k) -> b k', b = b_sz)
        p_lat = rearrange(crl.predict_survival(all_h).clamp(0., 1.).min(dim = -1).values, '(b k) -> b k', b = b_sz)
        o_flat = repeat(obs_c, 'b d -> (b k) d', k = k)
        p_col = rearrange(self.ema_col.ema_model.min_prob(o_flat, a_flat), '(b k) -> b k', b = b_sz)
        p_fall = rearrange(self.ema_fall.ema_model.min_prob(o_flat, a_flat), '(b k) -> b k', b = b_sz)

        tc, tf = (0.92, 0.96) if hinged else (None, None)
        sc = z_score(goal_score, dim = -1) - col_weight * surv_penalty(p_col, tc) - surv_penalty(p_lat, tc) - fall_weight * surv_penalty(p_fall, tf)
        if hinged:
            far = (((obs[:, :2] - goal) * obs.new_tensor(POS_SCALE)).norm(dim = -1, keepdim = True) > GOAL_RADIUS).to(cands.dtype)
            sc = sc - 4.0 * far * F.relu(-0.45 - cands[..., 0]) * F.relu(0.50 - cands[..., 1].abs())
        return sc

    def awr_loss(
        self, pred_act: Tensor, obs_v: Tensor, goal_v: Tensor, *, topo_v: Tensor | None = None,
        num_cands: int = 24, uniform_frac: float = 0.30, temp: float = 2.5,
        col_weight: float = 2.0, fall_weight: float = 1.0, hinged: bool = False, surv_w: tuple[float, float] = (0.03, 0.01),
    ) -> Tensor:
        with frozen(self.crls), frozen(self.ema_col), frozen(self.ema_fall):
            cands = sample_action_candidates(pred_act, num_candidates = num_cands, noise_std = 0.35, uniform_frac = uniform_frac, bounds = (-1., 1.))
            if exists(topo_v):
                scores = obs_v.new_zeros((obs_v.shape[0], cands.shape[1]))
                for k, crl_k in enumerate(self.crls):
                    if (m := topo_v == k).any():
                        scores[m] = self.score(crl_k, obs_v[m], cands[m], goal_v[m], col_weight = col_weight, fall_weight = fall_weight, hinged = hinged)
            else:
                scores = self.score(self.crls[0], obs_v, cands, goal_v, col_weight = col_weight, fall_weight = fall_weight, hinged = hinged)
            target_act = einsum((temp * scores).softmax(dim = -1), cands, 'b k, b k d -> b d')
        return F.mse_loss(pred_act, target_act) + self.survival_penalty(obs_v, pred_act, hinged = hinged, weights = surv_w)

def teacher_step(teacher: LidarDoorwayTeacher, ema_teacher: EMA, critics: SafeCRLCritics, t_opt, buffers: list[ReplayBuffer], col_weight: float, fall_weight: float):
    if not (ready := [(k, b) for k, b in enumerate(buffers) if b.num_episodes >= 2]):
        return
    per_buf = max(2, 15 // len(ready))
    data = fetch_multi([(k, b, min(per_buf, b.num_episodes)) for k, b in ready], (), critics.device)
    b_idx, t_idx, goal, valid = sample_goal_batch(data['pos'], data['cmd_goal'], data['lens'], data['safe_max'], 16, critics.gamma, fut_p = 0.30, cmd_p = 0.65, rand_p = 0.95)
    if int(valid.sum()) < 4:
        return
    obs_v, goal_v = gather_valid(data['obs'], b_idx, t_idx, valid), rearrange(norm_xy(goal), 'b q d -> (b q) d')[valid]
    topo_v = repeat(data['topo'], 'b -> (b q)', q = 16)[valid]
    loss = critics.awr_loss(
        teacher(obs_v, goal_v, topo_v), obs_v, goal_v, topo_v = topo_v,
        num_cands = 48, uniform_frac = 0.35, temp = 3.5, col_weight = col_weight, fall_weight = fall_weight, hinged = True, surv_w = (0.10, 0.04),
    )
    step_opt(t_opt, loss, teacher.parameters())
    ema_teacher.update()

def stage2b_vision_step(
    actor: StereoVisionApartmentActor, ema_actor: EMA, aux_lidar_head: nn.Module, ray_w: Tensor,
    teacher: LidarDoorwayTeacher, critics: SafeCRLCritics, s_opt, s_params, buffers: list[ReplayBuffer],
    *, belief_w: float = 0.50, lidar_w: float = 1.5,
) -> tuple[float, float, float]:
    dev = critics.device
    ready_blk = [(k, b) for k, b in enumerate(buffers[1:], start = 1) if b.num_episodes >= 2]
    if buffers[0].num_episodes < 2 or not ready_blk:
        return 0., 0., 0.

    # balanced 50/50 OPEN vs BLOCKED minibatch
    data = fetch_multi([(0, buffers[0], min(len(ready_blk), buffers[0].num_episodes)), *((k, b, 1) for k, b in ready_blk)], ('stereo', 'seen_blocked'), dev)
    lens = data['lens']
    t_len = int(lens.max().item())
    obs_seq, seen_seq = data['obs'][:, :t_len], data['seen_blocked'][:, :t_len]
    valid_step = rearrange(torch.arange(t_len, device = dev), 't -> 1 t') < rearrange(lens, 'b -> b 1')

    stereo_valid = stereo_to_float(data['stereo'][:, :t_len][valid_step.cpu()].to(dev), augment = True)
    pose_seq = obs_seq[:, :, :DIM_POSE] * rearrange(valid_step, 'b t -> b t 1').to(obs_seq.dtype)
    vis_flat, vis_seq, mem_seq, topo_logits = actor.encode_sequence(pose_seq, stereo_valid, valid_step)

    # 1) simplex belief loss (1.6x OPEN weight curbs false positives) + 2) training-only forward-weighted lidar/proximity loss
    cls_w = torch.tensor([1.6, *([1.0] * actor.num_doors)], device = dev)
    ce = F.cross_entropy(rearrange(topo_logits, 'b t c -> (b t) c'), seen_to_topo_id(seen_seq).reshape(-1), weight = cls_w, reduction = 'none')
    belief_loss = (rearrange(ce, '(b t) -> b t', b = obs_seq.shape[0]) * valid_step.float()).sum() / valid_step.float().sum().clamp(min = 1.)
    lidar_loss = (F.smooth_l1_loss(aux_lidar_head(vis_flat), augment_critic_obs(obs_seq[valid_step])[..., DIM_ONBOARD:], reduction = 'none') * ray_w).mean()

    # 3) epistemic teacher distillation + survival barrier
    b_idx, t_idx, goal, valid = sample_goal_batch(data['pos'], data['cmd_goal'], lens, data['safe_max'], 32, critics.gamma, fut_p = 0.25, cmd_p = 0.72, rand_p = 0.94)
    if int(valid.sum()) < 4:
        step_opt(s_opt, belief_w * belief_loss + lidar_w * lidar_loss, s_params)
        ema_actor.update()
        return 0., belief_loss.item(), lidar_loss.item()

    obs_v, seen_v, vis_v, mem_v, probs_v = (gather_valid(x, b_idx, t_idx, valid) for x in (obs_seq, seen_seq, vis_seq, mem_seq, topo_logits.softmax(dim = -1)))
    goal_v, topo_v = rearrange(norm_xy(goal), 'b q d -> (b q) d')[valid], seen_to_topo_id(seen_v)
    cond_probs = torch.where(torch.rand((probs_v.shape[0], 1), device = dev) < 0.50, F.one_hot(topo_v, actor.num_topos).to(probs_v.dtype), probs_v.detach())
    pred_act = actor.act_from_features(obs_v[:, :DIM_ONBOARD], vis_v, goal_v, mem_v, cond_probs)
    with torch.no_grad():
        target_act = teacher(obs_v, goal_v, topo_v)
    act_mse = F.mse_loss(pred_act, target_act)
    surv_pen = critics.survival_penalty(obs_v, pred_act, hinged = True, weights = (0.06, 0.02))
    step_opt(s_opt, act_mse + surv_pen + belief_w * belief_loss + lidar_w * lidar_loss, s_params)
    ema_actor.update()
    return act_mse.item(), belief_loss.item(), lidar_loss.item()

def actor_step(actor, ema_actor: EMA, critics: SafeCRLCritics, a_opt, buffer: ReplayBuffer):
    batch, obs_b, pos, _, lens, safe_max = fetch_episodes(buffer, min(16, buffer.num_episodes), ('stereo', 'cmd_goal'), critics.device)
    b_idx, t_idx, goal, valid = sample_goal_batch(pos, batch.cmd_goal[:, :-1].to(critics.device), lens, safe_max, 16, critics.gamma, fut_p = 0.30, cmd_p = 0.60, rand_p = 0.95)
    if int(valid.sum()) < 4:
        return
    obs_v, goal_v = gather_valid(obs_b, b_idx, t_idx, valid), rearrange(norm_xy(goal), 'b q d -> (b q) d')[valid]
    stereo_v = stereo_to_float(batch.stereo[b_idx.cpu(), t_idx.cpu()].reshape(-1, *VISION_SHAPE)[valid.cpu()].to(critics.device), augment = True)
    step_opt(a_opt, critics.awr_loss(actor(obs_v[:, :DIM_ONBOARD], stereo_v, goal_v), obs_v, goal_v), actor.parameters())
    ema_actor.update()

# pipelines

def eval_and_report(env: MicroDuckApartmentEnv, actor, dev: torch.device, header: str, video_dir: Path | None, *, blocked: bool, show_routes: bool = True) -> dict:
    try:
        final = eval_policy(env, actor, dev, num_routes = 16 if blocked else 18, max_steps = 200 if blocked else 140, video_dir = video_dir, run_blind_ablation = blocked)
    finally:
        env.close()
    print_eval_report(header, final, blocked = blocked, show_routes = show_routes)
    return final

def blocked_score(ev: dict, fp_weight: float = 0.) -> float:
    o, b = ev['paired']['open'], ev['paired']['blk']
    return 2.0 * ev['reach'] + o['reach'] + 1.5 * b['reach'] - ev['col'] - ev['falls'] - fp_weight * o['det']

def fmt_ab(ev: dict, show_det: bool = False) -> str:
    o, b = ev['paired']['open'], ev['paired']['blk']
    det, ofp, bdet = (f', det={ev["det"]:.1f}%', f',fp={o["det"]:3.0f}%', f',det={b["det"]:3.0f}%') if show_det else ('', '', '')
    return (
        f'detour={ev["reach"]:5.1f}% ({ev["steps"]:4.1f}st{det}) col={ev["col"]:4.1f}% '
        f'| A/B open={o["reach"]:5.1f}%({o["steps"]:4.1f}st{ofp}) blk={b["reach"]:5.1f}%({b["steps"]:4.1f}st{bdet})'
    )

@dataclass
class RunCtx:
    walker_ckpt: Path
    out_dir: Path
    dev: torch.device
    rng: np.random.Generator
    layout_seed: int = 10_000
    layout_path: str | None = None
    block_doorways: bool = False
    door_block_prob: float = 0.8
    distance_type: str = 'hyperbolic'
    hyperbolic_curvature: float = 0.5
    wm_horizon: int = 4
    render_video: bool = True
    seed: int = 0
    t_start: float = field(default_factory = time.perf_counter)

    @property
    def geom_tag(self) -> str:
        c = f'c={self.hyperbolic_curvature},' if self.distance_type.startswith('hyperbolic') else ''
        return f'{self.distance_type}({c}H={self.wm_horizon})'

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.t_start

    def env(self, horizon: int, seed_off: int = 9000, **kw) -> MicroDuckApartmentEnv:
        kw = dict(block_doorways = self.block_doorways, door_block_prob = self.door_block_prob, **kw)
        return MicroDuckApartmentEnv(LearnedCommandWalker(self.walker_ckpt), self.layout_seed, self.layout_path, horizon, self.seed + seed_off, **kw)

    def vec_env(self, num_envs: int, horizon: int, seed_off: int = 1000, **kw) -> SubprocVecEnv:
        kw = dict(block_doorways = self.block_doorways, door_block_prob = self.door_block_prob, **kw)
        return SubprocVecEnv(self.walker_ckpt, self.layout_seed, self.layout_path, num_envs, horizon, self.seed + seed_off, **kw)

    def critics(self, num_topos: int, dim_state: int, dim_goal: int, gamma: float, t_max: int) -> SafeCRLCritics:
        return SafeCRLCritics(
            num_topos, dim_state, dim_goal, wm_horizon = self.wm_horizon, distance_type = self.distance_type,
            hyperbolic_curvature = self.hyperbolic_curvature, gamma = gamma, hazard_gamma = 0.65, t_max = t_max, device = self.dev,
        )

    def save_actor(self, actor_sd: dict, **extra):
        payload = dict(
            actor = actor_sd, walker_ckpt = str(self.walker_ckpt), layout_seed = self.layout_seed, layout_path = self.layout_path,
            trainer = f'latent_crl_{self.distance_type}', hyperbolic_curvature = self.hyperbolic_curvature,
            vision_shape = VISION_SHAPE, vision_views = VISION_VIEWS, **extra,
        )
        torch.save(payload, self.out_dir / 'microduck_apartment.pt')

def train_crl(
    ctx: RunCtx, policy: nn.Module, critics: SafeCRLCritics, buffers: list[ReplayBuffer],
    *, iters: int, warmup: int, strict_at: int, eval_every: int, horizon: int, eval_horizon: int, warmup_steps: int,
    noise: tuple[float, float, float], eps: tuple[float, float], update_fn, eval_fn, desc: str,
    num_doors: int = 0, collect_steps: int | None = None, store_stereo: bool = True,
):
    ema_policy = make_ema(policy, 0.99, ctx.dev)
    p_opt = AdamW(policy.parameters(), lr = 3e-4, weight_decay = 1e-4)
    p_sched = CosineAnnealingLR(p_opt, T_max = max(1, iters - warmup), eta_min = 6e-5)
    vec_env, eval_env = ctx.vec_env(10, horizon, render_stereo = store_stereo), ctx.env(eval_horizon, render_stereo = store_stereo)
    rollouts = RolloutState(vec_env, 10, horizon, ctx.rng, ctx.dev, num_doors = num_doors, collect_steps = collect_steps, store_stereo = store_stereo)
    is_teacher, best_score, best_sd = isinstance(policy, LidarDoorwayTeacher), -1e9, None

    try:
        with tqdm(range(1, iters + 1), desc = desc, unit = 'it') as pbar:
            for it in pbar:
                strict, prog = it >= strict_at, clamp((it - warmup) / max(1, iters - warmup), 0., 1.)
                rollouts.collect(
                    None if is_teacher else policy, buffers, strict = strict, is_warmup = it <= warmup,
                    noise_std = lerp(noise[1] if strict else noise[0], noise[2], prog), eps_rand = 0.02 if strict else lerp(eps[0], eps[1], prog),
                    teacher = policy if is_teacher else None, teacher_beta = float(is_teacher), epistemic_prob = 0.5 * is_teacher,
                )
                total_eps = sum(b.num_episodes for b in buffers)
                if it < warmup or total_eps < 20 or (is_teacher and any(b.num_episodes < 4 for b in buffers)):
                    pbar.set_postfix(stage = f'warmup {min(it, warmup)}/{warmup}', eps = total_eps)
                    continue
                if it == warmup:
                    for m in (critics.crls, critics.col_critic, critics.fall_critic):
                        m.train()
                    for k, buf in enumerate(buffers):
                        for _ in range(warmup_steps):
                            critics.update(buf, k, update_surv_ema = False)
                    critics.sync_ema()
                    ema_policy.copy_params_from_model_to_ema()
                    continue

                for m in (critics.crls, critics.col_critic, critics.fall_critic, policy):
                    m.train()
                cl, wm, scol = update_fn(it, strict, ema_policy, p_opt)
                critics.sched.step()
                p_sched.step()

                mean_len = mean_episode_len(buffers)
                pbar.set_postfix(len = f'{mean_len:.0f}', cl = f'{cl:.2f}', wm = f'{wm:.3f}', scol = f'{scol:.2f}')
                if divisible_by(it, eval_every) or it == iters:
                    score, stop = eval_fn(eval_env, it, ema_policy.ema_model, mean_len, cl, wm)
                    if score >= best_score:
                        best_score, best_sd = score, copy.deepcopy(ema_policy.ema_model.state_dict())
                        if not is_teacher:
                            ctx.save_actor(best_sd)
                    if stop:
                        break
    finally:
        vec_env.close()
        if ctx.render_video:
            save_distance_map(critics.crls, eval_env, ctx.dev, ctx.out_dir / 'geodesic_distance_map.png', f'CRL {ctx.geom_tag}')
        eval_env.close()
    policy.load_state_dict(default(best_sd, ema_policy.ema_model.state_dict()))

def train_stage2a_teacher(ctx: RunCtx, num_doors: int, iters: int, teacher_ckpt: str | None) -> tuple[LidarDoorwayTeacher, SafeCRLCritics]:
    num_topos, horizon = num_doors + 1, 220
    warmup, strict_at, eval_every = min(6, max(1, iters - 2)), min(16, max(7, iters // 4)), min(15, max(1, iters))
    teacher = LidarDoorwayTeacher(num_topos).to(ctx.dev)
    if exists(teacher_ckpt):
        tsaved = torch.load(teacher_ckpt, map_location = ctx.dev, weights_only = False)
        teacher.load_state_dict(tsaved['teacher'])
        critics = ctx.critics(0, DIM_CRITIC_AUG, DIM_GOAL_FOURIER, gamma = 0.99, t_max = 1)
        critics.col_critic.load_state_dict(tsaved['col_critic'])
        critics.fall_critic.load_state_dict(tsaved['fall_critic'])
        critics.sync_ema()
        print(f'[Stage 2A] Loaded cached teacher from {teacher_ckpt}', flush = True)
        return teacher.eval().requires_grad_(False), critics

    print(f'[Stage 2A: Fourier-CRL {ctx.geom_tag} + Lidar Teacher | p={ctx.door_block_prob:.2f}, n={num_doors}] iters={iters} strict@{strict_at} device={ctx.dev}', flush = True)
    critics = ctx.critics(num_topos, DIM_CRITIC_AUG, DIM_GOAL_FOURIER, gamma = 0.99, t_max = iters - warmup)
    buffers = [make_replay_buffer(horizon, 224, num_doors = num_doors) for _ in range(num_topos)]

    def update_fn(it, strict, ema_t, t_opt):
        ramp = clamp((it - strict_at) / 10., 0., 1.) if strict else 0.
        col_w, fall_w = lerp(3.0, 5.5, ramp), lerp(1.5, 3.0, ramp)
        stats = np.mean([critics.update(buffers[i % num_topos], i % num_topos) for i in range(12 * num_topos)], axis = 0)
        for _ in range(44):
            teacher_step(teacher, ema_t, critics, t_opt, buffers, col_w, fall_w)
        return stats

    def eval_fn(eval_env, it, ema_m, mean_len, cl, wm):
        ev = eval_policy(eval_env, ema_m, ctx.dev, num_routes = 8, max_steps = 200, video_tag = f's2a_it{it}')
        if ctx.render_video:
            save_distance_map(critics.crls, eval_env, ctx.dev, ctx.out_dir / f's2a_it{it}_geodesic_distance_map.png', f'CRL {ctx.geom_tag} S2A it{it}')
        tags = ' '.join('OK' if ok else ('C' if co else ('F' if fe else 'T')) for _, ok, co, fe in ev['summary'])
        tqdm.write(f'  [S2A Teacher] it {it:2d}/{iters} | len={mean_len:4.1f} | cl={cl:.2f} wm={wm:.3f} | {fmt_ab(ev)} [{tags}] | {ctx.elapsed:5.1f}s')
        o, b = ev['paired']['open'], ev['paired']['blk']
        stop = it >= max(30, strict_at + 12) and ev['reach'] >= 87.5 and o['reach'] >= 87.5 and b['reach'] >= 87.5
        if stop:
            tqdm.write(f'  [S2A Teacher] Early stop: detour={ev["reach"]:.1f}% open={o["reach"]:.1f}% blk={b["reach"]:.1f}%!')
        return blocked_score(ev), stop

    train_crl(
        ctx, teacher, critics, buffers, iters = iters, warmup = warmup, strict_at = strict_at, eval_every = eval_every,
        horizon = horizon, eval_horizon = horizon, warmup_steps = 50, noise = (0.24, 0.10, 0.03), eps = (0.14, 0.03),
        update_fn = update_fn, eval_fn = eval_fn, desc = '[S2A CRL Teacher]', num_doors = num_doors, collect_steps = 160, store_stereo = False,
    )
    saved = dict(
        teacher = teacher.state_dict(), col_critic = critics.ema_col.ema_model.state_dict(),
        fall_critic = critics.ema_fall.ema_model.state_dict(), num_topos = num_topos,
    )
    torch.save(saved, ctx.out_dir / 's2a_teacher.pt')
    return teacher.eval().requires_grad_(False), critics

def train_stage2b_vision(ctx: RunCtx, num_doors: int, teacher: LidarDoorwayTeacher, critics: SafeCRLCritics, iters: int) -> dict:
    num_topos, horizon, eval_every = num_doors + 1, 180, min(15, max(1, iters))
    actor_kw = dict(recurrent = True, dim_mem = 128, num_doors = num_doors, dim_vis = 48, depth_vis = 3, res_head = True)
    ckpt_extra = dict(block_doorways = True, door_block_prob = ctx.door_block_prob, **actor_kw)
    print(f'\n[Stage 2B: Pure Stereo VisionSimba + Belief GRU] iters={iters} (ZERO LiDAR / ZERO oracle at eval, device={ctx.dev})', flush = True)

    actor = StereoVisionApartmentActor(**actor_kw).to(ctx.dev)
    ema_actor = make_ema(actor, 0.99, ctx.dev)
    aux_lidar_head = nn.Sequential(nn.Linear(actor.vision.dim_out, 192), nn.SiLU(), nn.Linear(192, 2 * N_RAYS)).to(ctx.dev)
    fwd_w = np.where(np.abs(np.arctan2(np.sin(RAY_ANGLES), np.cos(RAY_ANGLES))) <= math.radians(65.), 3.0, 0.5).astype(np.float32)
    ray_w = repeat(cast_tensor(fwd_w / fwd_w.mean(), device = ctx.dev), 'r -> (two r)', two = 2)

    s_params = [p for p in (*actor.parameters(), *aux_lidar_head.parameters()) if p.requires_grad]
    s_opt = AdamW(s_params, lr = 4e-4, weight_decay = 1e-4)
    s_sched = CosineAnnealingLR(s_opt, T_max = max(1, iters), eta_min = 3e-5)
    buffers = [make_replay_buffer(horizon, 224, stereo = True, num_doors = num_doors) for _ in range(num_topos)]
    vec_env, eval_env = ctx.vec_env(10, horizon, seed_off = 3000, door_block_prob = min(0.55, ctx.door_block_prob)), ctx.env(220)
    rollouts, best_score, best_sd = RolloutState(vec_env, 10, horizon, ctx.rng, ctx.dev, num_doors = num_doors, collect_steps = 110), -1e9, None

    try:
        with tqdm(range(1, iters + 1), desc = '[S2B Stereo Vision]', unit = 'it') as pbar:
            for it in pbar:
                beta = 1.0 if it <= 5 else (0.75 * max(0., 1. - (it - 5) / max(1, iters // 2)) if it <= (5 + iters // 2) else 0.0)
                rollouts.collect(
                    actor, buffers, strict = True, is_warmup = False,
                    noise_std = 0.04 if beta > 0. else 0.025, eps_rand = 0.0, teacher = teacher, teacher_beta = beta, epistemic_prob = 1.0,
                )
                if buffers[0].num_episodes < 2 or not any(b.num_episodes >= 2 for b in buffers[1:]):
                    continue
                actor.train()
                aux_lidar_head.train()
                amse, blf, lloss = np.mean([stage2b_vision_step(actor, ema_actor, aux_lidar_head, ray_w, teacher, critics, s_opt, s_params, buffers) for _ in range(54)], axis = 0)
                s_sched.step()
                mean_len = mean_episode_len(buffers)
                pbar.set_postfix(beta = f'{beta:.2f}', len = f'{mean_len:.0f}', mse = f'{amse:.3f}', blf = f'{blf:.3f}', ldr = f'{lloss:.3f}')

                if divisible_by(it, eval_every) or it == iters:
                    ev = eval_policy(eval_env, ema_actor.ema_model, ctx.dev, num_routes = 8, max_steps = 200, video_dir = ctx.out_dir if ctx.render_video else None, video_tag = f'it{it}')
                    if (score := blocked_score(ev, fp_weight = 1.5)) >= best_score:
                        best_score, best_sd = score, copy.deepcopy(ema_actor.ema_model.state_dict())
                        ctx.save_actor(best_sd, **ckpt_extra)
                    tqdm.write(
                        f'  [S2B Vision] it {it:2d}/{iters} (b={beta:.2f}) | len={mean_len:4.1f} '
                        f'| mse={amse:.3f} blf={blf:.3f} ldr={lloss:.3f} | {fmt_ab(ev, show_det = True)} | {ctx.elapsed:5.1f}s'
                    )
    finally:
        vec_env.close()
        eval_env.close()

    actor.load_state_dict(default(best_sd, ema_actor.ema_model.state_dict()))
    ctx.save_actor(actor.state_dict(), **ckpt_extra)
    hdr = f'Final 16-Route Blocked-Doorway Detour Eval ({ctx.geom_tag}) | {ctx.elapsed:.1f}s'
    return eval_and_report(ctx.env(220), actor, ctx.dev, hdr, ctx.out_dir if ctx.render_video else None, blocked = True)

def train_standard(ctx: RunCtx, iters: int, strict_col_start: int, eval_every: int) -> dict:
    horizon, warmup = 110, 8
    print(f'[CRL {ctx.geom_tag} + Safe-CRL + Stereo VisionSimba] iters={iters} strict@{strict_col_start} layout={ctx.layout_path or f"#{ctx.layout_seed}"} device={ctx.dev}', flush = True)
    actor = StereoVisionApartmentActor().to(ctx.dev)
    critics, buffers = ctx.critics(1, DIM_CRITIC_OBS, 2, gamma = 0.975, t_max = iters - warmup), [make_replay_buffer(horizon, 1536, stereo = True)]

    def update_fn(_it, _strict, ema_a, a_opt):
        return np.mean([(critics.update(buffers[0]), actor_step(actor, ema_a, critics, a_opt, buffers[0]))[0] for _ in range(32)], axis = 0)

    def eval_fn(eval_env, it, ema_m, mean_len, cl, wm):
        ev = eval_policy(eval_env, ema_m, ctx.dev, num_routes = 12, video_dir = ctx.out_dir if ctx.render_video else None, video_tag = f'it{it}')
        tqdm.write(
            f'  [CRL {ctx.distance_type}] it {it:3d}/{iters} | len={mean_len:4.1f} | cl={cl:.2f} wm={wm:.3f} '
            f'| reach={ev["reach"]:5.1f}% ({ev["steps"]:4.1f}st) col={ev["col"]:4.1f}% falls={ev["falls"]:4.1f}% | {ctx.elapsed:5.1f}s'
        )
        return 2.5 * ev['reach'] - ev['col'] - ev['falls'], False

    train_crl(
        ctx, actor, critics, buffers, iters = iters, warmup = warmup, strict_at = strict_col_start, eval_every = eval_every,
        horizon = horizon, eval_horizon = 160, warmup_steps = 80, noise = (0.30, 0.14, 0.04), eps = (0.16, 0.04),
        update_fn = update_fn, eval_fn = eval_fn, desc = f'[CRL {ctx.distance_type}]',
    )
    ctx.save_actor(actor.state_dict())
    hdr = f'Final 18-Route Zero-Col Eval ({ctx.geom_tag}) | {ctx.elapsed:.1f}s'
    return eval_and_report(ctx.env(160), actor, ctx.dev, hdr, ctx.out_dir if ctx.render_video else None, blocked = False)

# main

def main(
    distance_type: str = 'hyperbolic', hyperbolic_curvature: float = 0.5, wm_horizon: int = 4,
    phase2_iters: int = 80, stage2a_iters: int = 70, stage2b_iters: int = 55, strict_col_start: int = 30, eval_every: int = 20,
    layout_seed: int = 10_000, layout_path: str | None = None, block_doorways: bool = False, door_block_prob: float = 0.8,
    phase1_ckpt: str | None = None, teacher_ckpt: str | None = None, eval_ckpt: str | None = None,
    video_dir: str | None = None, render_video: bool = True, seed: int = 0, device: str | None = None,
):
    assert distance_type in DISTANCE_TYPES, f'unknown distance_type {distance_type!r}'
    layout_path, phase1_ckpt, teacher_ckpt, eval_ckpt, device = layout_path or None, phase1_ckpt or None, teacher_ckpt or None, eval_ckpt or None, device or None
    dev = select_device(device)
    out_dir = Path(default(video_dir or None, 'videos/microduck_apartment_blocked_doors' if block_doorways else 'videos/microduck_apartment_hyperbolic'))
    out_dir.mkdir(parents = True, exist_ok = True)

    if exists(eval_ckpt):
        saved = torch.load(eval_ckpt, map_location = dev, weights_only = False)
        blk = bool(block_doorways or saved.get('block_doorways', False))
        eval_env = MicroDuckApartmentEnv(
            LearnedCommandWalker(Path(default(phase1_ckpt, saved['walker_ckpt']))),
            int(saved.get('layout_seed', layout_seed)), default(layout_path, saved.get('layout_path')),
            220 if blk else 160, seed + 9000, block_doorways = blk, door_block_prob = float(saved.get('door_block_prob', door_block_prob)),
        )
        return eval_and_report(eval_env, StereoVisionApartmentActor.from_checkpoint(saved, dev), dev, f'Eval ({eval_ckpt})', out_dir if render_video else None, blocked = blk, show_routes = False)

    walker_ckpt = Path(phase1_ckpt) if exists(phase1_ckpt) else find_walker(out_dir)
    if not walker_ckpt.exists():
        raise FileNotFoundError(f'Phase 1 walker not found at {walker_ckpt}. Pass --phase1_ckpt /path/to/supermimic_cmd_walker.pt.')

    torch.manual_seed(seed)
    np.random.seed(seed)
    ctx = RunCtx(
        walker_ckpt, out_dir, dev, np.random.default_rng(seed),
        layout_seed = layout_seed, layout_path = layout_path, block_doorways = block_doorways, door_block_prob = door_block_prob,
        distance_type = distance_type, hyperbolic_curvature = hyperbolic_curvature, wm_horizon = wm_horizon, render_video = render_video, seed = seed,
    )
    if not block_doorways:
        return train_standard(ctx, phase2_iters, strict_col_start, eval_every)

    num_doors = int(resolve_layout(layout_seed, layout_path, clutter_seed = 0, block_doorways = True, door_block_prob = 1.).door_mask.shape[0])
    assert num_doors > 0, 'block_doorways=True requires a layout with at least one blockable doorway'
    teacher, critics = train_stage2a_teacher(ctx, num_doors, stage2a_iters, teacher_ckpt)
    return train_stage2b_vision(ctx, num_doors, teacher, critics, stage2b_iters)

if __name__ == '__main__':
    fire.Fire(main)
