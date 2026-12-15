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
from contrastive_rl_pytorch.latent_world_model import calc_step_weights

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

N_RAYS, LIDAR_MAX_RANGE = 36, 2.00
DIM_POSE, DIM_ONBOARD, DIM_EVENT = 4, 9, 7
DIM_CRITIC_OBS = DIM_ONBOARD + N_RAYS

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
    if exists(device):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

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

def bind_gl_ctx(renderer):
    gl_ctx = getattr(renderer, '_gl_context', None)
    if exists(gl_ctx):
        gl_ctx.make_current()

def close_renderer(renderer):
    if exists(renderer):
        bind_gl_ctx(renderer)  # bind own GL context before freeing mjrContext so another Renderer's FBO stays intact
        renderer.close()

def save_video(frames: list, path: Path, fps: int = 20):
    if not frames:
        return
    path.parent.mkdir(parents = True, exist_ok = True)
    imageio.mimsave(str(path), frames, fps = fps, codec = 'libx264', quality = 8, macro_block_size = 1)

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
    kind: str = ''      # 'outer_wall' | 'wall' | 'furniture' | 'clutter'

def room_center(box: tuple[float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1 = box
    return np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], np.float32)

def grid_xy(ix, iy):
    return (-HALF_W + (ix + 0.5) * GRID_RES, -HALF_H + (iy + 0.5) * GRID_RES)

def xy_to_grid(x: float, y: float) -> tuple[int, int]:
    return (
        int(np.clip(math.floor((x + HALF_W) / GRID_RES), 0, GRID_NX - 1)),
        int(np.clip(math.floor((y + HALF_H) / GRID_RES), 0, GRID_NY - 1)),
    )

def pack_obstacles(geoms: list[Geom]) -> tuple:
    boxes = [g for g in geoms if g.shape == 'box']
    cyls = [g for g in geoms if g.shape != 'box']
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
        box_d = np.hypot(np.maximum(qx, 0.), np.maximum(qy, 0.)) + np.minimum(np.maximum(qx, qy), 0.)
        min_d = np.minimum(min_d, box_d.min(-1))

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
            comp = flood_fill(grid, (int(ix), int(iy)), visited)
            if len(comp) > len(best):
                best = comp
    out = np.zeros_like(grid, bool)
    for cell in best:
        out[cell] = True
    return out

def nearest_free(grid: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    pts = np.stack(grid_xy(*np.argwhere(grid).T), -1).astype(np.float32)
    return pts[int(np.argmin(((pts - target_xy[None]) ** 2).sum(-1)))]

def footprint_grid(rooms: dict[str, tuple[float, float, float, float]]):
    xs, ys = grid_xy(np.arange(GRID_NX, dtype = np.float32), np.arange(GRID_NY, dtype = np.float32))
    gx, gy = np.meshgrid(xs, ys, indexing = 'ij')
    pad, mask = 0.5 * WALL_THICK + 0.015, np.zeros((GRID_NX, GRID_NY), bool)
    for x0, x1, y0, y1 in rooms.values():
        mask |= (gx >= x0 - pad) & (gx <= x1 + pad) & (gy >= y0 - pad) & (gy <= y1 + pad)
    return gx, gy, mask

@dataclass
class Layout:
    """Navigable apartment scene: supply rooms + geom pools (procedural or real2sim); free space is derived."""
    rooms: dict[str, tuple[float, float, float, float]]
    pools: dict[str, list[Geom]]
    adj: dict[str, tuple[str, ...]] | None = None
    free_grid: np.ndarray | None = field(default = None, repr = False)

    obstacles: list[Geom] = field(init = False)
    packed: tuple = field(init = False)
    free_points: np.ndarray = field(init = False)
    room_free_points: dict[str, np.ndarray] = field(init = False)

    def __post_init__(self):
        self.pools = {k: list(self.pools.get(k, ()))[:POOL_CAP[k]] for k in POOL_CAP}
        self.obstacles = [g for k in COLLIDE_KEYS for g in self.pools[k]]
        self.packed = pack_obstacles(self.obstacles)

        if not exists(self.free_grid):
            gx, gy, in_fp = footprint_grid(self.rooms)
            clear = obstacle_clearance(np.stack((gx.ravel(), gy.ravel()), -1), self.packed).reshape(GRID_NX, GRID_NY)
            grid = largest_component(in_fp & (clear >= ROBOT_RADIUS + 0.045))
        else:
            grid = largest_component(self.free_grid)

        self.free_points = np.stack(grid_xy(*np.argwhere(grid).T), -1).astype(np.float32)
        self.room_free_points = {}
        for rn, box in self.rooms.items():
            x0, x1, y0, y1 = box
            in_rm = (self.free_points[:, 0] >= x0) & (self.free_points[:, 0] <= x1) & (self.free_points[:, 1] >= y0) & (self.free_points[:, 1] <= y1)
            pts = self.free_points[in_rm]
            self.room_free_points[rn] = pts if len(pts) else nearest_free(grid, room_center(box))[None]

        if not exists(self.adj):
            names = tuple(self.rooms)
            self.adj = {rn: tuple(n for n in names if n != rn) or (rn,) for rn in names}

def load_layout_json(path: Path) -> Layout:
    """Load a real2sim JSON layout: {rooms, adj?, walls, furniture?, clutter?, floor_patches?}."""
    spec = json.loads(Path(path).read_text())
    rooms = {k: (*sorted((float(b[0]), float(b[1]))), *sorted((float(b[2]), float(b[3])))) for k, b in spec['rooms'].items()}
    pools: dict[str, list[Geom]] = {k: [] for k in POOL_CAP}

    for w in spec.get('walls', ()):
        hh = 0.5 * float(w.get('height', WALL_HEIGHT))
        kind = 'outer_wall' if w.get('outer') else 'wall'
        pools['walls'].append(Geom('box', float(w['cx']), float(w['cy']), hh, (float(w['sx']), float(w['sy']), hh), float(w.get('yaw', 0.)), tuple(w.get('rgba', (0.78, 0.74, 0.68, 1.))), kind))

    for f in spec.get('furniture', ()):
        cx, cy, hh, yaw = float(f['cx']), float(f['cy']), 0.5 * float(f.get('height', 0.22)), float(f.get('yaw', 0.))
        rgba = tuple(f.get('rgba', (0.55, 0.42, 0.28, 1.)))
        if f.get('shape', 'box') in ('cyl', 'circle'):
            r = float(f.get('radius', f.get('sx', 0.1)))
            pools['vis_cyls'].append(Geom('cyl', cx, cy, hh, (r, hh, 0.), 0., rgba))
            pools['col_cyls'].append(Geom('cyl', cx, cy, 0.13, (r, 0.13, 0.), 0., (0., 0., 0., 0.), 'furniture'))
        else:
            sx, sy = float(f['sx']), float(f['sy'])
            pools['vis_boxes'].append(Geom('box', cx, cy, hh, (sx, sy, hh), yaw, rgba))
            pools['col_boxes'].append(Geom('box', cx, cy, 0.13, (sx, sy, 0.13), yaw, (0., 0., 0., 0.), 'furniture'))

    for c in spec.get('clutter', ()):
        shape, cx, cy, yaw = c.get('shape', 'box'), float(c['cx']), float(c['cy']), float(c.get('yaw', 0.))
        rgba = tuple(c.get('rgba', (0.72, 0.45, 0.28, 1.)))
        if shape == 'sphere':
            r = float(c.get('radius', c.get('sx', 0.06)))
            pools['clutter_spheres'].append(Geom('sphere', cx, cy, r, (r, 0., 0.), 0., rgba, 'clutter'))
        elif shape in ('cyl', 'circle'):
            r, hc = float(c.get('radius', c.get('sx', 0.06))), 0.5 * float(c.get('height', 0.12))
            pools['clutter_cyls'].append(Geom('cyl', cx, cy, hc, (r, hc, 0.), 0., rgba, 'clutter'))
        else:
            sx, sy, sz = float(c['sx']), float(c['sy']), 0.5 * float(c.get('height', 0.12))
            pools['clutter_boxes'].append(Geom('box', cx, cy, sz, (sx, sy, sz), yaw, rgba, 'clutter'))

    for fp in spec.get('floor_patches', ()):
        pools['floor_patches'].append(Geom('box', float(fp['cx']), float(fp['cy']), 0.0015, (float(fp['sx']), float(fp['sy']), 0.0015), 0., tuple(fp.get('rgba', (0.52, 0.48, 0.44, 1.)))))
    if not pools['floor_patches']:
        for x0, x1, y0, y1 in rooms.values():
            pools['floor_patches'].append(Geom('box', 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0015, (0.5 * (x1 - x0) + 0.01, 0.5 * (y1 - y0) + 0.01, 0.0015), 0., (0.52, 0.48, 0.44, 1.)))

    adj = {k: tuple(v) for k, v in spec['adj'].items()} if 'adj' in spec else None
    return Layout(rooms = rooms, pools = pools, adj = adj)

def resolve_layout(layout_seed: int, layout_path: str | None = None, clutter_seed: int | None = None) -> Layout:
    return load_layout_json(Path(layout_path)) if exists(layout_path) else generate_apartment(layout_seed, clutter_seed = clutter_seed)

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
)

class _ProceduralApartment:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.fx = 1. if seed == 10_000 else (-1. if self.rng.random() < 0.5 else 1.)
        self.fy = 1. if seed == 10_000 else (-1. if self.rng.random() < 0.5 else 1.)
        self.pools: dict[str, list[Geom]] = {k: [] for k in POOL_CAP}
        self.door_pts: list[np.ndarray] = []

    def box(self, cx, cy, cz, sx, sy, sz, yaw = 0., rgba = (0.8, 0.8, 0.8, 1.), kind = '') -> Geom:
        y = (math.pi - yaw) if self.fx < 0 else yaw
        return Geom('box', self.fx * cx, self.fy * cy, cz, (sx, sy, sz), -y if self.fy < 0 else y, rgba, kind)

    def cyl(self, cx, cy, cz, r, hh, rgba = (0.6, 0.6, 0.6, 1.), kind = '') -> Geom:
        return Geom('cyl', self.fx * cx, self.fy * cy, cz, (r, hh, 0.), 0., rgba, kind)

    def place(self, shape: str, cx, cy, sx, sy, door_pad = 0.24, gap = 0.04) -> bool:
        fcx, fcy = self.fx * cx, self.fy * cy
        if any(abs(fcx - float(d[0])) < sx + door_pad and abs(fcy - float(d[1])) < sy + door_pad for d in self.door_pts):
            return False
        placed = (*self.pools['col_boxes'], *self.pools['col_cyls'])
        if any(abs(fcx - g.cx) < sx + g.size[0] + gap and abs(fcy - g.cy) < sy + (g.size[1] if g.shape == 'box' else g.size[0]) + gap for g in placed):
            return False

        if shape == 'box' and len(self.pools['col_boxes']) < POOL_CAP['col_boxes']:
            self.pools['col_boxes'].append(Geom('box', fcx, fcy, 0.13, (sx, sy, 0.13), 0., (0., 0., 0., 0.), 'furniture'))
        elif shape == 'cyl' and len(self.pools['col_cyls']) < POOL_CAP['col_cyls']:
            self.pools['col_cyls'].append(Geom('cyl', fcx, fcy, 0.13, (sx, 0.13, 0.), 0., (0., 0., 0., 0.), 'furniture'))
        else:
            return False
        return True

    def add_table(self, cx, cy, sx, sy, h, color, accent = True) -> bool:
        if not self.place('box', cx, cy, sx, sy, door_pad = 0.26, gap = 0.08):
            return False
        self.pools['vis_boxes'].append(self.box(cx, cy, h, sx, sy, 0.015, 0., color))
        leg_hh = 0.5 * (h - 0.015)
        for lx in (-1., 1.):
            for ly in (-1., 1.):
                self.pools['vis_cyls'].append(self.cyl(cx + lx * (sx - 0.025), cy + ly * (sy - 0.025), leg_hh, 0.014, leg_hh, self.dwood_c))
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

        x_sp = float(rng.uniform(-0.30, -0.18))
        y_sw = float(rng.uniform(-0.04, 0.08))
        y_se = float(rng.uniform(-0.08, 0.04))
        x_ba = float(rng.uniform(0.54, 0.64))
        cl_x1, cl_y0, cl_y1 = float(rng.uniform(2.00, 2.06)), y_se, float(rng.uniform(1.00, 1.10))

        wall_c = (float(rng.uniform(0.77, 0.84)), float(rng.uniform(0.72, 0.79)), float(rng.uniform(0.65, 0.72)), 1.)
        out_c = (wall_c[0] * 0.94, wall_c[1] * 0.94, wall_c[2] * 0.93, 1.)
        self.sofa_c = PROC_PAL['sofa'][int(rng.integers(0, len(PROC_PAL['sofa'])))]
        self.sofa_d = tuple(c * 0.82 for c in self.sofa_c[:3]) + (1.,)
        self.wood_c = PROC_PAL['wood'][int(rng.integers(0, len(PROC_PAL['wood'])))]
        self.dwood_c = tuple(c * 0.68 for c in self.wood_c[:3]) + (1.,)
        self.duvet_c = PROC_PAL['duvet'][int(rng.integers(0, len(PROC_PAL['duvet'])))]
        self.rug_c = PROC_PAL['rug'][int(rng.integers(0, len(PROC_PAL['rug'])))]

        self.canon = dict(
            living = (mx0 + ht, x_sp - ht, my0 + ht, y_sw - ht), kitchen = (mx0 + ht, x_sp - ht, y_sw + ht, my1 - ht),
            bedroom = (x_sp + ht, mx1 - ht, y_se + ht, my1 - ht), study = (x_sp + ht, x_ba - ht, my0 + ht, y_se - ht),
            bathroom = (x_ba + ht, mx1 - ht, my0 + ht, y_se - ht), closet = (mx1 + ht, cl_x1 - ht, cl_y0 + ht, cl_y1 - ht),
        )

        def wx(y, a, b, rgba, kind):
            return self.box(0.5 * (a + b), y, hh, 0.5 * (b - a), ht, hh, 0., rgba, kind)

        def wy(x, a, b, rgba, kind):
            return self.box(x, 0.5 * (a + b), hh, ht, 0.5 * (b - a), hh, 0., rgba, kind)

        walls = [
            wy(mx0, my0 - ht, my1 + ht, out_c, 'outer_wall'), wx(my1, mx0 - ht, mx1 + ht, out_c, 'outer_wall'),
            wx(my0, mx0 - ht, mx1 + ht, out_c, 'outer_wall'), wy(mx1, my0 - ht, cl_y0 + ht, out_c, 'outer_wall'),
            wx(cl_y1, mx1 - ht, cl_x1 + ht, out_c, 'outer_wall'), wx(cl_y0, mx1 - ht, cl_x1 + ht, out_c, 'outer_wall'),
            wy(cl_x1, cl_y0 - ht, cl_y1 + ht, out_c, 'outer_wall'),
        ]
        if my1 - cl_y1 > 0.04:
            walls.append(wy(mx1, cl_y1 - ht, my1 + ht, out_c, 'outer_wall'))

        y_mid = 0.5 * (y_sw + y_se)
        walls.append(wx(y_se, x_ba - ht, mx1 + ht, wall_c, 'wall'))
        door_specs = (
            ('x', y_sw, mx0,   x_sp,  rng.uniform(mx0 + 0.56, x_sp - 0.50),            rng.uniform(0.60, 0.72)),
            ('y', x_sp, my0,   y_mid, rng.uniform(my0 + 0.44, min(y_sw, y_se) - 0.42), rng.uniform(0.56, 0.64)),
            ('y', x_sp, y_mid, my1,   rng.uniform(max(y_sw, y_se) + 0.42, my1 - 0.44), rng.uniform(0.56, 0.64)),
            ('x', y_se, x_sp,  x_ba,  rng.uniform(x_sp + 0.34, x_ba - 0.34),           0.54),
            ('y', x_ba, my0,   y_se,  rng.uniform(my0 + 0.44, y_se - 0.44),            0.54),
            ('y', mx1,  cl_y0, cl_y1, rng.uniform(cl_y0 + 0.38, cl_y1 - 0.38),         0.54),
        )
        for axis, coord, lo, hi, dc, dw in door_specs:
            d0, d1 = max(lo + 0.08, float(dc) - 0.5 * float(dw)), min(hi - 0.08, float(dc) + 0.5 * float(dw))
            mk = wx if axis == 'x' else wy
            walls.extend(mk(coord, a, b, wall_c, 'wall') for a, b in ((lo, d0), (d1, hi)) if b - a > 0.06)
            px, py = (0.5 * (d0 + d1), coord) if axis == 'x' else (coord, 0.5 * (d0 + d1))
            self.door_pts.append(np.array([self.fx * px, self.fy * py], np.float32))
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
                vb.extend([self.box(scx, scy + s * (ssy - 0.045), 0.11, ssx, 0.045, 0.065, 0., self.sofa_d), self.box(scx - ssx + 0.105, scy + s * ssy * 0.45, 0.155, 0.04, 0.075, 0.04, 0., (0.92, 0.84, 0.66, 1.))])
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
        gx, gy, in_fp = footprint_grid(self.rooms)
        obs = [g for k in ('walls', 'col_boxes', 'col_cyls') for g in self.pools[k]]
        packed, clr_bfs = pack_obstacles(obs), ROBOT_RADIUS + 0.045
        clear_map = obstacle_clearance(np.stack((gx.ravel(), gy.ravel()), -1), packed).reshape(GRID_NX, GRID_NY) >= clr_bfs
        cur_grid = largest_component(in_fp & clear_map)
        anchors = [xy_to_grid(*nearest_free(cur_grid, room_center(box))) for box in self.rooms.values()]
        base_pts = np.stack(grid_xy(*np.argwhere(cur_grid).T), -1).astype(np.float32)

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

    def build(self, num_clutter_range: tuple[int, int], clutter_seed: int | None) -> Layout:
        self._build_shell()
        self._furnish()
        crng = np.random.default_rng(clutter_seed) if exists(clutter_seed) else self.rng
        free_grid = self._populate_clutter(crng, num_clutter_range)
        return Layout(rooms = self.rooms, pools = self.pools, adj = PROC_ADJ, free_grid = free_grid)

def generate_apartment(seed: int, *, num_clutter_range: tuple[int, int] = CLUTTER_RANGE, clutter_seed: int | None = None) -> Layout:
    return _ProceduralApartment(seed).build(num_clutter_range, clutter_seed)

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
    if g.shape == 'cyl':
        return g.size, math.hypot(sx, sy), (sx, sx, sy)
    return g.size, sx, (sx, sx, sx)

def set_geom_bounds(model: mujoco.MjModel, gid: int, size, rbound: float, aabb):
    model.geom_size[gid], model.geom_rbound[gid], model.geom_aabb[gid] = size, rbound, [0., 0., 0., *aabb]
    bid = int(model.geom_bodyid[gid])
    if bid > 0 and model.body_bvhnum[bid] == 1 and int(model.body_bvhadr[bid]) >= 0:
        model.bvh_aabb[int(model.body_bvhadr[bid])] = [0., 0., 0., *aabb]

def build_apartment_model() -> tuple[mujoco.MjModel, dict, np.ndarray, np.ndarray]:
    add, dd = ET.SubElement, microduck_dir()
    root = ET.parse(str(dd / 'robot_groundcontact.xml')).getroot()
    if exists(root.find('compiler')):
        root.find('compiler').set('meshdir', str((dd / 'assets').resolve()))

    sc = ET.fromstring(SCENE_XML)
    root.append(sc.find('visual'))
    asset = default(root.find('asset'), lambda: add(root, 'asset'))
    for el in sc.find('asset'):
        asset.append(el)
    wb = root.find('worldbody')
    assert exists(wb)
    for el in sc.find('worldbody'):
        wb.append(el)

    pools = {}
    for key, cap, prefix, gtype, sz, mode, kw in POOL_SPECS:
        names = []
        for k in range(cap):
            nm = f'{prefix}_{k}'
            attrs = dict(name = nm, type = gtype, size = sz, rgba = '0.7 0.7 0.7 1', group = kw.get('grp', '0'))
            if mode == 'static':
                attrs.update(pos = '0 0 -5', contype = '0', conaffinity = '0')
                if gtype == 'box':
                    attrs['euler'] = '0 0 0.001'
                add(wb, 'geom', **attrs)
            elif mode == 'mocap':
                body = add(wb, 'body', name = f'{nm}_b', mocap = 'true', pos = '0 0 -5', quat = '1 0 0 0')
                add(body, 'geom', pos = '0 0 0', contype = '1', conaffinity = '1', **attrs)
            else:
                body = add(wb, 'body', name = f'{nm}_b', pos = f'{0.35 * k:.2f} -10 -4.94', quat = '1 0 0 0')
                add(body, 'freejoint', name = f'{nm}_j')
                add(body, 'geom', pos = '0 0 0', mass = kw['mass'], friction = kw['fric'], solref = '0.008 0.6', contype = '1', conaffinity = '1', **attrs)
            names.append(nm)
        pools[key] = names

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

    pool_ids = {k: [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ns] for k, ns in pools.items()}
    stereo_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'stereo_rig')
    obs_gids = {g for k in COLLIDE_KEYS for g in pool_ids[k]}
    non_duck = {0, stereo_bid} | {int(model.geom_bodyid[g]) for g in obs_gids}

    pool_ids.update(
        stereo_rig_mid = int(model.body_mocapid[stereo_bid]),
        goal_marker = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'goal_marker'),
        obs_gids = obs_gids,
        duck_bodies = {b for b in range(1, model.nbody) if b not in non_duck},
    )
    return model, pool_ids, home_qpos, home_ctrl

def world_goal_to_event(pose: Tensor, goal_xy: Tensor, scale: float = GOAL_SCALE) -> Tensor:
    xy, cy, sy = pose[..., :2], pose[..., 2:3], pose[..., 3:4]
    rot = rearrange(safe_cat((cy, sy, -sy, cy), dim = -1), '... (i j) -> ... i j', i = 2, j = 2)
    dxy_b = einsum(rot, goal_xy - xy, '... i j, ... j -> ... i')
    dist = (reduce(dxy_b.square(), '... d -> ... 1', 'sum') + 1e-8).sqrt()
    return safe_cat((norm_xy(goal_xy), (dxy_b / scale).tanh(), (dist / scale).tanh(), dxy_b / (dist + 1e-4)), dim = -1)

class MicroDuckApartmentEnv:
    def __init__(self, walker: LearnedCommandWalker, layout_seed: int = 10_000, layout_path: str | None = None, horizon: int = 110, seed: int = 0):
        self.walker, self.layout_seed, self.layout_path, self.horizon = walker, layout_seed, layout_path, horizon
        self.rng = np.random.default_rng(seed)

        self.model, self.pool_ids, self.home_qpos, self.home_ctrl = build_apartment_model()
        self.data = mujoco.MjData(self.model)
        self.vel_buf = np.zeros(6, np.float64)
        self._ray_gid, self._ray_dist, self._multiray_has_normal = np.full(N_RAYS, -1, np.int32), np.full(N_RAYS, -1., np.float64), True
        self._clutter_qpos = self.data.qpos[len(self.home_qpos):].copy()

        self._stereo_opt, self._view_opt = mujoco.MjvOption(), mujoco.MjvOption()
        self._stereo_opt.geomgroup[1:5], self._view_opt.geomgroup[3:5] = 0, 0
        self._stereo_renderer = mujoco.Renderer(self.model, height = VISION_H, width = VISION_W)
        self._stereo_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self._stereo_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

        self.layout: Layout | None = None
        self.step_count, self.kin = 0, {}

    def close(self):
        close_renderer(self._stereo_renderer)
        self._stereo_renderer = None

    def apply_layout(self, lay: Layout) -> Layout:
        self.layout = lay
        for key in STATIC_KEYS:
            items = lay.pools[key]
            for i, gid in enumerate(self.pool_ids[key]):
                item = items[i] if i < len(items) else None
                bid = int(self.model.geom_bodyid[gid])
                mid = int(self.model.body_mocapid[bid]) if bid > 0 else -1
                if exists(item):
                    pos, quat, (sz, rb, bb) = [item.cx, item.cy, item.cz], yaw_quat(item.yaw), geom_bounds(item)
                    # Keep group-4 collision envelopes opaque (alpha=1) so mj_multiRay hits them; group 4 is hidden in all renderers.
                    self.model.geom_rgba[gid] = (*item.rgba[:3], 1.) if int(self.model.geom_group[gid]) == 4 else item.rgba
                else:
                    pos, quat, sz, rb, bb = [0., 0., -5.], [1., 0., 0., 0.], (0.005, 0.005, 0.005), 0.01, (0.005, 0.005, 0.005)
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
                    self.model.geom_rgba[gid] = it.rgba
                    sz, rb, bb = geom_bounds(it)
                    self.data.qpos[qadr:qadr + 7] = [it.cx, it.cy, it.cz, *yaw_quat(it.yaw)]
                else:
                    sz, rb, bb = park_sz[key], 0.07, (0.04, 0.04, 0.04)
                    self.data.qpos[qadr:qadr + 7] = [0.35 * slot, -10., -4.96, 1., 0., 0., 0.]
                set_geom_bounds(self.model, gid, sz, rb, bb)
                slot += 1

        self._clutter_qpos = self.data.qpos[len(self.home_qpos):].copy()
        return lay

    def load_layout(self, clutter_seed: int | None = None) -> Layout:
        return self.apply_layout(resolve_layout(self.layout_seed, self.layout_path, clutter_seed))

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
        mujoco.mj_camlight(self.model, self.data)

        bind_gl_ctx(self._stereo_renderer)
        views = []
        for cam in ('stereo_left', 'stereo_right'):
            self._stereo_renderer.update_scene(self.data, camera = cam, scene_option = self._stereo_opt)
            views.append(self._stereo_renderer.render().transpose(2, 0, 1))
        return obs, pose, np.stack(views).astype(np.uint8, copy = True)

    def room_of(self, x: float, y: float) -> str:
        for rn, (x0, x1, y0, y1) in self.layout.rooms.items():
            if x0 - 0.05 <= x <= x1 + 0.05 and y0 - 0.05 <= y <= y1 + 0.05:
                return rn
        return next(iter(self.layout.rooms))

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
        elif r.random() < prefer_adj and self.layout.adj.get(sr):
            adj = self.layout.adj[sr]
            gr = adj[int(r.integers(0, len(adj)))]
        else:
            others = [name for name in rnames if name != sr] or [sr]
            gr = others[int(r.integers(0, len(others)))]
        return sr, self.sample_point_in_room(sr, r), gr, self.sample_point_in_room(gr, r)

    def reset(self, clutter_seed: int | None = None, start_xy = None, start_yaw: float | None = None):
        self.load_layout(clutter_seed = default(clutter_seed, lambda: int(self.rng.integers(0, 2_000_000))))
        _, sample_start, _, goal = self.sample_cross_room_pair(self.rng, prefer_adj = 0.50)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:len(self.home_qpos)], self.data.qpos[len(self.home_qpos):] = self.home_qpos, self._clutter_qpos
        self.data.qpos[:2] = default(start_xy, sample_start)
        self.data.qpos[3:7] = yaw_quat(float(default(start_yaw, lambda: float(self.rng.uniform(-math.pi, math.pi)))))
        self.data.qvel[:], self.data.ctrl[:], self.step_count = 0., self.home_ctrl, 0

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
                    fr[12:84, 12:84] = np.repeat(np.repeat(pip_stereo[0].transpose(1, 2, 0), 3, 0), 3, 1)
                    fr[12:84, 88:160] = np.repeat(np.repeat(pip_stereo[1].transpose(1, 2, 0), 3, 0), 3, 1)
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

def _apt_worker(conn, ckpt_str: str, layout_seed: int, layout_path: str | None, horizon: int, seed: int):
    torch.set_num_threads(1)
    env = MicroDuckApartmentEnv(LearnedCommandWalker(Path(ckpt_str)), layout_seed, layout_path, horizon, seed)
    conn.send('ready')
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == 'close':
                break
            if cmd == 'reset':
                conn.send(env.reset())
            elif cmd == 'step':
                conn.send(env.step(payload[0], fail_on_collision = payload[1]))
            else:
                conn.send(env.sample_cross_room_pair(start_room = env.room_of(env.kin['x'], env.kin['y']), prefer_adj = 0.60)[3])
    finally:
        env.close()
        conn.close()

class SubprocVecEnv:
    def __init__(self, ckpt: Path, layout_seed: int, layout_path: str | None, num_envs: int, horizon: int, seed: int):
        ctx, self.conns, self.procs = mp.get_context('spawn'), [], []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target = _apt_worker, args = (child, str(ckpt), layout_seed, layout_path, horizon, seed + 100 * i), daemon = True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)

        pending = list(self.conns)
        while pending:
            for conn in mp_conn.wait(pending):
                assert conn.recv() == 'ready'
                pending.remove(conn)

    def reset_one(self, idx: int):
        self.conns[idx].send(('reset', None))
        return self.conns[idx].recv()

    def next_goal(self, idx: int) -> np.ndarray:
        self.conns[idx].send(('next_goal', None))
        return self.conns[idx].recv()

    def reset_all(self):
        for conn in self.conns:
            conn.send(('reset', None))
        return tuple(np.stack(x) for x in zip(*(conn.recv() for conn in self.conns)))

    def step(self, actions: np.ndarray, fail_on_collision: bool = True):
        for conn, act in zip(self.conns, actions):
            conn.send(('step', (act, fail_on_collision)))
        obs, poses, stereos, fells, truncs, hits = zip(*(conn.recv() for conn in self.conns))
        return np.stack(obs), np.stack(poses), np.stack(stereos), np.asarray(fells, bool), np.asarray(truncs, bool), np.asarray(hits, bool)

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
    if augment:
        s = torch.empty((x.shape[0], 1, 1, 1, 1), device = x.device, dtype = x.dtype).uniform_(0.92, 1.08)
        t = torch.empty((x.shape[0], 1, 1, 1, 1), device = x.device, dtype = x.dtype).uniform_(-0.06, 0.06)
        x = (x * s + t).clamp(-1., 1.)
    return x

class StereoVisionApartmentActor(nn.Module):
    def __init__(self, dim_state_in: int = DIM_ONBOARD, dim_event: int = DIM_EVENT, dim_hidden: int = 256, num_views: int = VISION_VIEWS):
        super().__init__()
        self.dim_state_in = dim_state_in
        self.vision = VisionSimba(
            dim = 32, channels = VISION_C, dim_out = 64, depth = 2, expansion_factor = 2., dim_proj = 16,
            image_size = (VISION_H, VISION_W), downsample_factor = 4, coord_conv = True,
            num_views = num_views, share_params = True, view_embed_mode = 'add', combine_views = 'concat',
        )
        self.vis_norm = nn.RMSNorm(self.vision.dim_out)
        self.state_enc = nn.Sequential(nn.Linear(dim_state_in + dim_event, 128), nn.SiLU(), nn.RMSNorm(128))
        self.net = MLP(self.vision.dim_out + 128, dim_hidden, dim_hidden, DIM_CMD, activation = nn.SiLU())

    def forward(self, state_onboard: Tensor, stereo_rgb: Tensor, event: Tensor) -> Tensor:
        if event.shape[-1] == 2:
            scale = state_onboard.new_tensor(POS_SCALE)
            pose = safe_cat((state_onboard[..., :2] * scale, state_onboard[..., 2:4]), dim = -1)
            event = world_goal_to_event(pose, event * scale)
        return self.net(safe_cat((self.vis_norm(self.vision(stereo_rgb)), self.state_enc(safe_cat((state_onboard, event), dim = -1))), dim = -1)).tanh()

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
def save_distance_map(crl: LatentRolloutContrastiveRL, env: MicroDuckApartmentEnv, device: torch.device, out_path: Path, title: str):
    lay = env.load_layout(clutter_seed = 999_001)
    pref = [r for r in ('bathroom', 'closet', 'kitchen', 'living') if r in lay.rooms]
    goal_rooms = (pref + [r for r in lay.rooms if r not in pref])[:4]
    styles = dict(outer_wall = ('#362e28', 5), wall = ('#55493f', 2), furniture = ('#8b6f56', 3), clutter = ('#d95f36', 4))

    fig, axes = plt.subplots(2, 2, figsize = (12., 7.2), dpi = 130)
    with temp_eval(crl):
        z_pts = crl.encode_goal(norm_xy(cast_tensor(lay.free_points, device = device)))
        for ax, gr in zip(axes.flat, goal_rooms):
            goal_xy = room_center(lay.rooms[gr])
            z_g = crl.encode_goal(norm_xy(cast_tensor(goal_xy[None], device = device))).expand_as(z_pts)
            dists = crl._pair_distance(z_pts, z_g).cpu().numpy()

            ax.set_facecolor('#d4d8da')
            for g in lay.obstacles:
                fc, z = styles.get(g.kind, ('#55493f', 2))
                if g.shape != 'box':
                    ax.add_patch(patches.Circle((g.cx, g.cy), g.size[0], facecolor = fc, edgecolor = '#222', lw = 0.5, zorder = z))
                else:
                    sx, sy = g.size[0], g.size[1]
                    c, s = math.cos(g.yaw), math.sin(g.yaw)
                    verts = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) @ np.array([[c, s], [-s, c]]) + np.array([g.cx, g.cy])
                    ax.add_patch(patches.Polygon(verts, closed = True, facecolor = fc, edgecolor = '#222', lw = 0.5, zorder = z))

            ax.scatter(lay.free_points[:, 0], lay.free_points[:, 1], c = dists, cmap = 'viridis_r', s = 14, alpha = 0.85, zorder = 1)
            ax.scatter([goal_xy[0]], [goal_xy[1]], c = '#1db954', edgecolors = '#111', s = 80, marker = '*', zorder = 7)
            ax.set(xlim = (-HALF_W - 0.08, HALF_W + 0.08), ylim = (-HALF_H - 0.08, HALF_H + 0.08), aspect = 'equal', xticks = [], yticks = [], title = f'{title} -> {gr.upper()}')
        for ax in axes.flat[len(goal_rooms):]:
            ax.axis('off')

    plt.tight_layout()
    out_path.parent.mkdir(parents = True, exist_ok = True)
    plt.savefig(str(out_path), bbox_inches = 'tight')
    plt.close()

@torch.no_grad()
def eval_episode(env: MicroDuckApartmentEnv, actor: StereoVisionApartmentActor, device: torch.device, *, cseed: int, goal_xy: np.ndarray, start_xy: np.ndarray, start_yaw: float, max_steps: int, render: bool = False) -> dict:
    obs, pose, stereo, _ = env.reset(clutter_seed = cseed, start_xy = start_xy, start_yaw = start_yaw)
    renderer = mujoco.Renderer(env.model, height = 540, width = 720) if render else None
    cam = mujoco.MjvCamera()
    cam.type, cam.distance, cam.azimuth, cam.elevation, cam.lookat[:] = mujoco.mjtCamera.mjCAMERA_FREE, 5.10, 128., -54., [0.05, 0., 0.05]
    env.model.geom_pos[env.pool_ids['goal_marker']] = [float(goal_xy[0]), float(goal_xy[1]), 0.008] if render else [0., 0., -5.]

    frames, dwell, fell, collided, reached, first_reach = [], 0, False, False, False, max_steps
    goal_t = cast_tensor(goal_xy, device = device)[None]

    for st in range(1, max_steps + 1):
        ev = world_goal_to_event(cast_tensor(pose, device = device)[None], goal_t)
        act = actor(cast_tensor(obs[:actor.dim_state_in], device = device)[None], stereo_to_float(cast_tensor(stereo, dtype = torch.uint8, device = device)[None]), ev)[0].cpu().numpy()
        obs, pose, stereo, term, _, hit = env.step(act, renderer = renderer, camera = cam, frames = frames if render else None, pip_stereo = stereo if render else None, fail_on_collision = True)
        if hit or term:
            collided, fell = hit, (term and not hit)
            break
        if float(np.linalg.norm(pose[:2] - goal_xy)) <= GOAL_RADIUS:
            first_reach = st if not reached else first_reach
            reached, dwell = True, dwell + 1
            if dwell >= 6:
                break

    if exists(renderer):
        close_renderer(renderer)
        bind_gl_ctx(env._stereo_renderer)
    return dict(reached = reached, first_reach = first_reach, dist = float(np.linalg.norm(pose[:2] - goal_xy)), fell = fell, collided = collided, frames = frames)

@torch.no_grad()
def eval_policy(env: MicroDuckApartmentEnv, actor: StereoVisionApartmentActor, device: torch.device, *, num_routes: int = 12, max_steps: int = 140, video_dir: Path | None = None, video_tag: str | None = None) -> dict:
    erng, results = np.random.default_rng(77_777), []
    with temp_eval(actor):
        for i in range(num_routes):
            cseed = 500_000 + i * 137
            rnames = list(env.load_layout(clutter_seed = cseed).rooms)
            sr = rnames[i % len(rnames)]
            others = [r for r in rnames if r != sr] or [sr]
            gr = others[int(erng.integers(0, len(others)))]
            _, s_xy, _, g_xy = env.sample_cross_room_pair(erng, start_room = sr, goal_room = gr)
            s_yaw = float(erng.uniform(-math.pi, math.pi))
            res = eval_episode(env, actor, device, cseed = cseed, goal_xy = g_xy, start_xy = s_xy, start_yaw = s_yaw, max_steps = max_steps)
            res.update(route = f'{sr}->{gr}', cseed = cseed, start_xy = s_xy, start_yaw = s_yaw, goal_xy = g_xy)
            results.append(res)

        if exists(video_dir):
            pfx, n_clips = (f'{video_tag}_', 2) if exists(video_tag) else ('', 3)
            for cases, fname in (([r for r in results if r['reached']][:n_clips], 'cross_room_successes.mp4'), ([r for r in results if not r['reached']][:n_clips], 'cross_room_failures.mp4')):
                frames = [f for r in cases for f in eval_episode(env, actor, device, cseed = r['cseed'], goal_xy = r['goal_xy'], start_xy = r['start_xy'], start_yaw = r['start_yaw'], max_steps = max_steps, render = True)['frames']]
                save_video(frames, video_dir / f'{pfx}{fname}')

    r_steps = [r['first_reach'] for r in results if r['reached']]
    return dict(
        reach = 100. * float(np.mean([r['reached'] for r in results])),
        steps = float(np.mean(r_steps)) if r_steps else float(max_steps),
        dist = float(np.mean([r['dist'] for r in results])),
        col = 100. * float(np.mean([r['collided'] for r in results])),
        falls = 100. * float(np.mean([r['fell'] for r in results])),
        summary = [(r['route'], r['reached'], r['collided'], r['fell']) for r in results],
    )

# training - Hyperbolic Geodesic Latent-Rollout Safe-CRL + Stereo VisionSimba

def sample_t(max_excl: Tensor, q: int) -> Tensor:
    return (torch.rand((max_excl.shape[0], q), device = max_excl.device) * rearrange(max_excl.float(), 'b -> b 1')).floor().long()

def sample_future_t(t_idx: Tensor, max_t: Tensor, gamma: float) -> Tensor:
    return (t_idx + sample_truncated_geometric((max_t - t_idx).clamp(min = 1), gamma, device = t_idx.device)).clamp(max = max_t)

def first_hit_steps(hit_b: Tensor, lens: Tensor, t_idx: Tensor) -> tuple[Tensor, Tensor]:
    steps = torch.arange(hit_b.shape[1], device = hit_b.device)
    fut_hit = rearrange(hit_b & (rearrange(steps, 't -> 1 t') < rearrange(lens, 'b -> b 1')), 'b t -> b 1 t') & (rearrange(steps, 't -> 1 1 t') >= rearrange(t_idx, 'b q -> b q 1'))
    has_hit = fut_hit.any(dim = -1)
    rem = (rearrange(lens, 'b -> b 1') - t_idx).clamp(min = 1)
    return torch.where(has_hit, fut_hit.long().argmax(dim = -1) - t_idx + 1, rem).clamp(min = 1), has_hit

def surv_targets(steps: Tensor, failed: Tensor, discount: float):
    return calc_survival_targets(steps.reshape(-1), failed = failed.reshape(-1), discount = discount, truncated = (~failed).reshape(-1), censor_truncated = True)

def any_fail_targets(hit_b: Tensor, fell_b: Tensor, lens: Tensor, t_idx: Tensor, discount: float):
    col_st, has_hit = first_hit_steps(hit_b, lens, t_idx)
    rem = (rearrange(lens, 'b -> b 1') - t_idx).clamp(min = 1)
    fell_q = repeat(fell_b, 'b -> b q', q = t_idx.shape[1])
    any_st = torch.where(has_hit & fell_q, torch.minimum(col_st, rem), torch.where(has_hit, col_st, rem))
    return surv_targets(any_st, has_hit | fell_q, discount)

def fetch_episodes(buffer: ReplayBuffer, n_ep: int, extra: tuple[str, ...], device: torch.device):
    batch = next(iter(buffer.dataloader(batch_size = n_ep, to_named_tuple = ('obs', 'pose', 'fell', 'collided', '_lens', *extra), shuffle = True)))
    obs_b, pose_b, fell_b, col_b, lens = tree_map_tensor_to_device((batch.obs, batch.pose, batch.fell, batch.collided, (batch.lens - 1).long().clamp(min = 1)), device)
    safe_max = torch.where(col_b | fell_b, (lens - 1).clamp(min = 1), lens)
    return batch, obs_b, pose_b[..., :2], fell_b, lens, safe_max

class RolloutState:
    def __init__(self, vec_env: SubprocVecEnv, num_envs: int, horizon: int, rng: np.random.Generator, device: torch.device):
        self.vec_env, self.num_envs, self.horizon, self.rng, self.device = vec_env, num_envs, horizon, rng, device
        self.halo_thresh = 0.045 / (LIDAR_MAX_RANGE - ROBOT_RADIUS)
        self.obs, self.pose, self.stereo, self.ep_goals = vec_env.reset_all()
        self.bufs = [self._new_buf(i) for i in range(num_envs)]
        self.stay_cnt = np.zeros(num_envs, np.int64)
        self.since_goal = np.zeros(num_envs, np.int64)
        self.seg_left = np.zeros(num_envs, np.int64)
        self.seg_act = np.zeros((num_envs, DIM_CMD), np.float32)
        self.ou_noise = np.zeros((num_envs, DIM_CMD), np.float32)

    def _new_buf(self, i: int) -> dict:
        return dict(o = [self.obs[i].copy()], p = [self.pose[i].copy()], s = [self.stereo[i].copy()], a = [], g = [], h = [])

    def collect(self, actor: StereoVisionApartmentActor, buffer: ReplayBuffer, *, strict: bool, is_warmup: bool, noise_std: float, eps_rand: float):
        actor.eval()
        for _ in range(self.horizon):
            expired = self.seg_left <= 0
            if expired.any():
                n = int(expired.sum())
                self.seg_left[expired] = self.rng.integers(5, 11, size = n)
                cmd = np.stack((self.rng.uniform(0.10, 1., n), self.rng.uniform(-1., 1., n)), -1)
                self.seg_act[expired] = np.where((self.rng.random(n) < 0.10)[:, None], [-1., 0.], cmd)
            self.seg_left -= 1

            if is_warmup:
                acts = self.seg_act.copy()
            else:
                with torch.no_grad():
                    acts = actor(
                        cast_tensor(self.obs[:, :DIM_ONBOARD], device = self.device),
                        stereo_to_float(cast_tensor(self.stereo, dtype = torch.uint8, device = self.device)),
                        norm_xy(cast_tensor(self.ep_goals, device = self.device)),
                    ).cpu().numpy()
                self.ou_noise = 0.7 * self.ou_noise + self.rng.normal(0., noise_std, acts.shape).astype(np.float32)
                acts = np.clip(acts + self.ou_noise, -1., 1.)
                rm = self.rng.random(self.num_envs) < eps_rand
                if rm.any():
                    acts[rm] = self.seg_act[rm]

            next_o, next_p, next_s, fells, truncs, hits = self.vec_env.step(acts, fail_on_collision = strict)
            for i, b in enumerate(self.bufs):
                for k, v in (('a', acts[i]), ('g', self.ep_goals[i]), ('o', next_o[i]), ('p', next_p[i]), ('s', next_s[i])):
                    b[k].append(v.copy())
                b['h'].append(bool(hits[i]) or (float(next_o[i, DIM_ONBOARD:].min()) < self.halo_thresh))
                self.obs[i], self.pose[i], self.stereo[i] = next_o[i], next_p[i], next_s[i]
                self.since_goal[i] += 1

                term_col = bool(strict and hits[i])
                if fells[i] or term_col or truncs[i] or len(b['a']) >= self.horizon:
                    if len(b['a']) >= 2:
                        buffer.store_episode(
                            obs = np.asarray(b['o'], np.float32), pose = np.asarray(b['p'], np.float32), stereo = np.asarray(b['s'], np.uint8),
                            action = np.vstack((b['a'], np.zeros((1, DIM_CMD), np.float32))), cmd_goal = np.vstack((b['g'], b['g'][-1:])),
                            hit_obs = np.asarray(b['h'] + [False], bool), fell = bool(fells[i]), collided = term_col,
                        )
                    self.obs[i], self.pose[i], self.stereo[i], self.ep_goals[i] = self.vec_env.reset_one(i)
                    self.bufs[i] = self._new_buf(i)
                    self.stay_cnt[i] = self.since_goal[i] = self.seg_left[i] = 0
                    self.ou_noise[i] = 0.
                elif float(np.linalg.norm(self.pose[i, :2] - self.ep_goals[i])) <= GOAL_RADIUS:
                    self.stay_cnt[i] += 1
                    if self.stay_cnt[i] >= 3:
                        self.ep_goals[i], self.stay_cnt[i], self.since_goal[i] = self.vec_env.next_goal(i), 0, 0
                else:
                    self.stay_cnt[i] = 0
                    if self.since_goal[i] >= 55:
                        self.ep_goals[i], self.since_goal[i] = self.vec_env.next_goal(i), 0

def critic_step(crl, col_critic, fall_critic, ema_col, ema_fall, c_opt, c_params, buffer, device, *, wm_horizon: int, gamma: float, hazard_gamma: float, update_surv_ema: bool = True):
    q, H = 2, wm_horizon
    batch, obs_b, pos, fell_b, lens, safe_max = fetch_episodes(buffer, min(128, buffer.num_episodes), ('action', 'hit_obs'), device)
    act_b, hit_b = tree_map_tensor_to_device((batch.action[:, :-1], batch.hit_obs[:, :-1]), device)

    b_sz = act_b.shape[0]
    b_idx = repeat(torch.arange(b_sz, device = device), 'b -> b q', q = q)
    lens_q, safe_q = rearrange(lens, 'b -> b 1'), rearrange(safe_max, 'b -> b 1')
    lens_h, safe_h = rearrange(lens, 'b -> b 1 1'), rearrange(safe_max, 'b -> b 1 1')
    safe_last = (safe_q - 1).clamp(min = 0)

    # 1) real-state contrastive pairs + 1-step survival targets
    t_idx = sample_t(lens, q).clamp(max = lens_q - 1)
    t_safe = t_idx.clamp(max = safe_last)
    fut_pos = pos[b_idx, sample_future_t(t_safe, safe_q, gamma)]
    col_st, has_hit = first_hit_steps(hit_b, lens, t_idx)
    col_t = surv_targets(col_st, has_hit, hazard_gamma)
    fall_t = surv_targets((lens_q - t_idx).clamp(min = 1), repeat(fell_b, 'b -> b q', q = q), hazard_gamma)
    any_t = any_fail_targets(hit_b, fell_b, lens, t_safe, hazard_gamma)

    # 2) H-step latent world-model rollouts + geometric future goals
    t0 = torch.where(torch.rand((b_sz, q), device = device) < 0.25, sample_t(lens, q).clamp(max = lens_q - 1), sample_t((lens - H).clamp(min = 0) + 1, q)).clamp(max = safe_last)
    offs = rearrange(torch.arange(H + 1, device = device), 'h -> 1 1 h')
    t_seq_raw = rearrange(t0, 'b q -> b q 1') + offs
    t_seq, t_act = t_seq_raw.minimum(lens_h), (rearrange(t0, 'b q -> b q 1') + offs[..., :-1]).minimum((lens_h - 1).clamp(min = 0))
    seq_fut_t = sample_future_t(t0, safe_q, gamma)
    seq_t = any_fail_targets(hit_b, fell_b, lens, rearrange(t_act, 'b q h -> b (q h)'), hazard_gamma)

    b_seq, next_t = rearrange(b_idx, 'b q -> b q 1'), t_seq_raw[..., 1:]
    rl = crl.representation_loss(
        obs_b[b_idx, t_safe].reshape(-1, DIM_CRITIC_OBS), norm_xy(fut_pos).reshape(-1, 2),
        obs_b[b_seq, t_seq].reshape(-1, H + 1, DIM_CRITIC_OBS), act_b[b_seq, t_act].reshape(-1, H, DIM_CMD), norm_xy(pos[b_idx, seq_fut_t]).reshape(-1, 2),
        valid_wm = (next_t <= lens_h).reshape(-1, H),
        valid_crl = ((next_t < rearrange(seq_fut_t, 'b q -> b q 1')) & (next_t <= safe_h)).reshape(-1, H),
        survival_target = any_t.survival_target, survival_weight = any_t.survival_weight,
        seq_survival_target = seq_t.survival_target.reshape(-1, H), seq_survival_weight = seq_t.survival_weight.reshape(-1, H),
    )

    surv_s, surv_a = obs_b[b_idx, t_idx].reshape(-1, DIM_CRITIC_OBS), act_b[b_idx, t_idx].reshape(-1, DIM_CMD)
    col_loss, fall_loss = col_critic.loss(surv_s, surv_a, col_t), fall_critic.loss(surv_s, surv_a, fall_t)
    step_opt(c_opt, rl.total + col_loss + fall_loss, c_params)
    crl.update_ema()
    if update_surv_ema:
        ema_col.update()
        ema_fall.update()
    return rl.crl.item(), rl.wm.item(), 0.5 * col_loss.item()

@torch.no_grad()
def score_candidates(crl, ema_col, ema_fall, roll_weights, obs: Tensor, cands: Tensor, goal: Tensor, *, wm_horizon: int, surv_eps: float = 1e-3) -> Tensor:
    b_sz, k, _ = cands.shape
    h = repeat(crl.encode_state(obs), 'b d -> (b k) d', k = k)
    a_flat = rearrange(cands, 'b k d -> (b k) d')
    zg_flat = repeat(crl.encode_goal(goal), 'b d -> (b k) 1 d', k = k)

    latents = []
    for _ in range(wm_horizon):
        h = crl.encoder.step(h, a_flat)
        latents.append(h)
    all_h = torch.stack(latents, dim = 1)

    goal_score = -einsum(crl.goal_distance(all_h, zg_flat), roll_weights, 'n h, h -> n').view(b_sz, k)
    lat_pen = survival_distance_penalty(crl.predict_survival(all_h).clamp(0., 1.).min(dim = -1).values, eps = surv_eps).view(b_sz, k)
    o_flat = repeat(obs, 'b d -> (b k) d', k = k)
    p_col = ema_col.ema_model.min_prob(o_flat, a_flat).view(b_sz, k)
    p_fall = ema_fall.ema_model.min_prob(o_flat, a_flat).view(b_sz, k)
    return z_score(goal_score, dim = -1) - 2.0 * survival_distance_penalty(p_col, eps = surv_eps) - lat_pen - survival_distance_penalty(p_fall, eps = surv_eps)

def actor_step(actor, ema_actor, crl, ema_col, ema_fall, roll_weights, a_opt, buffer, device, *, wm_horizon: int, gamma: float):
    q = 16
    batch, obs_b, pos, _, lens, safe_max = fetch_episodes(buffer, min(16, buffer.num_episodes), ('stereo', 'cmd_goal'), device)
    cmd_g_b = batch.cmd_goal[:, :-1].to(device)
    b_sz = obs_b.shape[0]
    b_idx = repeat(torch.arange(b_sz, device = device), 'b -> b q', q = q)
    t_idx = sample_t(lens, q).clamp(max = rearrange(lens - 1, 'b -> b 1'))

    fut_g = pos[b_idx, sample_future_t(t_idx, rearrange(safe_max, 'b -> b 1'), gamma)]
    stay_g, coin = pos[b_idx, t_idx], torch.rand((b_sz, q), device = device)
    rand_g = torch.where(rearrange(coin < 0.95, 'b q -> b q 1'), fut_g.roll(1, dims = 0), stay_g)
    goal = torch.where(rearrange(coin < 0.30, 'b q -> b q 1'), fut_g, torch.where(rearrange(coin < 0.60, 'b q -> b q 1'), cmd_g_b[b_idx, t_idx], rand_g))

    valid = ~(((goal - stay_g).norm(dim = -1) <= GOAL_RADIUS) & (coin < 0.95)).reshape(-1)
    if int(valid.sum()) < 4:
        return

    obs_v = obs_b[b_idx, t_idx].reshape(-1, DIM_CRITIC_OBS)[valid]
    goal_v = norm_xy(goal).reshape(-1, 2)[valid]
    stereo_v = stereo_to_float(batch.stereo[b_idx.cpu(), t_idx.cpu()].reshape(-1, *VISION_SHAPE)[valid.cpu()].to(device), augment = True)

    pred_act = actor(obs_v[:, :DIM_ONBOARD], stereo_v, goal_v)
    with frozen(crl), frozen(ema_col), frozen(ema_fall):
        cands = sample_action_candidates(pred_act, num_candidates = 24, noise_std = 0.35, uniform_frac = 0.30, bounds = (-1., 1.))
        weights = (2.5 * score_candidates(crl, ema_col, ema_fall, roll_weights, obs_v, cands, goal_v, wm_horizon = wm_horizon)).softmax(dim = -1)
        act_loss = (
            F.mse_loss(pred_act, einsum(weights, cands, 'b k, b k d -> b d'))
            + 0.03 * survival_distance_penalty(ema_col.ema_model.min_prob(obs_v, pred_act), eps = 1e-3).mean()
            + 0.01 * survival_distance_penalty(ema_fall.ema_model.min_prob(obs_v, pred_act), eps = 1e-3).mean()
        )
    step_opt(a_opt, act_loss, actor.parameters())
    ema_actor.update()

# main

def main(
    distance_type: str = 'hyperbolic',
    hyperbolic_curvature: float = 0.5,
    wm_horizon: int = 4,
    phase2_iters: int = 80,
    strict_col_start: int = 30,
    eval_every: int = 20,
    layout_seed: int = 10_000,
    layout_path: str | None = None,
    phase1_ckpt: str | None = None,
    eval_ckpt: str | None = None,
    video_dir: str = 'videos/microduck_apartment_hyperbolic',
    render_video: bool = True,
    seed: int = 0,
    device: str | None = None,
):
    assert distance_type in DISTANCE_TYPES, f'unknown distance_type {distance_type!r}'
    layout_path, phase1_ckpt, eval_ckpt, device = layout_path or None, phase1_ckpt or None, eval_ckpt or None, device or None
    dev, out_dir = select_device(device), Path(video_dir)
    out_dir.mkdir(parents = True, exist_ok = True)

    if exists(eval_ckpt):
        saved = torch.load(eval_ckpt, map_location = dev, weights_only = False)
        walker = LearnedCommandWalker(Path(default(phase1_ckpt, saved['walker_ckpt'])))
        eval_env = MicroDuckApartmentEnv(walker, int(saved.get('layout_seed', layout_seed)), default(layout_path, saved.get('layout_path')), horizon = 160, seed = seed + 9000)
        actor = StereoVisionApartmentActor(num_views = int(saved.get('vision_views', VISION_VIEWS))).to(dev)
        actor.load_state_dict(saved['actor'])
        try:
            final = eval_policy(eval_env, actor, dev, num_routes = 18, video_dir = out_dir if render_video else None)
        finally:
            eval_env.close()
        print(f'Eval ({eval_ckpt}) | reach={final["reach"]:.1f}% ({final["steps"]:.1f}st) col={final["col"]:.1f}% falls={final["falls"]:.1f}%', flush = True)
        return final

    walker_ckpt = Path(phase1_ckpt) if exists(phase1_ckpt) else find_walker(out_dir)
    if not walker_ckpt.exists():
        raise FileNotFoundError(f'Phase 1 walker not found at {walker_ckpt}. Pass --phase1_ckpt /path/to/supermimic_cmd_walker.pt.')

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    num_envs, horizon, warmup, grad_steps, gamma, hazard_gamma = 10, 110, 8, 32, 0.975, 0.65
    geom_tag = f'{distance_type}(c={hyperbolic_curvature},H={wm_horizon})' if distance_type.startswith('hyperbolic') else f'{distance_type}(H={wm_horizon})'
    print(f'[CRL {geom_tag} + Safe-CRL + Stereo VisionSimba] iters={phase2_iters} strict@{strict_col_start} layout={layout_path or f"#{layout_seed}"} device={dev}', flush = True)

    actor = StereoVisionApartmentActor().to(dev)
    ema_actor = make_ema(actor, 0.99, dev)
    crl = LatentRolloutContrastiveRL(
        dim_state = DIM_CRITIC_OBS, dim_action = DIM_CMD, dim_goal = 2,
        model_based = True, horizon = wm_horizon, dim_hidden = 256, dim_embed = 64, depth = 3,
        distance_type = distance_type, lse_reg_weight = 0.05, hyperbolic_curvature = hyperbolic_curvature,
        wm_loss_weight = 30., rollout_crl_weight = 1.,
        predict_survival = True, survival_loss_weight = 1., survival_depth = 2, detach_survival_hidden = True,
    ).to(dev)
    col_critic, fall_critic = TwinSurvivalCritic().to(dev), TwinSurvivalCritic().to(dev)
    ema_col, ema_fall = make_ema(col_critic, 0.985, dev), make_ema(fall_critic, 0.985, dev)

    c_params = [p for p in (*crl.parameters(), *col_critic.parameters(), *fall_critic.parameters()) if p.requires_grad]
    c_opt, a_opt = AdamW(c_params, lr = 1e-3, weight_decay = 1e-4), AdamW(actor.parameters(), lr = 3e-4, weight_decay = 1e-4)
    c_sched = CosineAnnealingLR(c_opt, T_max = max(1, phase2_iters - warmup), eta_min = 2e-4)
    a_sched = CosineAnnealingLR(a_opt, T_max = max(1, phase2_iters - warmup), eta_min = 6e-5)
    roll_weights = calc_step_weights(wm_horizon, mode = 'linear_grow', device = dev)

    buffer = ReplayBuffer(
        None, max_episodes = 1536, max_timesteps = horizon + 1, circular = True,
        fields = dict(obs = ('float', DIM_CRITIC_OBS), pose = ('float', DIM_POSE), stereo = ('uint8', VISION_SHAPE), action = ('float', DIM_CMD), cmd_goal = ('float', 2), hit_obs = 'bool'),
        meta_fields = dict(fell = 'bool', collided = 'bool'),
    )

    def save_ckpt(actor_sd: dict):
        torch.save(dict(actor = actor_sd, walker_ckpt = str(walker_ckpt), layout_seed = layout_seed, layout_path = layout_path, trainer = f'latent_crl_{distance_type}', hyperbolic_curvature = hyperbolic_curvature, vision_shape = VISION_SHAPE, vision_views = VISION_VIEWS), out_dir / 'microduck_apartment.pt')

    vec_env = SubprocVecEnv(walker_ckpt, layout_seed, layout_path, num_envs, horizon, seed + 1000)
    eval_env = MicroDuckApartmentEnv(LearnedCommandWalker(walker_ckpt), layout_seed, layout_path, horizon = 160, seed = seed + 9000)
    rollouts = RolloutState(vec_env, num_envs, horizon, rng, dev)
    best_score, best_sd, t_start = -1e9, None, time.perf_counter()

    try:
        with tqdm(range(1, phase2_iters + 1), desc = f'[CRL {distance_type}]', unit = 'it') as pbar:
            for it in pbar:
                strict = it >= strict_col_start
                progress = clamp((it - warmup) / max(1, phase2_iters - warmup), 0., 1.)
                rollouts.collect(actor, buffer, strict = strict, is_warmup = it <= warmup, noise_std = lerp(0.14 if strict else 0.30, 0.04, progress), eps_rand = 0.02 if strict else lerp(0.16, 0.04, progress))

                if it < warmup or buffer.num_episodes < 20:
                    pbar.set_postfix(stage = f'warmup {min(it, warmup)}/{warmup}', eps = buffer.num_episodes)
                    continue

                if it == warmup:
                    for m in (crl, col_critic, fall_critic):
                        m.train()
                    for _ in range(80):
                        critic_step(crl, col_critic, fall_critic, ema_col, ema_fall, c_opt, c_params, buffer, dev, wm_horizon = wm_horizon, gamma = gamma, hazard_gamma = hazard_gamma, update_surv_ema = False)
                    for e in (ema_col, ema_fall, ema_actor):
                        e.copy_params_from_model_to_ema()
                    continue

                for m in (crl, col_critic, fall_critic, actor):
                    m.train()
                stats = []
                for _ in range(grad_steps):
                    stats.append(critic_step(crl, col_critic, fall_critic, ema_col, ema_fall, c_opt, c_params, buffer, dev, wm_horizon = wm_horizon, gamma = gamma, hazard_gamma = hazard_gamma))
                    actor_step(actor, ema_actor, crl, ema_col, ema_fall, roll_weights, a_opt, buffer, dev, wm_horizon = wm_horizon, gamma = gamma)
                cl, wm, scol = np.mean(stats, axis = 0)
                c_sched.step()
                a_sched.step()

                mean_len = float(buffer.episode_lens[:buffer.num_episodes].mean()) - 1.
                pbar.set_postfix(len = f'{mean_len:.0f}', cl = f'{cl:.2f}', wm = f'{wm:.3f}', scol = f'{scol:.2f}')

                if divisible_by(it, eval_every) or it == phase2_iters:
                    ev = eval_policy(eval_env, ema_actor.ema_model, dev, num_routes = 12, video_dir = out_dir if render_video else None, video_tag = f'it{it}')
                    score = 2.5 * ev['reach'] - ev['col'] - ev['falls']
                    if score >= best_score:
                        best_score, best_sd = score, copy.deepcopy(ema_actor.ema_model.state_dict())
                        save_ckpt(best_sd)
                    tqdm.write(f'  [CRL {distance_type}] it {it:3d}/{phase2_iters} | len={mean_len:4.1f} | cl={cl:.2f} wm={wm:.3f} | reach={ev["reach"]:5.1f}% ({ev["steps"]:4.1f}st) col={ev["col"]:4.1f}% falls={ev["falls"]:4.1f}% | {time.perf_counter() - t_start:5.1f}s')
    finally:
        vec_env.close()

    actor.load_state_dict(default(best_sd, ema_actor.ema_model.state_dict()))
    save_ckpt(actor.state_dict())
    try:
        if render_video:
            save_distance_map(crl, eval_env, dev, out_dir / 'geodesic_distance_map.png', f'CRL {geom_tag}')
        final = eval_policy(eval_env, actor, dev, num_routes = 18, video_dir = out_dir if render_video else None)
    finally:
        eval_env.close()

    print(f'\n[Final 18-Route Zero-Col Eval ({geom_tag})] reach={final["reach"]:.1f}% ({final["steps"]:.1f}st) col={final["col"]:.1f}% falls={final["falls"]:.1f}% | {time.perf_counter() - t_start:.1f}s', flush = True)
    for route, ok, collided, fell in final['summary']:
        print(f'    {route:22s}: {"ZERO-COL OK" if ok else ("COLLIDED" if collided else ("FELL" if fell else "TIMEOUT"))}', flush = True)
    return final

if __name__ == '__main__':
    fire.Fire(main)
