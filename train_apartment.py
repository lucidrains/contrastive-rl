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
Hyperbolic Geodesic Contrastive RL for Generalized Robot Stereo-Vision Apartment Navigation.

Supports bipedal (MicroDuck) and quadrupedal (Unitree Go2) MJCF robots via `apartment_robots.py`
(`--robot unitree_go2`, `--robot microduck`, or any custom registered `RobotSpec`).

  - Contrastive RL:  Eysenbach et al. (2022), https://arxiv.org/abs/2206.07568
  - Hyperbolic GCRL: Klein et al. (2026), https://arxiv.org/abs/2610.20009
"""

from __future__ import annotations

import copy
import heapq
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
from contextlib import nullcontext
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
from torch_einops_utils import cast_tensor, frozen, lens_to_mask, masked_mean, safe_cat, shift_right, temp_eval, tree_map_tensor_to_device, z_score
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
from contrastive_rl_pytorch.latent_world_model import NormedResidualMLP, calc_step_weights, decay_grad
from apartment_inhabitants import (
    ApartmentInhabitants,
    DIM_DYN_OBS,
    InhabitantSafetyInfo,
    add_inhabitants_xml,
    is_still_action,
    resolve_inhabitant_ids,
)
from apartment_robots import (
    DEFAULT_ROBOT,
    DEFAULT_WORLD,
    DIM_CMD,
    DIM_CRITIC_AUG,
    DIM_CRITIC_OBS,
    DIM_EVENT,
    DIM_GOAL_FOURIER,
    DIM_IMU,
    DIM_ONBOARD,
    DIM_POSE,
    GRID_NX,
    GRID_NY,
    LOC_GRID_CELLS,
    LOC_GRID_NX,
    LOC_GRID_NY,
    MICRODUCK_SPEC,
    N_RAYS,
    UNITREE_GO2_SPEC,
    WORLD_UP,
    LearnedCommandWalker,
    RobotSpec,
    WorldConfig,
    get_robot,
    list_robots,
    microduck_dir,
    register_robot,
    train_phase1_walker,
    trunk_kinematics,
    unitree_go2_dir,
)

# default constants (canonical scale = 1.0; generalized configs use RobotSpec / WorldConfig)

_DEFAULT_TUNING = DEFAULT_ROBOT.tuning
PHYSICS_DT, N_SUBSTEPS, LOW_STEPS_PER_HIGH = DEFAULT_ROBOT.physics_dt, DEFAULT_ROBOT.n_substeps, DEFAULT_ROBOT.low_steps_per_high
ACTION_SCALE, KP_MULT, KV = float(_DEFAULT_TUNING.action_scale), _DEFAULT_TUNING.kp_mult, _DEFAULT_TUNING.kv
NUM_JOINTS, TRUNK_BODY, DIM_PROPRIO = DEFAULT_ROBOT.num_joints, 1, DEFAULT_ROBOT.dim_proprio
VX_MAX, W_MAX = _DEFAULT_TUNING.vx_max, _DEFAULT_TUNING.w_max

HALF_W, HALF_H = DEFAULT_WORLD.half_w, DEFAULT_WORLD.half_h
OFFICE_HALF_W, OFFICE_HALF_H = 2.60, 1.60
POS_SCALE = DEFAULT_WORLD.pos_scale
WALL_THICK, WALL_HEIGHT = DEFAULT_WORLD.wall_thick, DEFAULT_WORLD.wall_height
ROBOT_RADIUS, GOAL_RADIUS, GOAL_SCALE = DEFAULT_WORLD.robot_radius, DEFAULT_WORLD.goal_radius, DEFAULT_WORLD.goal_scale
CLUTTER_RANGE = (10, 16)
OFFICE_CLUTTER_RANGE = (8, 12)
ONE_WAY_GATE_CAP = 12
DOOR_VIS_RANGE, DOOR_VIS_FOV_TAN = DEFAULT_WORLD.door_vis_range, math.tan(math.radians(44.))
VIS_RAY_GROUPS = np.array([1, 0, 0, 0, 0, 1], np.uint8)

LIDAR_MAX_RANGE = DEFAULT_WORLD.lidar_max_range

VISION_VIEWS, VISION_C, VISION_H, VISION_W = 2, 3, 24, 24
VISION_SHAPE = (VISION_VIEWS, VISION_C, VISION_H, VISION_W)
STEREO_BASELINE, CAM_FWD_OFFSET, CAM_HEIGHT, CAM_FOVY, CAM_ELEV_DEG = (
    _DEFAULT_TUNING.stereo_baseline, _DEFAULT_TUNING.cam_fwd_offset, _DEFAULT_TUNING.cam_height, _DEFAULT_TUNING.cam_fovy, _DEFAULT_TUNING.cam_elev_deg,
)

DIM_LOC_CONF, DIM_LOC_FEAT = 4, 64
WALKER_VX_RATIO, WALKER_W_RATIO = _DEFAULT_TUNING.walker_vx_ratio, _DEFAULT_TUNING.walker_w_ratio

GRID_RES = DEFAULT_WORLD.grid_res
RAY_ANGLES = np.linspace(0., 2. * math.pi, N_RAYS, endpoint = False, dtype = np.float64)
RAY_COS, RAY_SIN = np.cos(RAY_ANGLES), np.sin(RAY_ANGLES)
RAY_GROUPS = np.array([1, 0, 0, 0, 1, 1], np.uint8)

POOL_SPECS = (
    ('walls',           64,  'wall', 'box',      '0.05 0.05 0.05',  'mocap',  {}),
    ('floor_patches',   16,  'fp',   'box',      '0.05 0.05 0.002', 'static', {}),
    ('vis_boxes',       144, 'vb',   'box',      '0.05 0.05 0.05',  'static', {}),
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

def norm_xy(xy: Tensor, world: WorldConfig = DEFAULT_WORLD) -> Tensor:
    return world.norm_xy(xy)

def goal_fourier(g_norm: Tensor) -> Tensor:
    feats = [g_norm, *(fn(f * g_norm) for f in (math.pi, 2. * math.pi, 4. * math.pi) for fn in (torch.sin, torch.cos))]
    return safe_cat(tuple(feats), dim = -1)

def augment_critic_obs(obs: Tensor, world: WorldConfig = DEFAULT_WORLD) -> Tensor:
    return world.augment_critic_obs(obs)

def surv_penalty(prob: Tensor, tol: float | None = None, eps: float = 1e-3) -> Tensor:
    pen = survival_distance_penalty(prob, eps = eps)
    return F.relu(pen - (-math.log(tol))) if exists(tol) else pen

def world_goal_to_event(pose: Tensor, goal_xy: Tensor, scale: float | None = None, world: WorldConfig = DEFAULT_WORLD) -> Tensor:
    return world.world_goal_to_event(pose, goal_xy, scale = scale)

def resolve_event(state: Tensor, event: Tensor, world: WorldConfig = DEFAULT_WORLD) -> Tensor:
    return world.resolve_event(state, event)

def pose_from_obs(obs: Tensor, world: WorldConfig = DEFAULT_WORLD) -> Tensor:
    return world.pose_from_obs(obs)

def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    return float(np.corrcoef(a, b)[0, 1]) if (a.std() > 0. and b.std() > 0.) else 0.

def bind_gl_ctx(renderer):
    if exists(gl_ctx := getattr(renderer, '_gl_context', None)):
        gl_ctx.make_current()

def close_renderer(renderer):
    if exists(renderer):
        bind_gl_ctx(renderer)  # bind own GL context before freeing mjrContext so another Renderer's FBO stays intact
        renderer.close()

def find_walker(out_dir: Path, robot: RobotSpec | str = DEFAULT_ROBOT) -> Path:
    return get_robot(robot).find_walker(out_dir)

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
    one_way: int = 0           # 0 = two-way, +1 = rooms[0] -> rooms[1], -1 = rooms[1] -> rooms[0]

class _OneWayGate(NamedTuple):
    door: Doorway
    from_room: str
    nx: float
    ny: float
    bid: int
    mid: int

def door_one_way_spec(door: Doorway, rooms: dict[str, tuple[float, float, float, float]]) -> tuple[str, str, float, float] | None:
    if door.one_way == 0 or not all(r in rooms for r in door.rooms):
        return None

    from_r, to_r = door.rooms if door.one_way > 0 else door.rooms[::-1]
    diff = room_center(rooms[to_r]) - room_center(rooms[from_r])

    if door.axis == 'x':
        return from_r, to_r, 0., (1. if diff[1] >= 0. else -1.)

    return from_r, to_r, (1. if diff[0] >= 0. else -1.), 0.

def _directed_adj_from_doors(rooms: dict, doors: tuple[Doorway, ...]) -> dict[str, tuple[str, ...]]:
    adj: dict[str, list[str]] = {rn: [] for rn in rooms}
    for d in doors:
        a, b = d.rooms
        if a in adj and b in adj:
            if d.one_way >= 0 and b not in adj[a]:
                adj[a].append(b)
            if d.one_way <= 0 and a not in adj[b]:
                adj[b].append(a)
    return {k: tuple(v) or (k,) for k, v in adj.items()}

def _directed_shortest_hops(adj: dict[str, tuple[str, ...]]) -> dict[str, dict[str, int]]:
    out = {}
    for src in adj:
        dist, q = {src: 0}, deque([src])
        while q:
            u = q.popleft()
            for v in adj.get(u, ()):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        out[src] = dist
    return out

def _add_one_way_floor_markers(pools: dict[str, list[Geom]], rooms: dict, doors: tuple[Doorway, ...], *, world: WorldConfig = DEFAULT_WORLD):
    """Green entry arrows and crimson exit threshold bars for one-way doorways."""
    s = world.scale
    vb = pools['vis_boxes']
    green, red = (0.14, 0.78, 0.36, 1.), (0.86, 0.22, 0.18, 1.)

    for d in doors:
        spec = door_one_way_spec(d, rooms)
        if not exists(spec) or len(vb) + 4 > POOL_CAP['vis_boxes']:
            continue

        _, _, nx, ny = spec
        ang = math.atan2(ny, nx)
        hx, hy = d.cx - 0.075 * s * nx, d.cy - 0.075 * s * ny
        bar_sz = (0.46 * d.width, 0.020 * s, 0.0022 * s) if d.axis == 'x' else (0.020 * s, 0.46 * d.width, 0.0022 * s)

        vb.append(Geom('box', d.cx - 0.17 * s * nx, d.cy - 0.17 * s * ny, 0.0042 * s, (0.085 * s, 0.022 * s, 0.0022 * s), ang, green, 'one_way_arrow'))

        for sgn in (-1., 1.):
            cx = hx - 0.032 * s * nx - sgn * 0.032 * s * ny
            cy = hy - 0.032 * s * ny + sgn * 0.032 * s * nx
            vb.append(Geom('box', cx, cy, 0.0044 * s, (0.052 * s, 0.018 * s, 0.0022 * s), ang - sgn * 0.785, green, 'one_way_arrow'))

        vb.append(Geom('box', d.cx + 0.075 * s * nx, d.cy + 0.075 * s * ny, 0.0044 * s, bar_sz, 0., red, 'one_way_stop'))

def room_center(box: tuple[float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1 = box
    return np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], np.float32)

def in_box(x, y, box: tuple[float, float, float, float], pad: float = 0.):
    x0, x1, y0, y1 = box
    return (x >= x0 - pad) & (x <= x1 + pad) & (y >= y0 - pad) & (y <= y1 + pad)

def grid_xy(ix, iy, world: WorldConfig = DEFAULT_WORLD):
    return world.grid_xy(ix, iy)

def xy_to_grid(x: float, y: float, world: WorldConfig = DEFAULT_WORLD) -> tuple[int, int]:
    return world.xy_to_grid(x, y)

def scale_geom(g: Geom, s: float) -> Geom:
    if math.isclose(s, 1.0):
        return g
    return g._replace(cx = g.cx * s, cy = g.cy * s, cz = g.cz * s, size = tuple(v * s for v in g.size))

def scale_doorway(d: Doorway, s: float) -> Doorway:
    if math.isclose(s, 1.0):
        return d
    return d._replace(cx = d.cx * s, cy = d.cy * s, width = d.width * s)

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
    nx_max, ny_max = grid.shape
    comp, queue = [], deque([start])
    visited[start] = True
    while queue:
        cx, cy = queue.popleft()
        comp.append((cx, cy))
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < nx_max and 0 <= ny < ny_max and grid[nx, ny] and not visited[nx, ny]:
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

def grid_points(grid: np.ndarray, world: WorldConfig = DEFAULT_WORLD) -> np.ndarray:
    return np.stack(world.grid_xy(*np.argwhere(grid).T), -1).astype(np.float32) if grid.any() else np.zeros((0, 2), np.float32)

def nearest_free(grid: np.ndarray, target_xy: np.ndarray, world: WorldConfig = DEFAULT_WORLD) -> np.ndarray:
    pts = grid_points(grid, world = world)
    return pts[int(np.argmin(((pts - target_xy[None]) ** 2).sum(-1)))]

def free_space_grid(rooms: dict[str, tuple[float, float, float, float]], packed: tuple, world: WorldConfig = DEFAULT_WORLD):
    xs, ys = world.grid_xy(np.arange(world.grid_nx, dtype = np.float32), np.arange(world.grid_ny, dtype = np.float32))
    gx, gy = np.meshgrid(xs, ys, indexing = 'ij')
    in_fp = np.logical_or.reduce([in_box(gx, gy, box, 0.5 * world.wall_thick + 0.015 * world.scale) for box in rooms.values()])
    clear = obstacle_clearance(np.stack((gx.ravel(), gy.ravel()), -1), packed).reshape(world.grid_nx, world.grid_ny)
    return gx, gy, largest_component(in_fp & (clear >= world.robot_radius + 0.045 * world.scale))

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
    world: WorldConfig = field(default_factory = lambda: DEFAULT_WORLD)

    obstacles: list[Geom] = field(init = False)
    packed: tuple = field(init = False)
    free_points: np.ndarray = field(init = False)
    room_free_points: dict[str, np.ndarray] = field(init = False)

    def __post_init__(self):
        self.pools = {k: list(self.pools.get(k, ()))[:POOL_CAP[k]] for k in POOL_CAP}
        self.obstacles = [g for k in COLLIDE_KEYS for g in self.pools[k]]
        self.packed = pack_obstacles(self.obstacles)

        grid = largest_component(self.free_grid) if exists(self.free_grid) else free_space_grid(self.rooms, self.packed, world = self.world)[2]
        self.free_points = grid_points(grid, world = self.world)
        self.room_free_points = {}
        for rn, box in self.rooms.items():
            pts = self.free_points[in_box(self.free_points[:, 0], self.free_points[:, 1], box)]
            self.room_free_points[rn] = pts if len(pts) else nearest_free(grid, room_center(box), world = self.world)[None]
        if not exists(self.adj):
            names = tuple(self.rooms)
            self.adj = {rn: tuple(n for n in names if n != rn) or (rn,) for rn in names}

    @property
    def blockable_doors(self) -> tuple[int, ...]:
        return tuple(i for i, d in enumerate(self.doors) if d.blockable)

    @property
    def one_way_doors(self) -> tuple[int, ...]:
        return tuple(i for i, d in enumerate(self.doors) if d.one_way != 0)

    @property
    def two_way_doors(self) -> tuple[int, ...]:
        return tuple(i for i, d in enumerate(self.doors) if d.one_way == 0)

def _add_door_blocker(pools: dict[str, list[Geom]], door: Doorway, door_idx: int, rng: np.random.Generator, *, world: WorldConfig = DEFAULT_WORLD) -> bool:
    if len(pools['col_boxes']) >= POOL_CAP['col_boxes']:
        return False

    s = world.scale
    kind, hw, hd = f'door_blocker_{door_idx}', 0.5 * door.width, float(rng.uniform(0.080 * s, 0.105 * s))
    u = lambda lo, hi: float(rng.uniform(lo * s, hi * s))
    def dgeom(shape, x, y, cz, sx, sy, sz, yaw = 0., rgba = (0., 0., 0., 0.)):
        if door.axis == 'x':
            return Geom(shape, door.cx + x, door.cy + y, cz, (sx, sy, sz), yaw, rgba, kind)
        return Geom(shape, door.cx + y, door.cy + x, cz, (sy, sx, sz) if shape == 'box' else (sx, sy, sz), -yaw, rgba, kind)

    dbox = lambda *a: dgeom('box', *a)
    dcyl = lambda x, y, cz, r, hh, rgba: dgeom('cyl', x, y, cz, r, hh, 0., 0., rgba)
    pools['col_boxes'].append(dbox(0., 0., 0.14 * s, max(hw - 0.005 * s, 0.05 * s), hd, 0.14 * s))
    vb, vc, pal = pools['vis_boxes'], pools['vis_cyls'], PROC_PAL['blocker']
    c1, c2, c3 = (pal[int(rng.integers(0, len(pal)))] for _ in range(3))
    style = int(rng.integers(0, 5))

    if style == 0:
        n_base, top_h = int(rng.integers(2, 4)), 0.
        seg = (door.width - 0.01 * s) / n_base
        for j in range(n_base):
            px, h, sv = -hw + 0.005 * s + (j + 0.5) * seg, u(0.17, 0.22), float(rng.uniform(0.072 * s, hd))
            top_h = max(top_h, h)
            vb.extend([
                dbox(px, u(-0.012, 0.012), 0.5 * h, 0.48 * seg, sv, 0.5 * h, float(rng.uniform(-0.08, 0.08)), (c1, c2, c3)[j % 3]),
                dbox(px, 0., h + 0.004 * s, 0.46 * seg, 0.014 * s, 0.005 * s, 0., (0.90, 0.84, 0.68, 1.)),
            ])
        th = u(0.065, 0.090)
        vb.append(dbox(u(-0.06, 0.06), 0., top_h + 0.5 * th, min(0.11 * s, 0.34 * hw), 0.068 * s, 0.5 * th, float(rng.uniform(-0.22, 0.22)), c3))
    elif style == 1:
        bh = u(0.17, 0.21)
        vb.extend([
            dbox(0., 0., 0.5 * bh + 0.015 * s, hw - 0.012 * s, hd - 0.008 * s, 0.5 * bh - 0.015 * s, 0., c1),
            dbox(0., 0., bh + 0.014 * s, hw - 0.006 * s, hd, 0.022 * s, 0., c2),
            dbox(u(-0.10, 0.10), 0., bh + 0.060 * s, 0.085 * s, 0.058 * s, 0.032 * s, float(rng.uniform(-0.25, 0.25)), c3),
        ])
    elif style == 2 and len(vc) + 6 <= POOL_CAP['vis_cyls']:
        r = (door.width - 0.01 * s) / 6.
        for j in range(3):
            px, h = -hw + 0.005 * s + (2 * j + 1) * r, u(0.20, 0.25)
            vc.extend([dcyl(px, 0., 0.5 * h, r * 0.96, 0.5 * h, c1 if j != 1 else c2), dcyl(px, 0., h + 0.008 * s, r, 0.010 * s, c3)])
    elif style == 3:
        gh = u(0.22, 0.26)
        vb.extend([
            dbox(0., 0., 0.060 * s, hw - 0.008 * s, 0.040 * s, 0.060 * s, 0., c1),
            dbox(0., 0., gh - 0.018 * s, hw - 0.006 * s, 0.032 * s, 0.020 * s, 0., c1),
            dbox(0., 0., 0.170 * s, hw - 0.008 * s, 0.038 * s, 0.024 * s, 0., c2),
            *[dbox(lerp(-hw + 0.04 * s, hw - 0.04 * s, j / 4.), 0., 0.5 * gh, 0.018 * s, 0.026 * s, 0.5 * gh, 0., c3 if j % 2 else c1) for j in range(5)],
        ])
    else:
        su1, su2, h1, h2 = 0.55 * (hw - 0.01 * s), 0.43 * (hw - 0.01 * s), u(0.20, 0.25), u(0.17, 0.22)
        u1, u2 = -hw + 0.01 * s + su1, hw - 0.01 * s - su2
        vb.extend([
            dbox(u1, 0., 0.5 * h1, su1, hd - 0.010 * s, 0.5 * h1, 0., c1),
            dbox(u1, 0., 0.5 * h1, 0.018 * s, hd - 0.003 * s, 0.5 * h1 + 0.004 * s, 0., c3),
            dbox(u1, 0., h1 + 0.016 * s, 0.045 * s, 0.016 * s, 0.016 * s, 0., (0.18, 0.18, 0.20, 1.)),
            dbox(u2, 0., 0.5 * h2, su2, hd - 0.006 * s, 0.5 * h2, 0., c2),
            dbox(u2, 0., h2 + 0.012 * s, su2 + 0.006 * s, hd, 0.014 * s, 0., c3),
        ])
    return True

def _select_and_apply_door_blocks(
    rooms: dict, pools: dict, doors: tuple[Doorway, ...], rng: np.random.Generator,
    *, block_doorways: bool, door_block_prob: float, forced_block_door: int | None, world: WorldConfig = DEFAULT_WORLD,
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
    s = world.scale
    door, base_obs = doors[chosen], [g for k in ('walls', 'col_boxes', 'col_cyls') for g in pools[k]]
    sz = (0.5 * door.width - 0.005 * s, 0.105 * s, 0.14 * s) if door.axis == 'x' else (0.105 * s, 0.5 * door.width - 0.005 * s, 0.14 * s)
    pts = grid_points(free_space_grid(rooms, pack_obstacles([*base_obs, Geom('box', door.cx, door.cy, 0.14 * s, sz, 0., (0.,) * 4, f'door_blocker_{chosen}')]), world = world)[2], world = world)
    if len(pts) and all(in_box(pts[:, 0], pts[:, 1], box).any() for box in rooms.values()) and _add_door_blocker(pools, door, chosen, rng, world = world):
        door_mask[blockable.index(chosen)] = 1.
        return (chosen,), door_mask
    return (), door_mask

def populate_procedural_clutter(
    rooms: dict[str, tuple[float, float, float, float]], pools: dict[str, list[Geom]],
    door_pts: list[np.ndarray], crng: np.random.Generator, num_clutter_range: tuple[int, int],
    *, world: WorldConfig = DEFAULT_WORLD,
) -> np.ndarray:
    s = world.scale
    obs = [g for k in ('walls', 'col_boxes', 'col_cyls') for g in pools[k]]
    base_obs = [g for g in obs if not g.kind.startswith('door_blocker_')]
    packed, clr_bfs = pack_obstacles(obs), world.robot_radius + 0.045 * world.scale
    gx, gy, cur_grid = free_space_grid(rooms, packed, world = world)
    if not cur_grid.any():
        return cur_grid
    anchors = [world.xy_to_grid(*nearest_free(cur_grid, room_center(box), world = world)) for box in rooms.values()]
    base_grid = cur_grid if len(base_obs) == len(obs) else free_space_grid(rooms, pack_obstacles(base_obs), world = world)[2]
    base_pts = grid_points(base_grid, world = world)
    if not len(base_pts):
        return cur_grid

    n_target = int(crng.integers(num_clutter_range[0], num_clutter_range[1] + 1)) if num_clutter_range[1] > 0 else 0
    clut_b, clut_c, clut_s = pools['clutter_boxes'], pools['clutter_cyls'], pools['clutter_spheres']
    box_pal, cyl_pal, sph_pal = PROC_PAL['clutter']

    for _ in range(n_target * 14):
        if len(clut_b) + len(clut_c) + len(clut_s) >= n_target:
            break
        pt = base_pts[int(crng.integers(0, len(base_pts)))]
        cx, cy = float(pt[0]), float(pt[1])
        if any(math.hypot(cx - float(d[0]), cy - float(d[1])) < 0.30 * s for d in door_pts):
            continue

        u = float(crng.random())
        if u < 0.56 and len(clut_b) < POOL_CAP['clutter_boxes']:
            sx, sy, sz, yaw = float(crng.uniform(0.052 * s, 0.092 * s)), float(crng.uniform(0.045 * s, 0.080 * s)), float(crng.uniform(0.048 * s, 0.072 * s)), float(crng.uniform(-math.pi, math.pi))
            rad, dst = math.hypot(sx, sy), clut_b
            geom = Geom('box', cx, cy, sz, (sx, sy, sz), yaw, box_pal[int(crng.integers(0, len(box_pal)))], 'clutter')
        elif u < 0.82 and len(clut_c) < POOL_CAP['clutter_cyls']:
            r, hc = float(crng.uniform(0.048 * s, 0.078 * s)), float(crng.uniform(0.048 * s, 0.072 * s))
            rad, dst = r, clut_c
            geom = Geom('cyl', cx, cy, hc, (r, hc, 0.), 0., cyl_pal[int(crng.integers(0, len(cyl_pal)))], 'clutter')
        elif len(clut_s) < POOL_CAP['clutter_spheres']:
            r = float(crng.uniform(0.052 * s, 0.072 * s))
            rad, dst = r, clut_s
            geom = Geom('sphere', cx, cy, r, (r, 0., 0.), 0., sph_pal[int(crng.integers(0, len(sph_pal)))], 'clutter')
        else:
            continue

        if float(obstacle_clearance(np.array([[cx, cy]], np.float32), packed)[0]) < rad + 0.055 * s:
            continue

        r_pad = rad + clr_bfs + world.grid_res
        ix0, ix1 = max(0, int(math.floor((cx - r_pad + world.half_w) / world.grid_res))), min(world.grid_nx - 1, int(math.ceil((cx + r_pad + world.half_w) / world.grid_res)))
        iy0, iy1 = max(0, int(math.floor((cy - r_pad + world.half_h) / world.grid_res))), min(world.grid_ny - 1, int(math.ceil((cy + r_pad + world.half_h) / world.grid_res)))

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

def layout_from_spec(
    spec: dict, *, clutter_seed: int | None = None, block_doorways: bool = False,
    door_block_prob: float = 0.8, forced_block_door: int | None = None, world: WorldConfig | None = None,
) -> Layout:
    """Build a real2sim Layout from a dict: {rooms, adj?, walls, doors?, furniture?, clutter?, floor_patches?, procedural_clutter?, world_scale?}."""
    spec_scale = float(spec.get('world_scale', 1.0))
    wcfg = default(world, lambda: WorldConfig(scale = spec_scale, robot_radius = ROBOT_RADIUS * spec_scale))
    s = wcfg.scale
    ratio = s / max(spec_scale, 1e-6)
    rooms = {k: (*sorted((float(b[0]) * ratio, float(b[1]) * ratio)), *sorted((float(b[2]) * ratio, float(b[3]) * ratio))) for k, b in spec['rooms'].items()}
    pools: dict[str, list[Geom]] = {k: [] for k in POOL_CAP}
    f = lambda d, k, dv = 0.: float(d.get(k, dv))

    def add_item(d: dict, default_h: float, default_r: float, default_rgba: tuple, kind: str, *, with_col: bool = False):
        shape, cx, cy, yaw = d.get('shape', 'box'), f(d, 'cx') * ratio, f(d, 'cy') * ratio, f(d, 'yaw')
        hh, rgba = 0.5 * f(d, 'height', default_h / ratio) * ratio, tuple(d.get('rgba', default_rgba))
        col_hh = 0.13 * s
        if shape == 'sphere':
            r = f(d, 'radius', f(d, 'sx', default_r / ratio)) * ratio
            pools['clutter_spheres'].append(Geom('sphere', cx, cy, r, (r, 0., 0.), 0., rgba, kind))
        elif shape in ('cyl', 'circle'):
            r = f(d, 'radius', f(d, 'sx', default_r / ratio)) * ratio
            pools['vis_cyls' if with_col else 'clutter_cyls'].append(Geom('cyl', cx, cy, hh, (r, hh, 0.), 0., rgba, '' if with_col else kind))
            if with_col:
                pools['col_cyls'].append(Geom('cyl', cx, cy, col_hh, (r, col_hh, 0.), 0., (0.,) * 4, kind))
        else:
            sx, sy = f(d, 'sx') * ratio, f(d, 'sy') * ratio
            pools['vis_boxes' if with_col else 'clutter_boxes'].append(Geom('box', cx, cy, hh, (sx, sy, hh), yaw, rgba, '' if with_col else kind))
            if with_col:
                pools['col_boxes'].append(Geom('box', cx, cy, col_hh, (sx, sy, col_hh), yaw, (0.,) * 4, kind))

    cseed = default(clutter_seed, 0)
    use_dr = bool(spec.get('sim2real_dr', False)) and exists(clutter_seed) and int(clutter_seed) > 0
    dr_rng = np.random.default_rng((int(cseed) * 2654435761 + 17) % (2 ** 32)) if use_dr else None
    j_rgb = (lambda rgba, mag: tuple(round(clamp(float(rgba[i]) + float(dr_rng.uniform(-mag, mag)), 0.10, 0.96), 3) for i in range(3)) + (1.0,)) if use_dr else (lambda rgba, mag: tuple(rgba))
    wall_shift = dr_rng.uniform(-0.14, 0.14, size = 3) if use_dr else np.zeros(3)

    for w in spec.get('walls', ()):
        hh = 0.5 * f(w, 'height', wcfg.wall_height / ratio) * ratio
        base_rgba = tuple(w.get('rgba', (0.78, 0.74, 0.68, 1.)))
        rgba = tuple(round(clamp(float(base_rgba[i]) + float(wall_shift[i]) + float(dr_rng.uniform(-0.03, 0.03)), 0.18, 0.95), 3) for i in range(3)) + (1.0,) if use_dr else base_rgba
        pools['walls'].append(Geom('box', f(w, 'cx') * ratio, f(w, 'cy') * ratio, hh, (f(w, 'sx') * ratio, f(w, 'sy') * ratio, hh), f(w, 'yaw'), rgba, 'outer_wall' if w.get('outer') else 'wall'))
    doors = tuple(Doorway(str(d['axis']), f(d, 'cx') * ratio, f(d, 'cy') * ratio, f(d, 'width') * ratio, tuple(d.get('rooms', ('', ''))), bool(d.get('blockable', True)), int(d.get('one_way', 0))) for d in spec.get('doors', ()))
    for fn in spec.get('furniture', ()):
        if use_dr and dr_rng.random() < 0.15:
            continue
        item = dict(fn)
        if use_dr:
            item['rgba'] = list(j_rgb(item.get('rgba', (0.55, 0.42, 0.28, 1.)), 0.14))
            ncx = f(item, 'cx') + float(dr_rng.uniform(-0.035, 0.035)) * spec_scale
            ncy = f(item, 'cy') + float(dr_rng.uniform(-0.035, 0.035)) * spec_scale
            if all(math.hypot(ncx * ratio - d.cx, ncy * ratio - d.cy) > 0.24 * s for d in doors):
                item['cx'], item['cy'] = ncx, ncy
            if item.get('shape', 'box') == 'box':
                item['sx'] = max(0.045 * spec_scale, f(item, 'sx') + float(dr_rng.uniform(-0.02, 0.02)) * spec_scale)
                item['sy'] = max(0.045 * spec_scale, f(item, 'sy') + float(dr_rng.uniform(-0.02, 0.02)) * spec_scale)
        add_item(item, 0.22 * s, 0.1 * s, (0.55, 0.42, 0.28, 1.), 'furniture', with_col = True)
    for c in spec.get('clutter', ()):
        add_item(c, 0.12 * s, 0.06 * s, (0.72, 0.45, 0.28, 1.), 'clutter')

    fps = spec.get('floor_patches', ())
    if fps:
        fp_list = []
        for p in fps:
            is_rug = f(p, 'cz', 0.0015 * spec_scale) > 0.0025 * spec_scale
            if use_dr and is_rug and dr_rng.random() < 0.25:
                continue
            rgba = j_rgb(p.get('rgba', (0.52, 0.48, 0.44, 1.)), 0.12 if is_rug else 0.10)
            fp_list.append(Geom('box', f(p, 'cx') * ratio, f(p, 'cy') * ratio, f(p, 'cz', 0.0015) * ratio, (f(p, 'sx') * ratio, f(p, 'sy') * ratio, f(p, 'sz', 0.0015) * ratio), f(p, 'yaw'), rgba))
        if use_dr and len(fp_list) < POOL_CAP['floor_patches'] and dr_rng.random() < 0.45:
            rboxes = [b for b in rooms.values() if (b[1] - b[0]) > 0.65 * s and (b[3] - b[2]) > 0.65 * s]
            if rboxes:
                rx0, rx1, ry0, ry1 = rboxes[int(dr_rng.integers(0, len(rboxes)))]
                rsx, rsy = float(dr_rng.uniform(0.16 * s, 0.34 * s)), float(dr_rng.uniform(0.16 * s, 0.34 * s))
                rcx = clamp(0.5 * (rx0 + rx1) + float(dr_rng.uniform(-0.14 * s, 0.14 * s)), rx0 + rsx, rx1 - rsx)
                rcy = clamp(0.5 * (ry0 + ry1) + float(dr_rng.uniform(-0.14 * s, 0.14 * s)), ry0 + rsy, ry1 - rsy)
                rc = tuple(round(float(v), 3) for v in dr_rng.uniform(0.24, 0.82, size = 3)) + (1.0,)
                fp_list.append(Geom('box', rcx, rcy, 0.004 * s, (rsx, rsy, 0.002 * s), 0.0, rc))
        if use_dr and dr_rng.random() < 0.50:
            for d in doors:
                if len(fp_list) >= POOL_CAP['floor_patches']:
                    break
                sx_s, sy_s = (0.5 * d.width, 0.018 * s) if d.axis == 'x' else (0.018 * s, 0.5 * d.width)
                fp_list.append(Geom('box', d.cx, d.cy, 0.0032 * s, (sx_s, sy_s, 0.0012 * s), 0.0, (0.20, 0.22, 0.25, 1.0)))
        pools['floor_patches'] = fp_list[:POOL_CAP['floor_patches']]
    else:
        pools['floor_patches'] = [
            Geom('box', 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0015 * s, (0.5 * (x1 - x0) + 0.01 * s, 0.5 * (y1 - y0) + 0.01 * s, 0.0015 * s), 0., j_rgb((0.52, 0.48, 0.44, 1.), 0.10))
            for x0, x1, y0, y1 in rooms.values()
        ]
    brng = np.random.default_rng(int(cseed) + 1_000_003) if block_doorways else np.random.default_rng(int(cseed))
    blocked_doors, door_mask = _select_and_apply_door_blocks(
        rooms, pools, doors, brng,
        block_doorways = block_doorways, door_block_prob = door_block_prob, forced_block_door = forced_block_door, world = wcfg,
    )
    if any(d.one_way != 0 for d in doors):
        _add_one_way_floor_markers(pools, rooms, doors, world = wcfg)
    free_grid = None
    if bool(spec.get('procedural_clutter', False)) and not spec.get('clutter'):
        clutter_range = tuple(int(v) for v in spec.get('clutter_range', CLUTTER_RANGE))
        door_pts = [np.array([d.cx, d.cy], np.float32) for d in doors]
        free_grid = populate_procedural_clutter(rooms, pools, door_pts, np.random.default_rng(int(cseed)), clutter_range, world = wcfg)
    adj = _directed_adj_from_doors(rooms, doors) if any(d.one_way != 0 for d in doors) else ({k: tuple(v) for k, v in spec['adj'].items()} if 'adj' in spec else None)
    return Layout(rooms = rooms, pools = pools, adj = adj, free_grid = free_grid, doors = doors, blocked_doors = blocked_doors, door_mask = door_mask, world = wcfg)

def load_layout_json(
    path: Path, *, clutter_seed: int | None = None, block_doorways: bool = False,
    door_block_prob: float = 0.8, forced_block_door: int | None = None, world: WorldConfig | None = None,
) -> Layout:
    return layout_from_spec(
        json.loads(Path(path).read_text()),
        clutter_seed = clutter_seed, block_doorways = block_doorways,
        door_block_prob = door_block_prob, forced_block_door = forced_block_door, world = world,
    )

def resolve_layout(layout_seed: int, layout_path: str | None = None, clutter_seed: int | None = None, *, aliased_maze: bool = False, office: bool = False, one_way_doors: bool = False, world: WorldConfig = DEFAULT_WORLD, **kw) -> Layout:
    if exists(layout_path):
        return load_layout_json(Path(layout_path), clutter_seed = clutter_seed, world = world, **kw)
    if aliased_maze:
        return _AliasedGridMaze(world = world).build(**kw)
    if office:
        return _OfficeSpace(layout_seed, world = world).build(OFFICE_CLUTTER_RANGE, clutter_seed, one_way_doors = one_way_doors, **kw)
    return _ProceduralApartment(layout_seed, world = world).build(CLUTTER_RANGE, clutter_seed, one_way_doors = one_way_doors, **kw)

# perceptually aliased 5x3 identical-room grid maze (negative control for memoryless localization)

MAZE_COLS, MAZE_ROWS = 5, 3
MAZE_CELL, MAZE_DOOR_W, MAZE_WALL_HEIGHT = 0.80, 0.48, 0.72
MAZE_EDGES = (
    ((0, 0), (0, 1)), ((0, 0), (1, 0)), ((0, 1), (0, 2)), ((0, 1), (1, 1)),
    ((0, 2), (1, 2)), ((1, 0), (2, 0)), ((1, 2), (2, 2)), ((2, 0), (2, 1)),
    ((2, 1), (2, 2)), ((2, 1), (3, 1)), ((3, 0), (3, 1)), ((3, 0), (4, 0)),
    ((3, 1), (3, 2)), ((3, 1), (4, 1)), ((3, 2), (4, 2)), ((4, 1), (4, 2)),
)

class _AliasedGridMaze:
    """
    15 identical rooms on a 5x3 grid (scaled by `world.scale`).
    Per-cell uniform tall walls and floors with identical centered doorways eliminate single-frame
    appearance leaks, while asymmetric connectivity lets recurrent memory uniquely lock on across 2-3 rooms.
    """
    def __init__(self, world: WorldConfig = DEFAULT_WORLD):
        self.world = world

    def build(self, **_kw) -> Layout:
        s = self.world.scale
        s = self.world.scale
        cell, door_w, wh, wt = 0.80 * s, 0.48 * s, 0.72 * s, self.world.wall_thick
        ht, hh = 0.5 * wt, 0.5 * wh
        x0_all, y0_all = -0.5 * MAZE_COLS * cell, -0.5 * MAZE_ROWS * cell
        x1_all, y1_all = -x0_all, -y0_all
        wall_c, floor_c = (0.78, 0.74, 0.68, 1.), (0.52, 0.50, 0.47, 1.)
        open_edges = {tuple(sorted(e)) for e in MAZE_EDGES}
        pools: dict[str, list[Geom]] = {k: [] for k in POOL_CAP}

        wx = lambda y, a, b, kind = 'wall': Geom('box', 0.5 * (a + b), y, hh, (0.5 * (b - a), ht, hh), 0., wall_c, kind)
        wy = lambda x, a, b, kind = 'wall': Geom('box', x, 0.5 * (a + b), hh, (ht, 0.5 * (b - a), hh), 0., wall_c, kind)
        walls, floors, rooms, doors = [], [], {}, []
        adj_l = {f'r{c}{r}': [] for r in range(MAZE_ROWS) for c in range(MAZE_COLS)}

        def add_boundary(axis: str, coord: float, lo: float, hi: float, a: str, b: str, is_open: bool):
            mk = wx if axis == 'x' else wy
            if not is_open:
                walls.append(mk(coord, lo - ht, hi + ht))
                return
            mid = 0.5 * (lo + hi)
            d0, d1 = mid - 0.5 * door_w, mid + 0.5 * door_w
            walls.extend((mk(coord, lo - ht, d0), mk(coord, d1, hi + ht)))
            px, py = (mid, coord) if axis == 'x' else (coord, mid)
            doors.append(Doorway(axis, px, py, door_w, (a, b), False))
            adj_l[a].append(b)
            adj_l[b].append(a)

        # Per-cell outer wall segments & floor slabs match interior geometry identically (zero vertex-shading leak)
        for c in range(MAZE_COLS):
            rx0, rx1 = x0_all + c * cell, x0_all + (c + 1) * cell
            walls.extend((wx(y0_all, rx0 - ht, rx1 + ht, 'outer_wall'), wx(y1_all, rx0 - ht, rx1 + ht, 'outer_wall')))
        for r in range(MAZE_ROWS):
            ry0, ry1 = y0_all + r * cell, y0_all + (r + 1) * cell
            walls.extend((wy(x0_all, ry0 - ht, ry1 + ht, 'outer_wall'), wy(x1_all, ry0 - ht, ry1 + ht, 'outer_wall')))
            for c in range(MAZE_COLS):
                rx0, rx1 = x0_all + c * cell, x0_all + (c + 1) * cell
                rooms[f'r{c}{r}'] = (rx0 + ht, rx1 - ht, ry0 + ht, ry1 - ht)
                floors.append(Geom('box', 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1), 0.0015 * s, (0.5 * cell + ht, 0.5 * cell + ht, 0.0015 * s), 0., floor_c))
                if c + 1 < MAZE_COLS:
                    add_boundary('y', rx1, ry0, ry1, f'r{c}{r}', f'r{c + 1}{r}', ((c, r), (c + 1, r)) in open_edges)
                if r + 1 < MAZE_ROWS:
                    add_boundary('x', ry1, rx0, rx1, f'r{c}{r}', f'r{c}{r + 1}', ((c, r), (c, r + 1)) in open_edges)

        pools['walls'], pools['floor_patches'] = walls, floors
        return Layout(rooms = rooms, pools = pools, adj = {k: tuple(v) for k, v in adj_l.items()}, doors = tuple(doors), world = self.world)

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
    def __init__(self, seed: int, world: WorldConfig = DEFAULT_WORLD):
        self.world = world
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
        return populate_procedural_clutter(self.rooms, self.pools, self.door_pts, crng, num_clutter_range, world = self.world)

    ONE_WAY_MAP: dict[int, int] = {0: 1, 1: -1, 2: 1, 3: -1}

    def build(
        self, num_clutter_range: tuple[int, int], clutter_seed: int | None,
        *, block_doorways: bool = False, door_block_prob: float = 0.8, forced_block_door: int | None = None, one_way_doors: bool = False,
    ) -> Layout:
        self._build_shell()
        self._furnish()
        if one_way_doors:
            self.doors = [d._replace(one_way = self.ONE_WAY_MAP.get(i, 0)) for i, d in enumerate(self.doors)]
        s = self.world.scale
        if abs(s - 1.0) > 1e-6:
            self.rooms = {rn: tuple(v * s for v in b) for rn, b in self.rooms.items()}
            self.pools = {k: [scale_geom(g, s) for g in gs] for k, gs in self.pools.items()}
            self.doors = [scale_doorway(d, s) for d in self.doors]
            self.door_pts = [p * s for p in self.door_pts]
        crng, doors = (np.random.default_rng(clutter_seed) if exists(clutter_seed) else self.rng), tuple(self.doors)
        brng = np.random.default_rng(int(clutter_seed) + 1_000_003 if exists(clutter_seed) else int(self.rng.integers(0, 2**31 - 1))) if block_doorways else self.rng
        blocked_doors, door_mask = _select_and_apply_door_blocks(
            self.rooms, self.pools, doors, brng,
            block_doorways = block_doorways, door_block_prob = door_block_prob, forced_block_door = forced_block_door, world = self.world,
        )
        if one_way_doors:
            _add_one_way_floor_markers(self.pools, self.rooms, doors, world = self.world)
        adj = _directed_adj_from_doors(self.rooms, doors) if (one_way_doors or type(self) is not _ProceduralApartment) else PROC_ADJ
        return Layout(
            rooms = self.rooms, pools = self.pools, adj = adj, free_grid = self._populate_clutter(crng, num_clutter_range),
            doors = doors, blocked_doors = blocked_doors, door_mask = door_mask, world = self.world,
        )

# 6-zone modern office floor plan (5.0m x 3.04m canonical, ~1.7x apartment area) with outer-ring one-way badge gates

OFFICE_FLOOR_PAL = dict(
    reception = (0.62, 0.56, 0.48, 1.), open_office = (0.42, 0.48, 0.56, 1.), conference = (0.38, 0.42, 0.48, 1.),
    eng_lab = (0.56, 0.59, 0.61, 1.), lounge = (0.55, 0.50, 0.44, 1.), pantry = (0.68, 0.66, 0.60, 1.),
)

class _OfficeSpace(_ProceduralApartment):
    """6-zone office: open_office -> conference -> eng_lab (N), reception <- lounge <- pantry (S), central two-way lounge <-> conference."""
    ONE_WAY_MAP: dict[int, int] = {0: 1, 1: 1, 2: 1, 3: -1, 4: -1, 5: -1}

    def __init__(self, seed: int, world: WorldConfig | None = None):
        super().__init__(seed, world = default(world, lambda: DEFAULT_WORLD.with_extent(OFFICE_HALF_W, OFFICE_HALF_H)))

    def _build_shell(self):
        rng, ht, hh = self.rng, 0.5 * WALL_THICK, 0.5 * WALL_HEIGHT
        mx0, mx1, my0, my1 = -2.50, 2.50, -1.52, 1.52
        x_l, x_r, y_m = float(rng.uniform(-0.90, -0.82)), float(rng.uniform(0.82, 0.90)), float(rng.uniform(-0.04, 0.04))
        wall_c, out_c = (0.84, 0.85, 0.86, 1.), (0.76, 0.78, 0.80, 1.)
        self.sofa_c, self.sofa_d = (0.24, 0.38, 0.52, 1.), (0.18, 0.29, 0.40, 1.)
        self.wood_c, self.dwood_c = (0.62, 0.46, 0.30, 1.), (0.34, 0.27, 0.22, 1.)
        self.desk_c, self.metal_c = (0.88, 0.87, 0.84, 1.), (0.24, 0.26, 0.30, 1.)

        self.canon = dict(
            reception = (mx0 + ht, x_l - ht, my0 + ht, y_m - ht), open_office = (mx0 + ht, x_l - ht, y_m + ht, my1 - ht),
            conference = (x_l + ht, x_r - ht, y_m + ht, my1 - ht), eng_lab = (x_r + ht, mx1 - ht, y_m + ht, my1 - ht),
            lounge = (x_l + ht, x_r - ht, my0 + ht, y_m - ht), pantry = (x_r + ht, mx1 - ht, my0 + ht, y_m - ht),
        )
        def seg(axis: str, coord: float, a: float, b: float, rgba: tuple, kind: str) -> Geom:
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            if axis == 'x':
                return self.box(mid, coord, hh, half, ht, hh, 0., rgba, kind)
            return self.box(coord, mid, hh, ht, half, hh, 0., rgba, kind)

        walls = [
            seg('y', mx0, my0 - ht, my1 + ht, out_c, 'outer_wall'),
            seg('y', mx1, my0 - ht, my1 + ht, out_c, 'outer_wall'),
            seg('x', my0, mx0 - ht, mx1 + ht, out_c, 'outer_wall'),
            seg('x', my1, mx0 - ht, mx1 + ht, out_c, 'outer_wall'),
        ]
        door_specs = (
            ('x', y_m, mx0, x_l, rng.uniform(mx0 + 0.58, x_l - 0.56), 0.66, ('reception', 'open_office')),
            ('y', x_l, y_m, my1, rng.uniform(y_m + 0.54, my1 - 0.54), 0.64, ('open_office', 'conference')),
            ('y', x_r, y_m, my1, rng.uniform(y_m + 0.54, my1 - 0.54), 0.64, ('conference', 'eng_lab')),
            ('x', y_m, x_r, mx1, rng.uniform(x_r + 0.56, mx1 - 0.58), 0.66, ('pantry', 'eng_lab')),
            ('y', x_r, my0, y_m, rng.uniform(my0 + 0.54, y_m - 0.54), 0.64, ('lounge', 'pantry')),
            ('y', x_l, my0, y_m, rng.uniform(my0 + 0.54, y_m - 0.54), 0.64, ('reception', 'lounge')),
            ('x', y_m, x_l, x_r, rng.uniform(x_l + 0.54, x_r - 0.54), 0.66, ('lounge', 'conference')),
        )
        for axis, coord, lo, hi, dc, dw, drooms in door_specs:
            d0 = max(lo + 0.10, float(dc) - 0.5 * dw)
            d1 = min(hi - 0.10, float(dc) + 0.5 * dw)
            walls.extend(seg(axis, coord, a, b, wall_c, 'wall') for a, b in ((lo, d0), (d1, hi)) if b - a > 0.06)
            px, py = (0.5 * (d0 + d1), coord) if axis == 'x' else (coord, 0.5 * (d0 + d1))
            self.door_pts.append(np.array([self.fx * px, self.fy * py], np.float32))
            self.doors.append(Doorway(axis, float(self.fx * px), float(self.fy * py), float(d1 - d0), drooms, True))

        self.pools['walls'] = walls
        self.rooms = {rn: (*sorted((self.fx * x0, self.fx * x1)), *sorted((self.fy * y0, self.fy * y1))) for rn, (x0, x1, y0, y1) in self.canon.items()}
        self.pools['floor_patches'] = [
            Geom('box', 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0015, (0.5 * (x1 - x0) + 0.01, 0.5 * (y1 - y0) + 0.01, 0.0015), 0., OFFICE_FLOOR_PAL[rn])
            for rn, (x0, x1, y0, y1) in self.rooms.items()
        ]

    def _add_desk(self, cx: float, cy: float, sx: float, sy: float) -> bool:
        if not self.place('box', cx, cy, sx, sy, door_pad = 0.28, gap = 0.08):
            return False

        vb, vc = self.pools['vis_boxes'], self.pools['vis_cyls']
        h, leg_hh = 0.175, 0.0805
        vb.append(self.box(cx, cy, h, sx, sy, 0.014, 0., self.desk_c))
        vc.extend(self.cyl(cx + lx * (sx - 0.025), cy + ly * (sy - 0.025), leg_hh, 0.014, leg_hh, self.metal_c) for lx in (-1., 1.) for ly in (-1., 1.))
        vb.extend(self.box(cx + dx_m, cy + sy * 0.42, h + 0.052, min(0.08, sx * 0.30), 0.012, 0.042, 0., (0.12, 0.14, 0.18, 1.)) for dx_m in (-sx * 0.36, sx * 0.36))
        return True

    def _furnish(self):
        vb, vc, fp = self.pools['vis_boxes'], self.pools['vis_cyls'], self.pools['floor_patches']

        # reception
        rx0, rx1, ry0, ry1 = self.canon['reception']
        rmx, rmy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        fp.append(self.box(rmx - 0.08, ry0 + 0.36, 0.004, 0.34, 0.22, 0.002, 0., (0.28, 0.36, 0.46, 1.)))
        self.add_cabinet(rmx - 0.06, ry0 + 0.16, 0.34, 0.11, 0.21, self.wood_c, top_c = self.desk_c, accent = (0.14, 0.16, 0.20, 1.))
        if self.place('box', rx0 + 0.16, rmy + 0.10, 0.13, 0.34, door_pad = 0.28):
            vb.append(self.box(rx0 + 0.16, rmy + 0.10, 0.065, 0.13, 0.34, 0.065, 0., self.sofa_c))
            vb.append(self.box(rx0 + 0.065, rmy + 0.10, 0.14, 0.04, 0.34, 0.08, 0., self.sofa_d))
        if self.place('cyl', rx0 + 0.15, ry0 + 0.15, 0.085, 0.085):
            vc.append(self.cyl(rx0 + 0.15, ry0 + 0.15, 0.065, 0.065, 0.065, (0.72, 0.42, 0.26, 1.)))
            vc.append(self.cyl(rx0 + 0.15, ry0 + 0.15, 0.175, 0.085, 0.075, (0.20, 0.52, 0.28, 1.)))

        # open_office
        ox0, ox1, oy0, oy1 = self.canon['open_office']
        self._add_desk(ox0 + 0.40, oy1 - 0.22, 0.28, 0.13)
        self._add_desk(0.5 * (ox0 + ox1) + 0.06, 0.5 * (oy0 + oy1) + 0.04, 0.26, 0.13)
        self.add_cabinet(ox0 + 0.14, oy0 + 0.24, 0.10, 0.16, 0.22, self.metal_c, top_c = (0.74, 0.76, 0.78, 1.))

        # conference
        cx0, cx1, cy0, cy1 = self.canon['conference']
        cmx, cmy = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1) + 0.02
        fp.append(self.box(cmx, cmy, 0.004, 0.52, 0.36, 0.002, 0., (0.30, 0.36, 0.44, 1.)))
        if self.add_table(cmx, cmy, 0.34, 0.18, 0.175, self.wood_c, accent = False):
            for sx_c, sy_c in ((-0.20, -0.28), (-0.20, 0.28), (0.20, -0.28), (0.20, 0.28)):
                if self.place('cyl', cmx + sx_c, cmy + sy_c, 0.075, 0.075, door_pad = 0.26, gap = 0.04):
                    vc.append(self.cyl(cmx + sx_c, cmy + sy_c, 0.05, 0.015, 0.05, self.metal_c))
                    vc.append(self.cyl(cmx + sx_c, cmy + sy_c, 0.10, 0.07, 0.016, self.sofa_c))
        self.add_cabinet(cmx, cy1 - 0.11, 0.34, 0.085, 0.16, self.dwood_c, accent = (0.10, 0.12, 0.16, 1.))

        # eng_lab
        ex0, ex1, ey0, ey1 = self.canon['eng_lab']
        emx, emy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
        self._add_desk(emx - 0.10, ey1 - 0.20, 0.32, 0.13)
        for j, ry_s in enumerate((emy + 0.22, emy - 0.14)):
            if self.place('box', ex1 - 0.16, ry_s, 0.12, 0.13, door_pad = 0.28):
                led = (0.16, 0.86, 0.72, 1.) if j == 0 else (0.30, 0.72, 0.96, 1.)
                vb.append(self.box(ex1 - 0.16, ry_s, 0.16, 0.12, 0.13, 0.16, 0., (0.16, 0.18, 0.22, 1.)))
                vb.append(self.box(ex1 - 0.28, ry_s, 0.22, 0.008, 0.09, 0.012, 0., led))
                vb.append(self.box(ex1 - 0.28, ry_s, 0.16, 0.008, 0.09, 0.012, 0., (0.24, 0.88, 0.42, 1.)))

        # lounge
        lx0, lx1, ly0, ly1 = self.canon['lounge']
        lmx, lmy = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
        fp.append(self.box(lmx, lmy, 0.004, 0.48, 0.34, 0.002, 0., (0.64, 0.42, 0.32, 1.)))
        if self.place('box', lmx, ly0 + 0.18, 0.40, 0.14, door_pad = 0.28):
            vb.append(self.box(lmx, ly0 + 0.18, 0.065, 0.40, 0.14, 0.065, 0., self.sofa_c))
            vb.append(self.box(lmx, ly0 + 0.08, 0.14, 0.40, 0.045, 0.085, 0., self.sofa_d))
        self.add_table(lmx, lmy + 0.02, 0.22, 0.14, 0.115, self.wood_c)

        # pantry
        px0, px1, py0, py1 = self.canon['pantry']
        pmx, pmy = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
        self.add_cabinet(pmx - 0.16, py0 + 0.12, 0.36, 0.10, 0.20, (0.88, 0.86, 0.82, 1.), top_c = (0.34, 0.36, 0.38, 1.), accent = (0.22, 0.20, 0.22, 1.))
        self.add_cabinet(px1 - 0.15, py0 + 0.15, 0.12, 0.12, 0.34, (0.82, 0.86, 0.90, 1.))
        if self.place('cyl', pmx + 0.06, pmy + 0.06, 0.16, 0.16, door_pad = 0.28, gap = 0.08):
            vc.append(self.cyl(pmx + 0.06, pmy + 0.06, 0.08, 0.025, 0.08, self.metal_c))
            vc.append(self.cyl(pmx + 0.06, pmy + 0.06, 0.165, 0.16, 0.014, self.desk_c))

# mujoco environment & vectorized workers

def make_scene_xml(world: WorldConfig = DEFAULT_WORLD) -> str:
    s = world.scale
    return f"""
<scene>
  <visual>
    <headlight diffuse="0.45 0.44 0.42" ambient="0.25 0.24 0.23" specular="0.06 0.06 0.06"/>
    <global azimuth="130" elevation="-52" fovy="45" offwidth="800" offheight="600"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.78 0.82 0.84" rgb2="0.68 0.72 0.74" width="64" height="64"/>
    <texture type="2d" name="fl_tex" builtin="checker" mark="edge" rgb1="0.22 0.24 0.27" rgb2="0.19 0.21 0.24" markrgb="0.29 0.31 0.35" width="256" height="256"/>
    <material name="fl_mat" texture="fl_tex" texuniform="true" texrepeat="{3.0 / s:.3f} {3.0 / s:.3f}"/>
  </asset>
  <worldbody>
    <light pos="0 0 {3.8 * s:.3f}" dir="0 0 -1" directional="true" diffuse="0.52 0.50 0.46"/>
    <light pos="{-1.8 * s:.3f} {-1.4 * s:.3f} {2.5 * s:.3f}" dir="0.5 0.4 -1" directional="true" diffuse="0.22 0.22 0.24"/>
    <geom name="floor" type="plane" pos="0 0 0" size="0 0 {0.05 * s:.3f}" material="fl_mat" contype="1" conaffinity="1"/>
    <geom name="park_floor" type="plane" pos="0 0 {world.park_z:.3f}" size="0 0 {0.05 * s:.3f}" contype="1" conaffinity="1" group="4"/>
    <geom name="goal_marker" type="cylinder" pos="0 0 {world.park_z:.3f}" size="{0.124 * s:.4f} {0.006 * s:.4f}" rgba="1 0.78 0.1 0.94" contype="0" conaffinity="0" group="1"/>
    <geom name="loc_marker" type="cylinder" pos="0 0 {world.park_z:.3f}" size="{0.095 * s:.4f} {0.005 * s:.4f}" rgba="0.12 0.88 0.96 0.85" contype="0" conaffinity="0" group="1"/>
  </worldbody>
</scene>
"""

SCENE_XML = make_scene_xml(DEFAULT_WORLD)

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

def build_apartment_model(
    robot: RobotSpec = DEFAULT_ROBOT,
    *,
    world: WorldConfig | None = None,
    include_inhabitants: bool = False,
    surround_cams: bool = False,
) -> tuple[mujoco.MjModel, dict, np.ndarray, np.ndarray]:
    add, world = ET.SubElement, default(world, robot.world)
    s = world.scale
    xml_p, meshdir, scene_xml = robot.resolve_assets()
    root = ET.parse(str(xml_p)).getroot()
    if exists(meshdir):
        if exists(comp := root.find('compiler')):
            comp.set('meshdir', str(meshdir.resolve()))
        else:
            add(root, 'compiler', meshdir = str(meshdir.resolve()))

    sc = ET.fromstring(make_scene_xml(world))
    if exists(vis := root.find('visual')):
        vis.extend(sc.find('visual'))
    else:
        root.append(sc.find('visual'))
    default(root.find('asset'), lambda: add(root, 'asset')).extend(sc.find('asset'))
    wb = root.find('worldbody')
    assert exists(wb)
    wb.extend(sc.find('worldbody'))

    def _scale_sz(sz_s: str) -> str:
        return ' '.join(f'{float(tok) * s:.4f}' for tok in sz_s.split())

    pools = {}
    for key, cap, prefix, gtype, sz, mode, kw in POOL_SPECS:
        pools[key] = [f'{prefix}_{k}' for k in range(cap)]
        sz_scaled = _scale_sz(sz)
        for k, nm in enumerate(pools[key]):
            attrs = dict(name = nm, type = gtype, size = sz_scaled, rgba = '0.7 0.7 0.7 1', group = kw.get('grp', '0'))
            if mode == 'static':
                attrs.update(pos = f'0 0 {world.park_z:.3f}', contype = '0', conaffinity = '0', **({'euler': '0 0 0.001'} if gtype == 'box' else {}))
                add(wb, 'geom', **attrs)
            elif mode == 'mocap':
                body = add(wb, 'body', name = f'{nm}_b', mocap = 'true', pos = f'0 0 {world.park_z:.3f}', quat = '1 0 0 0')
                add(body, 'geom', pos = '0 0 0', contype = '1', conaffinity = '1', **attrs)
            else:
                mass = float(kw['mass']) * (s ** 2)
                body = add(wb, 'body', name = f'{nm}_b', pos = f'{0.35 * s * k:.2f} {-10.0 * s:.2f} {world.park_z + 0.06 * s:.3f}', quat = '1 0 0 0')
                add(body, 'freejoint', name = f'{nm}_j')
                add(body, 'geom', pos = '0 0 0', mass = f'{mass:.4f}', friction = kw['fric'], solref = '0.008 0.6', contype = '1', conaffinity = '1', **attrs)

    ow_gate_names = [f'owg_{k}' for k in range(ONE_WAY_GATE_CAP)]
    ow_sz = _scale_sz('0.25 0.02 0.12')
    for nm in ow_gate_names:
        body = add(wb, 'body', name = f'{nm}_b', mocap = 'true', pos = f'0 0 {world.park_z:.3f}', quat = '1 0 0 0')
        add(body, 'geom', name = nm, type = 'box', size = ow_sz, pos = '0 0 0', rgba = '0.88 0.18 0.16 0.92', contype = '1', conaffinity = '1', group = '0')

    t = robot.tuning
    pitch = math.radians(-t.cam_elev_deg)
    xyaxes = f'0 -1 0 {math.sin(pitch):.6f} 0 {math.cos(pitch):.6f}'
    rig = add(wb, 'body', name = 'stereo_rig', mocap = 'true', pos = f'0 0 {t.cam_height:.4f}', quat = '1 0 0 0')
    for cam_name, dy in (('stereo_left', 0.5 * t.stereo_baseline), ('stereo_right', -0.5 * t.stereo_baseline)):
        add(rig, 'camera', name = cam_name, pos = f'{t.cam_fwd_offset:.4f} {dy:.4f} 0', xyaxes = xyaxes, fovy = f'{t.cam_fovy:.1f}')

    if surround_cams:
        off = 0.04 * s
        for cname, th in (('cam_front', 0.), ('cam_right', -0.5 * math.pi), ('cam_back', math.pi), ('cam_left', 0.5 * math.pi)):
            ct, st = math.cos(th), math.sin(th)
            xy_c = f'{st:.6f} {-ct:.6f} 0 {ct * math.sin(pitch):.6f} {st * math.sin(pitch):.6f} {math.cos(pitch):.6f}'
            add(rig, 'camera', name = cname, pos = f'{ct * off:.4f} {st * off:.4f} 0', xyaxes = xy_c, fovy = f'{t.cam_fovy:.1f}')

    inhab_names = add_inhabitants_xml(wb, world) if include_inhabitants else None

    with tempfile.NamedTemporaryFile(mode = 'w', suffix = '.xml', delete = True) as f:
        f.write(ET.tostring(root, encoding = 'unicode'))
        f.flush()
        model = mujoco.MjModel.from_xml_path(f.name)

    robot.configure_actuators(model)
    home_qpos, home_ctrl = robot.load_home_pose(model, scene_xml)

    id_of = lambda obj, nm: mujoco.mj_name2id(model, obj, nm)
    pool_ids = {k: [id_of(mujoco.mjtObj.mjOBJ_GEOM, n) for n in ns] for k, ns in pools.items()}
    ow_gate_ids = [id_of(mujoco.mjtObj.mjOBJ_GEOM, n) for n in ow_gate_names]
    pool_ids['one_way_gates'] = ow_gate_ids
    pool_ids['one_way_gate_gids'] = set(ow_gate_ids)
    stereo_bid = id_of(mujoco.mjtObj.mjOBJ_BODY, 'stereo_rig')
    obs_gids = {g for k in COLLIDE_KEYS for g in pool_ids[k]} | set(ow_gate_ids)
    non_robot = {0, stereo_bid} | {int(model.geom_bodyid[g]) for g in obs_gids}
    if exists(inhab_names):
        inhab_ids = resolve_inhabitant_ids(model, inhab_names)
        pool_ids.update(inhab_ids)
        non_robot |= set(inhab_ids['inhab_bids']) | {inhab_ids['vicinity_ring_bid']}
    else:
        pool_ids['inhab_col_set'] = set()
    robot_bodies = {b for b in range(1, model.nbody) if b not in non_robot}
    if exists(inhab_names):
        # Enable collision bit 1 on robot's active colliding geoms so robot collides with both static/clutter (bit 0) and inhabitants (bit 1),
        # while mocap inhabitants (bit 1 only) never explode freejoint clutter boxes (bit 0 only).
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) in robot_bodies and (model.geom_contype[gid] != 0 or model.geom_conaffinity[gid] != 0):
                model.geom_contype[gid] |= 2
                model.geom_conaffinity[gid] |= 2
    pool_ids.update(
        stereo_rig_mid = int(model.body_mocapid[stereo_bid]),
        stereo_cams = (id_of(mujoco.mjtObj.mjOBJ_CAMERA, 'stereo_left'), id_of(mujoco.mjtObj.mjOBJ_CAMERA, 'stereo_right')),
        surround_cam_names = ('cam_front', 'cam_right', 'cam_back', 'cam_left') if surround_cams else (),
        goal_marker = id_of(mujoco.mjtObj.mjOBJ_GEOM, 'goal_marker'),
        loc_marker = id_of(mujoco.mjtObj.mjOBJ_GEOM, 'loc_marker'),
        obs_gids = obs_gids,
        robot_bodies = robot_bodies,
        duck_bodies = robot_bodies,
        trunk_bid = robot.trunk_body_id(model),
    )
    return model, pool_ids, home_qpos, home_ctrl

class ApartmentEnv:
    def __init__(
        self, walker: LearnedCommandWalker, layout_seed: int = 10_000, layout_path: str | None = None, horizon: int = 110, seed: int = 0,
        *, robot: RobotSpec | str | None = None, block_doorways: bool = False, door_block_prob: float = 0.8, render_stereo: bool = True,
        aliased_maze: bool = False, office: bool = False, one_way_doors: bool = False, vision_size: int = VISION_H, world: WorldConfig | None = None,
        inhabitants: bool = False, surround_cams: bool = False, encounter_bias: float = 0.45,
    ):
        self.robot = get_robot(robot) if exists(robot) else getattr(walker, 'robot', DEFAULT_ROBOT)
        self.office, self.one_way_doors = bool(office), bool(one_way_doors)
        self.use_inhabitants, self.surround_cams = bool(inhabitants), bool(surround_cams)
        self.world = default(world, self.robot.world.with_extent(OFFICE_HALF_W, OFFICE_HALF_H) if self.office else self.robot.world)
        self.walker, self.layout_seed, self.layout_path, self.horizon = walker, layout_seed, layout_path, horizon
        self.block_doorways, self.door_block_prob, self.render_stereo, self.aliased_maze, self.vision_size = block_doorways, door_block_prob, render_stereo, aliased_maze, int(vision_size)
        self.rng = np.random.default_rng(seed)

        self.model, self.pool_ids, self.home_qpos, self.home_ctrl = build_apartment_model(
            self.robot, world = self.world, include_inhabitants = self.use_inhabitants, surround_cams = self.surround_cams,
        )
        self.trunk_bid = int(self.pool_ids['trunk_bid'])
        self.action_scale = self.robot.action_scale_np
        self.data, self.vel_buf = mujoco.MjData(self.model), np.zeros(6, np.float64)
        self._ray_gid, self._ray_dist, self._multiray_has_normal = np.full(N_RAYS, -1, np.int32), np.full(N_RAYS, -1., np.float64), True
        self._clutter_qpos = self.data.qpos[len(self.home_qpos):].copy()

        self._stereo_opt, self._view_opt = mujoco.MjvOption(), mujoco.MjvOption()
        self._stereo_opt.geomgroup[1:5], self._view_opt.geomgroup[3:5] = 0, 0
        self._stereo_renderer = mujoco.Renderer(self.model, height = self.vision_size, width = self.vision_size) if render_stereo else None
        if exists(self._stereo_renderer):
            self._stereo_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self._stereo_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

        self.layout: Layout | None = None
        self._blocker_gids: dict[int, set[int]] = {}
        self._one_way_gates: list[_OneWayGate] = []
        self._gate_open: list[bool] = []
        self.last_hit_gate: bool = False
        self.last_hit_static: bool = False
        self.last_hit_dyn: bool = False
        self._cur_goal: np.ndarray | None = None
        self.inhabitants: ApartmentInhabitants | None = (
            ApartmentInhabitants(
                self.model, self.data, self.pool_ids, self.world, self.rng,
                trunk_bid = self.trunk_bid, cam_height = self.robot.tuning.cam_height, encounter_bias = encounter_bias,
            )
            if self.use_inhabitants else None
        )
        self.last_safety: InhabitantSafetyInfo | None = None
        self.seen_blocked, self.step_count, self.kin = np.zeros(0, np.float32), 0, {}

    def close(self):
        close_renderer(self._stereo_renderer)
        self._stereo_renderer = None

    def apply_layout(self, lay: Layout) -> Layout:
        s, park_z = self.world.scale, self.world.park_z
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
                        if int(self.model.geom_group[gid]) != 4:
                            self.model.geom_group[gid] = 5
                    elif int(self.model.geom_group[gid]) == 5:
                        self.model.geom_group[gid] = 0
                else:
                    pos, quat, sz, rb, bb = [0., 0., park_z], [1., 0., 0., 0.], (0.005 * s,) * 3, 0.01 * s, (0.005 * s,) * 3
                if mid >= 0:
                    self.model.body_pos[bid], self.model.body_quat[bid] = pos, quat
                    self.data.mocap_pos[mid], self.data.mocap_quat[mid] = pos, quat
                else:
                    self.model.geom_sameframe[gid] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
                    self.model.geom_pos[gid], self.model.geom_quat[gid] = pos, quat
                set_geom_bounds(self.model, gid, sz, rb, bb)

        park_sz, slot = dict(clutter_boxes = (0.04 * s, 0.04 * s, 0.04 * s), clutter_cyls = (0.04 * s, 0.04 * s, 0.), clutter_spheres = (0.04 * s, 0., 0.)), 0
        for key in CLUTTER_KEYS:
            items = lay.pools[key]
            for i, gid in enumerate(self.pool_ids[key]):
                self.model.geom_group[gid] = 5
                qadr = int(self.model.jnt_qposadr[int(self.model.body_jntadr[int(self.model.geom_bodyid[gid])])])
                if i < len(items):
                    it = items[i]
                    self.model.geom_rgba[gid], (sz, rb, bb) = it.rgba, geom_bounds(it)
                    q7 = [it.cx, it.cy, it.cz, *yaw_quat(it.yaw)]
                else:
                    sz, rb, bb, q7 = park_sz[key], 0.07 * s, (0.04 * s,) * 3, [0.35 * s * slot, -10. * s, park_z + 0.04 * s, 1., 0., 0., 0.]
                self.data.qpos[qadr:qadr + 7] = q7
                set_geom_bounds(self.model, gid, sz, rb, bb)
                slot += 1

        self._clutter_qpos = self.data.qpos[len(self.home_qpos):].copy()
        self.seen_blocked = np.zeros(len(lay.door_mask), np.float32)

        # retractable physical one-way doorway gates
        ow_gids = self.pool_ids['one_way_gates']
        active_ow = [(d, sp) for d in lay.doors if exists(sp := door_one_way_spec(d, lay.rooms))][:len(ow_gids)]
        self._one_way_gates = []
        for k, gid in enumerate(ow_gids):
            bid = int(self.model.geom_bodyid[gid])
            mid = int(self.model.body_mocapid[bid])
            if k < len(active_ow):
                door, (from_r, _, nx, ny) = active_ow[k]
                hh, hw = 0.12 * s, max(0.5 * door.width - 0.005 * s, 0.04 * s)
                sx, sy = (hw, 0.018 * s) if door.axis == 'x' else (0.018 * s, hw)
                sz, pos = (sx, sy, hh), [door.cx, door.cy, hh]
                set_geom_bounds(self.model, gid, sz, math.hypot(sx, sy, hh), sz)
                self.model.geom_rgba[gid] = (0.88, 0.18, 0.16, 0.92)
                self._one_way_gates.append(_OneWayGate(door, from_r, nx, ny, bid, mid))
            else:
                set_geom_bounds(self.model, gid, (0.005 * s,) * 3, 0.01 * s, (0.005 * s,) * 3)
                pos = [0., 0., park_z]
            self.model.body_pos[bid], self.model.body_quat[bid] = pos, [1., 0., 0., 0.]
            self.data.mocap_pos[mid], self.data.mocap_quat[mid] = pos, [1., 0., 0., 0.]
        self._gate_open = [False] * len(self._one_way_gates)
        return lay

    def _set_gate_pose(self, k: int, is_open: bool):
        g = self._one_way_gates[k]
        pos = [g.door.cx, g.door.cy, self.world.park_z if is_open else 0.12 * self.world.scale]
        self.model.body_pos[g.bid] = self.data.mocap_pos[g.mid] = pos
        self._gate_open[k] = is_open

    def _update_one_way_gates(self, x: float, y: float, *, force_init: bool = False) -> bool:
        if not self._one_way_gates or not exists(self.layout):
            return False

        s = self.world.scale
        r_clear = self.world.robot_radius + 0.08 * s
        rooms = self.layout.rooms
        changed = False

        for k, g in enumerate(self._one_way_gates):
            dx, dy = x - g.door.cx, y - g.door.cy
            s_perp = dx * g.nx + dy * g.ny
            s_par = abs(-dx * g.ny + dy * g.nx)
            in_from = bool(in_box(x, y, rooms[g.from_room], pad = 0.03 * s))

            if force_init:
                want_open = in_from and s_perp < 0.
            elif not self._gate_open[k]:
                want_open = in_from and s_perp < -r_clear
            else:
                left_exit = s_perp >= r_clear
                left_from = not in_from and (s_perp < -r_clear or s_par > 0.5 * g.door.width + r_clear)
                want_open = not (left_exit or left_from)

            if force_init or want_open != self._gate_open[k]:
                self._set_gate_pose(k, want_open)
                changed = True

        return changed

    def load_layout(self, clutter_seed: int | None = None, *, forced_block_door: int | None = None) -> Layout:
        return self.apply_layout(resolve_layout(
            self.layout_seed, self.layout_path, clutter_seed, aliased_maze = self.aliased_maze, office = self.office,
            one_way_doors = self.one_way_doors, world = self.world,
            block_doorways = self.block_doorways, door_block_prob = self.door_block_prob, forced_block_door = forced_block_door,
        ))

    def _update_seen_blocked(self):
        if not (exists(self.layout) and len(self.seen_blocked) and self.layout.blocked_doors):
            return
        s = self.world.scale
        blockable, hit_gid = self.layout.blockable_doors, np.array([-1], np.int32)
        for d in self.layout.blocked_doors:
            slot, gids = blockable.index(d), self._blocker_gids.get(d)
            if self.seen_blocked[slot] > 0.5 or not gids:
                continue
            door, du = self.layout.doors[d], 0.30 * self.layout.doors[d].width
            pts = np.array([[door.cx + o, door.cy, z] if door.axis == 'x' else [door.cx, door.cy + o, z] for o in (-du, 0., du) for z in (0.09 * s, 0.17 * s)], np.float64)
            for cid in self.pool_ids['stereo_cams']:
                cpos, rel = self.data.cam_xpos[cid], pts - self.data.cam_xpos[cid]
                dist, loc = np.linalg.norm(rel, axis = -1), rel @ self.data.cam_xmat[cid].reshape(3, 3)
                lz = -loc[:, 2]
                in_fov = (dist >= 0.08 * s) & (dist <= self.world.door_vis_range) & (lz > 0.06 * s) & (np.abs(loc[:, 0]) <= lz * DOOR_VIS_FOV_TAN) & (np.abs(loc[:, 1]) <= lz * DOOR_VIS_FOV_TAN)
                hits = sum(
                    mujoco.mj_ray(self.model, self.data, cpos, rel[j] / dist[j], VIS_RAY_GROUPS, 1, self.trunk_bid, hit_gid) >= 0. and int(hit_gid[0]) in gids
                    for j in np.flatnonzero(in_fov)
                )
                if hits >= 2:
                    self.seen_blocked[slot] = 1.
                    break

    def _lidar(self) -> np.ndarray:
        k, w = self.kin, self.world
        origin = np.array([k['x'], k['y'], self.robot.tuning.lidar_z], np.float64)
        dirs = np.stack((k['cy'] * RAY_COS - k['sy'] * RAY_SIN, k['sy'] * RAY_COS + k['cy'] * RAY_SIN, np.zeros_like(RAY_COS)), -1).ravel()
        args = (self.model, self.data, origin, dirs, RAY_GROUPS, 1, self.trunk_bid, self._ray_gid, self._ray_dist)
        vis_gids = self.pool_ids.get('inhab_vis_gids') if self.use_inhabitants else None
        if exists(vis_gids):
            self.model.geom_group[vis_gids] = 2
        try:
            try:
                mujoco.mj_multiRay(*args, *((None,) if self._multiray_has_normal else ()), N_RAYS, w.lidar_max_range)
            except TypeError:
                self._multiray_has_normal = False
                mujoco.mj_multiRay(*args, N_RAYS, w.lidar_max_range)
        finally:
            if exists(vis_gids):
                self.model.geom_group[vis_gids] = 0
        dist = np.where(self._ray_dist >= 0., self._ray_dist, w.lidar_max_range)
        return np.clip((dist - w.robot_radius) / (w.lidar_max_range - w.robot_radius), 0., 1.).astype(np.float32)

    def _render_stereo(self) -> np.ndarray:
        mujoco.mj_camlight(self.model, self.data)
        bind_gl_ctx(self._stereo_renderer)
        cams = self.pool_ids['surround_cam_names'] if self.surround_cams else ('stereo_left', 'stereo_right')
        views = []
        for cam in cams:
            self._stereo_renderer.update_scene(self.data, camera = cam, scene_option = self._stereo_opt)
            views.append(self._stereo_renderer.render().transpose(2, 0, 1))
        return np.stack(views).astype(np.uint8, copy = True)

    def _observe(self):
        k, r, t, w = self.kin, self.robot, self.robot.tuning, self.world
        pose = np.array([k['x'], k['y'], k['cy'], k['sy']], np.float32)
        onboard = [
            k['x'] / w.pos_scale[0], k['y'] / w.pos_scale[1], k['cy'], k['sy'],
            k['lin_b'][0] / r.vel_norm_xy, k['lin_b'][1] / r.vel_norm_xy, float(k['ang_local'][2]) / r.vel_norm_w, k['upright'], k['trunk_h'] / t.trunk_h_nom,
        ]
        obs = np.concatenate((onboard, self._lidar())).astype(np.float32)

        mid = self.pool_ids['stereo_rig_mid']
        self.data.mocap_pos[mid], self.data.mocap_quat[mid] = [k['x'], k['y'], t.cam_height], yaw_quat(math.atan2(k['sy'], k['cy']))
        mujoco.mj_kinematics(self.model, self.data)
        self._update_seen_blocked()
        return obs, pose, self._render_stereo() if exists(self._stereo_renderer) else np.zeros((0,), np.uint8)

    def render_stereo_at(self, x: float, y: float, yaw: float) -> np.ndarray:
        """Fast exact kinematic stereo render at (x, y, yaw) for visual localizer dataset generation."""
        assert exists(self._stereo_renderer), 'render_stereo_at requires render_stereo=True'
        self.data.qpos[:len(self.home_qpos)] = self.home_qpos
        self.data.qpos[:2], self.data.qpos[3:7] = [x, y], yaw_quat(yaw)
        self._update_one_way_gates(x, y, force_init = True)
        mid = self.pool_ids['stereo_rig_mid']
        self.data.mocap_pos[mid], self.data.mocap_quat[mid] = [x, y, self.robot.tuning.cam_height], yaw_quat(yaw)
        mujoco.mj_kinematics(self.model, self.data)
        return self._render_stereo()

    def kinematic_obs_at(self, x: float, y: float, yaw: float) -> np.ndarray:
        """Kinematic critic observation (nominal walking onboard + gate-aware LiDAR) at (x, y, yaw)."""
        w = self.world
        qpos_bak = self.data.qpos.copy()
        mocap_bak = self.data.mocap_pos.copy()
        gate_bak = list(self._gate_open)
        kin_bak = self.kin

        try:
            self.data.qpos[:len(self.home_qpos)] = self.home_qpos
            self.data.qpos[:2] = [x, y]
            self.data.qpos[3:7] = yaw_quat(yaw)
            self._update_one_way_gates(x, y, force_init = True)
            mujoco.mj_kinematics(self.model, self.data)

            cy, sy = math.cos(yaw), math.sin(yaw)
            self.kin = dict(x = float(x), y = float(y), cy = cy, sy = sy)
            onboard = np.array([x / w.pos_scale[0], y / w.pos_scale[1], cy, sy, 0.35, 0., 0., 0.97, 0.96], np.float32)
            return np.concatenate((onboard, self._lidar())).astype(np.float32)
        finally:
            self.data.qpos[:] = qpos_bak
            self.data.mocap_pos[:] = mocap_bak
            self.kin = kin_bak
            for k, was_open in enumerate(gate_bak):
                self._set_gate_pose(k, was_open)
            mujoco.mj_kinematics(self.model, self.data)

    def room_of(self, x: float, y: float) -> str:
        pad = 0.05 * self.world.scale
        return next((rn for rn, box in self.layout.rooms.items() if in_box(x, y, box, pad)), next(iter(self.layout.rooms)))

    def _clear_room_points(self, room_name: str, extra_pad: float = 0.065) -> np.ndarray:
        pts, w = self.layout.room_free_points[room_name], self.world
        mask = obstacle_clearance(pts, self.layout.packed) >= w.robot_radius + extra_pad * w.scale
        if self._one_way_gates:
            gate_pad = w.robot_radius + 0.14 * w.scale
            for g in self._one_way_gates:
                mask &= np.hypot(pts[:, 0] - g.door.cx, pts[:, 1] - g.door.cy) >= gate_pad
        return pts[mask] if mask.any() else pts

    def sample_point_in_room(self, room_name: str, rng = None) -> np.ndarray:
        r, pool = default(rng, self.rng), self._clear_room_points(room_name)
        return pool[int(r.integers(0, len(pool)))].copy()

    def sample_cross_room_pair(self, rng = None, start_room = None, goal_room = None, prefer_adj: float = 0.):
        r, rnames = default(rng, self.rng), list(self.layout.rooms)
        sr = default(start_room, lambda: rnames[int(r.integers(0, len(rnames)))])
        if exists(goal_room):
            gr = goal_room
        else:
            adj_nb = list(self.layout.adj.get(sr, ()))
            others = [n for n in rnames if n != sr] or [sr]
            far = [n for n in others if n not in adj_nb]
            if r.random() < prefer_adj and adj_nb:
                cand = adj_nb
            elif far and r.random() < 0.60:
                cand = far
            else:
                cand = others
            gr = cand[int(r.integers(0, len(cand)))]
        return sr, self.sample_point_in_room(sr, r), gr, self.sample_point_in_room(gr, r)

    def reset(
        self, clutter_seed: int | None = None, start_xy = None, start_yaw: float | None = None,
        *, forced_block_door: int | None = None, goal_xy = None, scenario: str | None = None,
    ):
        self.load_layout(clutter_seed = default(clutter_seed, lambda: int(self.rng.integers(0, 2_000_000))), forced_block_door = forced_block_door)
        if not exists(start_xy) and self.block_doorways and self.layout.blocked_doors and self.rng.random() < 0.35:
            drooms = self.layout.doors[self.layout.blocked_doors[0]].rooms
            sr, gr = (drooms[0], drooms[1]) if self.rng.random() < 0.5 else (drooms[1], drooms[0])
            _, sample_start, _, goal = self.sample_cross_room_pair(self.rng, start_room = sr, goal_room = gr)
        else:
            _, sample_start, _, goal = self.sample_cross_room_pair(self.rng, prefer_adj = 0.15)
        if exists(goal_xy):
            goal = np.asarray(goal_xy, np.float32).copy()

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:len(self.home_qpos)], self.data.qpos[len(self.home_qpos):] = self.home_qpos, self._clutter_qpos
        start_pos = default(start_xy, sample_start)
        yaw_val = float(default(start_yaw, lambda: float(self.rng.uniform(-math.pi, math.pi))))
        self.data.qpos[:2] = start_pos
        self.data.qpos[3:7] = yaw_quat(yaw_val)
        self.data.qvel[:], self.data.ctrl[:], self.step_count = 0., self.home_ctrl, 0
        self.seen_blocked.fill(0.)
        self.last_hit_gate = self.last_hit_static = self.last_hit_dyn = False
        self._cur_goal = goal.copy()
        self._update_one_way_gates(float(start_pos[0]), float(start_pos[1]), force_init = True)
        if exists(self.inhabitants):
            self.inhabitants.reset(self.layout, np.asarray(start_pos, np.float32), yaw_val, goal, scenario = scenario)
        mujoco.mj_forward(self.model, self.data)
        self.walker.reset()
        self.kin = trunk_kinematics(self.model, self.data, self.home_qpos, self.vel_buf, robot = self.robot, trunk_body = self.trunk_bid)
        if exists(self.inhabitants):
            self.last_safety = self.inhabitants.observe_and_safety(self.kin)
        return (*self._observe(), goal)

    def _contact_info(self) -> tuple[bool, bool, bool]:
        obs_gids = self.pool_ids['obs_gids']
        gate_gids = self.pool_ids['one_way_gate_gids']
        dyn_gids = self.pool_ids['inhab_col_set']
        robot_bodies = self.pool_ids['robot_bodies']
        bid = self.model.geom_bodyid
        hit_static = hit_gate = hit_dyn = False

        for c in self.data.contact[:self.data.ncon]:
            for g_obs, g_rob in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
                if int(bid[g_rob]) in robot_bodies:
                    if g_obs in obs_gids:
                        hit_static = True
                        hit_gate = hit_gate or (g_obs in gate_gids)
                    elif g_obs in dyn_gids:
                        hit_dyn = True

        return hit_static, hit_gate, hit_dyn

    def _has_contact(self) -> bool:
        c_st, _, c_dyn = self._contact_info()
        return c_st or c_dyn

    def step(
        self, action_2d: np.ndarray, renderer = None, camera = None, frames = None, pip_stereo = None,
        render_stride: int = 5, fail_on_collision: bool = True, frame_hook = None,
    ):
        r, t = self.robot, self.robot.tuning
        cmd = np.array([np.clip(0.5 * (float(action_2d[0]) + 1.) * t.vx_max, 0., t.vx_max), np.clip(float(action_2d[1]) * t.w_max, -t.w_max, t.w_max)], np.float32)
        still_cmd = is_still_action(action_2d)
        pre_safety = self.last_safety if exists(self.inhabitants) else None
        low_dt = r.n_substeps * r.physics_dt
        fell, hit_static, hit_dyn, hit_gate, post_hit = False, False, False, False, 0

        for sub in range(r.low_steps_per_high):
            if exists(self.inhabitants):
                r_xy = np.array([self.kin['x'], self.kin['y']], np.float32)
                r_vel = np.array([self.kin['lin_b'][0] * self.kin['cy'] - self.kin['lin_b'][1] * self.kin['sy'], self.kin['lin_b'][0] * self.kin['sy'] + self.kin['lin_b'][1] * self.kin['cy']], np.float32)
                self.inhabitants.step(low_dt, r_xy, r_vel, robot_still = still_cmd, robot_goal = self._cur_goal)
            self.data.ctrl[:] = self.home_ctrl + self.action_scale * self.walker.step(self.kin['proprio'], cmd).astype(np.float64)
            for _ in range(r.n_substeps):
                mujoco.mj_step(self.model, self.data)
                c_st, c_gate, c_dyn = self._contact_info()
                hit_static = hit_static or c_st
                hit_gate = hit_gate or c_gate
                hit_dyn = hit_dyn or c_dyn
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                fell = True
                break
            self.kin = trunk_kinematics(self.model, self.data, self.home_qpos, self.vel_buf, robot = r, trunk_body = self.trunk_bid)
            if self._update_one_way_gates(self.kin['x'], self.kin['y']):
                mujoco.mj_kinematics(self.model, self.data)
            hit_obs = hit_static or hit_dyn
            if exists(renderer) and exists(frames) and divisible_by(sub, render_stride):
                if exists(self.inhabitants):
                    in_vic_now = bool(pre_safety.in_vicinity) if exists(pre_safety) else False
                    self.inhabitants.update_ring(np.array([self.kin['x'], self.kin['y']], np.float32), in_vic_now, True)
                    mujoco.mj_kinematics(self.model, self.data)
                bind_gl_ctx(renderer)
                renderer.update_scene(self.data, camera = camera, scene_option = self._view_opt)
                fr = renderer.render().copy()
                if exists(self.inhabitants):
                    self.inhabitants.update_ring(np.array([self.kin['x'], self.kin['y']], np.float32), False, False)
                if exists(frame_hook):
                    fr = frame_hook(fr, sub)
                elif exists(pip_stereo):
                    h_p = int(pip_stereo.shape[-1])
                    sc = max(1, 72 // h_p)
                    sz = h_p * sc
                    n_v = int(pip_stereo.shape[0])
                    fr[10:14 + sz, 10:12 + n_v * (sz + 2)] = 24
                    for v in range(n_v):
                        x0 = 12 + v * (sz + 2)
                        fr[12:12 + sz, x0:x0 + sz] = np.repeat(np.repeat(pip_stereo[v].transpose(1, 2, 0), sc, 0), sc, 1)
                frames.append(fr)
            if self.kin['upright'] < t.min_upright or self.kin['trunk_h'] < t.min_trunk_h:
                fell = True
                break
            if hit_obs and fail_on_collision:
                post_hit += 1
                if not exists(frames) or post_hit >= 12:
                    break

        hit_obs = hit_static or hit_dyn
        self.last_hit_gate = hit_gate
        self.last_hit_static = hit_static
        self.last_hit_dyn = hit_dyn
        self.step_count += 1
        if exists(self.inhabitants):
            # Evaluate causal safety flags for (s_t, a_t) from pre_safety + actual dynamic contact,
            # then compute fresh post-step dyn_obs for s_{t+1}.
            post_safety = self.inhabitants.observe_and_safety(self.kin)
            vx_norm = 0.5 * (float(action_2d[0]) + 1.0)
            hit_yield = bool(exists(pre_safety) and pre_safety.in_vicinity and (not still_cmd))
            hit_dyn_dir = bool(hit_dyn or (exists(pre_safety) and pre_safety.dir_hazard and vx_norm > 0.12))
            self.last_safety = post_safety._replace(hit_yield = hit_yield, hit_dyn_dir = hit_dyn_dir)
        trunc = (self.step_count >= self.horizon) and not (fell or (hit_obs and fail_on_collision))
        return (*self._observe(), fell, trunc, hit_obs)

MicroDuckApartmentEnv = ApartmentEnv

N_ORACLE_GOALS = 4

def body_vec_to_cmd_np(vec: np.ndarray, prev_act: np.ndarray, smooth_alpha: float | None = None, robot: RobotSpec = DEFAULT_ROBOT) -> np.ndarray:
    """Wrap-free body-frame steering vector (ux_b, uy_b, speed_cap) -> robot-safe (fwd, yaw)."""
    smooth_alpha = default(smooth_alpha, robot.tuning.smooth_alpha)
    u, sc = vec[..., :2], np.clip(vec[..., 2], 0.0, 0.90)
    err = np.arctan2(u[..., 1], u[..., 0])
    py = prev_act[..., 1]
    turn_sign = np.where(np.abs(py) > 0.08, np.sign(py), 1.0)
    err = np.where(np.abs(err) > 2.35, np.abs(err) * turn_sign, err)
    yaw_cmd = np.clip(err / 0.68, -0.68, 0.68)
    align = np.maximum(0.0, np.cos(err))
    v_des = 0.11 + (sc - 0.11) * (align ** 2.0)
    fwd_cmd = np.clip(2.0 * v_des - 1.0, -0.82, 0.82)
    stop_m = sc < 0.10
    raw = np.stack((np.where(stop_m, -0.82, fwd_cmd), np.where(stop_m, 0.0, yaw_cmd)), axis = -1).astype(np.float32)
    return np.clip(smooth_alpha * raw + (1.0 - smooth_alpha) * prev_act, -1.0, 1.0).astype(np.float32) if smooth_alpha < 1.0 else raw

def body_vec_to_cmd_torch(u: Tensor, scap: Tensor, prev_act: Tensor, smooth_alpha: float | None = None, robot: RobotSpec = DEFAULT_ROBOT) -> Tensor:
    smooth_alpha = default(smooth_alpha, robot.tuning.smooth_alpha)
    err = torch.atan2(u[..., 1], u[..., 0])
    py = prev_act[..., 1]
    turn_sign = torch.where(py.abs() > 0.08, py.sign(), torch.ones_like(py))
    err = torch.where(err.abs() > 2.35, err.abs() * turn_sign, err)
    yaw_cmd = (err / 0.68).clamp(-0.68, 0.68)
    align = torch.cos(err).clamp(min = 0.0)
    sc = scap.squeeze(-1).clamp(0.0, 0.90)
    v_des = 0.11 + (sc - 0.11) * align.square()
    fwd_cmd = (2.0 * v_des - 1.0).clamp(-0.82, 0.82)
    stop_m = sc < 0.10
    raw = torch.stack((torch.where(stop_m, torch.full_like(fwd_cmd, -0.82), fwd_cmd), torch.where(stop_m, torch.zeros_like(yaw_cmd), yaw_cmd)), dim = -1)
    return (smooth_alpha * raw + (1.0 - smooth_alpha) * prev_act).clamp(-1.0, 1.0) if smooth_alpha < 1.0 else raw

class GeodesicSimOracle:
    """
    100%-Causally-Observable Epistemic Pure-Vision POMDP Expert (training-only):
      - Plans ridge-centered Dijkstra with deterministic cycle tie-breaker (+12% on y>0) on
        static walls/furniture + ONLY clutter boxes monotonically seen inside the robot's front stereo FOV.
      - Outputs wrap-free body-frame steering vectors (ux_b, uy_b, speed_cap) for M causal goals simultaneously.
    """
    NX, NY = 169, 105

    def __init__(self, epistemic: bool = True, world: WorldConfig = DEFAULT_WORLD):
        self.epistemic = bool(epistemic)
        self.world = world
        self._skey = None
        self._sgrid = None
        self._d_base_key = None
        self._d_base = None
        self._goal_fields: dict[tuple, tuple] = {}
        self.discovered: set[int] = set()

    def reset_episode(self):
        self.discovered.clear()
        self._d_base_key = None
        self._goal_fields.clear()

    def _ensure_static(self, lay: Layout):
        static_obs = [g for g in lay.obstacles if g.kind != 'clutter']
        skey = (round(self.world.scale, 3), tuple((round(g.cx, 3), round(g.cy, 3), round(g.size[0], 3), round(g.size[1], 3)) for g in static_obs))
        if skey == self._skey:
            return
        hx, hy = self.world.pos_scale
        xs, ys = np.linspace(-hx, hx, self.NX), np.linspace(-hy, hy, self.NY)
        gx, gy = np.meshgrid(xs, ys, indexing = 'ij')
        pts = np.stack((gx.ravel(), gy.ravel()), axis = -1).astype(np.float32)
        spacked = pack_obstacles(static_obs)
        sclr = obstacle_clearance(pts, spacked).reshape(self.NX, self.NY)
        tie = (1.0 + 0.12 * (gy > 0.0)).astype(np.float32)
        self._skey = skey
        self._sgrid = (xs, ys, pts, spacked, sclr, tie)
        self._d_base_key = None
        self._goal_fields.clear()

    def _update_discovered(self, lay: Layout, pose: np.ndarray):
        if not self.epistemic:
            return
        s = self.world.scale
        _, _, _, spacked, _, _ = self._sgrid
        x, y, cy, sy = float(pose[0]), float(pose[1]), float(pose[2]), float(pose[3])
        p0 = np.array([x, y], np.float32)
        clutters = [g for g in lay.obstacles if g.kind == 'clutter']
        for idx, g in enumerate(clutters):
            if idx in self.discovered:
                continue
            dx, dy = g.cx - x, g.cy - y
            dist = math.hypot(dx, dy)
            if dist > 1.25 * s:
                continue
            fwd_proj = (dx * cy + dy * sy) / max(dist, 1e-4)
            if dist > 0.32 * s and fwd_proj < 0.58:
                continue
            ts = np.linspace(0.15, 0.85, 5, dtype = np.float32)[:, None]
            seg = p0[None] * (1.0 - ts) + np.array([[g.cx, g.cy]], np.float32) * ts
            if float(obstacle_clearance(seg, spacked).min()) >= 0.01 * s:
                self.discovered.add(idx)

    def _ensure_known_map(self, lay: Layout):
        s, rr = self.world.scale, self.world.robot_radius
        xs, ys, pts, spacked, sclr, tie = self._sgrid
        disc_t = tuple(sorted(self.discovered)) if self.epistemic else ('all',)
        bkey = (self._skey, id(lay), disc_t)
        if bkey == self._d_base_key:
            return
        if self.epistemic:
            clutters = [g for g in lay.obstacles if g.kind == 'clutter']
            known_clut = [clutters[i] for i in disc_t if i < len(clutters)]
            if known_clut:
                cclr = obstacle_clearance(pts, pack_obstacles(known_clut)).reshape(self.NX, self.NY)
                clr = np.minimum(sclr, cclr)
                known_packed = pack_obstacles([g for g in lay.obstacles if g.kind != 'clutter'] + known_clut)
            else:
                clr, known_packed = sclr, spacked
        else:
            clr = obstacle_clearance(pts, lay.packed).reshape(self.NX, self.NY)
            known_packed = lay.packed
        dclr_x, dclr_y = np.gradient(clr, xs[1] - xs[0], ys[1] - ys[0])
        passable = clr >= (rr + 0.015 * s)
        margin = np.maximum(clr - rr, 0.004 * s)
        pass_l = passable.ravel().tolist()
        cost_l = ((1.0 + 40.0 * np.exp(-margin / (0.036 * s))) * tie).ravel().tolist()
        self._d_base_key = bkey
        self._d_base = (clr, dclr_x, dclr_y, passable, pass_l, cost_l, known_packed)
        self._goal_fields.clear()

    def _get_goal_field(self, goal_xy: np.ndarray):
        gkey = (round(float(goal_xy[0]), 3), round(float(goal_xy[1]), 3))
        if gkey in self._goal_fields:
            return self._goal_fields[gkey]
        _, _, _, passable, pass_l, cost_l, _ = self._d_base
        hx, hy = self.world.pos_scale
        nx, ny, inf = self.NX, self.NY, float('inf')
        gi = int(np.clip(round((float(goal_xy[0]) + hx) / (2. * hx) * (nx - 1)), 0, nx - 1))
        gj = int(np.clip(round((float(goal_xy[1]) + hy) / (2. * hy) * (ny - 1)), 0, ny - 1))
        if not passable[gi, gj]:
            pi, pj = np.where(passable)
            k = int(np.argmin((pi - gi) ** 2 + (pj - gj) ** 2))
            gi, gj = int(pi[k]), int(pj[k])
        dist_l, par_l = [inf] * (nx * ny), [-1] * (nx * ny)
        s_u = gi * ny + gj
        dist_l[s_u] = 0.0
        pq, hpop, hpush = [(0.0, s_u)], heapq.heappop, heapq.heappush
        nbrs = ((-ny, 1.0, -1, 0), (ny, 1.0, 1, 0), (-1, 1.0, 0, -1), (1, 1.0, 0, 1), (-ny - 1, 1.4142, -1, -1), (-ny + 1, 1.4142, -1, 1), (ny - 1, 1.4142, 1, -1), (ny + 1, 1.4142, 1, 1))
        while pq:
            d, u = hpop(pq)
            if d > dist_l[u] + 1e-6:
                continue
            ui, uj = u // ny, u % ny
            for du, w, di, dj in nbrs:
                ni, nj = ui + di, uj + dj
                if 0 <= ni < nx and 0 <= nj < ny:
                    v = u + du
                    if pass_l[v]:
                        nd = d + w * cost_l[v]
                        if nd < dist_l[v]:
                            dist_l[v] = nd
                            par_l[v] = u
                            hpush(pq, (nd, v))
        dist = np.asarray(dist_l, np.float32).reshape(nx, ny)
        par_arr = np.asarray(par_l, np.int32).reshape(nx, ny)
        parent = np.stack((np.where(par_arr >= 0, par_arr // ny, -1), np.where(par_arr >= 0, par_arr % ny, -1)), axis = -1).astype(np.int16)
        self._goal_fields[gkey] = (dist, parent)
        return dist, parent

    def _body_vec_for_goal(self, pose: np.ndarray, goal_xy: np.ndarray) -> np.ndarray:
        s, rr = self.world.scale, self.world.robot_radius
        xs, ys = self._sgrid[0], self._sgrid[1]
        _, dclr_x, dclr_y, _, _, _, known_packed = self._d_base
        dist, parent = self._get_goal_field(goal_xy)
        hx, hy = self.world.pos_scale
        x, y, cy, sy = float(pose[0]), float(pose[1]), float(pose[2]), float(pose[3])
        p0 = np.array([x, y], np.float32)
        d_goal = math.hypot(float(goal_xy[0]) - x, float(goal_xy[1]) - y)
        if d_goal < 0.13 * s:
            return np.array([1.0, 0.0, 0.0], np.float32)
        i = int(np.clip(round((x + hx) / (2. * hx) * (self.NX - 1)), 0, self.NX - 1))
        j = int(np.clip(round((y + hy) / (2. * hy) * (self.NY - 1)), 0, self.NY - 1))
        if not np.isfinite(dist[i, j]):
            best = (1e9, i, j)
            for di in range(-8, 9):
                for dj in range(-8, 9):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.NX and 0 <= nj < self.NY and np.isfinite(dist[ni, nj]):
                        sc = di * di + dj * dj
                        if sc < best[0]:
                            best = (sc, ni, nj)
            i, j = best[1], best[2]
        cur_clr = float(obstacle_clearance(p0[None], known_packed)[0]) - rr
        los_req = rr + min(0.06 * s, max(0.028 * s, cur_clr * 0.80))
        ci, cj = i, j
        tx, ty = float(xs[ci]), float(ys[cj])
        ts_los = np.linspace(0.15, 1.0, 6, dtype = np.float32)[:, None]
        for step_k in range(14):
            pi, pj = int(parent[ci, cj, 0]), int(parent[ci, cj, 1])
            if pi < 0:
                break
            cand = np.array([xs[pi], ys[pj]], np.float32)
            if step_k >= 3 and float(obstacle_clearance(p0[None] * (1.0 - ts_los) + cand[None] * ts_los, known_packed).min()) < los_req:
                break
            ci, cj, tx, ty = pi, pj, float(cand[0]), float(cand[1])
            if math.hypot(tx - x, ty - y) >= 0.24 * s:
                break
        if d_goal < 0.28 * s and float(obstacle_clearance(p0[None] * (1.0 - ts_los) + np.asarray(goal_xy, np.float32)[None] * ts_los, known_packed).min()) >= los_req:
            tx, ty = float(goal_xy[0]), float(goal_xy[1])
        dx, dy = tx - x, ty - y
        dn = max(math.hypot(dx, dy), 1e-4)
        ux, uy = dx / dn, dy / dn
        rep_r = 0.09 * s
        if cur_clr < rep_r:
            gx_v, gy_v = float(dclr_x[i, j]), float(dclr_y[i, j])
            gn = max(math.hypot(gx_v, gy_v), 1e-4)
            w_rep = 1.25 * ((rep_r - max(cur_clr, 0.0)) / rep_r) ** 1.3
            ux, uy = ux + w_rep * (gx_v / gn), uy + w_rep * (gy_v / gn)
            un = max(math.hypot(ux, uy), 1e-4)
            ux, uy = ux / un, uy / un
        ux_b, uy_b = cy * ux + sy * uy, -sy * ux + cy * uy
        clr_t = float(np.clip((cur_clr - 0.03 * s) / (0.08 * s), 0.0, 1.0))
        scap = 0.34 + 0.54 * clr_t
        if d_goal < 0.26 * s:
            scap = min(scap, 0.14 + 0.74 * max(0.0, (d_goal - 0.13 * s) / (0.13 * s)))
        return np.array([ux_b, uy_b, scap], np.float32)

    def body_vec_multi(self, lay: Layout, pose: np.ndarray, goals: np.ndarray) -> np.ndarray:
        self._ensure_static(lay)
        self._update_discovered(lay, pose)
        self._ensure_known_map(lay)
        return np.stack([self._body_vec_for_goal(pose, g) for g in goals], axis = 0)

def _sample_extra_goals(env: ApartmentEnv, main_goal: np.ndarray, n_total: int = N_ORACLE_GOALS) -> np.ndarray:
    rnames = list(env.layout.rooms)
    picks = env.rng.choice(len(rnames), size = max(0, n_total - 1), replace = len(rnames) < n_total - 1)
    extras = [env.sample_point_in_room(rnames[int(ri)]) for ri in picks]
    return np.stack([np.asarray(main_goal, np.float32), *extras], axis = 0).astype(np.float32)

def _apt_worker(conn, ckpt_str: str, robot_name: str, layout_seed: int, layout_path: str | None, horizon: int, seed: int, block_doorways: bool, door_block_prob: float, render_stereo: bool, aliased_maze: bool, vision_size: int = VISION_H, use_oracle: bool = False, office: bool = False, one_way_doors: bool = False):
    torch.set_num_threads(1)
    robot = get_robot(robot_name)
    env = ApartmentEnv(
        LearnedCommandWalker(Path(ckpt_str), robot = robot), layout_seed, layout_path, horizon, seed,
        robot = robot, block_doorways = block_doorways, door_block_prob = door_block_prob, render_stereo = render_stereo,
        aliased_maze = aliased_maze, office = office, one_way_doors = one_way_doors, vision_size = vision_size,
    )
    oracle, cur_goals, last_pose = (GeodesicSimOracle(epistemic = True, world = env.world) if use_oracle else None), None, None
    conn.send('ready')
    try:
        while (msg := conn.recv())[0] != 'close':
            cmd, payload = msg
            if cmd == 'reset':
                obs, pose, stereo, goal = env.reset()
                last_pose = pose
                if exists(oracle):
                    oracle.reset_episode()
                    cur_goals = _sample_extra_goals(env, goal, N_ORACLE_GOALS)
                conn.send((obs, pose, stereo, goal, env.seen_blocked.copy(), env.layout.door_mask.copy()))
            elif cmd == 'step':
                obs, pose, stereo, fell, trunc, hit = env.step(payload[0], fail_on_collision = payload[1])
                last_pose = pose
                conn.send((obs, pose, stereo, fell, trunc, hit, env.seen_blocked.copy()))
            elif cmd == 'oracle_vec':
                if exists(oracle) and exists(cur_goals):
                    conn.send((cur_goals.copy(), oracle.body_vec_multi(env.layout, last_pose, cur_goals)))
                else:
                    conn.send((np.zeros((N_ORACLE_GOALS, 2), np.float32), np.zeros((N_ORACLE_GOALS, 3), np.float32)))
            else:
                cur_goal = env.sample_cross_room_pair(start_room = env.room_of(env.kin['x'], env.kin['y']), prefer_adj = 0.15)[3]
                if exists(oracle):
                    cur_goals = _sample_extra_goals(env, cur_goal, N_ORACLE_GOALS)
                conn.send(cur_goal)
    finally:
        env.close()
        conn.close()

class SubprocVecEnv:
    def __init__(
        self, ckpt: Path, layout_seed: int, layout_path: str | None, num_envs: int, horizon: int, seed: int,
        *, robot: RobotSpec | str = DEFAULT_ROBOT, block_doorways: bool = False, door_block_prob: float = 0.8, render_stereo: bool = True,
        aliased_maze: bool = False, office: bool = False, one_way_doors: bool = False, vision_size: int = VISION_H, use_oracle: bool = False,
    ):
        robot_name = get_robot(robot).name
        ctx, self.conns, self.procs = mp.get_context('spawn'), [], []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            args = (child, str(ckpt), robot_name, layout_seed, layout_path, horizon, seed + 100 * i, block_doorways, door_block_prob, render_stereo, aliased_maze, vision_size, use_oracle, office, one_way_doors)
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

    def oracle_vec_all(self) -> tuple[np.ndarray, np.ndarray]:
        for conn in self.conns:
            conn.send(('oracle_vec', None))
        gs, vs = zip(*(conn.recv() for conn in self.conns))
        return np.stack(gs), np.stack(vs)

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

def stereo_to_float(u8: Tensor, augment: bool = False, noise_std: float = 0., cutout_prob: float = 0.) -> Tensor:
    x = u8.float() * (2. / 255.) - 1.
    if not augment:
        return x
    c_shape = (x.shape[0], *((1,) * max(0, x.ndim - 4)), x.shape[-3], 1, 1)
    b_shape = (x.shape[0], *((1,) * (x.ndim - 1)))
    s = torch.empty(c_shape, device = x.device, dtype = x.dtype).uniform_(0.90, 1.10)
    t = torch.empty(c_shape, device = x.device, dtype = x.dtype).uniform_(-0.08, 0.08)
    sat = torch.empty(b_shape, device = x.device, dtype = x.dtype).uniform_(0.84, 1.16)
    gray = x.mean(dim = -3, keepdim = True)
    x = (gray + (x - gray) * sat) * s + t
    if noise_std > 0.:
        x = x + torch.randn_like(x) * noise_std
    # Optional stereo-consistent random occluder patch (enabled for Real2Sim DR, disabled for clean sim)
    if cutout_prob > 0. and x.ndim >= 4 and x.shape[-2] >= 12 and x.shape[-1] >= 12:
        h, w = x.shape[-2], x.shape[-1]
        flat = x.reshape(-1, x.shape[-4], x.shape[-3], h, w) if x.ndim >= 5 else x.reshape(-1, 1, x.shape[-3], h, w)
        n_b = flat.shape[0]
        do_cut = torch.rand((n_b,), device = x.device) < cutout_prob
        if do_cut.any():
            idxs = do_cut.nonzero(as_tuple = False).squeeze(-1)
            ys = torch.randint(h // 3, h - 4, (idxs.shape[0],), device = x.device)
            xs = torch.randint(0, w - 5, (idxs.shape[0],), device = x.device)
            ph, pw = int(torch.randint(3, 6, (1,)).item()), int(torch.randint(3, 6, (1,)).item())
            cols = torch.empty((idxs.shape[0], 1, flat.shape[2], 1, 1), device = x.device, dtype = x.dtype).uniform_(-0.75, 0.75)
            gy = torch.arange(h, device = x.device)[None, :, None]
            gx = torch.arange(w, device = x.device)[None, None, :]
            m = ((gy >= ys[:, None, None]) & (gy < ys[:, None, None] + ph) & (gx >= xs[:, None, None]) & (gx < xs[:, None, None] + pw))[:, None, None]
            flat = flat.clone()
            flat[idxs] = torch.where(m, cols, flat[idxs])
            x = flat.reshape(x.shape)
    return x.clamp(-1., 1.)

def stereo_to_stacked9(stereo_f: Tensor) -> Tensor:
    """Stack [left_RGB, right_RGB, left_RGB - right_RGB] for pixel-aligned stereo disparity cues."""
    left, right = stereo_f[..., 0, :, :, :], stereo_f[..., 1, :, :, :]
    return safe_cat((left, right, left - right), dim = -3)

class LocalizerPred(NamedTuple):
    xy: Tensor          # (..., 2) normalized 2D coords (world = xy * world.pos_scale)
    cs: Tensor          # (..., 2) unit heading (cos(yaw), sin(yaw))
    std_xy: Tensor      # (..., 2) predicted axis-aligned std in meters
    kappa: Tensor       # (..., 1) von Mises heading concentration
    conf_xy: Tensor     # (..., 1) calibrated position confidence in (0, 1]
    conf_yaw: Tensor    # (..., 1) calibrated heading confidence in (0, 1)
    grid_logits: Tensor # (..., LOC_GRID_CELLS) coarse 2D spatial belief logits
    feat: Tensor        # (..., DIM_LOC_FEAT) normalized localization embedding

    @property
    def pose_norm(self) -> Tensor:
        return safe_cat((self.xy, self.cs), dim = -1)

    def pose_world(self, world: WorldConfig = DEFAULT_WORLD) -> Tensor:
        return safe_cat((self.xy * self.xy.new_tensor(world.pos_scale), self.cs), dim = -1)

    def conf_vec(self, world: WorldConfig = DEFAULT_WORLD) -> Tensor:
        return safe_cat((self.conf_xy, self.conf_yaw, self.std_xy / self.std_xy.new_tensor(world.pos_scale)), dim = -1)

def vision_only_state(pred: LocalizerPred, prev_action: Tensor, world: WorldConfig = DEFAULT_WORLD) -> tuple[Tensor, Tensor]:
    """Pack localizer pose/confidence + previous command as actor state (zero oracle pose/obs)."""
    return safe_cat((pred.pose_norm, pred.conf_vec(world), prev_action), dim = -1), pred.feat

def pixel_only_state(prev_action: Tensor, obs: Tensor | None = None, *, use_imu: bool = False) -> Tensor:
    """Pack previous command + optional onboard IMU dynamics (vx, vy, wz, upright, trunk_h; ZERO world pose or LiDAR)."""
    if use_imu and exists(obs):
        return safe_cat((prev_action, obs[..., DIM_POSE:DIM_ONBOARD]), dim = -1)
    return prev_action

class StereoVisualLocalizer(nn.Module):
    """
    Recurrent stereo-vision 2D pose localizer with calibrated heteroscedastic confidence.
    Single-frame branch (`localize_frame`) maps a stereo pair to (xy, heading, std, kappa, spatial belief, feat)
    and also supports future image-based destinations (`encode_destination`); the GRU branch fuses observations
    with previous commands over time.
    """
    def __init__(self, dim_vis: int = 64, depth_vis: int = 3, dim_mem: int = 192, dim_feat: int = DIM_LOC_FEAT, *, world: WorldConfig = DEFAULT_WORLD):
        super().__init__()
        self.dim_vis, self.depth_vis, self.dim_mem, self.dim_feat, self.world = dim_vis, depth_vis, dim_mem, dim_feat, world
        self.vision = VisionSimba(
            dim = dim_vis, channels = 3 * VISION_C, dim_out = 192, depth = depth_vis, expansion_factor = 2., dim_proj = 16,
            image_size = (VISION_H, VISION_W), downsample_factor = 2, coord_conv = True, pool_weight = 0., num_views = 1,
        )
        self.vis_norm = nn.RMSNorm(self.vision.dim_out)
        self.frame_mlp = NormedResidualMLP(self.vision.dim_out, 256, 192, depth = 2)
        self.frame_grid = nn.Linear(192, LOC_GRID_CELLS)
        self.frame_pose = nn.Linear(192, 7)
        self.frame_feat = nn.Sequential(nn.Linear(192, dim_feat), nn.SiLU(), nn.RMSNorm(dim_feat))

        self.mem_drop = nn.Dropout(0.10)
        self.mem_in = nn.Sequential(nn.Linear(192 + LOC_GRID_CELLS + 8 + DIM_CMD, dim_mem), nn.SiLU(), nn.RMSNorm(dim_mem))
        self.gru, self.mem_norm = nn.GRU(dim_mem, dim_mem, batch_first = True), nn.RMSNorm(dim_mem)
        self.rec_grid = nn.Linear(dim_mem, LOC_GRID_CELLS)
        self.rec_pose = nn.Linear(dim_mem, 7)
        self.rec_feat = nn.Sequential(nn.Linear(dim_mem, dim_feat), nn.SiLU(), nn.RMSNorm(dim_feat))

        xs = torch.linspace(-1. + 1. / LOC_GRID_NX, 1. - 1. / LOC_GRID_NX, LOC_GRID_NX)
        ys = torch.linspace(-1. + 1. / LOC_GRID_NY, 1. - 1. / LOC_GRID_NY, LOC_GRID_NY)
        gx, gy = torch.meshgrid(xs, ys, indexing = 'ij')
        self.register_buffer('grid_centers', rearrange(torch.stack((gx, gy), dim = -1), 'nx ny d -> (nx ny) d'))

    def to_config(self) -> dict:
        return dict(
            dim_vis = self.dim_vis, depth_vis = self.depth_vis, dim_mem = self.dim_mem, dim_feat = self.dim_feat,
            world_scale = self.world.scale, robot_radius = self.world.robot_radius,
        )

    @classmethod
    def from_checkpoint(cls, saved: dict, device: torch.device) -> StereoVisualLocalizer:
        cfg = saved.get('localizer_cfg', {})
        world = WorldConfig(
            scale = float(cfg.get('world_scale', saved.get('world_scale', 1.0))),
            robot_radius = float(cfg.get('robot_radius', saved.get('robot_radius', ROBOT_RADIUS))),
        )
        loc = cls(**{k: int(cfg[k]) for k in ('dim_vis', 'depth_vis', 'dim_mem', 'dim_feat') if k in cfg}, world = world).to(device)
        loc.load_state_dict(saved['localizer'])
        return loc

    def _parse(self, raw: Tensor, grid_logits: Tensor, feat: Tensor) -> LocalizerPred:
        s = self.world.scale
        xy = 1.05 * raw[..., :2].tanh()
        std_xy = raw[..., 2:4].clamp(-4.2, 0.7).exp() * s
        cs = F.normalize(raw[..., 4:6], dim = -1, eps = 1e-6)
        kappa = F.softplus(raw[..., 6:7]).clamp(min = 1e-3, max = 100.)
        conf_xy = (-std_xy.norm(dim = -1, keepdim = True) / (0.35 * s)).exp()
        conf_yaw = kappa / (kappa + 2.0)
        return LocalizerPred(xy, cs, std_xy, kappa, conf_xy, conf_yaw, grid_logits, feat)

    def _gru_inputs(self, fh: Tensor, fp: LocalizerPred, prev_action: Tensor) -> Tensor:
        feats = (fh, fp.grid_logits.softmax(dim = -1), fp.xy, fp.cs, fp.conf_xy, fp.conf_yaw, (fp.std_xy / self.world.scale).log(), prev_action)
        return self.mem_in(self.mem_drop(safe_cat(feats, dim = -1)))

    def encode_frame_features(self, stereo_rgb: Tensor) -> tuple[Tensor, LocalizerPred]:
        fh = self.frame_mlp(self.vis_norm(self.vision(stereo_to_stacked9(stereo_rgb))))
        return fh, self._parse(self.frame_pose(fh), self.frame_grid(fh), self.frame_feat(fh))

    def localize_frame(self, stereo_rgb: Tensor) -> LocalizerPred:
        return self.encode_frame_features(stereo_rgb)[1]

    def encode_destination(
        self, goal_xy: Tensor | None = None, goal_stereo: Tensor | None = None, *, normalized: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Unified destination interface: coordinate goals today, or stereo-image goals via localize_frame."""
        if exists(goal_stereo):
            pred = self.localize_frame(goal_stereo)
            return pred.xy, safe_cat((pred.conf_xy, pred.conf_yaw), dim = -1), pred.feat
        assert exists(goal_xy), 'either goal_xy or goal_stereo must be provided'
        goal_n = goal_xy if normalized else norm_xy(goal_xy, self.world)
        return goal_n, goal_n.new_ones((*goal_n.shape[:-1], 2)), None

    def step(self, stereo_rgb: Tensor, prev_action: Tensor, h_prev: Tensor | None = None) -> tuple[LocalizerPred, Tensor]:
        fh, fp = self.encode_frame_features(stereo_rgb)
        mem_out, h_next = self.gru(rearrange(self._gru_inputs(fh, fp, prev_action), 'b d -> b 1 d'), h_prev)
        mem = self.mem_norm(mem_out[:, 0])
        return self._parse(self.rec_pose(mem), self.rec_grid(mem), self.rec_feat(mem)), h_next

    def forward_sequence(self, stereo_valid: Tensor, prev_action_seq: Tensor, valid_mask: Tensor) -> tuple[LocalizerPred, LocalizerPred]:
        fh_valid, fp_valid = self.encode_frame_features(stereo_valid)
        fh_gru = decay_grad(fh_valid, 0.25) if self.training else fh_valid
        gin_valid = self._gru_inputs(fh_gru, fp_valid, prev_action_seq[valid_mask])
        gin_seq = gin_valid.new_zeros((*valid_mask.shape, self.dim_mem))
        gin_seq[valid_mask] = gin_valid
        mem_seq = self.mem_norm(self.gru(gin_seq)[0])
        return fp_valid, self._parse(self.rec_pose(mem_seq), self.rec_grid(mem_seq), self.rec_feat(mem_seq))

    def loss(self, pred: LocalizerPred, pose_true: Tensor, valid_mask: Tensor | None = None) -> tuple[Tensor, dict]:
        s = self.world.scale
        scale = pose_true.new_tensor(self.world.pos_scale)
        xy_true_n, cs_true = pose_true[..., :2] / scale, pose_true[..., 2:4]
        err_m, std = (pred.xy - xy_true_n) * scale, pred.std_xy

        # beta-NLL (beta=0.5) + Smooth-L1 anchor for calibrated 2D position (scale-normalized for consistent gradients)
        err_u, std_u = err_m / s, std / s
        per_xy = reduce(std_u.detach() * 0.5 * ((err_u / std_u).square() + 2. * std_u.log()), '... d -> ...', 'sum')
        per_l1 = reduce(F.smooth_l1_loss(err_u, torch.zeros_like(err_u), beta = 0.08, reduction = 'none'), '... d -> ...', 'sum')

        # exact von Mises NLL on S^1 + cosine alignment for calibrated heading
        cos_err = reduce(pred.cs * cs_true, '... d -> ... 1', 'sum')
        per_yaw = (pred.kappa * (1. - cos_err) + torch.special.i0e(pred.kappa).clamp(min = 1e-12).log()).squeeze(-1)
        per_cos = (1. - cos_err).squeeze(-1)

        # soft Gaussian 2D spatial grid CE for multimodal place-recognition belief
        dist_sq = reduce(((xy_true_n[..., None, :] - self.grid_centers) * (scale / s)).square(), '... c d -> ... c', 'sum')
        per_grid = -reduce((-dist_sq / (2. * 0.22 ** 2)).softmax(dim = -1) * pred.grid_logits.log_softmax(dim = -1), '... c -> ...', 'sum')

        tot = masked_mean(per_xy + 0.5 * per_l1 + per_yaw + per_cos + 0.5 * per_grid, valid_mask)
        pos_cm = masked_mean(err_m.detach().norm(dim = -1), valid_mask) * 100.
        return tot, dict(pos_cm = float(pos_cm.item()), loss = float(tot.item()))

class LidarDoorwayTeacher(nn.Module):
    """Training-only Stage 2A privileged teacher (onboard + lidar + topology embedding)."""
    def __init__(self, num_topos: int, dim_hidden: int = 320, depth: int = 6, *, use_prev_act: bool = False, smooth_alpha: float = 1.0, world: WorldConfig = DEFAULT_WORLD):
        super().__init__()
        self.num_topos, self.use_prev_act, self.smooth_alpha, self.world = num_topos, use_prev_act, float(smooth_alpha), world
        self.topo_emb = nn.Embedding(num_topos, 32)
        in_dim = DIM_CRITIC_AUG + DIM_EVENT + 32 + num_topos + (DIM_CMD if use_prev_act else 0)
        self.net = NormedResidualMLP(in_dim, dim_hidden, DIM_CMD, depth = depth)

    def _features(self, obs: Tensor, event: Tensor, topo_id: Tensor, prev_act: Tensor | None = None) -> Tensor:
        obs_aug = augment_critic_obs(obs, self.world) if obs.shape[-1] == DIM_CRITIC_OBS else obs
        t_idx = topo_id.long()
        parts = (obs_aug, resolve_event(obs, event, self.world), self.topo_emb(t_idx), F.one_hot(t_idx, self.num_topos).to(obs.dtype))
        if self.use_prev_act:
            pa = prev_act if exists(prev_act) else obs.new_zeros((obs.shape[0], DIM_CMD))
            parts = (*parts, pa)
        return self.net(safe_cat(parts, dim = -1))

    def raw_action(self, obs: Tensor, event: Tensor, topo_id: Tensor, prev_act: Tensor | None = None) -> Tensor:
        return self._features(obs, event, topo_id, prev_act = prev_act).tanh()

    def forward(self, obs: Tensor, event: Tensor, topo_id: Tensor, prev_act: Tensor | None = None) -> Tensor:
        raw = self.raw_action(obs, event, topo_id, prev_act = prev_act)
        if self.smooth_alpha < 1.0 and exists(prev_act):
            return self.smooth_alpha * raw + (1.0 - self.smooth_alpha) * prev_act
        return raw

class StereoVisionApartmentActor(nn.Module):
    def __init__(
        self, dim_state_in: int = DIM_ONBOARD, dim_event: int = DIM_EVENT, dim_hidden: int = 256, num_views: int = VISION_VIEWS,
        *, recurrent: bool = False, dim_mem: int = 128, num_doors: int = 0, dim_vis: int = 32, depth_vis: int = 2, res_head: bool = False,
        vision_only: bool = False, pixel_only: bool = False, dim_loc_feat: int = DIM_LOC_FEAT, head_depth: int = 5, use_disparity: bool = False,
        vis_ds: int = 4, vis_dim_out: int = 96, vis_pool_w: float | None = None, use_imu: bool = False, smooth_alpha: float = 1.0, vision_size: int = VISION_H, no_prev_act_head: bool = False, vec_head: bool = False,
        robot: RobotSpec = DEFAULT_ROBOT, world: WorldConfig | None = None,
    ):
        super().__init__()
        self.robot = robot
        self.world = default(world, robot.world)
        recurrent = recurrent or vision_only or pixel_only
        use_disparity = use_disparity or pixel_only
        self.dim_state_in, self.recurrent, self.dim_mem, self.num_doors = dim_state_in, recurrent, dim_mem, num_doors
        self.vision_only, self.pixel_only, self.use_disparity = vision_only, pixel_only, use_disparity
        self.vis_ds, self.vis_dim_out, self.vis_pool_w, self.use_imu, self.smooth_alpha, self.vision_size, self.no_prev_act_head, self.vec_head = vis_ds, vis_dim_out, vis_pool_w, bool(use_imu and pixel_only), float(smooth_alpha), int(vision_size), bool(no_prev_act_head), bool(vec_head)
        self.dim_loc_feat = dim_loc_feat if (vision_only and not pixel_only) else 0
        self.num_topos = (num_doors + 1) if (recurrent and num_doors > 0) else 0
        if use_disparity:
            v_kw = dict(pool_weight = vis_pool_w) if exists(vis_pool_w) else {}
            self.vision = VisionSimba(
                dim = dim_vis, channels = 9, dim_out = vis_dim_out, depth = depth_vis, expansion_factor = 2., dim_proj = 16,
                image_size = (self.vision_size, self.vision_size), downsample_factor = vis_ds, coord_conv = True, num_views = 1, **v_kw,
            )
        else:
            self.vision = VisionSimba(
                dim = dim_vis, channels = VISION_C, dim_out = 64, depth = depth_vis, expansion_factor = 2., dim_proj = 16,
                image_size = (self.vision_size, self.vision_size), downsample_factor = 4, coord_conv = True,
                num_views = num_views, share_params = True, view_embed_mode = 'add', combine_views = 'concat',
            )
        self.vis_norm = nn.RMSNorm(self.vision.dim_out)
        if pixel_only:
            state_dim = DIM_CMD + (DIM_IMU if self.use_imu else 0)
            mem_ctx_dim, ev_dim = state_dim, DIM_GOAL_FOURIER
        else:
            state_dim = (DIM_POSE + DIM_LOC_CONF + DIM_CMD) if vision_only else dim_state_in
            mem_ctx_dim = (DIM_POSE + DIM_LOC_CONF + DIM_CMD) if vision_only else DIM_POSE
            ev_dim = dim_event
        self.state_enc = nn.Sequential(nn.Linear(state_dim + ev_dim + self.num_topos, 128), nn.SiLU(), nn.RMSNorm(128))
        act_out_dim = 3 if self.vec_head else DIM_CMD
        if recurrent:
            self.mem_in = nn.Sequential(nn.Linear(self.vision.dim_out + mem_ctx_dim, dim_mem), nn.SiLU(), nn.RMSNorm(dim_mem))
            self.gru, self.mem_norm = nn.GRU(dim_mem, dim_mem, batch_first = True), nn.RMSNorm(dim_mem)
            self.topo_belief_head = nn.Linear(dim_mem, self.num_topos) if self.num_topos > 0 else None
            net_in = self.vision.dim_out + self.dim_loc_feat + dim_mem + self.num_topos + 128
            self.net = NormedResidualMLP(net_in, dim_hidden, act_out_dim, depth = head_depth) if res_head else MLP(net_in, dim_hidden, dim_hidden, dim_hidden, act_out_dim, activation = nn.SiLU())
        else:
            self.mem_in = self.gru = self.mem_norm = self.topo_belief_head = None
            self.net = MLP(self.vision.dim_out + 128, dim_hidden, dim_hidden, act_out_dim, activation = nn.SiLU())

    def _encode_stereo(self, stereo_rgb: Tensor) -> Tensor:
        return self.vis_norm(self.vision(stereo_to_stacked9(stereo_rgb) if self.use_disparity else stereo_rgb))

    @classmethod
    def from_checkpoint(cls, saved: dict, device: torch.device) -> StereoVisionApartmentActor:
        robot = get_robot(saved.get('robot', 'microduck'))
        world = WorldConfig(
            scale = float(saved.get('world_scale', robot.tuning.world_scale)),
            robot_radius = float(saved.get('robot_radius', robot.tuning.robot_radius)),
        )
        if 'base_half_w' in saved and 'base_half_h' in saved:
            world = world.with_extent(float(saved['base_half_w']), float(saved['base_half_h']))
        elif bool(saved.get('office', False)):
            world = world.with_extent(OFFICE_HALF_W, OFFICE_HALF_H)
        actor = cls(
            dim_hidden = int(saved.get('dim_hidden', 256)),
            num_views = int(saved.get('vision_views', VISION_VIEWS)), recurrent = bool(saved.get('recurrent', False)),
            dim_mem = int(saved.get('dim_mem', 128)), num_doors = int(saved.get('num_doors', 0)),
            dim_vis = int(saved.get('dim_vis', 32)), depth_vis = int(saved.get('depth_vis', 2)), res_head = bool(saved.get('res_head', False)),
            vision_only = bool(saved.get('vision_only', False)), pixel_only = bool(saved.get('pixel_only', False)),
            dim_loc_feat = int(saved.get('dim_loc_feat', DIM_LOC_FEAT)), head_depth = int(saved.get('head_depth', 5)),
            use_disparity = bool(saved.get('use_disparity', False)),
            vis_ds = int(saved.get('vis_ds', 4)), vis_dim_out = int(saved.get('vis_dim_out', 96)),
            vis_pool_w = saved.get('vis_pool_w', None), use_imu = bool(saved.get('use_imu', False)),
            smooth_alpha = float(saved.get('smooth_alpha', 1.0)),
            vision_size = int(saved.get('vision_shape', VISION_SHAPE)[-1]),
            no_prev_act_head = bool(saved.get('no_prev_act_head', False)),
            vec_head = bool(saved.get('vec_head', False)),
            robot = robot, world = world,
        ).to(device)
        actor.load_state_dict(saved['actor'])
        return actor

    def _head_out(
        self, state: Tensor, vis: Tensor, event: Tensor,
        mem: Tensor | None = None, topo_probs: Tensor | None = None, loc_feat: Tensor | None = None,
    ) -> Tensor:
        ev = goal_fourier(event) if self.pixel_only else resolve_event(state, event, self.world)
        st_in = safe_cat((torch.zeros_like(state[..., :DIM_CMD]), state[..., DIM_CMD:]), dim = -1) if (self.pixel_only and self.no_prev_act_head) else state
        st = self.state_enc(safe_cat((st_in, ev, topo_probs) if (self.recurrent and exists(topo_probs)) else (st_in, ev), dim = -1))
        parts = (vis, loc_feat, mem, topo_probs, st) if self.recurrent else (vis, st)
        return self.net(safe_cat(tuple(p for p in parts if exists(p)), dim = -1))

    def vec_from_features(
        self, state: Tensor, vis: Tensor, event: Tensor,
        mem: Tensor | None = None, topo_probs: Tensor | None = None, loc_feat: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        out = self._head_out(state, vis, event, mem, topo_probs, loc_feat)
        return F.normalize(out[..., :2], dim = -1, eps = 1e-4), out[..., 2:3].sigmoid() * 0.90

    def act_from_features(
        self, state: Tensor, vis: Tensor, event: Tensor,
        mem: Tensor | None = None, topo_probs: Tensor | None = None, loc_feat: Tensor | None = None,
    ) -> Tensor:
        if self.vec_head:
            u, scap = self.vec_from_features(state, vis, event, mem, topo_probs, loc_feat)
            return body_vec_to_cmd_torch(u, scap, state[..., :DIM_CMD], smooth_alpha = self.smooth_alpha, robot = self.robot)
        raw = self._head_out(state, vis, event, mem, topo_probs, loc_feat).tanh()
        if self.smooth_alpha < 1.0 and self.pixel_only:
            return self.smooth_alpha * raw + (1.0 - self.smooth_alpha) * state[..., :DIM_CMD]
        return raw

    def encode_sequence(self, ctx_seq: Tensor, stereo_valid: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        vis_flat = self._encode_stereo(stereo_valid)
        vis_seq = vis_flat.new_zeros((*valid_mask.shape, self.vision.dim_out))
        vis_seq[valid_mask] = vis_flat
        mem_seq = self.mem_norm(self.gru(self.mem_in(safe_cat((vis_seq, ctx_seq), dim = -1)))[0])
        return vis_flat, vis_seq, mem_seq, self.topo_belief_head(mem_seq) if exists(self.topo_belief_head) else None

    def step_recurrent(
        self, state: Tensor, stereo_rgb: Tensor, event: Tensor, h_prev: Tensor | None = None, *, loc_feat: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        vis = self._encode_stereo(stereo_rgb)
        if not self.recurrent:
            return self.act_from_features(state, vis, event), None, None
        mem_ctx = state if (self.vision_only or self.pixel_only) else state[..., :DIM_POSE]
        mem_out, h_next = self.gru(rearrange(self.mem_in(safe_cat((vis, mem_ctx), dim = -1)), 'b d -> b 1 d'), h_prev)
        mem = self.mem_norm(mem_out[:, 0])
        topo_probs = self.topo_belief_head(mem).softmax(dim = -1) if exists(self.topo_belief_head) else None
        return self.act_from_features(state, vis, event, mem, topo_probs, loc_feat), h_next, topo_probs

    def forward(self, state: Tensor, stereo_rgb: Tensor, event: Tensor, h_prev: Tensor | None = None) -> Tensor:
        return self.step_recurrent(state, stereo_rgb, event, h_prev = h_prev)[0]

class TwinSurvivalCritic(nn.Module):
    def __init__(self, dim_state: int = DIM_CRITIC_OBS, dim_action: int = DIM_CMD, dim_act_embed: int = 64, dim_hidden: int = 256, depth: int = 4):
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

def _draw_layout_obstacles(ax, lay: Layout, *, facecolor: str = '#e9e5de'):
    styles = dict(outer_wall = ('#362e28', 5), wall = ('#55493f', 2), furniture = ('#8b6f56', 3), clutter = ('#d95f36', 4))
    ax.set_facecolor(facecolor)
    for g in lay.obstacles:
        fc, z = ('#e63946', 6) if g.kind.startswith('door_blocker_') else styles.get(g.kind, ('#55493f', 2))
        if g.shape != 'box':
            patch = patches.Circle((g.cx, g.cy), g.size[0], facecolor = fc, edgecolor = '#222', lw = 0.5, zorder = z)
        else:
            sx, sy, c, s = g.size[0], g.size[1], math.cos(g.yaw), math.sin(g.yaw)
            verts = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) @ np.array([[c, s], [-s, c]]) + [g.cx, g.cy]
            patch = patches.Polygon(verts, closed = True, facecolor = fc, edgecolor = '#222', lw = 0.5, zorder = z)
        ax.add_patch(patch)
    s = lay.world.scale
    for d in lay.doors:
        spec = door_one_way_spec(d, lay.rooms)
        if not exists(spec):
            continue
        _, _, nx, ny = spec
        tx, ty = -ny, nx
        bar_h = 0.44 * d.width
        bx, by = d.cx + 0.045 * s * nx, d.cy + 0.045 * s * ny
        ax.plot([bx - bar_h * tx, bx + bar_h * tx], [by - bar_h * ty, by + bar_h * ty], color = '#d62828', lw = 2.4, zorder = 8)
        ax.annotate(
            '', xy = (d.cx + 0.16 * s * nx, d.cy + 0.16 * s * ny), xytext = (d.cx - 0.18 * s * nx, d.cy - 0.18 * s * ny),
            arrowprops = dict(arrowstyle = '->', color = '#1b9e4b', lw = 2.0, mutation_scale = 11), zorder = 9,
        )

def _plot_traj_ellipses(ax, tr: np.ndarray, pr: np.ndarray, sd: np.ndarray, *, true_color: str = '#1db954', stride: int = 4, label: bool = False):
    ax.plot(tr[:, 0], tr[:, 1], '-', color = true_color, lw = 2.2, zorder = 7, label = 'True path' if label else None)
    ax.plot(pr[:, 0], pr[:, 1], '--', color = '#00a8e8', lw = 1.7, zorder = 8, label = 'Localizer est.' if label else None)
    ax.scatter([tr[0, 0]], [tr[0, 1]], c = '#1f77b4', s = 34, edgecolors = '#111', zorder = 9, label = 'Start' if label else None)
    for t in range(0, len(pr), max(1, stride)):
        ax.add_patch(patches.Ellipse((pr[t, 0], pr[t, 1]), 2. * sd[t, 0], 2. * sd[t, 1], facecolor = 'none', edgecolor = '#00a8e8', lw = 0.7, alpha = 0.38, zorder = 6))

def _finish_apt_ax(ax, title: str, world: WorldConfig = DEFAULT_WORLD):
    pad = 0.08 * world.scale
    ax.set(xlim = (-world.half_w - pad, world.half_w + pad), ylim = (-world.half_h - pad, world.half_h + pad), aspect = 'equal', xticks = [], yticks = [], title = title)

def _save_fig(out_path: Path, *, tight: bool = False):
    if tight:
        plt.tight_layout()
    out_path.parent.mkdir(parents = True, exist_ok = True)
    plt.savefig(str(out_path), bbox_inches = 'tight')
    plt.close()

def _plot_median_iqr(ax, ts: np.ndarray, arr: np.ndarray, color: str, ls: str, label: str, fmt: str):
    med, q25, q75 = np.median(arr, axis = 0), np.percentile(arr, 25, axis = 0), np.percentile(arr, 75, axis = 0)
    ax.plot(ts, med, ls, color = color, lw = 2.2, label = f'{label}: t=0 {fmt(med[0])} → t={ts[-1]} {fmt(med[-1])}')
    ax.fill_between(ts, q25, q75, color = color, alpha = 0.16)

def _cardinal_kinematic_obs(env: ApartmentEnv, pts: np.ndarray) -> np.ndarray:
    """(N, 4, DIM_CRITIC_OBS) kinematic observations across 4 cardinal headings via LiDAR rolling."""
    base = np.stack([env.kinematic_obs_at(float(p[0]), float(p[1]), 0.0) for p in pts], axis = 0)
    out = np.empty((len(pts), 4, DIM_CRITIC_OBS), np.float32)

    for k, (cy, sy) in enumerate(((1., 0.), (0., 1.), (-1., 0.), (0., -1.))):
        obs_k = base.copy()
        obs_k[:, 2], obs_k[:, 3] = cy, sy
        if k > 0:
            obs_k[:, DIM_ONBOARD:] = np.roll(base[:, DIM_ONBOARD:], -(N_RAYS // 4) * k, axis = -1)
        out[:, k] = obs_k

    return out

@torch.no_grad()
def _directed_state_to_goal_dists(crl_k: LatentRolloutContrastiveRL, obs_4: np.ndarray, goal_xy: np.ndarray, world: WorldConfig, device: torch.device) -> np.ndarray:
    """Directed critic distance d(s -> g), averaged over 4 cardinal headings."""
    n = obs_4.shape[0]
    obs_t = cast_tensor(obs_4.reshape(n * 4, DIM_CRITIC_OBS), device = device)
    obs_c = augment_critic_obs(obs_t, world) if crl_k.dim_state > DIM_CRITIC_OBS else obs_t
    goal_n = norm_xy(cast_tensor(goal_xy, device = device), world)
    goal_in = goal_fourier(goal_n) if crl_k.dim_goal > 2 else goal_n

    with temp_eval(crl_k):
        hs = crl_k.encode_state(obs_c)
        zg = crl_k.encode_goal(goal_in)
        hs_e = repeat(hs, 's d -> s m d', m = zg.shape[0])
        zg_e = repeat(zg, 'm d -> s m d', s = hs.shape[0])
        dists = crl_k.goal_distance(hs_e, zg_e).reshape(n, 4, zg.shape[0]).mean(dim = 1)
        return (dists[:, 0] if zg.shape[0] == 1 else dists).cpu().numpy()

@torch.no_grad()
def measure_critic_asymmetry(crl: LatentRolloutContrastiveRL, env: ApartmentEnv, device: torch.device, *, clutter_seed: int = 999_001, pts_per_room: int = 20) -> dict:
    """Probe directed critic distances across rooms, one-way doors, and two-way control doors."""
    lay = env.load_layout(clutter_seed = clutter_seed)
    prng = np.random.default_rng(424_242)
    rnames = list(lay.rooms)
    r_idx = {rn: i for i, rn in enumerate(rnames)}

    room_pts = {}
    for rn in rnames:
        pool = env._clear_room_points(rn, 0.08)
        room_pts[rn] = pool[prng.choice(len(pool), min(pts_per_room, len(pool)), replace = False)]

    all_goals = np.concatenate([room_pts[rn] for rn in rnames], axis = 0)
    offsets = np.cumsum([0, *(len(room_pts[rn]) for rn in rnames)])
    slices = {rn: slice(int(offsets[i]), int(offsets[i + 1])) for i, rn in enumerate(rnames)}

    dist_mat = np.zeros((len(rnames), len(rnames)), np.float32)
    for i, sr in enumerate(rnames):
        d_sr = _directed_state_to_goal_dists(crl, _cardinal_kinematic_obs(env, room_pts[sr]), all_goals, env.world, device)
        for j, gr in enumerate(rnames):
            dist_mat[i, j] = float(d_sr[:, slices[gr]].mean())

    dir_hops = _directed_shortest_hops(lay.adj)
    by_hop: dict[int, list[float]] = {}
    p_vals, d_vals = [], []
    for i, sr in enumerate(rnames):
        for j, gr in enumerate(rnames):
            if gr in dir_hops[sr]:
                hd, dv = dir_hops[sr][gr], float(dist_mat[i, j])
                by_hop.setdefault(hd, []).append(dv)
                p_vals.append(dv)
                d_vals.append(hd)

    ow_doors = []
    for di, d in enumerate(lay.doors):
        spec = door_one_way_spec(d, lay.rooms)
        if not exists(spec):
            continue
        fr, to, _, _ = spec
        df, dr = float(dist_mat[r_idx[fr], r_idx[to]]), float(dist_mat[r_idx[to], r_idx[fr]])
        ow_doors.append(dict(door = di, from_room = fr, to_room = to, d_fwd = df, d_rev = dr, gap = dr - df))

    tw_doors = []
    for di in lay.two_way_doors:
        a, b = lay.doors[di].rooms
        if a in r_idx and b in r_idx:
            dab, dba = float(dist_mat[r_idx[a], r_idx[b]]), float(dist_mat[r_idx[b], r_idx[a]])
            tw_doors.append(dict(door = di, a = a, b = b, d_ab = dab, d_ba = dba, abs_diff = abs(dab - dba)))

    gaps = [x['gap'] for x in ow_doors]
    return dict(
        by_hop = {int(k): float(np.mean(v)) for k, v in sorted(by_hop.items())},
        dir_corr = safe_corr(np.asarray(p_vals), np.asarray(d_vals)) if p_vals else 0.,
        ow_doors = ow_doors,
        tw_doors = tw_doors,
        mean_gap = float(np.mean(gaps)) if gaps else 0.,
        frac_correct_sign = 100. * float(np.mean([g > 0. for g in gaps])) if gaps else 0.,
        mean_tw_diff = float(np.mean([x['abs_diff'] for x in tw_doors])) if tw_doors else 0.,
    )

def print_critic_asymmetry(asym: dict, header: str = 'Directed Hyperbolic Critic Asymmetry'):
    hop_s = ' '.join(f'{h}h={v:.2f}' for h, v in asym['by_hop'].items())
    print(
        f'\n[{header}] corr(dir)={asym["dir_corr"]:.3f} | gap={asym["mean_gap"]:+.2f} '
        f'(sign_ok={asym["frac_correct_sign"]:.0f}%) | 2-way |Δ|={asym["mean_tw_diff"]:.2f}\n    by directed hops: {hop_s}',
        flush = True,
    )
    for d in asym['ow_doors']:
        tag = 'OK' if d['gap'] > 0. else 'INV'
        print(f'    D{d["door"]} {d["from_room"]:11s} -> {d["to_room"]:11s} | fwd={d["d_fwd"]:5.2f} rev={d["d_rev"]:5.2f} gap={d["gap"]:+5.2f} [{tag}]', flush = True)
    for d in asym['tw_doors']:
        print(f'    D{d["door"]} {d["a"]:11s} <-> {d["b"]:10s} (2-way) | a->b={d["d_ab"]:5.2f} b->a={d["d_ba"]:5.2f} |Δ|={d["abs_diff"]:4.2f}', flush = True)

@torch.no_grad()
def save_distance_map(crls: nn.ModuleList | LatentRolloutContrastiveRL, env: ApartmentEnv, device: torch.device, out_path: Path, title: str):
    w = env.world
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
        pref_keys = (
            ('r00', 'r40', 'r02', 'r42') if env.aliased_maze
            else ('reception', 'open_office', 'eng_lab', 'pantry') if env.office
            else ('bathroom', 'closet', 'kitchen', 'living')
        )
        pref = [r for r in pref_keys if r in base_lay.rooms]
        panels = [(gr, None, 0, f'{title} -> {gr.upper()}') for gr in (pref + [r for r in base_lay.rooms if r not in pref])[:4]]

    obs_cache: dict[int | None, np.ndarray] = {}
    fig, axes = plt.subplots(2, 2, figsize = (12.8 if env.office else 12., 7.6 if env.office else 7.2), dpi = 130)
    for ax, (gr, fdoor, topo_k, ptitle) in zip(axes.flat, panels):
        crl_k = crl_list[min(topo_k, len(crl_list) - 1)]
        lay = env.load_layout(clutter_seed = 999_001, forced_block_door = fdoor) if exists(fdoor) else base_lay
        goal_xy = room_center(lay.rooms[gr])
        if crl_k.model_based:
            if fdoor not in obs_cache:
                obs_cache[fdoor] = _cardinal_kinematic_obs(env, lay.free_points)
            dists = _directed_state_to_goal_dists(crl_k, obs_cache[fdoor], goal_xy[None], w, device)
        else:
            with temp_eval(crl_k):
                enc_g = lambda xy: crl_k.encode_goal(goal_fourier(norm_xy(xy, w)) if crl_k.dim_goal > 2 else norm_xy(xy, w))
                z_pts = enc_g(cast_tensor(lay.free_points, device = device))
                dists = crl_k._pair_distance(z_pts, enc_g(cast_tensor(goal_xy[None], device = device)).expand_as(z_pts)).cpu().numpy()

        _draw_layout_obstacles(ax, lay, facecolor = '#d4d8da')
        ax.scatter(lay.free_points[:, 0], lay.free_points[:, 1], c = dists, cmap = 'viridis_r', s = 14, alpha = 0.85, zorder = 1)
        ax.scatter([goal_xy[0]], [goal_xy[1]], c = '#1db954', edgecolors = '#111', s = 80, marker = '*', zorder = 7)
        _finish_apt_ax(ax, ptitle, world = w)
    for ax in axes.flat[len(panels):]:
        ax.axis('off')
    _save_fig(out_path, tight = True)

def save_localizer_eval_plot(
    lay_fn, true_trajs: np.ndarray, pred_trajs: np.ndarray, pred_stds: np.ndarray, traj_cseeds: np.ndarray,
    frame_errs: np.ndarray, frame_stds: np.ndarray, rec_errs: np.ndarray, rec_stds: np.ndarray,
    out_path: Path, title: str, *, world: WorldConfig = DEFAULT_WORLD,
):
    picks = np.argsort(np.linalg.norm(true_trajs[:, -1] - true_trajs[:, 0], axis = -1))[::-1][:4]
    fig = plt.figure(figsize = (14.2, 6.4), dpi = 135)
    gs = fig.add_gridspec(2, 3, width_ratios = [1.0, 1.0, 1.25], wspace = 0.14, hspace = 0.18)

    for idx, ti in enumerate(picks):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        _draw_layout_obstacles(ax, lay_fn(int(traj_cseeds[ti])))
        tr, pr, sd = true_trajs[ti], pred_trajs[ti], pred_stds[ti]
        _plot_traj_ellipses(ax, tr, pr, sd, stride = 4, label = idx == 0)
        if idx == 0:
            ax.legend(loc = 'lower right', fontsize = 7.5, framealpha = 0.9)
        err_cm = float(np.median(np.linalg.norm(pr[4:] - tr[4:], axis = -1))) * 100.
        _finish_apt_ax(ax, f'Val Traj #{int(ti)} (med={err_cm:.1f}cm)', world = world)

    ax_cal = fig.add_subplot(gs[:, 2])
    fe_cm, fs_cm = frame_errs.ravel() * 100., frame_stds.ravel() * 100.
    re_cm, rs_cm = rec_errs.ravel() * 100., rec_stds.ravel() * 100.
    lim = float(np.clip(np.percentile(np.concatenate((fe_cm, fs_cm, re_cm, rs_cm)), 97), 20. * world.scale, 65. * world.scale))
    for xs, ys, col, name, alpha in ((fs_cm, fe_cm, '#1f77b4', 'Single-frame', 0.16), (rs_cm, re_cm, '#e63946', 'Recurrent', 0.20)):
        ax_cal.scatter(xs[::2], ys[::2], s = 7, alpha = alpha, color = col)
        qs = np.quantile(xs, np.linspace(0., 1., 9))
        bins = [(float(xs[m].mean()), float(np.sqrt((ys[m] ** 2).mean()))) for a, b in zip(qs[:-1], qs[1:]) if (m := (xs >= a) & (xs <= b)).sum() >= 8]
        if bins:
            ax_cal.plot(*zip(*bins), '-o', color = col, lw = 2.0, ms = 4.5, label = f'{name} (r={safe_corr(xs, ys):.2f})')
    ax_cal.plot([0, lim], [0, lim], 'k--', lw = 1.2, alpha = 0.7, label = 'Ideal (RMS = σ)')
    ax_cal.axhline(world.goal_radius * 100., color = '#1db954', ls = ':', lw = 1.2, label = f'Goal radius ({world.goal_radius * 100:.0f}cm)')
    ax_cal.set(xlim = (0, lim), ylim = (0, lim), xlabel = 'Predicted Uncertainty ||σ_xy|| (cm)', ylabel = 'True Position Error / Binned RMS (cm)', title = 'Uncertainty Calibration')
    ax_cal.grid(True, alpha = 0.25)
    ax_cal.legend(loc = 'upper left', fontsize = 8)
    fig.suptitle(title, fontsize = 11.5, y = 0.99)
    _save_fig(out_path)

def save_maze_memory_plot(lay: Layout, ev: dict, out_path: Path, title: str):
    """Negative-control plot: memoryless ambiguity at t=0 collapsing via recurrent memory across rooms."""
    w = lay.world
    fe_cm, re_cm = ev['frame_errs'] * 100., ev['rec_errs'] * 100.
    fc, rc = ev['frame_confs'], ev['rec_confs']
    fs_cm, rs_cm = ev['frame_stds'] * 100., ev['rec_stds'] * 100.
    tr_all, pr_all, sd_all, gp_all = ev['true_trajs'], ev['pred_trajs'], ev['pred_stds'], ev['rec_grid_probs']
    ts = np.arange(re_cm.shape[1])

    fig = plt.figure(figsize = (15.4, 7.8), dpi = 140)
    gs = fig.add_gridspec(2, 4, height_ratios = [1.05, 1.0], wspace = 0.28, hspace = 0.28)

    ax_err = fig.add_subplot(gs[0, :2])
    _plot_median_iqr(ax_err, ts, fe_cm, '#1f77b4', '--', 'Memoryless (single-frame)', lambda v: f'{v:.0f}cm')
    _plot_median_iqr(ax_err, ts, re_cm, '#e63946', '-', 'Recurrent (with memory)', lambda v: f'{v:.0f}cm')
    ax_err.axhline(w.goal_radius * 100., color = '#1db954', ls = ':', lw = 1.3, label = f'Goal radius ({w.goal_radius * 100:.0f}cm)')
    ax_err.set(xlabel = 'Timestep t (0.5s/step)', ylabel = 'Position Error (cm, median ± IQR)', title = 'Localization Error Over Time')
    ax_err.grid(True, alpha = 0.25)
    ax_err.legend(loc = 'upper right', fontsize = 8.2)

    ax_c = fig.add_subplot(gs[0, 2:])
    _plot_median_iqr(ax_c, ts, fc, '#1f77b4', '--', 'Memoryless conf_xy', lambda v: f'{v:.2f}')
    _plot_median_iqr(ax_c, ts, rc, '#e63946', '-', 'Recurrent conf_xy', lambda v: f'{v:.2f}')
    ax_c.set(xlabel = 'Timestep t (0.5s/step)', ylabel = 'Predicted Confidence conf_xy', ylim = (0., 1.02), title = 'Calibrated Confidence & Uncertainty Over Time')
    ax_c.grid(True, alpha = 0.25)
    ax_s = ax_c.twinx()
    ax_s.plot(ts, np.median(rs_cm, axis = 0), ':', color = '#6c757d', lw = 1.6, label = 'Recurrent ||σ_xy|| (cm)')
    ax_s.plot(ts, np.median(fs_cm, axis = 0), '-.', color = '#90a4ae', lw = 1.2, label = 'Memoryless ||σ_xy|| (cm)')
    ax_s.set_ylabel('Predicted ||σ_xy|| (cm)', color = '#555')
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_s.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc = 'center right', fontsize = 7.6, framealpha = 0.92)

    # Pick a representative multi-room trajectory with clear bimodal -> unimodal belief collapse
    gain = re_cm[:, 0] - np.median(re_cm[:, -8:], axis = -1)
    ti = int(np.argmax(gain * (np.linalg.norm(tr_all[:, -1] - tr_all[:, 0], axis = -1) > 1.2 * w.scale)))
    for idx, tk in enumerate((0, min(14, ts[-1]), min(32, ts[-1]), int(ts[-1]))):
        ax = fig.add_subplot(gs[1, idx])
        _draw_layout_obstacles(ax, lay, facecolor = '#f3f0ea')
        grid = gp_all[ti, tk].reshape(LOC_GRID_NX, LOC_GRID_NY).T
        ax.imshow(grid, origin = 'lower', extent = (-w.half_w, w.half_w, -w.half_h, w.half_h), cmap = 'YlOrRd', alpha = 0.72, vmin = 0., vmax = max(0.08, float(grid.max())), zorder = 1)
        tr, pr, sd = tr_all[ti, :tk + 1], pr_all[ti, tk], sd_all[ti, tk]
        ax.plot(tr[:, 0], tr[:, 1], '-', color = '#1db954', lw = 2.0, zorder = 7, label = 'True path' if idx == 0 else None)
        ax.scatter([tr[-1, 0]], [tr[-1, 1]], c = '#1db954', edgecolors = '#111', s = 70, marker = '*', zorder = 9, label = 'True pos' if idx == 0 else None)
        ax.scatter([pr[0]], [pr[1]], c = '#00a8e8', edgecolors = '#111', s = 42, zorder = 8, label = 'Est. pos' if idx == 0 else None)
        ax.add_patch(patches.Ellipse((pr[0], pr[1]), 2. * sd[0], 2. * sd[1], facecolor = 'none', edgecolor = '#00a8e8', lw = 1.2, alpha = 0.75, zorder = 8))
        if idx == 0:
            ax.legend(loc = 'lower right', fontsize = 6.8, framealpha = 0.9)
        _finish_apt_ax(ax, f't={tk} | err={re_cm[ti, tk]:.0f}cm | conf={rc[ti, tk]:.2f}', world = w)

    fig.suptitle(title, fontsize = 11.5, y = 0.99)
    _save_fig(out_path)

def save_vision_only_trajectories_plot(env: ApartmentEnv, results: list[dict], out_path: Path, title: str):
    picks = ([r for r in results if r['reached']][:4] + [r for r in results if not r['reached']][:2])[:4]
    if not picks or not exists(picks[0].get('true_traj')):
        return
    fig, axes = plt.subplots(2, 2, figsize = (12.4, 7.6), dpi = 135)
    for idx, (ax, r) in enumerate(zip(axes.flat, picks)):
        _draw_layout_obstacles(ax, env.load_layout(clutter_seed = r['cseed'], forced_block_door = r.get('door')))
        _plot_traj_ellipses(ax, r['true_traj'], r['pred_traj'], r['pred_stds'], true_color = '#1db954' if r['reached'] else '#d62728', stride = max(1, len(r['pred_traj']) // 16), label = idx == 0)
        ax.scatter([r['goal_xy'][0]], [r['goal_xy'][1]], c = '#ffb703', edgecolors = '#111', s = 110, marker = '*', zorder = 10, label = 'Goal' if idx == 0 else None)
        tag = f'OK {r["first_reach"]}st' if r['reached'] else ('COL' if r['collided'] else ('FELL' if r['fell'] else 'TO'))
        _finish_apt_ax(ax, f'{r["route"]} | {tag} | loc={r["loc_err_cm"]:.1f}cm, {r["loc_yaw_deg"]:.1f}°', world = env.world)
    axes.flat[0].legend(loc = 'lower right', fontsize = 7.5, framealpha = 0.9)
    for ax in axes.flat[len(picks):]:
        ax.axis('off')
    fig.suptitle(title, fontsize = 11, y = 0.995)
    _save_fig(out_path, tight = True)

@torch.no_grad()
def eval_episode(
    env: ApartmentEnv, actor: StereoVisionApartmentActor | LidarDoorwayTeacher, device: torch.device,
    ep: dict, max_steps: int, *, render: bool = False, forced_block_door: int | None = None, blind_stereo: bool = False,
    memoryless: bool = False, localizer: StereoVisualLocalizer | None = None,
) -> dict:
    w = env.world
    goal_xy = ep['goal_xy']
    obs, pose, stereo, _ = env.reset(clutter_seed = ep['cseed'], start_xy = ep['start_xy'], start_yaw = ep['start_yaw'], forced_block_door = forced_block_door)
    renderer, cam = mujoco.Renderer(env.model, height = 540, width = 720) if render else None, mujoco.MjvCamera()
    ext_scale = w.base_half_w / 2.10
    if env.aliased_maze:
        dist_c, azim_c, elev_c = 5.45 * w.scale, 128., -68.
    elif env.office:
        dist_c, azim_c, elev_c = 4.95 * ext_scale * w.scale, 90., -66.
    else:
        dist_c, azim_c, elev_c = 5.10 * ext_scale * w.scale, 128., -54.
    cam.type, cam.distance, cam.azimuth, cam.elevation, cam.lookat[:] = mujoco.mjtCamera.mjCAMERA_FREE, dist_c, azim_c, elev_c, [0.02 * w.scale, 0., 0.05 * w.scale]
    env.model.geom_pos[env.pool_ids['goal_marker']] = [float(goal_xy[0]), float(goal_xy[1]), 0.008 * w.scale] if render else [0., 0., w.park_z]
    env.model.geom_pos[env.pool_ids['loc_marker']] = [0., 0., w.park_z]

    is_teacher = isinstance(actor, LidarDoorwayTeacher)
    is_pixel_only = (not is_teacher) and bool(getattr(actor, 'pixel_only', False))
    is_vision_only = (not is_teacher) and (not is_pixel_only) and exists(localizer) and bool(getattr(actor, 'vision_only', False))
    num_doors = (actor.num_topos - 1) if is_teacher else actor.num_doors
    frames, dwell, fell, collided, hit_gate, reached, first_reach, h_state, loc_h = [], 0, False, False, False, False, max_steps, None, None
    rooms_visited = [env.room_of(float(pose[0]), float(pose[1]))]
    goal_t = cast_tensor(goal_xy, device = device)[None]
    goal_n, prev_act = norm_xy(goal_t, w), torch.zeros((1, DIM_CMD), device = device)
    max_door_prob = np.zeros(num_doors, np.float32) if num_doors > 0 else None
    loc_errs, loc_yaws, loc_confs, true_traj, pred_traj, pred_stds = [], [], [], [], [], []
    scale_np = np.array(w.pos_scale, np.float32)

    for st in range(1, max_steps + 1):
        if is_teacher:
            ev = world_goal_to_event(cast_tensor(pose, device = device)[None], goal_t, world = w)
            act_t = actor(cast_tensor(obs, device = device)[None], ev, torch.tensor([door_mask_to_topo_id(env.seen_blocked)], dtype = torch.long, device = device), prev_act = prev_act)
            prev_act = act_t
            if exists(max_door_prob) and len(env.seen_blocked):
                max_door_prob = np.maximum(max_door_prob, env.seen_blocked)
        else:
            stereo_f = stereo_to_float(cast_tensor(stereo, dtype = torch.uint8, device = device)[None])
            if blind_stereo:
                stereo_f = torch.zeros_like(stereo_f)
            if is_pixel_only:
                obs_t = cast_tensor(obs, device = device)[None]
                state_in, loc_feat, event_in = pixel_only_state(prev_act, obs_t, use_imu = bool(getattr(actor, 'use_imu', False))), None, goal_n
            elif is_vision_only:
                loc_pred, loc_h = localizer.step(stereo_f, prev_act, h_prev = None if memoryless else loc_h)
                state_in, loc_feat = vision_only_state(loc_pred, prev_act, world = w)
                event_in = goal_n
                pred_xy_w, pred_cs, pred_sd = loc_pred.xy[0].cpu().numpy() * scale_np, loc_pred.cs[0].cpu().numpy(), loc_pred.std_xy[0].cpu().numpy()
                loc_errs.append(float(np.linalg.norm(pred_xy_w - pose[:2])))
                loc_yaws.append(math.degrees(math.acos(clamp(float(np.dot(pred_cs, pose[2:4])), -1., 1.))))
                loc_confs.append(float(loc_pred.conf_xy[0, 0].item()))
                true_traj.append(pose[:2].copy())
                pred_traj.append(pred_xy_w.copy())
                pred_stds.append(pred_sd.copy())
                if render:
                    env.model.geom_pos[env.pool_ids['loc_marker']] = [float(pred_xy_w[0]), float(pred_xy_w[1]), 0.005 * w.scale]
            else:
                state_in, loc_feat = cast_tensor(obs[:actor.dim_state_in], device = device)[None], None
                event_in = world_goal_to_event(cast_tensor(pose, device = device)[None], goal_t, world = w)

            act_t, h_state, topo_p = actor.step_recurrent(state_in, stereo_f, event_in, h_prev = None if memoryless else h_state, loc_feat = loc_feat)
            prev_act = act_t
            if exists(topo_p) and exists(max_door_prob):
                max_door_prob = np.maximum(max_door_prob, topo_p[0, 1:].cpu().numpy())

        obs, pose, stereo, term, _, hit = env.step(
            act_t[0].cpu().numpy(), renderer = renderer, camera = cam,
            frames = frames if render else None, pip_stereo = stereo if (render and stereo.ndim == 4) else None, fail_on_collision = True,
        )
        cur_r = env.room_of(float(pose[0]), float(pose[1]))
        if cur_r != rooms_visited[-1]:
            rooms_visited.append(cur_r)
        if env.last_hit_gate:
            hit_gate = True
        if hit or term:
            collided, fell = hit, (term and not hit)
            break
        if float(np.linalg.norm(pose[:2] - goal_xy)) <= w.goal_radius:
            first_reach, reached, dwell = (st if not reached else first_reach), True, dwell + 1
            if dwell >= 6:
                break

    env.model.geom_pos[env.pool_ids['loc_marker']] = [0., 0., w.park_z]
    if exists(renderer):
        close_renderer(renderer)
        bind_gl_ctx(env._stereo_renderer)
    res = {
        **ep,
        **dict(
            reached = reached, first_reach = first_reach, dist = float(np.linalg.norm(pose[:2] - goal_xy)),
            fell = fell, collided = collided, hit_gate = hit_gate, rooms_visited = rooms_visited, frames = frames, max_door_prob = max_door_prob,
        ),
    }
    if loc_errs:
        res.update(
            loc_err_cm = float(np.median(loc_errs)) * 100., loc_err_mean_cm = float(np.mean(loc_errs)) * 100.,
            loc_yaw_deg = float(np.median(loc_yaws)), loc_conf = float(np.mean(loc_confs)),
            true_traj = np.asarray(true_traj, np.float32), pred_traj = np.asarray(pred_traj, np.float32), pred_stds = np.asarray(pred_stds, np.float32),
        )
    return res

def door_route_pairs(lay: Layout) -> list[tuple[str, str, int]]:
    return [(a, b, d) for d in lay.blockable_doors for r0, r1 in (lay.doors[d].rooms,) for a, b in ((r0, r1), (r1, r0))]

def ep_door_prob(r: dict) -> float:
    return float(r['max_door_prob'][r['slot']]) if (exists(r['max_door_prob']) and r.get('slot', -1) >= 0) else 0.

def ep_stats(xs: list[dict], max_steps: int) -> dict:
    ok_st = [r['first_reach'] for r in xs if r['reached']]
    out = dict(
        reach = 100. * float(np.mean([r['reached'] for r in xs])),
        steps = float(np.mean(ok_st)) if ok_st else float(max_steps),
        col = 100. * float(np.mean([r['collided'] for r in xs])),
        gate_col = 100. * float(np.mean([r.get('hit_gate', False) for r in xs])),
        det = 100. * float(np.mean([ep_door_prob(r) > 0.5 for r in xs])) if (xs and exists(xs[0]['max_door_prob'])) else 0.,
    )
    if xs and 'loc_err_cm' in xs[0]:
        out.update(
            loc_cm = float(np.mean([r['loc_err_cm'] for r in xs])),
            loc_yaw = float(np.mean([r['loc_yaw_deg'] for r in xs])),
            loc_conf = float(np.mean([r['loc_conf'] for r in xs])),
        )
    return out

def render_episodes(env: ApartmentEnv, actor, device: torch.device, items: list[tuple[dict, int | None]], max_steps: int, out_path: Path, *, localizer = None):
    frames = [f for r, fd in items for f in eval_episode(env, actor, device, r, max_steps, render = True, forced_block_door = fd, localizer = localizer)['frames']]
    if frames:
        out_path.parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(str(out_path), frames, fps = 20, codec = 'libx264', quality = 8, macro_block_size = 1)

@torch.no_grad()
def eval_paired_doorways(
    env: ApartmentEnv, actor, device: torch.device,
    *, num_pairs: int = 8, max_steps: int = 200, video_dir: Path | None = None, video_tag: str | None = None, run_blind_ablation: bool = False,
    localizer: StereoVisualLocalizer | None = None,
) -> dict:
    erng, w = np.random.default_rng(88_888), env.world
    base_lay = env.load_layout(clutter_seed = 600_000, forced_block_door = -1)
    blockable, open_res, blk_res, blind_res = base_lay.blockable_doors, [], [], []

    with temp_eval(actor), temp_eval(localizer) if exists(localizer) else nullcontext():
        for i, (sr, gr, d) in enumerate(door_route_pairs(base_lay)[:num_pairs]):
            cseed, slot = 600_000 + i * 193, blockable.index(d)
            lay_open, lay_blk = env.load_layout(clutter_seed = cseed, forced_block_door = -1), env.load_layout(clutter_seed = cseed, forced_block_door = d)
            def sample_clear_both(rn: str) -> np.ndarray:
                pts = lay_blk.room_free_points[rn]
                clr = np.minimum(obstacle_clearance(pts, lay_blk.packed), obstacle_clearance(pts, lay_open.packed))
                pool = next((pts[clr >= w.robot_radius + pad * w.scale] for pad in (0.08, 0.04) if (clr >= w.robot_radius + pad * w.scale).any()), pts)
                return pool[int(erng.integers(0, len(pool)))].copy()

            ep = dict(
                route = f'{sr}->{gr} (D{d})', door = d, slot = slot, cseed = cseed,
                start_xy = sample_clear_both(sr), goal_xy = sample_clear_both(gr), start_yaw = float(erng.uniform(-math.pi, math.pi)),
            )
            open_res.append(eval_episode(env, actor, device, ep, max_steps, forced_block_door = -1, localizer = localizer))
            blk_res.append(eval_episode(env, actor, device, ep, max_steps, forced_block_door = d, localizer = localizer))
            if run_blind_ablation and not isinstance(actor, LidarDoorwayTeacher):
                blind_res.append(eval_episode(env, actor, device, ep, max_steps, forced_block_door = d, blind_stereo = True, localizer = localizer))

        if exists(video_dir):
            zipped = list(zip(open_res, blk_res))
            picks = [(o, b) for o, b in zipped if o['reached'] and b['reached']][:3] or [(o, b) for o, b in zipped if b['reached']][:2] or zipped[:2]
            pfx = f'{video_tag}_' if exists(video_tag) else ''
            render_episodes(env, actor, device, [(r, fd) for o, b in picks for r, fd in ((o, -1), (b, b['door']))], max_steps, video_dir / f'{pfx}paired_open_vs_blocked.mp4', localizer = localizer)

    out = dict(
        open = ep_stats(open_res, max_steps), blk = ep_stats(blk_res, max_steps),
        pairs = [(o['route'], o['reached'], o['first_reach'], ep_door_prob(o), b['reached'], b['first_reach'], b['collided'], ep_door_prob(b)) for o, b in zip(open_res, blk_res)],
    )
    if blind_res:
        out['blind'] = ep_stats(blind_res, max_steps)
    return out

@torch.no_grad()
def eval_one_way_doors(
    env: ApartmentEnv, actor, device: torch.device,
    *, trials_per_door: int = 2, max_steps: int = 260, video_dir: Path | None = None, video_tag: str | None = None,
    localizer: StereoVisualLocalizer | None = None,
) -> dict:
    """Paired A/B asymmetry benchmark: Forward (1-door open) vs Reverse (3-door detour) on swapped endpoints."""
    erng = np.random.default_rng(91_919)
    base_lay = env.load_layout(clutter_seed = 700_000)
    fwd_res, rev_res, tw_res = [], [], []

    def mk_ep(route: str, di: int, cs: int, sxy: np.ndarray, gxy: np.ndarray) -> dict:
        return dict(
            route = route, door = di, slot = -1, cseed = cs,
            start_xy = sxy, goal_xy = gxy, start_yaw = float(erng.uniform(-math.pi, math.pi)),
        )

    with temp_eval(actor), temp_eval(localizer) if exists(localizer) else nullcontext():
        trial = 0
        for di in base_lay.one_way_doors:
            spec = door_one_way_spec(base_lay.doors[di], base_lay.rooms)
            if not exists(spec):
                continue
            fr, to, _, _ = spec

            for _ in range(trials_per_door):
                cs = 700_000 + trial * 197
                trial += 1
                env.load_layout(clutter_seed = cs)
                pa, pb = env.sample_point_in_room(fr, erng), env.sample_point_in_room(to, erng)
                fwd_res.append(eval_episode(env, actor, device, mk_ep(f'{fr}->{to} (D{di} FWD)', di, cs, pa, pb), max_steps, localizer = localizer))
                rev_res.append(eval_episode(env, actor, device, mk_ep(f'{to}->{fr} (D{di} REV)', di, cs, pb, pa), max_steps, localizer = localizer))

        for di in base_lay.two_way_doors:
            a, b = base_lay.doors[di].rooms
            for tr in range(max(1, trials_per_door)):
                cs = 750_000 + di * 97 + tr * 31
                env.load_layout(clutter_seed = cs)
                pa, pb = env.sample_point_in_room(a, erng), env.sample_point_in_room(b, erng)
                for sr, gr, sxy, gxy in ((a, b, pa, pb), (b, a, pb, pa)):
                    tw_res.append(eval_episode(env, actor, device, mk_ep(f'{sr}->{gr} (D{di} 2WAY)', di, cs, sxy, gxy), max_steps, localizer = localizer))

        if exists(video_dir) and fwd_res:
            zipped = list(zip(fwd_res, rev_res))
            both_ok = [(f, r) for f, r in zipped if f['reached'] and r['reached']]
            rev_ok = [(f, r) for f, r in zipped if r['reached']]
            picks = both_ok[:3] or rev_ok[:2] or zipped[:2]
            pfx = f'{video_tag}_' if exists(video_tag) else ''
            render_episodes(env, actor, device, [(r, None) for f, rv in picks for r in (f, rv)], max_steps, video_dir / f'{pfx}paired_fwd_vs_rev.mp4', localizer = localizer)

    empty = dict(reach = 0., steps = float(max_steps), col = 0., gate_col = 0., det = 0.)
    fwd_st = ep_stats(fwd_res, max_steps) if fwd_res else dict(empty)
    rev_st = ep_stats(rev_res, max_steps) if rev_res else dict(empty)
    fwd_ok = [r for r in fwd_res if r['reached']]
    rev_ok = [r for r in rev_res if r['reached']]
    fwd_st['direct_pct'] = 100. * float(np.mean([len(r['rooms_visited']) <= 2 for r in fwd_ok])) if fwd_ok else 0.
    rev_st['detour_pct'] = 100. * float(np.mean([len(r['rooms_visited']) >= 4 for r in rev_ok])) if rev_ok else 0.

    out = dict(
        fwd = fwd_st,
        rev = rev_st,
        pairs = [(f['route'], f['reached'], f['first_reach'], f['rooms_visited'], r['reached'], r['first_reach'], r['collided'], r['hit_gate'], r['rooms_visited']) for f, r in zip(fwd_res, rev_res)],
    )
    if tw_res:
        out['two_way'] = ep_stats(tw_res, max_steps)
    return out

@torch.no_grad()
def eval_policy(
    env: ApartmentEnv, actor, device: torch.device,
    *, num_routes: int = 12, max_steps: int = 140, video_dir: Path | None = None, video_tag: str | None = None, run_blind_ablation: bool = False,
    localizer: StereoVisualLocalizer | None = None,
) -> dict:
    erng, results, blind_open, memless_open = np.random.default_rng(77_777), [], [], []
    with temp_eval(actor), temp_eval(localizer) if exists(localizer) else nullcontext():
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
            results.append(eval_episode(env, actor, device, ep, max_steps, forced_block_door = d, localizer = localizer))
            if run_blind_ablation and not env.block_doorways and i < min(8, num_routes):
                blind_open.append(eval_episode(env, actor, device, ep, max_steps, forced_block_door = d, blind_stereo = True, localizer = localizer))
                if env.aliased_maze and exists(localizer):
                    memless_open.append(eval_episode(env, actor, device, ep, max_steps, forced_block_door = d, memoryless = True, localizer = localizer))

        if exists(video_dir):
            pfx, n_clips = (f'{video_tag}_', 2) if exists(video_tag) else ('', 3)
            names = ('blocked_detour_successes.mp4', 'blocked_detour_failures.mp4') if env.block_doorways else ('cross_room_successes.mp4', 'cross_room_failures.mp4')
            for cases, fname in (([r for r in results if r['reached']][:n_clips], names[0]), ([r for r in results if not r['reached']][:n_clips], names[1])):
                render_episodes(env, actor, device, [(r, r['door']) for r in cases], max_steps, video_dir / f'{pfx}{fname}', localizer = localizer)
            if exists(localizer) and not exists(video_tag):
                ttl = 'Aliased 5x3 Maze: Vision-Only Closed-Loop Navigation & Localization' if env.aliased_maze else 'Vision-Only Closed-Loop Navigation & Localization'
                save_vision_only_trajectories_plot(env, results, video_dir / 'vision_only_trajectories.png', ttl)

    out = dict(
        **ep_stats(results, max_steps),
        dist = float(np.mean([r['dist'] for r in results])),
        falls = 100. * float(np.mean([r['fell'] for r in results])),
        summary = [(r['route'], r['reached'], r['collided'], r['fell']) for r in results],
    )
    if memless_open:
        out['memoryless'] = ep_stats(memless_open, max_steps)
    if blind_open:
        out['blind'] = ep_stats(blind_open, max_steps)
    if env.block_doorways:
        out['paired'] = eval_paired_doorways(
            env, actor, device, num_pairs = 4 if exists(video_tag) else 8, max_steps = max_steps,
            video_dir = video_dir, video_tag = video_tag, run_blind_ablation = run_blind_ablation, localizer = localizer,
        )
    if env.one_way_doors:
        out['one_way'] = eval_one_way_doors(
            env, actor, device, trials_per_door = 1 if exists(video_tag) else 2, max_steps = max_steps,
            video_dir = video_dir, video_tag = video_tag, localizer = localizer,
        )
    return out

def print_eval_report(header: str, res: dict, *, blocked: bool, show_routes: bool = True):
    det_s = f' det={res["det"]:.1f}%' if blocked else ''
    gcol_s = f' gate_col={res["gate_col"]:.1f}%' if res.get('gate_col', 0.) > 0. or 'one_way' in res else ''
    loc_s = f' | loc={res["loc_cm"]:.1f}cm ({res["loc_yaw"]:.1f}°, conf={res["loc_conf"]:.2f})' if 'loc_cm' in res else ''
    print(f'\n[{header}] reach={res["reach"]:.1f}% ({res["steps"]:.1f}st){det_s} col={res["col"]:.1f}%{gcol_s} falls={res["falls"]:.1f}%{loc_s}', flush = True)
    if show_routes:
        ok_lbl, w = ('ZERO-COL DETOUR OK', 26) if blocked else ('ZERO-COL OK', 22)
        for route, ok, collided, fell in res['summary']:
            print(f'    {route:{w}s}: {ok_lbl if ok else ("COLLIDED" if collided else ("FELL" if fell else "TIMEOUT"))}', flush = True)
    if 'one_way' in res:
        ow = res['one_way']
        f_s, r_s = ow['fwd'], ow['rev']
        print(f'\n[Paired One-Way Door Asymmetry Benchmark ({len(ow["pairs"])} pairs, swapped A<->B endpoints)]', flush = True)
        print(f'    FWD (1-door open)   : reach={f_s["reach"]:5.1f}% ({f_s["steps"]:5.1f}st) col={f_s["col"]:4.1f}% gate_col={f_s["gate_col"]:4.1f}% direct={f_s["direct_pct"]:5.1f}%', flush = True)
        print(f'    REV (3-door detour) : reach={r_s["reach"]:5.1f}% ({r_s["steps"]:5.1f}st) col={r_s["col"]:4.1f}% gate_col={r_s["gate_col"]:4.1f}% detour={r_s["detour_pct"]:5.1f}%', flush = True)
        if 'two_way' in ow:
            tw = ow['two_way']
            print(f'    2-WAY CONTROL (D6)  : reach={tw["reach"]:5.1f}% ({tw["steps"]:5.1f}st) col={tw["col"]:4.1f}%', flush = True)
        for route, f_ok, f_st, f_rm, r_ok, r_st, r_col, r_gate, r_rm in ow['pairs']:
            r_tag = 'OK' if r_ok else ('GATE' if r_gate else ('COL' if r_col else 'TO'))
            print(f'    {route:32s} | FWD: {"OK" if f_ok else "FAIL":4s} ({f_st:3d}st, {len(f_rm)}rm) | REV: {r_tag:4s} ({r_st:3d}st, {"->".join(r_rm)})', flush = True)
    if 'memoryless' in res:
        ml = res['memoryless']
        ml_loc = f' loc={ml["loc_cm"]:.1f}cm ({ml["loc_yaw"]:.1f}°, conf={ml["loc_conf"]:.2f})' if 'loc_cm' in ml else ''
        print(f'\n[Memoryless Ablation (reset GRU every step)] reach={ml["reach"]:5.1f}% col={ml["col"]:4.1f}%{ml_loc}', flush = True)
    if 'blind' in res:
        bl = res['blind']
        bl_loc = f' loc={bl["loc_cm"]:.1f}cm ({bl["loc_yaw"]:.1f}°, conf={bl["loc_conf"]:.2f})' if 'loc_cm' in bl else ''
        print(f'\n[Blind-Stereo Ablation (zeroed cameras)] reach={bl["reach"]:5.1f}% col={bl["col"]:4.1f}%{bl_loc}', flush = True)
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

def make_replay_buffer(horizon: int, max_episodes: int, *, stereo: bool = False, num_doors: int = 0, vision_size: int = VISION_H, oracle: bool = False) -> ReplayBuffer:
    fields = dict(obs = ('float', DIM_CRITIC_OBS), pose = ('float', DIM_POSE), action = ('float', DIM_CMD), cmd_goal = ('float', 2), hit_obs = 'bool')
    if stereo:
        fields['stereo'] = ('uint8', (VISION_VIEWS, VISION_C, int(vision_size), int(vision_size)))
    if num_doors > 0:
        fields['seen_blocked'] = ('float', num_doors)
    if oracle:
        fields['oracle_goals'] = ('float', (N_ORACLE_GOALS, 2))
        fields['oracle_vecs'] = ('float', (N_ORACLE_GOALS, 3))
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

def sample_goal_batch(pos: Tensor, cmd_goal: Tensor, lens: Tensor, safe_max: Tensor, q: int, gamma: float, *, fut_p: float, cmd_p: float, rand_p: float, world: WorldConfig = DEFAULT_WORLD):
    b_sz, dev = pos.shape[0], pos.device
    b_idx = repeat(torch.arange(b_sz, device = dev), 'b -> b q', q = q)
    t_idx = sample_t(lens, q).clamp(max = rearrange(lens - 1, 'b -> b 1'))
    fut_g = pos[b_idx, sample_future_t(t_idx, rearrange(safe_max, 'b -> b 1'), gamma)]
    stay_g, coin = pos[b_idx, t_idx], torch.rand((b_sz, q), device = dev)
    rand_g = torch.where(rearrange(coin < rand_p, 'b q -> b q 1'), fut_g.roll(1, dims = 0), stay_g)
    goal = torch.where(rearrange(coin < fut_p, 'b q -> b q 1'), fut_g, torch.where(rearrange(coin < cmd_p, 'b q -> b q 1'), cmd_goal[b_idx, t_idx], rand_g))
    return b_idx, t_idx, goal, ~(((goal - stay_g).norm(dim = -1) <= world.goal_radius) & (coin < rand_p)).reshape(-1)

class RolloutState:
    def __init__(
        self, vec_env: SubprocVecEnv, num_envs: int, horizon: int, rng: np.random.Generator, device: torch.device,
        *, robot: RobotSpec = DEFAULT_ROBOT, world: WorldConfig | None = None, num_doors: int = 0, collect_steps: int | None = None, store_stereo: bool = True, halo_m: float | None = None, use_oracle: bool = False,
    ):
        self.robot, self.world = robot, default(world, robot.world)
        self.vec_env, self.num_envs, self.horizon, self.rng, self.device = vec_env, num_envs, horizon, rng, device
        self.collect_steps, self.num_doors, self.store_stereo, self.use_oracle = default(collect_steps, horizon), num_doors, store_stereo, bool(use_oracle)
        self.since_goal_limit = 160 if (num_doors > 0 or horizon >= 220) else 100
        halo = default(halo_m, robot.tuning.halo_m)
        self.halo_thresh = (halo * self.world.scale) / (self.world.lidar_max_range - self.world.robot_radius)
        self.obs, self.pose, self.stereo, self.ep_goals, self.seen_blocked, self.door_mask = vec_env.reset_all()
        self.bufs = [self._new_buf(i) for i in range(num_envs)]
        self.stay_cnt, self.since_goal, self.seg_left = np.zeros(num_envs, np.int64), np.zeros(num_envs, np.int64), np.zeros(num_envs, np.int64)
        self.seg_act, self.ou_noise = np.zeros((num_envs, DIM_CMD), np.float32), np.zeros((num_envs, DIM_CMD), np.float32)
        self.prev_act = np.zeros((num_envs, DIM_CMD), np.float32)
        self.use_teacher, self.use_epistemic, self.actor_h, self.loc_h = np.ones(num_envs, bool), np.zeros(num_envs, bool), None, None

    def _new_buf(self, i: int) -> dict:
        return dict(
            o = [self.obs[i].copy()], p = [self.pose[i].copy()], a = [], g = [], h = [],
            s = [self.stereo[i].copy()] if self.store_stereo else [],
            sb = [self.seen_blocked[i].copy()] if self.num_doors > 0 else [],
            ogoals = [] if self.use_oracle else None,
            ovecs = [] if self.use_oracle else None,
            dm = self.door_mask[i].copy(),
        )

    @torch.no_grad()
    def _select_actions(self, actor, teacher, noise_std: float, eps_rand: float, localizer = None, oracle_vecs: np.ndarray | None = None) -> np.ndarray:
        goal_n, t_acts, s_acts = norm_xy(cast_tensor(self.ep_goals, device = self.device), self.world), None, None
        has_teacher = exists(teacher) or (self.use_oracle and exists(oracle_vecs))
        if has_teacher and self.use_teacher.any():
            if self.use_oracle and exists(oracle_vecs):
                t_acts = body_vec_to_cmd_np(oracle_vecs[:, 0], self.prev_act, smooth_alpha = self.robot.tuning.smooth_alpha, robot = self.robot)
            else:
                src_dm = np.where(self.use_epistemic[:, None], self.seen_blocked, self.door_mask)
                topo_ids = cast_tensor([door_mask_to_topo_id(dm) for dm in src_dm], dtype = torch.long, device = self.device)
                t_acts = teacher(cast_tensor(self.obs, device = self.device), goal_n, topo_ids, prev_act = cast_tensor(self.prev_act, device = self.device)).cpu().numpy()
        if exists(actor) and (not has_teacher or (~self.use_teacher).any()):
            if isinstance(actor, LidarDoorwayTeacher):
                topo_z = torch.zeros((self.num_envs,), dtype = torch.long, device = self.device)
                s_acts = actor(cast_tensor(self.obs, device = self.device), goal_n, topo_z, prev_act = cast_tensor(self.prev_act, device = self.device)).cpu().numpy()
            else:
                stereo_f = stereo_to_float(cast_tensor(self.stereo, dtype = torch.uint8, device = self.device))
                if bool(getattr(actor, 'pixel_only', False)):
                    prev_a = cast_tensor(self.prev_act, device = self.device)
                    obs_t = cast_tensor(self.obs, device = self.device)
                    state_in, loc_feat = pixel_only_state(prev_a, obs_t, use_imu = bool(getattr(actor, 'use_imu', False))), None
                elif exists(localizer) and bool(getattr(actor, 'vision_only', False)):
                    prev_a = cast_tensor(self.prev_act, device = self.device)
                    loc_pred, self.loc_h = localizer.step(stereo_f, prev_a, h_prev = self.loc_h)
                    state_in, loc_feat = vision_only_state(loc_pred, prev_a, world = self.world)
                else:
                    state_in, loc_feat = cast_tensor(self.obs[:, :DIM_ONBOARD], device = self.device), None
                acts_t, self.actor_h, _ = actor.step_recurrent(state_in, stereo_f, goal_n, h_prev = self.actor_h, loc_feat = loc_feat)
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
            if self.use_oracle:
                ep['oracle_goals'] = np.concatenate((np.asarray(b['ogoals'], np.float32), b['ogoals'][-1:]), axis = 0)
                ep['oracle_vecs'] = np.concatenate((np.asarray(b['ovecs'], np.float32), np.zeros((1, N_ORACLE_GOALS, 3), np.float32)), axis = 0)
            buffers[door_mask_to_topo_id(b['dm']) if self.num_doors > 0 else 0].store_episode(**ep)
        self.obs[i], self.pose[i], self.stereo[i], self.ep_goals[i], self.seen_blocked[i], self.door_mask[i] = self.vec_env.call(i, 'reset')
        if exists(self.actor_h):
            self.actor_h[:, i].zero_()
        if exists(self.loc_h):
            self.loc_h[:, i].zero_()
        self.prev_act[i] = 0.
        self.use_teacher[i], self.use_epistemic[i] = bool(self.rng.random() < teacher_beta), bool(self.rng.random() < epistemic_prob)
        self.bufs[i], self.stay_cnt[i], self.since_goal[i], self.seg_left[i], self.ou_noise[i] = self._new_buf(i), 0, 0, 0, 0.

    def collect(
        self, actor, buffers: list[ReplayBuffer], *, strict: bool, is_warmup: bool,
        noise_std: float, eps_rand: float, teacher = None, teacher_beta: float = 0., epistemic_prob: float = 0., localizer = None,
    ):
        for m in (actor, teacher, localizer):
            if exists(m):
                m.eval()
        if teacher_beta >= 1. or teacher_beta <= 0.:
            self.use_teacher[:] = teacher_beta >= 1.
        if epistemic_prob >= 1. or epistemic_prob <= 0.:
            self.use_epistemic[:] = epistemic_prob >= 1.

        long_ep = self.horizon >= 220
        for _ in range(self.collect_steps):
            if (expired := self.seg_left <= 0).any():
                n = int(expired.sum())
                self.seg_left[expired] = self.rng.integers(5, 11, size = n)
                vx_hi, yaw_lim, stop_p, stop_vx = (0.90, 0.78, 0.05, -0.8) if long_ep else (1., 1., 0.10, -1.)
                cmd = np.stack((self.rng.uniform(0.10, vx_hi, n), self.rng.uniform(-yaw_lim, yaw_lim, n)), -1)
                self.seg_act[expired] = np.where((self.rng.random(n) < stop_p)[:, None], [stop_vx, 0.], cmd)
            self.seg_left -= 1

            og, ov = self.vec_env.oracle_vec_all() if self.use_oracle else (None, None)
            if is_warmup:
                sa = self.robot.tuning.smooth_alpha
                acts = (sa * self.seg_act + (1. - sa) * self.prev_act).astype(np.float32) if (long_ep and sa < 1.0) else self.seg_act.copy()
            else:
                acts = self._select_actions(actor, teacher, noise_std, eps_rand, localizer = localizer, oracle_vecs = ov)
            self.prev_act[:] = acts
            next_o, next_p, next_s, fells, truncs, hits, next_sb = self.vec_env.step(acts, fail_on_collision = strict)
            for i, b in enumerate(self.bufs):
                for k, v in (('a', acts[i]), ('g', self.ep_goals[i]), ('o', next_o[i]), ('p', next_p[i])):
                    b[k].append(v.copy())
                if self.store_stereo:
                    b['s'].append(next_s[i].copy())
                if self.num_doors > 0:
                    b['sb'].append(next_sb[i].copy())
                if self.use_oracle:
                    b['ogoals'].append(og[i].copy())
                    b['ovecs'].append(ov[i].copy())
                b['h'].append(bool(hits[i]) or (float(next_o[i, DIM_ONBOARD:].min()) < self.halo_thresh))
                self.obs[i], self.pose[i], self.stereo[i], self.seen_blocked[i] = next_o[i], next_p[i], next_s[i], next_sb[i]
                self.since_goal[i] += 1

                term_col = bool(strict and hits[i])
                if fells[i] or term_col or truncs[i] or len(b['a']) >= self.horizon:
                    self._flush_episode(i, buffers, bool(fells[i]), term_col, teacher_beta, epistemic_prob)
                else:
                    near = float(np.linalg.norm(self.pose[i, :2] - self.ep_goals[i])) <= self.world.goal_radius
                    self.stay_cnt[i] = (self.stay_cnt[i] + 1) if near else 0
                    if self.stay_cnt[i] >= 3 or (not near and self.since_goal[i] >= self.since_goal_limit):
                        self.ep_goals[i], self.stay_cnt[i], self.since_goal[i] = self.vec_env.call(i, 'next_goal'), 0, 0

class SafeCRLCritics:
    """Geodesic latent-rollout CRL ensemble paired with twin collision/fall survival critics."""
    def __init__(
        self, num_topos: int, dim_state: int, dim_goal: int, *, wm_horizon: int, distance_type: str,
        hyperbolic_curvature: float, gamma: float, hazard_gamma: float, t_max: int, device: torch.device,
        egocentric_surv: bool = False, world: WorldConfig = DEFAULT_WORLD, hyperbolic_depth: int = 0,
    ):
        self.dim_state, self.dim_goal, self.wm_horizon, self.gamma, self.hazard_gamma, self.device = dim_state, dim_goal, wm_horizon, gamma, hazard_gamma, device
        self.egocentric_surv = bool(egocentric_surv)
        self.world = world
        self.dim_surv = (dim_state - DIM_POSE) if self.egocentric_surv else dim_state
        self.crls = nn.ModuleList([
            LatentRolloutContrastiveRL(
                dim_state = dim_state, dim_action = DIM_CMD, dim_goal = dim_goal,
                model_based = True, horizon = wm_horizon, dim_hidden = 256, dim_embed = 64, depth = 4,
                distance_type = distance_type, lse_reg_weight = 0.05, hyperbolic_curvature = hyperbolic_curvature,
                hyperbolic_depth = hyperbolic_depth,
                wm_loss_weight = 30., rollout_crl_weight = 1., predict_survival = True, survival_loss_weight = 1., survival_depth = 3, detach_survival_hidden = True,
            )
            for _ in range(num_topos)
        ]).to(device)
        self.col_critic, self.fall_critic = TwinSurvivalCritic(dim_state = self.dim_surv, dim_hidden = 256, depth = 3).to(device), TwinSurvivalCritic(dim_state = self.dim_surv, dim_hidden = 256, depth = 3).to(device)
        self.ema_col, self.ema_fall = make_ema(self.col_critic, 0.985, device), make_ema(self.fall_critic, 0.985, device)
        self.params = [p for p in (*self.crls.parameters(), *self.col_critic.parameters(), *self.fall_critic.parameters()) if p.requires_grad]
        self.opt = AdamW(self.params, lr = 1e-3, weight_decay = 1e-4) if num_topos > 0 else None
        self.sched = CosineAnnealingLR(self.opt, T_max = max(1, t_max), eta_min = 2e-4) if exists(self.opt) else None
        self.roll_weights = calc_step_weights(wm_horizon, mode = 'linear_grow', device = device) if num_topos > 0 else None

    def _obs(self, obs: Tensor) -> Tensor:
        return augment_critic_obs(obs, self.world) if self.dim_state > DIM_CRITIC_OBS else obs

    def _surv_obs(self, obs_c: Tensor) -> Tensor:
        return obs_c[..., DIM_POSE:] if self.egocentric_surv else obs_c

    def _goal(self, goal_n: Tensor) -> Tensor:
        return goal_fourier(goal_n) if self.dim_goal > 2 else goal_n

    def sync_ema(self):
        self.ema_col.copy_params_from_model_to_ema()
        self.ema_fall.copy_params_from_model_to_ema()

    def survival_penalty(self, obs: Tensor, act: Tensor, *, hinged: bool = False, weights: tuple[float, float] = (0.03, 0.01)) -> Tensor:
        obs_s, (tc, tf) = self._surv_obs(self._obs(obs)), (0.92, 0.96) if hinged else (None, None)
        with frozen(self.ema_col), frozen(self.ema_fall):
            col_p = surv_penalty(self.ema_col.ema_model.min_prob(obs_s, act), tc).mean()
            fall_p = surv_penalty(self.ema_fall.ema_model.min_prob(obs_s, act), tf).mean()
            return weights[0] * col_p + weights[1] * fall_p

    def update(self, buffer: ReplayBuffer, topo_k: int = 0, *, update_surv_ema: bool = True) -> tuple[float, float, float]:
        crl, q, H, dev, w = self.crls[topo_k], 2, self.wm_horizon, self.device, self.world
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
            obs_c[b_idx, t_safe].reshape(-1, self.dim_state), self._goal(norm_xy(fut_pos, w)).reshape(-1, self.dim_goal),
            obs_c[b_seq, t_seq].reshape(-1, H + 1, self.dim_state), act_b[b_seq, t_act].reshape(-1, H, DIM_CMD), self._goal(norm_xy(pos[b_idx, seq_fut_t], w)).reshape(-1, self.dim_goal),
            valid_wm = (next_t <= lens_h).reshape(-1, H), valid_crl = ((next_t < rearrange(seq_fut_t, 'b q -> b q 1')) & (next_t <= safe_h)).reshape(-1, H),
            survival_target = any_t.survival_target, survival_weight = any_t.survival_weight,
            seq_survival_target = seq_t.survival_target.reshape(-1, H), seq_survival_weight = seq_t.survival_weight.reshape(-1, H),
        )
        obs_s = self._surv_obs(obs_c)
        col_loss = self.col_critic.loss(obs_s[b_idx, t_col].reshape(-1, self.dim_surv), act_b[b_idx, t_col].reshape(-1, DIM_CMD), col_t)
        fall_loss = self.fall_critic.loss(obs_s[b_idx, t_fall].reshape(-1, self.dim_surv), act_b[b_idx, t_fall].reshape(-1, DIM_CMD), fall_t)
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
        o_flat = repeat(self._surv_obs(obs_c), 'b d -> (b k) d', k = k)
        p_col = rearrange(self.ema_col.ema_model.min_prob(o_flat, a_flat), '(b k) -> b k', b = b_sz)
        p_fall = rearrange(self.ema_fall.ema_model.min_prob(o_flat, a_flat), '(b k) -> b k', b = b_sz)

        tc, tf = (0.92, 0.96) if hinged else (None, None)
        sc = z_score(goal_score, dim = -1) - col_weight * surv_penalty(p_col, tc) - surv_penalty(p_lat, tc) - fall_weight * surv_penalty(p_fall, tf)
        if hinged:
            far = (((obs[:, :2] - goal) * obs.new_tensor(self.world.pos_scale)).norm(dim = -1, keepdim = True) > self.world.goal_radius).to(cands.dtype)
            sc = sc - 4.0 * far * F.relu(-0.45 - cands[..., 0]) * F.relu(0.50 - cands[..., 1].abs())
        return sc

    def awr_loss(
        self, pred_act: Tensor, obs_v: Tensor, goal_v: Tensor, *, topo_v: Tensor | None = None,
        num_cands: int = 24, uniform_frac: float = 0.30, temp: float = 2.5,
        col_weight: float = 2.0, fall_weight: float = 1.0, hinged: bool = False, surv_w: tuple[float, float] = (0.03, 0.01),
        mode_seeking: bool = False, prev_act: Tensor | None = None, smooth_w: float = 0.,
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
            if exists(prev_act) and smooth_w > 0.:
                scores = scores - (4.0 * smooth_w) * (cands - rearrange(prev_act, 'b d -> b 1 d')).pow(2).sum(dim = -1)
            if mode_seeking:
                best_act = cands[torch.arange(cands.shape[0], device = cands.device), scores.argmax(dim = -1)]
                scores = scores - 2.0 * (cands - rearrange(best_act, 'b d -> b 1 d')).pow(2).sum(dim = -1)
            target_act = einsum((temp * scores).softmax(dim = -1), cands, 'b k, b k d -> b d')
        smooth = smooth_w * F.mse_loss(pred_act, prev_act) if (exists(prev_act) and smooth_w > 0.) else 0.
        return F.mse_loss(pred_act, target_act) + self.survival_penalty(obs_v, pred_act, hinged = hinged, weights = surv_w) + smooth

def teacher_step(
    teacher: LidarDoorwayTeacher, ema_teacher: EMA, critics: SafeCRLCritics, t_opt, buffers: list[ReplayBuffer],
    col_weight: float, fall_weight: float, *, hinged: bool = True, temp: float = 3.5, surv_w: tuple[float, float] = (0.10, 0.04),
    mode_seeking: bool = False, smooth_w: float = 0.,
):
    if not (ready := [(k, b) for k, b in enumerate(buffers) if b.num_episodes >= 2]):
        return
    per_buf = max(2, 15 // len(ready))
    need_prev = bool(getattr(teacher, 'use_prev_act', False) or smooth_w > 0.)
    data = fetch_multi([(k, b, min(per_buf, b.num_episodes)) for k, b in ready], ('action',) if need_prev else (), critics.device)
    b_idx, t_idx, goal, valid = sample_goal_batch(data['pos'], data['cmd_goal'], data['lens'], data['safe_max'], 16, critics.gamma, fut_p = 0.25, cmd_p = 0.65, rand_p = 0.96, world = critics.world)
    if int(valid.sum()) < 4:
        return
    obs_v, goal_v = gather_valid(data['obs'], b_idx, t_idx, valid), rearrange(norm_xy(goal, critics.world), 'b q d -> (b q) d')[valid]
    topo_v = repeat(data['topo'], 'b -> (b q)', q = 16)[valid]
    prev_v = gather_valid(shift_right(data['action'][:, :-1], 1, dim = 1), b_idx, t_idx, valid) if need_prev else None
    loss = critics.awr_loss(
        teacher(obs_v, goal_v, topo_v, prev_act = prev_v), obs_v, goal_v, topo_v = topo_v,
        num_cands = 48, uniform_frac = 0.35, temp = temp, col_weight = col_weight, fall_weight = fall_weight, hinged = hinged, surv_w = surv_w,
        mode_seeking = mode_seeking, prev_act = prev_v, smooth_w = smooth_w,
    )
    step_opt(t_opt, loss, teacher.parameters())
    ema_teacher.update()

def _make_ray_weights(device: torch.device) -> Tensor:
    fwd_w = np.where(np.abs(np.arctan2(np.sin(RAY_ANGLES), np.cos(RAY_ANGLES))) <= math.radians(65.), 3.0, 0.5).astype(np.float32)
    return repeat(cast_tensor(fwd_w / fwd_w.mean(), device = device), 'r -> (two r)', two = 2)

def _make_aux_lidar_head(dim_in: int, device: torch.device) -> nn.Module:
    return nn.Sequential(nn.Linear(dim_in, 192), nn.SiLU(), nn.Linear(192, 2 * N_RAYS)).to(device)

def _aux_lidar_loss(aux_head: nn.Module, vis_flat: Tensor, obs_valid: Tensor, ray_w: Tensor, world: WorldConfig = DEFAULT_WORLD) -> Tensor:
    return (F.smooth_l1_loss(aux_head(vis_flat), augment_critic_obs(obs_valid, world)[..., DIM_ONBOARD:], reduction = 'none') * ray_w).mean()

def _localizer_payload(localizer: StereoVisualLocalizer, sd: dict | None = None) -> dict:
    return dict(localizer = default(sd, localizer.state_dict()), localizer_cfg = localizer.to_config())

def _pose_errors(pred: LocalizerPred, pose_true: Tensor, *, reshape_b: int | None = None, world: WorldConfig = DEFAULT_WORLD) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scale = pose_true.new_tensor(world.pos_scale)
    xy, cs, std_xy = pred.xy, pred.cs, pred.std_xy
    if exists(reshape_b):
        xy, cs, std_xy = (rearrange(t, '(b t) d -> b t d', b = reshape_b) for t in (xy, cs, std_xy))
    xy_w = xy * scale
    pos_err = (xy_w - pose_true[..., :2]).norm(dim = -1).cpu().numpy()
    yaw_err = torch.acos(reduce(cs * pose_true[..., 2:4], '... d -> ...', 'sum').clamp(-1., 1.)).cpu().numpy() * (180. / math.pi)
    std_norm = std_xy.norm(dim = -1).cpu().numpy()
    return xy_w.cpu().numpy(), pos_err, yaw_err, std_norm

@torch.no_grad()
def _run_localizer_seq(ema_localizer: EMA, stereo_valid: Tensor, act_seq: Tensor, valid_step: Tensor, *, noise_std: float = 0.015) -> tuple[Tensor, Tensor, Tensor]:
    prev_act = shift_right(act_seq, 1, dim = 1) * rearrange(valid_step, 'b t -> b t 1').to(act_seq.dtype)
    noisy = (stereo_valid + torch.randn_like(stereo_valid) * noise_std).clamp(-1., 1.) if noise_std > 0. else stereo_valid
    with temp_eval(ema_localizer.ema_model):
        _, loc_rec = ema_localizer.ema_model.forward_sequence(noisy, prev_act, valid_step)
    state_seq, feat_seq = vision_only_state(loc_rec, prev_act, ema_localizer.ema_model.world)
    return state_seq * rearrange(valid_step, 'b t -> b t 1').to(state_seq.dtype), feat_seq, prev_act

def _next_maze_waypoints(env: ApartmentEnv, cur_r: str, prev_r: str | None, rng: np.random.Generator):
    nbs = list(env.layout.adj[cur_r])
    fwd = [n for n in nbs if n != prev_r]
    pool = fwd if (fwd and rng.random() < 0.88) else nbs
    nxt = pool[int(rng.integers(0, len(pool)))]
    c_cur, c_nxt = room_center(env.layout.rooms[cur_r]), room_center(env.layout.rooms[nxt])
    jit = 0.08 * env.world.scale
    return nxt, (0.5 * (c_cur + c_nxt), c_nxt + rng.uniform(-jit, jit, size = 2).astype(np.float32))

def _step_kinematic(xy: np.ndarray, yaw: float, act: np.ndarray, packed: tuple, rng: np.random.Generator, robot: RobotSpec = DEFAULT_ROBOT) -> tuple[float, bool]:
    w, t = robot.world, robot.tuning
    vx, omega = 0.5 * (float(act[0]) + 1.) * t.vx_max, float(act[1]) * t.w_max
    dxb, dyb = t.walker_vx_ratio * vx + float(rng.normal(0., 0.015 * w.scale)), float(rng.normal(0., 0.014 * w.scale))
    dyaw = t.walker_w_ratio * omega + float(rng.normal(0., 0.09))
    cy, sy = math.cos(yaw), math.sin(yaw)
    nx, ny = xy[0] + cy * dxb - sy * dyb, xy[1] + sy * dxb + cy * dyb
    ok = float(obstacle_clearance(np.array([[nx, ny]], np.float32), packed)[0]) >= w.robot_radius + 0.03 * w.scale and abs(nx) < w.half_w - 0.08 * w.scale and abs(ny) < w.half_h - 0.08 * w.scale
    if ok:
        xy[0], xy[1] = nx, ny
    return (yaw + dyaw + math.pi) % (2. * math.pi) - math.pi, not ok

def _localizer_data_worker(args: tuple):
    wid, ckpt_str, robot_name, layout_seed, layout_path, n_rand, n_traj, seq_len, seed_base, block_doorways, door_block_prob, aliased_maze, out_npz = args
    torch.set_num_threads(1)
    if wid > 0:
        time.sleep(0.45 * wid)
    robot = get_robot(robot_name)
    w = robot.world
    env = ApartmentEnv(
        LearnedCommandWalker(Path(ckpt_str), robot = robot), layout_seed, layout_path, seq_len + 4, seed_base + wid,
        robot = robot, block_doorways = block_doorways, door_block_prob = min(0.65, door_block_prob) if block_doorways else 0., render_stereo = True, aliased_maze = aliased_maze,
    )
    rng = np.random.default_rng(seed_base + wid * 997)

    r_s, r_p = np.zeros((n_rand, *VISION_SHAPE), np.uint8), np.zeros((n_rand, DIM_POSE), np.float32)
    jit = 0.02 * w.scale
    for i in range(n_rand):
        if i == 0 or (not aliased_maze and divisible_by(i, 64)):
            env.load_layout(clutter_seed = int(rng.integers(0, 2_000_000)))
        xy = env.layout.free_points[int(rng.integers(0, len(env.layout.free_points)))]
        x, y, yaw = float(xy[0]) + float(rng.uniform(-jit, jit)), float(xy[1]) + float(rng.uniform(-jit, jit)), float(rng.uniform(-math.pi, math.pi))
        r_s[i], r_p[i] = env.render_stereo_at(x, y, yaw), [x, y, math.cos(yaw), math.sin(yaw)]

    t_s = np.zeros((n_traj, seq_len, *VISION_SHAPE), np.uint8)
    t_p, t_a, t_c = np.zeros((n_traj, seq_len, DIM_POSE), np.float32), np.zeros((n_traj, seq_len, DIM_CMD), np.float32), np.zeros((n_traj,), np.int64)
    cseed = int(rng.integers(0, 2_000_000))
    wp_tol = 0.14 * w.scale
    for i in range(n_traj):
        if i == 0 or (not aliased_maze and divisible_by(i, 4)):
            cseed = int(rng.integers(0, 2_000_000))
            env.load_layout(clutter_seed = cseed)
        t_c[i] = cseed
        xy = env.layout.free_points[int(rng.integers(0, len(env.layout.free_points)))].astype(np.float64)
        yaw, guided = float(rng.uniform(-math.pi, math.pi)), aliased_maze and (rng.random() < 0.85)
        cur_r, prev_r, wps, seg_left, act = env.room_of(float(xy[0]), float(xy[1])), None, deque(), 0, np.zeros(DIM_CMD, np.float32)

        for t in range(seq_len):
            t_s[i, t], t_p[i, t], t_a[i, t] = env.render_stereo_at(float(xy[0]), float(xy[1]), yaw), [xy[0], xy[1], math.cos(yaw), math.sin(yaw)], (act if t > 0 else 0.)
            if guided:
                while wps and float(np.linalg.norm(wps[0] - xy)) < wp_tol:
                    wps.popleft()
                if not wps:
                    nxt, pts_w = _next_maze_waypoints(env, cur_r, prev_r, rng)
                    wps.extend(pts_w)
                    prev_r, cur_r = cur_r, nxt
                ang = (math.atan2(float(wps[0][1] - xy[1]), float(wps[0][0] - xy[0])) - yaw + math.pi) % (2. * math.pi) - math.pi
                act = np.array([clamp(1. - 1.35 * abs(ang) / math.pi + float(rng.normal(0., 0.10)), -0.35, 1.), clamp(ang / (robot.tuning.walker_w_ratio * robot.tuning.w_max) + float(rng.normal(0., 0.12)), -1., 1.)], np.float32)
            else:
                if seg_left <= 0:
                    seg_left = int(rng.integers(5, 13))
                    act = np.array([-0.8, rng.uniform(-1., 1.)] if rng.random() < 0.08 else [rng.uniform(0.15, 1.), rng.uniform(-0.75, 0.75)], np.float32)
                seg_left -= 1
            yaw, blocked = _step_kinematic(xy, yaw, act, env.layout.packed, rng, robot = robot)
            if blocked:
                act, seg_left = np.array([-0.5, float(rng.choice((-0.9, 0.9)))], np.float32), int(rng.integers(2, 5))

    env.close()
    res = (r_s, r_p, t_s, t_p, t_a, t_c)
    if exists(out_npz):
        np.savez(out_npz, r_s = r_s, r_p = r_p, t_s = t_s, t_p = t_p, t_a = t_a, t_c = t_c)
        return out_npz
    return res

def collect_localizer_dataset(
    ctx: RunCtx, *, num_workers: int = 4, rand_per_worker: int | None = None, traj_per_worker: int | None = None, seq_len: int | None = None,
):
    seq_len = default(seq_len, 56 if ctx.aliased_maze else 28)
    rand_per_worker = default(rand_per_worker, 3600 if ctx.aliased_maze else 4800)
    traj_per_worker = default(traj_per_worker, 300 if ctx.aliased_maze else 360)
    mp_ctx = mp.get_context('spawn')
    keys = ('r_s', 'r_p', 't_s', 't_p', 't_a', 't_c')
    with tempfile.TemporaryDirectory() as tmp_dir:
        tr_args = [
            (i, str(ctx.walker_ckpt), ctx.robot.name, ctx.layout_seed, ctx.layout_path, rand_per_worker, traj_per_worker, seq_len, 10_000 + ctx.seed * 100, ctx.block_doorways, ctx.door_block_prob, ctx.aliased_maze, str(Path(tmp_dir) / f'part_{i}.npz'))
            for i in range(num_workers)
        ]
        with mp_ctx.Pool(num_workers) as pool:
            paths = pool.map(_localizer_data_worker, tr_args)
        parts = [dict(np.load(p)) for p in paths]
        train_data = tuple(np.concatenate([p[k] for p in parts], axis = 0) for k in keys)
    n_val_traj = 64 if ctx.aliased_maze else 48
    val_data = _localizer_data_worker((0, str(ctx.walker_ckpt), ctx.robot.name, ctx.layout_seed, ctx.layout_path, 600, n_val_traj, seq_len, 999_000 + ctx.seed * 100, ctx.block_doorways, ctx.door_block_prob, ctx.aliased_maze, None))
    return train_data, val_data

@torch.no_grad()
def eval_localizer(localizer: StereoVisualLocalizer, val_data: tuple, device: torch.device) -> dict:
    va_rs, va_rp, va_ts, va_tp, va_ta, va_tc = val_data
    w = localizer.world
    with temp_eval(localizer):
        fp_r = localizer.localize_frame(stereo_to_float(cast_tensor(va_rs, dtype = torch.uint8, device = device)))
        _, r_pe, r_ye, r_sd = _pose_errors(fp_r, cast_tensor(va_rp, device = device), world = w)

        b, t = va_ts.shape[:2]
        valid = torch.ones((b, t), dtype = torch.bool, device = device)
        st_valid = stereo_to_float(rearrange(cast_tensor(va_ts, dtype = torch.uint8, device = device), 'b t v c h w -> (b t) v c h w'))
        fp_v, rp_s = localizer.forward_sequence(st_valid, cast_tensor(va_ta, device = device), valid)
        tp_t = cast_tensor(va_tp, device = device)
        _, f_pe, _, f_sd = _pose_errors(fp_v, tp_t, reshape_b = b, world = w)
        rec_xy, rec_pe, rec_ye, rec_sd = _pose_errors(rp_s, tp_t, world = w)
        f_conf = rearrange(fp_v.conf_xy, '(b t) 1 -> b t', b = b).cpu().numpy()
        r_conf = rp_s.conf_xy.squeeze(-1).cpu().numpy()
        r_gprob = rp_s.grid_logits.softmax(dim = -1).cpu().numpy()

    late_s = slice(max(4, t - 12), t)
    return dict(
        rand_pos_med = float(np.median(r_pe)) * 100., rand_pos_mean = float(r_pe.mean()) * 100.,
        rand_sub20 = float((r_pe < w.goal_radius).mean()) * 100., rand_yaw_med = float(np.median(r_ye)), rand_corr = safe_corr(r_pe, r_sd),
        rand_conf = float(np.median(fp_r.conf_xy.cpu().numpy())),
        rec_pos_med = float(np.median(rec_pe[:, 4:])) * 100., rec_pos_mean = float(rec_pe[:, 4:].mean()) * 100.,
        rec_sub20 = float((rec_pe[:, 4:] < w.goal_radius).mean()) * 100., rec_yaw_med = float(np.median(rec_ye[:, 4:])), rec_corr = safe_corr(rec_pe, rec_sd),
        t0_rec_pos_med = float(np.median(rec_pe[:, 0])) * 100., t0_rec_conf = float(np.median(r_conf[:, 0])),
        late_rec_pos_med = float(np.median(rec_pe[:, late_s])) * 100., late_rec_sub20 = float((rec_pe[:, late_s] < w.goal_radius).mean()) * 100.,
        late_rec_yaw_med = float(np.median(rec_ye[:, late_s])), late_rec_conf = float(np.median(r_conf[:, late_s])),
        true_trajs = va_tp[..., :2], pred_trajs = rec_xy, pred_stds = rp_s.std_xy.cpu().numpy(), traj_cseeds = va_tc,
        frame_errs = f_pe, frame_stds = f_sd, frame_confs = f_conf, rec_errs = rec_pe, rec_stds = rec_sd, rec_confs = r_conf, rec_grid_probs = r_gprob,
    )

def train_visual_localizer(ctx: RunCtx, iters: int, localizer_ckpt: str | None) -> StereoVisualLocalizer:
    """Separate Phase L: train stereo-vision -> 2D pose + heading + calibrated confidence localizer."""
    if exists(localizer_ckpt):
        lsaved = torch.load(localizer_ckpt, map_location = ctx.dev, weights_only = False)
        loc = StereoVisualLocalizer.from_checkpoint(lsaved, ctx.dev)
        print(f'[Phase L: Visual Localizer] Loaded cached localizer from {localizer_ckpt}', flush = True)
        return loc

    t0 = time.perf_counter()
    env_tag = '5x3 aliased identical-room maze' if ctx.aliased_maze else f'apartment (block_doorways={ctx.block_doorways})'
    print(f'[Phase L: Stereo Visual Localizer ({ctx.robot.display_name})] Collecting dense poses & trajectories on {env_tag}...', flush = True)
    train_data, val_data = collect_localizer_dataset(ctx)
    r_s, r_p, t_s, t_p, t_a, _ = train_data
    n_total = len(r_s) + t_s.shape[0] * t_s.shape[1]
    print(f'[Phase L] Rendered {len(r_s)} poses + {t_s.shape[0]}x{t_s.shape[1]} trajectories ({n_total} stereo pairs) in {time.perf_counter() - t0:.1f}s', flush = True)

    loc = StereoVisualLocalizer(world = ctx.world).to(ctx.dev)
    ema_loc = make_ema(loc, 0.99, ctx.dev)
    opt = AdamW(loc.parameters(), lr = 1.2e-3, weight_decay = 1e-4)
    sched = CosineAnnealingLR(opt, T_max = max(1, iters), eta_min = 1e-4)
    seq_win = min(48, t_s.shape[1]) if ctx.aliased_maze else min(24, t_s.shape[1])
    occ_prob = 0.08 if ctx.aliased_maze else 0.14
    eval_every = max(1, min(400, iters // 4))
    best_err, best_sd = 1e9, None

    with tqdm(range(1, iters + 1), desc = '[Phase L Localizer]', unit = 'st') as pbar:
        for step in pbar:
            loc.train()
            idx_r = ctx.rng.integers(0, len(r_s), size = 128)
            sr = stereo_to_float(cast_tensor(r_s[idx_r], dtype = torch.uint8, device = ctx.dev), augment = True, noise_std = 0.02)
            pr_t = cast_tensor(r_p[idx_r], device = ctx.dev)
            loss_r, _ = loc.loss(loc.localize_frame(sr), pr_t)

            idx_t = ctx.rng.integers(0, len(t_s), size = 16)
            t0_off = int(ctx.rng.integers(0, t_s.shape[1] - seq_win + 1))
            s_seq = t_s[idx_t, t0_off:t0_off + seq_win]
            p_seq = cast_tensor(t_p[idx_t, t0_off:t0_off + seq_win], device = ctx.dev)
            a_seq = cast_tensor(t_a[idx_t, t0_off:t0_off + seq_win].copy(), device = ctx.dev)
            if t0_off > 0:
                a_seq[:, 0].zero_()
            valid = torch.ones((16, seq_win), dtype = torch.bool, device = ctx.dev)
            st_flat = stereo_to_float(rearrange(cast_tensor(s_seq, dtype = torch.uint8, device = ctx.dev), 'b t v c h w -> (b t) v c h w'), augment = True, noise_std = 0.025)
            # Occasional frame jitter/occlusion simulates clutter blocking view so GRU learns robust filtering & confidence
            occ = torch.rand((st_flat.shape[0], 1, 1, 1, 1), device = ctx.dev) < occ_prob
            st_flat = torch.where(occ, (st_flat * 0.20 + torch.randn_like(st_flat) * 0.30).clamp(-1., 1.), st_flat)

            fp_v, rp_s = loc.forward_sequence(st_flat, a_seq, valid)
            loss_rec, st_rec = loc.loss(rp_s, p_seq, valid)
            loss_fseq, _ = loc.loss(fp_v, p_seq[valid])
            loss = loss_r + loss_rec + 0.5 * loss_fseq
            step_opt(opt, loss, loc.parameters())
            sched.step()
            ema_loc.update()

            pbar.set_postfix(loss = f'{loss.item():.2f}', cm = f'{st_rec["pos_cm"]:.1f}')
            if divisible_by(step, eval_every) or step == iters:
                ev = eval_localizer(ema_loc.ema_model, val_data, ctx.dev)
                if ctx.aliased_maze:
                    tqdm.write(
                        f'  [Phase L Maze] st {step:4d}/{iters} | frame={ev["rand_pos_med"]:5.1f}cm (c={ev["rand_conf"]:.2f}, r={ev["rand_corr"]:.2f}) '
                        f'| recur t0={ev["t0_rec_pos_med"]:5.1f}cm (c={ev["t0_rec_conf"]:.2f}) -> late={ev["late_rec_pos_med"]:4.1f}cm ({ev["late_rec_yaw_med"]:4.1f}°, <goal={ev["late_rec_sub20"]:4.1f}%, c={ev["late_rec_conf"]:.2f}, r={ev["rec_corr"]:.2f}) | {ctx.elapsed:5.1f}s'
                    )
                else:
                    tqdm.write(
                        f'  [Phase L] st {step:4d}/{iters} | frame={ev["rand_pos_med"]:4.1f}cm ({ev["rand_yaw_med"]:4.1f}°, <goal={ev["rand_sub20"]:4.1f}%, r={ev["rand_corr"]:.2f}) '
                        f'| recur={ev["rec_pos_med"]:4.1f}cm ({ev["rec_yaw_med"]:4.1f}°, <goal={ev["rec_sub20"]:4.1f}%, r={ev["rec_corr"]:.2f}) | {ctx.elapsed:5.1f}s'
                    )
                score_err = ev['late_rec_pos_med'] if ctx.aliased_maze else ev['rec_pos_med']
                if score_err < best_err:
                    best_err, best_sd = score_err, copy.deepcopy(ema_loc.ema_model.state_dict())

    loc.load_state_dict(default(best_sd, ema_loc.ema_model.state_dict()))
    ev_final = eval_localizer(loc, val_data, ctx.dev)
    torch.save(
        dict(**_localizer_payload(loc), robot = ctx.robot.name, world_scale = ctx.world.scale, robot_radius = ctx.world.robot_radius, layout_seed = ctx.layout_seed, layout_path = ctx.layout_path, block_doorways = ctx.block_doorways, aliased_maze = ctx.aliased_maze),
        ctx.out_dir / 'visual_localizer.pt',
    )
    if ctx.render_video:
        lay_fn = lambda cs: resolve_layout(ctx.layout_seed, ctx.layout_path, clutter_seed = cs, aliased_maze = ctx.aliased_maze, block_doorways = ctx.block_doorways, door_block_prob = 0., world = ctx.world)
        hdr = (
            f'Aliased 5x3 Maze Localizer (t=0: {ev_final["t0_rec_pos_med"]:.1f}cm -> late: {ev_final["late_rec_pos_med"]:.1f}cm, frame={ev_final["rand_pos_med"]:.1f}cm)'
            if ctx.aliased_maze else f'Stereo Visual Localizer (med={ev_final["rec_pos_med"]:.1f}cm, {ev_final["rec_yaw_med"]:.1f}°)'
        )
        save_localizer_eval_plot(
            lay_fn, ev_final['true_trajs'], ev_final['pred_trajs'], ev_final['pred_stds'], ev_final['traj_cseeds'],
            ev_final['frame_errs'], ev_final['frame_stds'], ev_final['rec_errs'], ev_final['rec_stds'],
            ctx.out_dir / 'localizer_eval.png', hdr,
        )
        if ctx.aliased_maze:
            save_maze_memory_plot(lay_fn(0), ev_final, ctx.out_dir / 'aliased_maze_memory_eval.png', f'Negative Control — {hdr}')
    return loc

def localizer_online_step(localizer: StereoVisualLocalizer, ema_localizer: EMA, loc_opt, buffers: list[ReplayBuffer], device: torch.device, *, max_win: int = 64) -> float:
    """Gentle online adaptation of StereoVisualLocalizer on real closed-loop walking trajectories."""
    ready = [(k, b) for k, b in enumerate(buffers) if b.num_episodes >= 2]
    if not ready or sum(b.num_episodes for _, b in ready) < 16:
        return 0.
    per_buf = max(2, 8 // len(ready))
    data = fetch_multi([(k, b, min(per_buf, b.num_episodes)) for k, b in ready], ('stereo', 'action'), device)
    lens = data['lens']
    t_len = int(lens.max().item())
    t0 = 0 if (t_len <= max_win or float(torch.rand(()).item()) < 0.5) else int(torch.randint(0, t_len - max_win + 1, ()).item())
    t1 = min(t_len, t0 + max_win)
    valid_step = lens_to_mask((lens - t0).clamp(min = 0, max = t1 - t0), max_len = t1 - t0)
    if int(valid_step.sum().item()) < 4:
        return 0.

    obs_seq, act_seq = data['obs'][:, t0:t1], data['action'][:, t0:t1]
    prev_act = shift_right(act_seq, 1, dim = 1) * rearrange(valid_step, 'b t -> b t 1').to(act_seq.dtype)
    stereo_valid = stereo_to_float(data['stereo'][:, t0:t1][valid_step.cpu()].to(device), augment = True, noise_std = 0.015)
    pose_seq = pose_from_obs(obs_seq, localizer.world)

    localizer.train()
    fp_v, rp_s = localizer.forward_sequence(stereo_valid, prev_act, valid_step)
    loss_rec, st = localizer.loss(rp_s, pose_seq, valid_step)
    loss_fr, _ = localizer.loss(fp_v, pose_seq[valid_step])
    step_opt(loc_opt, loss_rec + 0.5 * loss_fr, localizer.parameters())
    ema_localizer.update()
    return st['pos_cm']

def stage2b_vision_step(
    actor: StereoVisionApartmentActor, ema_actor: EMA, aux_lidar_head: nn.Module, ray_w: Tensor,
    teacher: LidarDoorwayTeacher, critics: SafeCRLCritics, s_opt, s_params, buffers: list[ReplayBuffer],
    *, belief_w: float = 0.50, lidar_w: float = 1.5, ema_localizer: EMA | None = None,
) -> tuple[float, float, float]:
    dev, w = critics.device, critics.world
    ready_blk = [(k, b) for k, b in enumerate(buffers[1:], start = 1) if b.num_episodes >= 2]
    if buffers[0].num_episodes < 2 or not ready_blk:
        return 0., 0., 0.

    is_vo = actor.vision_only and exists(ema_localizer)
    extra_keys = ('stereo', 'seen_blocked', 'action') if is_vo else ('stereo', 'seen_blocked')
    data = fetch_multi([(0, buffers[0], min(len(ready_blk), buffers[0].num_episodes)), *((k, b, 1) for k, b in ready_blk)], extra_keys, dev)
    lens = data['lens']
    t_len = int(lens.max().item())
    obs_seq, seen_seq = data['obs'][:, :t_len], data['seen_blocked'][:, :t_len]
    valid_step = lens_to_mask(lens, max_len = t_len)

    stereo_valid = stereo_to_float(data['stereo'][:, :t_len][valid_step.cpu()].to(dev), augment = True)
    if is_vo:
        ctx_seq, loc_feat_seq, _ = _run_localizer_seq(ema_localizer, stereo_valid, data['action'][:, :t_len], valid_step)
    else:
        ctx_seq, loc_feat_seq = obs_seq[:, :, :DIM_POSE] * rearrange(valid_step, 'b t -> b t 1').to(obs_seq.dtype), None
    vis_flat, vis_seq, mem_seq, topo_logits = actor.encode_sequence(ctx_seq, stereo_valid, valid_step)

    # 1) simplex belief loss (1.6x OPEN weight curbs false positives) + 2) training-only forward-weighted lidar loss
    cls_w = torch.tensor([1.6, *([1.0] * actor.num_doors)], device = dev)
    ce = F.cross_entropy(rearrange(topo_logits, 'b t c -> (b t) c'), seen_to_topo_id(seen_seq).reshape(-1), weight = cls_w, reduction = 'none')
    belief_loss = masked_mean(rearrange(ce, '(b t) -> b t', b = obs_seq.shape[0]), valid_step)
    lidar_loss = _aux_lidar_loss(aux_lidar_head, vis_flat, obs_seq[valid_step], ray_w, w)

    # 3) epistemic teacher distillation + survival barrier
    b_idx, t_idx, goal, valid = sample_goal_batch(data['pos'], data['cmd_goal'], lens, data['safe_max'], 32, critics.gamma, fut_p = 0.25, cmd_p = 0.72, rand_p = 0.94, world = w)
    if int(valid.sum()) < 4:
        step_opt(s_opt, belief_w * belief_loss + lidar_w * lidar_loss, s_params)
        ema_actor.update()
        return 0., belief_loss.item(), lidar_loss.item()

    obs_v, seen_v, vis_v, mem_v, probs_v = (gather_valid(x, b_idx, t_idx, valid) for x in (obs_seq, seen_seq, vis_seq, mem_seq, topo_logits.softmax(dim = -1)))
    goal_v, topo_v = rearrange(norm_xy(goal, w), 'b q d -> (b q) d')[valid], seen_to_topo_id(seen_v)
    cond_probs = torch.where(torch.rand((probs_v.shape[0], 1), device = dev) < 0.50, F.one_hot(topo_v, actor.num_topos).to(probs_v.dtype), probs_v.detach())
    state_v = gather_valid(ctx_seq, b_idx, t_idx, valid) if is_vo else obs_v[:, :DIM_ONBOARD]
    loc_feat_v = gather_valid(loc_feat_seq, b_idx, t_idx, valid) if is_vo else None
    pred_act = actor.act_from_features(state_v, vis_v, goal_v, mem_v, cond_probs, loc_feat_v)
    with torch.no_grad():
        target_act = teacher(obs_v, goal_v, topo_v)
    act_mse = F.mse_loss(pred_act, target_act)
    surv_pen = critics.survival_penalty(obs_v, pred_act, hinged = True, weights = (0.06, 0.02))
    step_opt(s_opt, act_mse + surv_pen + belief_w * belief_loss + lidar_w * lidar_loss, s_params)
    ema_actor.update()
    return act_mse.item(), belief_loss.item(), lidar_loss.item()

def actor_step(actor, ema_actor: EMA, critics: SafeCRLCritics, a_opt, buffer: ReplayBuffer):
    batch, obs_b, pos, _, lens, safe_max = fetch_episodes(buffer, min(16, buffer.num_episodes), ('stereo', 'cmd_goal'), critics.device)
    b_idx, t_idx, goal, valid = sample_goal_batch(pos, batch.cmd_goal[:, :-1].to(critics.device), lens, safe_max, 16, critics.gamma, fut_p = 0.30, cmd_p = 0.60, rand_p = 0.95, world = critics.world)
    if int(valid.sum()) < 4:
        return
    obs_v, goal_v = gather_valid(obs_b, b_idx, t_idx, valid), rearrange(norm_xy(goal, critics.world), 'b q d -> (b q) d')[valid]
    stereo_v = stereo_to_float(batch.stereo[b_idx.cpu(), t_idx.cpu()].reshape(-1, *VISION_SHAPE)[valid.cpu()].to(critics.device), augment = True)
    step_opt(a_opt, critics.awr_loss(actor(obs_v[:, :DIM_ONBOARD], stereo_v, goal_v), obs_v, goal_v), actor.parameters())
    ema_actor.update()

def actor_step_vision_only(
    actor: StereoVisionApartmentActor, ema_actor: EMA, aux_lidar_head: nn.Module, ray_w: Tensor,
    ema_localizer: EMA, critics: SafeCRLCritics, a_opt, a_params, buffer: ReplayBuffer,
    *, lidar_w: float = 2.0, col_weight: float = 3.5, fall_weight: float = 1.5,
):
    dev, w = critics.device, critics.world
    batch, obs_b, pos, _, lens, safe_max = fetch_episodes(buffer, min(8, buffer.num_episodes), ('stereo', 'cmd_goal', 'action'), dev)
    t_len = int(lens.max().item())
    obs_seq = obs_b[:, :t_len]
    valid_step = lens_to_mask(lens, max_len = t_len)

    stereo_valid = stereo_to_float(batch.stereo[:, :t_len][valid_step.cpu()].to(dev), augment = True)
    state_seq, loc_feat_seq, _ = _run_localizer_seq(ema_localizer, stereo_valid, batch.action[:, :t_len].to(dev), valid_step)
    vis_flat, vis_seq, mem_seq, _ = actor.encode_sequence(state_seq, stereo_valid, valid_step)
    lidar_loss = _aux_lidar_loss(aux_lidar_head, vis_flat, obs_seq[valid_step], ray_w, w)

    b_idx, t_idx, goal, valid = sample_goal_batch(pos, batch.cmd_goal[:, :-1].to(dev), lens, safe_max, 28, critics.gamma, fut_p = 0.18, cmd_p = 0.65, rand_p = 0.97, world = w)
    if int(valid.sum()) < 4:
        step_opt(a_opt, lidar_w * lidar_loss, a_params)
        ema_actor.update()
        return

    obs_v, state_v, vis_v, mem_v, loc_feat_v = (gather_valid(x, b_idx, t_idx, valid) for x in (obs_seq, state_seq, vis_seq, mem_seq, loc_feat_seq))
    goal_v = rearrange(norm_xy(goal, w), 'b q d -> (b q) d')[valid]
    pred_act = actor.act_from_features(state_v, vis_v, goal_v, mem_v, loc_feat = loc_feat_v)
    awr = critics.awr_loss(pred_act, obs_v, goal_v, num_cands = 48, uniform_frac = 0.35, temp = 3.5, col_weight = col_weight, fall_weight = fall_weight, hinged = True, surv_w = (0.10, 0.04))
    step_opt(a_opt, awr + lidar_w * lidar_loss, a_params)
    ema_actor.update()

def pixel_only_oracle_step(
    actor: StereoVisionApartmentActor, ema_actor: EMA, aux_lidar_head: nn.Module, aux_lidar_mem_head: nn.Module, aux_latent_head: nn.Module, aux_phi_head: nn.Module, ray_w: Tensor,
    critics: SafeCRLCritics, s_opt, s_params, buffer: ReplayBuffer,
    *, lidar_w: float = 2.0, mem_lidar_w: float = 1.5, latent_w: float = 1.5, phi_w: float = 1.0, cutout_prob: float = 0., freeze_actor: bool = False,
) -> tuple[float, float, float]:
    """
    4-Goal Causal Epistemic POMDP DAgger step:
      - Always starts at t0=0 (55% full episode, 45% first-64-step cold-start window) so GRU h_0=0 matches discovered_clutter=empty 100% causally!
      - Encodes stereo + GRU ONCE per sequence, then supervises ALL 4 causal epistemic goals (cmd_goal + 3 random rooms) via wrap-free body-frame (ux_b, uy_b, speed_cap).
      - Jointly trains front stereo-LiDAR, 360°-memory GRU LiDAR, and Hyperbolic CRL latent/phi alignment (ZERO localizer!).
    """
    if buffer.num_episodes < 4:
        return 0., 0., 0.
    dev, w = critics.device, critics.world
    batch, obs_b, _, _, lens, _ = fetch_episodes(buffer, min(8, buffer.num_episodes), ('stereo', 'action', 'oracle_goals', 'oracle_vecs'), dev)
    b_sz, t_max_ep = obs_b.shape[0], int(lens.max().item())
    t1 = min(t_max_ep, 64) if (t_max_ep > 64 and float(torch.rand(()).item()) < 0.45) else t_max_ep
    valid_step = lens_to_mask(lens.clamp(max = t1), max_len = t1)

    obs_seq = obs_b[:, :t1]
    act_seq = batch.action[:, :t1].to(dev)
    og_seq = batch.oracle_goals[:, :t1].to(dev)   # (B, T, M, 2)
    ov_seq = batch.oracle_vecs[:, :t1].to(dev)    # (B, T, M, 3)
    mask_f = rearrange(valid_step, 'b t -> b t 1').to(act_seq.dtype)
    prev_act = shift_right(act_seq, 1, dim = 1) * mask_f
    state_seq = pixel_only_state(prev_act, obs_seq, use_imu = actor.use_imu) * mask_f

    stereo_valid = stereo_to_float(batch.stereo[:, :t1][valid_step.cpu()].to(dev), augment = True, noise_std = 0.015, cutout_prob = cutout_prob)
    with torch.no_grad() if freeze_actor else nullcontext():
        vis_flat, _, mem_seq, _ = actor.encode_sequence(state_seq, stereo_valid, valid_step)
    obs_valid, state_valid, mem_valid = obs_seq[valid_step], state_seq[valid_step], mem_seq[valid_step]
    og_valid, ov_valid = og_seq[valid_step], ov_seq[valid_step]  # (N, M, 2), (N, M, 3)
    m_goals = og_valid.shape[1]

    # Single batched MLP pass across ALL M=4 causal epistemic goals per valid frame!
    st_m = repeat(state_valid, 'n d -> (n m) d', m = m_goals)
    vis_m = repeat(vis_flat, 'n d -> (n m) d', m = m_goals)
    mem_m = repeat(mem_valid, 'n d -> (n m) d', m = m_goals)
    goal_m = norm_xy(rearrange(og_valid, 'n m d -> (n m) d'), w)
    tgt_m = rearrange(ov_valid, 'n m d -> (n m) d')
    with torch.no_grad() if freeze_actor else nullcontext():
        u_pred, sc_pred = actor.vec_from_features(st_m, vis_m, goal_m, mem_m)

    t_local = torch.arange(t1, device = dev)[None].expand(b_sz, -1)[valid_step]
    col_ep = batch.collided.to(dev)
    near_col = (col_ep[:, None] & (torch.arange(t1, device = dev)[None] >= (lens[:, None] - 14)))[valid_step]
    min_clr_m = obs_valid[:, DIM_ONBOARD:].min(dim = -1).values * (w.lidar_max_range - w.robot_radius)
    w_frame = torch.ones_like(min_clr_m) + (t_local < 16).float() + 2.0 * (min_clr_m < 0.16 * w.scale).float() + 2.0 * near_col.float()
    g_mult = obs_valid.new_tensor([2.0] + [1.0] * (m_goals - 1))
    w_all = rearrange(w_frame[:, None] * g_mult[None, :], 'n m -> (n m)') + 1.5 * (tgt_m[:, 0] < 0.35).float()
    w_all = w_all / w_all.mean()

    cos_sim = (u_pred * tgt_m[:, :2]).sum(dim = -1)
    dir_loss = 1.0 - cos_sim
    cap_loss = F.smooth_l1_loss(sc_pred.squeeze(-1), tgt_m[:, 2], beta = 0.04, reduction = 'none')
    vec_loss = ((dir_loss + 1.5 * cap_loss) * w_all).mean()

    lidar_loss = _aux_lidar_loss(aux_lidar_head, vis_flat, obs_valid, ray_w, w)
    mem_lidar_loss = _aux_lidar_loss(aux_lidar_mem_head, mem_valid, obs_valid, torch.ones_like(ray_w), w)
    with torch.no_grad():
        h_true = critics.crls[0].encode_state(critics._obs(obs_valid))
        phi_true = critics.crls[0].phi_head(h_true)
        ang_deg = torch.acos(cos_sim.clamp(-1.0, 1.0)).mean().item() * (180.0 / math.pi)
    h_pred, phi_pred = aux_latent_head(mem_valid), aux_phi_head(mem_valid)
    latent_loss = F.smooth_l1_loss(h_pred, h_true) + 0.5 * (1. - F.cosine_similarity(h_pred, h_true, dim = -1)).mean()
    phi_loss = F.smooth_l1_loss(phi_pred, phi_true) + 0.5 * (1. - F.cosine_similarity(phi_pred, phi_true, dim = -1)).mean()

    aux_total = lidar_w * lidar_loss + mem_lidar_w * mem_lidar_loss + latent_w * latent_loss + phi_w * phi_loss
    step_opt(s_opt, aux_total if freeze_actor else (2.5 * vec_loss + aux_total), s_params)
    if not freeze_actor:
        ema_actor.update()
    return ang_deg, lidar_loss.item(), latent_loss.item()

def pixel_only_distill_step(
    actor: StereoVisionApartmentActor, ema_actor: EMA, aux_lidar_head: nn.Module, aux_lidar_mem_head: nn.Module, aux_latent_head: nn.Module, aux_phi_head: nn.Module, ray_w: Tensor,
    teacher: LidarDoorwayTeacher, critics: SafeCRLCritics, s_opt, s_params, buffer: ReplayBuffer,
    *, lidar_w: float = 2.0, mem_lidar_w: float = 1.5, latent_w: float = 1.5, phi_w: float = 1.0, smooth_w: float = 0.0, awr_w: float = 0., cutout_prob: float = 0.,
) -> tuple[float, float, float]:
    if buffer.num_episodes < 4:
        return 0., 0., 0.
    dev, w = critics.device, critics.world
    batch, obs_b, pos, _, lens, safe_max = fetch_episodes(buffer, min(8, buffer.num_episodes), ('stereo', 'cmd_goal', 'action'), dev)
    b_sz, t_max_ep = obs_b.shape[0], int(lens.max().item())
    # Per-episode 64-step cold-start sub-windows (60%) / full episodes (40%) so short collided episodes never suppress sub-window training!
    use_win = (t_max_ep > 64) and (float(torch.rand(()).item()) < 0.60)
    win_len = min(t_max_ep, 64) if use_win else t_max_ep
    if use_win:
        max_t0 = (lens - win_len).clamp(min = 0)
        t0 = (torch.rand((b_sz,), device = dev) * (max_t0.float() + 1.)).long().minimum(max_t0)
    else:
        t0 = torch.zeros((b_sz,), dtype = torch.long, device = dev)
    t_rel = torch.arange(win_len, device = dev)[None, :]
    t_orig = (t0[:, None] + t_rel).clamp(max = t_max_ep - 1)
    valid_step = (t0[:, None] + t_rel) < lens[:, None]
    b_win = torch.arange(b_sz, device = dev)[:, None].expand(-1, win_len)
    lens_win = (lens - t0).clamp(min = 1, max = win_len)
    safe_win = (safe_max - t0).clamp(min = 1, max = win_len)

    obs_seq = obs_b[b_win, t_orig]
    act_seq = batch.action.to(dev)[b_win, t_orig]
    cmd_win = batch.cmd_goal.to(dev)[b_win, t_orig]
    pos_t = (t0[:, None] + torch.arange(win_len + 1, device = dev)[None, :]).clamp(max = pos.shape[1] - 1)
    pos_win = pos[torch.arange(b_sz, device = dev)[:, None].expand(-1, win_len + 1), pos_t]
    mask_f = rearrange(valid_step, 'b t -> b t 1').to(act_seq.dtype)
    prev_act = shift_right(act_seq, 1, dim = 1) * mask_f
    state_seq = pixel_only_state(prev_act, obs_seq, use_imu = actor.use_imu) * mask_f

    stereo_valid = stereo_to_float(batch.stereo[b_win[valid_step].cpu(), t_orig[valid_step].cpu()].to(dev), augment = True, noise_std = 0.015, cutout_prob = cutout_prob)
    vis_flat, vis_seq, mem_seq, _ = actor.encode_sequence(state_seq, stereo_valid, valid_step)
    obs_valid, mem_valid = obs_seq[valid_step], mem_seq[valid_step]
    lidar_loss = _aux_lidar_loss(aux_lidar_head, vis_flat, obs_valid, ray_w, w)
    # 360-deg recurrent obstacle memory: forces GRU to remember side/rear clutter boxes after they leave the front camera FOV!
    mem_lidar_loss = _aux_lidar_loss(aux_lidar_mem_head, mem_valid, obs_valid, torch.ones_like(ray_w), w)

    # Implicit spatial representation alignment: align pixel GRU memory directly to frozen Hyperbolic CRL critic latent h_t & geodesic phi_t (NO pose localizer!)
    with torch.no_grad():
        h_true = critics.crls[0].encode_state(critics._obs(obs_valid))
        phi_true = critics.crls[0].phi_head(h_true)
    h_pred, phi_pred = aux_latent_head(mem_valid), aux_phi_head(mem_valid)
    latent_loss = F.smooth_l1_loss(h_pred, h_true) + 0.5 * (1. - F.cosine_similarity(h_pred, h_true, dim = -1)).mean()
    phi_loss = F.smooth_l1_loss(phi_pred, phi_true) + 0.5 * (1. - F.cosine_similarity(phi_pred, phi_true, dim = -1)).mean()
    aux_total = lidar_w * lidar_loss + mem_lidar_w * mem_lidar_loss + latent_w * latent_loss + phi_w * phi_loss

    b_idx, t_idx, goal, valid = sample_goal_batch(pos_win, cmd_win, lens_win, safe_win, 48, critics.gamma, fut_p = 0.10, cmd_p = 0.72, rand_p = 0.97, world = w)
    # Enrich 25% of queries in cold-start (t<16) + 20% in the final 14 steps (pre-collision recovery!)
    early_t = torch.randint(0, 16, t_idx.shape, device = dev).minimum(rearrange(lens_win - 1, 'b -> b 1'))
    late_lo = (lens_win - 14).clamp(min = 0)[:, None]
    late_t = late_lo + (torch.rand(t_idx.shape, device = dev) * (lens_win[:, None] - late_lo).float()).long().minimum(lens_win[:, None] - 1 - late_lo)
    coin_e = torch.rand(t_idx.shape, device = dev)
    use_early, use_late = coin_e < 0.25, (coin_e >= 0.25) & (coin_e < 0.45)
    t_idx = torch.where(use_early, early_t, torch.where(use_late, late_t, t_idx))
    use_cmd_ov = use_early | use_late
    if use_cmd_ov.any():
        goal = torch.where(rearrange(use_cmd_ov, 'b q -> b q 1'), cmd_win[b_idx, t_idx], goal)
        valid = valid | use_cmd_ov.reshape(-1)
    if int(valid.sum()) < 4:
        step_opt(s_opt, aux_total, s_params)
        ema_actor.update()
        return 0., lidar_loss.item(), latent_loss.item()

    obs_v, state_v, prev_v, vis_v, mem_v = (gather_valid(x, b_idx, t_idx, valid) for x in (obs_seq, state_seq, prev_act, vis_seq, mem_seq))
    goal_v = rearrange(norm_xy(goal, w), 'b q d -> (b q) d')[valid]
    topo_z = torch.zeros((obs_v.shape[0],), dtype = torch.long, device = dev)
    min_clr_m = obs_v[:, DIM_ONBOARD:].min(dim = -1).values * (w.lidar_max_range - w.robot_radius)
    w_q = 1.0 + 1.5 * (min_clr_m < 0.16 * w.scale).float()
    w_q = w_q / w_q.mean()
    pred_act = actor.act_from_features(state_v, vis_v, goal_v, mem_v)
    with torch.no_grad():
        target_act = teacher(obs_v, goal_v, topo_z, prev_act = prev_v)
    act_mse = ((pred_act - target_act).pow(2).mean(dim = -1) * w_q).mean()
    if awr_w > 0.:
        awr = critics.awr_loss(
            pred_act, obs_v, goal_v, num_cands = 48, uniform_frac = 0.35, temp = 2.8,
            col_weight = 2.8, fall_weight = 2.0, hinged = False, surv_w = (0.04, 0.02),
            mode_seeking = False, prev_act = prev_v, smooth_w = smooth_w,
        )
        act_loss = (1. - awr_w) * (2.0 * act_mse) + awr_w * awr
    else:
        surv_pen = critics.survival_penalty(obs_v, pred_act, hinged = False, weights = (0.015, 0.005))
        act_loss = 2.0 * act_mse + surv_pen + (smooth_w * F.mse_loss(pred_act, prev_v) if smooth_w > 0. else 0.)
    step_opt(s_opt, act_loss + aux_total, s_params)
    ema_actor.update()
    return act_mse.item(), lidar_loss.item(), latent_loss.item()

# pipelines

def eval_and_report(
    env: ApartmentEnv, actor, dev: torch.device, header: str, video_dir: Path | None,
    *, blocked: bool, show_routes: bool = True, localizer: StereoVisualLocalizer | None = None, num_routes: int | None = None,
) -> dict:
    try:
        max_st = 260 if (env.office or env.one_way_doors) else (200 if (blocked or env.aliased_maze) else 180)
        final = eval_policy(
            env, actor, dev, num_routes = default(num_routes, 16 if blocked else 18), max_steps = max_st,
            video_dir = video_dir, run_blind_ablation = blocked or exists(localizer) or bool(getattr(actor, 'pixel_only', False)), localizer = localizer,
        )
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
    loc_s = f' loc={ev["loc_cm"]:.1f}cm' if 'loc_cm' in ev else ''
    return (
        f'detour={ev["reach"]:5.1f}% ({ev["steps"]:4.1f}st{det}) col={ev["col"]:4.1f}%{loc_s} '
        f'| A/B open={o["reach"]:5.1f}%({o["steps"]:4.1f}st{ofp}) blk={b["reach"]:5.1f}%({b["steps"]:4.1f}st{bdet})'
    )

@dataclass
class RunCtx:
    walker_ckpt: Path
    out_dir: Path
    dev: torch.device
    rng: np.random.Generator
    robot: RobotSpec = field(default_factory = lambda: DEFAULT_ROBOT)
    layout_seed: int = 10_000
    layout_path: str | None = None
    block_doorways: bool = False
    door_block_prob: float = 0.8
    vision_only: bool = False
    pixel_only: bool = False
    aliased_maze: bool = False
    office: bool = False
    one_way_doors: bool = False
    distance_type: str = 'hyperbolic'
    hyperbolic_curvature: float = 0.5
    hyperbolic_depth: int = 0
    wm_horizon: int = 4
    render_video: bool = True
    vision_size: int = VISION_H
    seed: int = 0
    t_start: float = field(default_factory = time.perf_counter)

    @property
    def world(self) -> WorldConfig:
        return self.robot.world.with_extent(OFFICE_HALF_W, OFFICE_HALF_H) if self.office else self.robot.world

    @property
    def geom_tag(self) -> str:
        c = f'c={self.hyperbolic_curvature},' if self.distance_type.startswith('hyperbolic') else ''
        d = f'd={self.hyperbolic_depth},' if (self.distance_type.startswith('hyperbolic') and self.hyperbolic_depth > 0) else ''
        return f'{self.distance_type}({c}{d}H={self.wm_horizon})'

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.t_start

    def env(self, horizon: int, seed_off: int = 9000, **kw) -> ApartmentEnv:
        kw = {**dict(robot = self.robot, block_doorways = self.block_doorways, door_block_prob = self.door_block_prob, aliased_maze = self.aliased_maze, office = self.office, one_way_doors = self.one_way_doors, vision_size = self.vision_size, world = self.world), **kw}
        return ApartmentEnv(LearnedCommandWalker(self.walker_ckpt, robot = self.robot), self.layout_seed, self.layout_path, horizon, self.seed + seed_off, **kw)

    def vec_env(self, num_envs: int, horizon: int, seed_off: int = 1000, **kw) -> SubprocVecEnv:
        kw = {**dict(robot = self.robot, block_doorways = self.block_doorways, door_block_prob = self.door_block_prob, aliased_maze = self.aliased_maze, office = self.office, one_way_doors = self.one_way_doors, vision_size = self.vision_size), **kw}
        return SubprocVecEnv(self.walker_ckpt, self.layout_seed, self.layout_path, num_envs, horizon, self.seed + seed_off, **kw)

    def critics(self, num_topos: int, dim_state: int, dim_goal: int, gamma: float, t_max: int, *, egocentric_surv: bool = False) -> SafeCRLCritics:
        return SafeCRLCritics(
            num_topos, dim_state, dim_goal, wm_horizon = self.wm_horizon, distance_type = self.distance_type,
            hyperbolic_curvature = self.hyperbolic_curvature, hyperbolic_depth = self.hyperbolic_depth,
            gamma = gamma, hazard_gamma = 0.65, t_max = t_max, device = self.dev,
            egocentric_surv = egocentric_surv, world = self.world,
        )

    def save_actor(self, actor_sd: dict, **extra):
        vsz = int(extra.pop('vision_size', self.vision_size))
        payload = {
            **dict(
                actor = actor_sd, robot = self.robot.name, world_scale = self.world.scale, robot_radius = self.world.robot_radius,
                base_half_w = self.world.base_half_w, base_half_h = self.world.base_half_h,
                walker_ckpt = str(self.walker_ckpt), layout_seed = self.layout_seed, layout_path = self.layout_path,
                trainer = f'latent_crl_{self.distance_type}', hyperbolic_curvature = self.hyperbolic_curvature, hyperbolic_depth = self.hyperbolic_depth,
                office = self.office, one_way_doors = self.one_way_doors,
                vision_shape = (VISION_VIEWS, VISION_C, vsz, vsz), vision_views = VISION_VIEWS, vision_only = self.vision_only, pixel_only = self.pixel_only, aliased_maze = self.aliased_maze,
            ),
            **extra,
        }
        torch.save(payload, self.out_dir / f'{self.robot.name}_apartment.pt')

def train_crl(
    ctx: RunCtx, policy: nn.Module, critics: SafeCRLCritics, buffers: list[ReplayBuffer],
    *, iters: int, warmup: int, strict_at: int, eval_every: int, horizon: int, eval_horizon: int, warmup_steps: int,
    noise: tuple[float, float, float], eps: tuple[float, float], update_fn, eval_fn, desc: str,
    num_envs: int = 10, num_doors: int = 0, collect_steps: int | None = None, store_stereo: bool = True, halo_m: float | None = None,
    extra_params: list | None = None, localizer_fn = None, on_best_fn = None,
):
    ema_policy = make_ema(policy, 0.99, ctx.dev)
    p_params = [p for p in (*policy.parameters(), *(extra_params or ())) if p.requires_grad]
    p_opt = AdamW(p_params, lr = 3e-4, weight_decay = 1e-4)
    p_sched = CosineAnnealingLR(p_opt, T_max = max(1, iters - warmup), eta_min = 6e-5)
    vec_env, eval_env = ctx.vec_env(num_envs, horizon, render_stereo = store_stereo), ctx.env(eval_horizon, render_stereo = store_stereo)
    rollouts = RolloutState(vec_env, num_envs, horizon, ctx.rng, ctx.dev, robot = ctx.robot, world = ctx.world, num_doors = num_doors, collect_steps = collect_steps, store_stereo = store_stereo, halo_m = halo_m)
    is_teacher, best_score, best_sd = isinstance(policy, LidarDoorwayTeacher), -1e9, None

    try:
        with tqdm(range(1, iters + 1), desc = desc, unit = 'it') as pbar:
            for it in pbar:
                strict, prog = it >= strict_at, clamp((it - warmup) / max(1, iters - warmup), 0., 1.)
                rollouts.collect(
                    None if is_teacher else policy, buffers, strict = strict, is_warmup = it <= warmup,
                    noise_std = lerp(noise[1] if strict else noise[0], noise[2], prog), eps_rand = 0.02 if strict else lerp(eps[0], eps[1], prog),
                    teacher = policy if is_teacher else None, teacher_beta = float(is_teacher), epistemic_prob = 0.5 * is_teacher,
                    localizer = localizer_fn() if exists(localizer_fn) else None,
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
                            extra = on_best_fn() if exists(on_best_fn) else {}
                            ctx.save_actor(best_sd, **extra)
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
    teacher = LidarDoorwayTeacher(num_topos, world = ctx.world).to(ctx.dev)
    if exists(teacher_ckpt):
        tsaved = torch.load(teacher_ckpt, map_location = ctx.dev, weights_only = False)
        teacher.load_state_dict(tsaved['teacher'])
        critics = ctx.critics(0, DIM_CRITIC_AUG, DIM_GOAL_FOURIER, gamma = 0.99, t_max = 1)
        critics.col_critic.load_state_dict(tsaved['col_critic'])
        critics.fall_critic.load_state_dict(tsaved['fall_critic'])
        critics.sync_ema()
        print(f'[Stage 2A] Loaded cached teacher from {teacher_ckpt}', flush = True)
        return teacher.eval().requires_grad_(False), critics

    print(f'[Stage 2A ({ctx.robot.display_name}): Fourier-CRL {ctx.geom_tag} + Lidar Teacher | p={ctx.door_block_prob:.2f}, n={num_doors}] iters={iters} strict@{strict_at} device={ctx.dev}', flush = True)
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
        robot = ctx.robot.name, world_scale = ctx.world.scale,
        teacher = teacher.state_dict(), col_critic = critics.ema_col.ema_model.state_dict(),
        fall_critic = critics.ema_fall.ema_model.state_dict(), num_topos = num_topos,
    )
    torch.save(saved, ctx.out_dir / 's2a_teacher.pt')
    return teacher.eval().requires_grad_(False), critics

def train_stage2b_vision(
    ctx: RunCtx, num_doors: int, teacher: LidarDoorwayTeacher, critics: SafeCRLCritics, iters: int,
    *, localizer: StereoVisualLocalizer | None = None,
) -> dict:
    num_topos, horizon, eval_every = num_doors + 1, 180, min(15, max(1, iters))
    is_vo = ctx.vision_only and exists(localizer)
    actor_kw = dict(
        recurrent = True, dim_mem = 128, num_doors = num_doors, dim_vis = 48, depth_vis = 3, res_head = True,
        vision_only = is_vo, dim_loc_feat = localizer.dim_feat if is_vo else DIM_LOC_FEAT,
    )
    ckpt_extra = dict(block_doorways = True, door_block_prob = ctx.door_block_prob, **actor_kw)
    mode_lbl = 'Vision-Only Localizer + VisionSimba + Belief GRU (ZERO pose/LiDAR/oracle at eval)' if is_vo else 'Pure Stereo VisionSimba + Belief GRU (ZERO LiDAR / ZERO oracle at eval)'
    print(f'\n[Stage 2B ({ctx.robot.display_name}): {mode_lbl}] iters={iters} device={ctx.dev}', flush = True)

    actor = StereoVisionApartmentActor(**actor_kw, robot = ctx.robot, world = ctx.world).to(ctx.dev)
    ema_actor = make_ema(actor, 0.99, ctx.dev)
    ema_localizer = make_ema(localizer, 0.995, ctx.dev) if is_vo else None
    loc_opt = AdamW(localizer.parameters(), lr = 6e-5, weight_decay = 1e-4) if is_vo else None
    aux_lidar_head, ray_w = _make_aux_lidar_head(actor.vision.dim_out, ctx.dev), _make_ray_weights(ctx.dev)

    s_params = [p for p in (*actor.parameters(), *aux_lidar_head.parameters()) if p.requires_grad]
    s_opt = AdamW(s_params, lr = 4e-4, weight_decay = 1e-4)
    s_sched = CosineAnnealingLR(s_opt, T_max = max(1, iters), eta_min = 3e-5)
    buffers = [make_replay_buffer(horizon, 224, stereo = True, num_doors = num_doors) for _ in range(num_topos)]
    vec_env, eval_env = ctx.vec_env(10, horizon, seed_off = 3000, door_block_prob = min(0.55, ctx.door_block_prob)), ctx.env(220)
    rollouts, best_score, best_sd, best_loc_sd = RolloutState(vec_env, 10, horizon, ctx.rng, ctx.dev, robot = ctx.robot, world = ctx.world, num_doors = num_doors, collect_steps = 110), -1e9, None, None

    try:
        with tqdm(range(1, iters + 1), desc = '[S2B Vision-Only]' if is_vo else '[S2B Stereo Vision]', unit = 'it') as pbar:
            for it in pbar:
                beta = 1.0 if it <= 5 else (0.75 * max(0., 1. - (it - 5) / max(1, iters // 2)) if it <= (5 + iters // 2) else 0.0)
                rollouts.collect(
                    actor, buffers, strict = True, is_warmup = False,
                    noise_std = 0.04 if beta > 0. else 0.025, eps_rand = 0.0, teacher = teacher, teacher_beta = beta, epistemic_prob = 1.0,
                    localizer = ema_localizer.ema_model if is_vo else None,
                )
                if buffers[0].num_episodes < 2 or not any(b.num_episodes >= 2 for b in buffers[1:]):
                    continue
                actor.train()
                aux_lidar_head.train()
                amse, blf, lloss = np.mean([
                    stage2b_vision_step(actor, ema_actor, aux_lidar_head, ray_w, teacher, critics, s_opt, s_params, buffers, ema_localizer = ema_localizer)
                    for _ in range(44 if is_vo else 54)
                ], axis = 0)
                if is_vo:
                    for _ in range(4):
                        localizer_online_step(localizer, ema_localizer, loc_opt, buffers, ctx.dev)
                s_sched.step()
                mean_len = mean_episode_len(buffers)
                pbar.set_postfix(beta = f'{beta:.2f}', len = f'{mean_len:.0f}', mse = f'{amse:.3f}', blf = f'{blf:.3f}', ldr = f'{lloss:.3f}')

                if divisible_by(it, eval_every) or it == iters:
                    loc_eval = ema_localizer.ema_model if is_vo else None
                    ev = eval_policy(eval_env, ema_actor.ema_model, ctx.dev, num_routes = 8, max_steps = 200, video_dir = ctx.out_dir if ctx.render_video else None, video_tag = f'it{it}', localizer = loc_eval)
                    if (score := blocked_score(ev, fp_weight = 1.5)) >= best_score:
                        best_score, best_sd = score, copy.deepcopy(ema_actor.ema_model.state_dict())
                        if is_vo:
                            best_loc_sd = copy.deepcopy(ema_localizer.ema_model.state_dict())
                        ctx.save_actor(best_sd, **ckpt_extra, **(_localizer_payload(localizer, best_loc_sd) if is_vo else {}))
                    tqdm.write(
                        f'  [S2B {"VisionOnly" if is_vo else "Vision"}] it {it:2d}/{iters} (b={beta:.2f}) | len={mean_len:4.1f} '
                        f'| mse={amse:.3f} blf={blf:.3f} ldr={lloss:.3f} | {fmt_ab(ev, show_det = True)} | {ctx.elapsed:5.1f}s'
                    )
    finally:
        vec_env.close()
        eval_env.close()

    actor.load_state_dict(default(best_sd, ema_actor.ema_model.state_dict()))
    if is_vo:
        localizer.load_state_dict(default(best_loc_sd, ema_localizer.ema_model.state_dict()))
    ctx.save_actor(actor.state_dict(), **ckpt_extra, **(_localizer_payload(localizer) if is_vo else {}))
    hdr = f'Final 16-Route {ctx.robot.display_name} {"Vision-Only " if is_vo else ""}Blocked-Doorway Detour Eval ({ctx.geom_tag}) | {ctx.elapsed:.1f}s'
    return eval_and_report(ctx.env(220), actor, ctx.dev, hdr, ctx.out_dir if ctx.render_video else None, blocked = True, localizer = localizer if is_vo else None)

def train_standard(ctx: RunCtx, iters: int, strict_col_start: int, eval_every: int, *, localizer: StereoVisualLocalizer | None = None) -> dict:
    horizon, eval_horizon, warmup = (220, 260, 8) if ctx.office else ((160, 200, 8) if ctx.aliased_maze else (160, 180, 8))
    is_vo = ctx.vision_only and exists(localizer)
    actor_kw = dict(vision_only = True, recurrent = True, dim_mem = 160, dim_vis = 48, depth_vis = 3, dim_hidden = 320, head_depth = 6, res_head = True, use_disparity = True, dim_loc_feat = localizer.dim_feat) if is_vo else {}
    mode_lbl = 'Vision-Only Localizer & Deep Residual Actor' if is_vo else 'Stereo VisionSimba'
    print(f'[CRL {ctx.robot.display_name} {ctx.geom_tag} + Safe-CRL + {mode_lbl}] iters={iters} strict@{strict_col_start} layout={ctx.layout_path or f"#{ctx.layout_seed}"} scale={ctx.world.scale:.2f}x device={ctx.dev}', flush = True)

    actor = StereoVisionApartmentActor(**actor_kw, robot = ctx.robot, world = ctx.world).to(ctx.dev)
    aux_lidar_head = _make_aux_lidar_head(actor.vision.dim_out, ctx.dev) if is_vo else None
    ray_w = _make_ray_weights(ctx.dev) if is_vo else None
    ema_localizer = make_ema(localizer, 0.995, ctx.dev) if is_vo else None
    loc_opt = AdamW(localizer.parameters(), lr = 6e-5, weight_decay = 1e-4) if is_vo else None
    a_params = [p for p in (*actor.parameters(), *aux_lidar_head.parameters()) if p.requires_grad] if is_vo else None
    best_loc_sd: dict[str, dict | None] = dict(sd = None)
    critics, buffers = ctx.critics(1, DIM_CRITIC_AUG, DIM_GOAL_FOURIER, gamma = 0.988, t_max = iters - warmup), [make_replay_buffer(horizon, 1536, stereo = True)]

    def update_fn(it, strict, ema_a, a_opt):
        ramp = clamp((it - strict_col_start) / 15., 0., 1.) if strict else 0.
        col_w, fall_w = lerp(3.5, 6.0, ramp), lerp(1.5, 3.0, ramp)
        if not is_vo:
            return np.mean([(critics.update(buffers[0]), actor_step(actor, ema_a, critics, a_opt, buffers[0]))[0] for _ in range(32)], axis = 0)
        aux_lidar_head.train()
        stats = []
        for s_i in range(32):
            stats.append(critics.update(buffers[0]))
            if divisible_by(s_i, 2):
                actor_step_vision_only(actor, ema_a, aux_lidar_head, ray_w, ema_localizer, critics, a_opt, a_params, buffers[0], col_weight = col_w, fall_weight = fall_w)
            if divisible_by(s_i, 8):
                localizer_online_step(localizer, ema_localizer, loc_opt, buffers, ctx.dev)
        return np.mean(stats, axis = 0)

    def eval_fn(eval_env, it, ema_m, mean_len, cl, wm):
        ev = eval_policy(eval_env, ema_m, ctx.dev, num_routes = 12, max_steps = eval_horizon, video_dir = ctx.out_dir if ctx.render_video else None, video_tag = f'it{it}', localizer = ema_localizer.ema_model if is_vo else None)
        loc_s = f' loc={ev["loc_cm"]:.1f}cm({ev["loc_yaw"]:.1f}°)' if 'loc_cm' in ev else ''
        tqdm.write(
            f'  [CRL {ctx.distance_type}{" VO" if is_vo else ""}] it {it:3d}/{iters} | len={mean_len:4.1f} | cl={cl:.2f} wm={wm:.3f} '
            f'| reach={ev["reach"]:5.1f}% ({ev["steps"]:4.1f}st) col={ev["col"]:4.1f}% falls={ev["falls"]:4.1f}%{loc_s} | {ctx.elapsed:5.1f}s'
        )
        return 2.5 * ev['reach'] - ev['col'] - ev['falls'], False

    def on_best_fn():
        best_loc_sd['sd'] = copy.deepcopy(ema_localizer.ema_model.state_dict())
        return dict(**actor_kw, **_localizer_payload(localizer, best_loc_sd['sd']))

    train_crl(
        ctx, actor, critics, buffers, iters = iters, warmup = warmup, strict_at = strict_col_start, eval_every = eval_every,
        horizon = horizon, eval_horizon = eval_horizon, warmup_steps = 80, noise = (0.30, 0.14, 0.04), eps = (0.16, 0.04),
        update_fn = update_fn, eval_fn = eval_fn, desc = f'[CRL {ctx.robot.name} {ctx.distance_type}{" VO" if is_vo else ""}]',
        extra_params = list(aux_lidar_head.parameters()) if is_vo else None,
        localizer_fn = (lambda: ema_localizer.ema_model) if is_vo else None,
        on_best_fn = on_best_fn if is_vo else None,
    )
    if is_vo:
        localizer.load_state_dict(default(best_loc_sd['sd'], ema_localizer.ema_model.state_dict()))
    ctx.save_actor(actor.state_dict(), **actor_kw, **(_localizer_payload(localizer) if is_vo else {}))
    hdr = f'Final 18-Route {ctx.robot.display_name} {"Office " if ctx.office else ""}{"Aliased-Maze " if ctx.aliased_maze else ""}{"Vision-Only " if is_vo else ""}Zero-Col Eval ({ctx.geom_tag}) | {ctx.elapsed:.1f}s'
    return eval_and_report(ctx.env(eval_horizon), actor, ctx.dev, hdr, ctx.out_dir if ctx.render_video else None, blocked = False, localizer = localizer if is_vo else None)

def train_one_way_doors(ctx: RunCtx, iters: int, strict_col_start: int, eval_every: int) -> dict:
    """Pure Latent-Rollout CRL (no oracle, no planner) for directional asymmetry across one-way doors."""
    horizon, eval_horizon = 240, 260
    warmup = min(6, max(1, iters - 2))
    strict_at = min(strict_col_start, max(warmup + 1, iters - 1))
    plan_lbl = 'OfficeSpace' if ctx.office else 'Apartment'
    print(f'[Pure-CRL One-Way Doors ({ctx.robot.display_name}) | {ctx.geom_tag} | {plan_lbl} {2 * ctx.world.half_w:.2f}x{2 * ctx.world.half_h:.2f}m] iters={iters} strict@{strict_at} device={ctx.dev}', flush = True)

    critics = ctx.critics(1, DIM_CRITIC_AUG, DIM_GOAL_FOURIER, gamma = 0.985, t_max = max(1, iters - warmup), egocentric_surv = True)
    policy = LidarDoorwayTeacher(1, dim_hidden = 384, depth = 6, use_prev_act = True, smooth_alpha = 0.65, world = ctx.world).to(ctx.dev)
    buffers = [make_replay_buffer(horizon, 768, stereo = False)]
    best_s = [-1e9]

    def save_ckpt(pol_sd: dict):
        torch.save(dict(
            robot = ctx.robot.name, world_scale = ctx.world.scale, robot_radius = ctx.world.robot_radius,
            base_half_w = ctx.world.base_half_w, base_half_h = ctx.world.base_half_h,
            walker_ckpt = str(ctx.walker_ckpt), layout_seed = ctx.layout_seed, layout_path = ctx.layout_path,
            office = ctx.office, one_way_doors = True, egocentric_surv = True,
            distance_type = ctx.distance_type, hyperbolic_curvature = ctx.hyperbolic_curvature, hyperbolic_depth = ctx.hyperbolic_depth,
            teacher = pol_sd, dim_hidden = 384, depth = 6, use_prev_act = True, smooth_alpha = 0.65, num_topos = 1,
            crl = critics.crls[0].state_dict(), col_critic = critics.ema_col.ema_model.state_dict(), fall_critic = critics.ema_fall.ema_model.state_dict(),
        ), ctx.out_dir / 'one_way_crl_policy.pt')

    def update_fn(it, strict, ema_p, p_opt):
        ramp = clamp((it - strict_at) / 14., 0., 1.) if strict else 0.
        col_w, fall_w = lerp(2.2, 3.8, ramp), lerp(1.2, 2.2, ramp)
        stats = np.mean([critics.update(buffers[0], 0) for _ in range(36)], axis = 0)
        for _ in range(48):
            teacher_step(policy, ema_p, critics, p_opt, buffers, col_w, fall_w, hinged = True, temp = 3.0, surv_w = (0.06, 0.025))
        return stats

    def eval_fn(eval_env, it, ema_m, mean_len, cl, wm):
        ev = eval_policy(eval_env, ema_m, ctx.dev, num_routes = 12, max_steps = eval_horizon, video_tag = f'it{it}')
        asym = measure_critic_asymmetry(critics.crls[0], eval_env, ctx.dev)
        f_s, r_s = ev['one_way']['fwd'], ev['one_way']['rev']
        tw_s = f' 2w={ev["one_way"]["two_way"]["reach"]:.0f}%' if 'two_way' in ev['one_way'] else ''

        if ctx.render_video:
            save_distance_map(critics.crls, eval_env, ctx.dev, ctx.out_dir / f'it{it}_geodesic_distance_map.png', f'CRL {ctx.geom_tag} it{it}')

        tqdm.write(
            f'  [OW {ctx.distance_type}] it {it:3d}/{iters} | len={mean_len:5.1f} | cl={cl:.2f} wm={wm:.3f} '
            f'| rand={ev["reach"]:5.1f}%({ev["steps"]:4.0f}st,col={ev["col"]:4.1f}%) '
            f'| FWD={f_s["reach"]:5.1f}%({f_s["steps"]:4.0f}st) REV={r_s["reach"]:5.1f}%({r_s["steps"]:4.0f}st,gcol={r_s["gate_col"]:3.0f}%){tw_s} '
            f'| gap={asym["mean_gap"]:+.2f}(r={asym["dir_corr"]:.2f}) | {ctx.elapsed:5.1f}s'
        )
        score = 1.5 * f_s['reach'] + 2.5 * r_s['reach'] + ev['reach'] - ev['col'] - ev['falls']
        if score >= best_s[0]:
            best_s[0] = score
            save_ckpt(copy.deepcopy(ema_m.state_dict()))

        stop = it >= max(45, strict_at + 20) and ev['reach'] >= 88.0 and f_s['reach'] >= 90.0 and r_s['reach'] >= 85.0 and ev['falls'] == 0.
        return score, stop

    train_crl(
        ctx, policy, critics, buffers, iters = iters, warmup = warmup, strict_at = strict_at, eval_every = eval_every,
        horizon = horizon, eval_horizon = eval_horizon, warmup_steps = 80, noise = (0.20, 0.08, 0.025), eps = (0.10, 0.02),
        update_fn = update_fn, eval_fn = eval_fn, desc = f'[OW CRL {ctx.robot.name} {ctx.distance_type}]',
        num_envs = 12, collect_steps = 180, store_stereo = False, halo_m = ctx.robot.tuning.halo_m,
    )
    save_ckpt(policy.state_dict())

    asym_env = ctx.env(eval_horizon, render_stereo = False)
    try:
        asym_final = measure_critic_asymmetry(critics.crls[0], asym_env, ctx.dev)
        save_distance_map(critics.crls, asym_env, ctx.dev, ctx.out_dir / 'geodesic_distance_map.png', f'CRL {ctx.geom_tag}')
    finally:
        asym_env.close()

    print_critic_asymmetry(asym_final, f'Final Directed Critic Asymmetry ({ctx.geom_tag})')
    hdr = f'Final 18-Route + 12-Pair {ctx.robot.display_name} {plan_lbl} One-Way Zero-Col Eval ({ctx.geom_tag}) | {ctx.elapsed:.1f}s'
    final_res = eval_and_report(ctx.env(eval_horizon, render_stereo = ctx.render_video), policy, ctx.dev, hdr, ctx.out_dir if ctx.render_video else None, blocked = False)
    final_res['critic_asymmetry'] = asym_final
    return final_res

def train_pixel_only(ctx: RunCtx, teacher_iters: int, student_iters: int, teacher_ckpt: str | None = None, crl_ckpt: str | None = None, teacher_mode: str = 'geodesic', resume_actor: str | None = None) -> dict:
    """
    Pure-pixel navigation without a visual localizer:
      Stage A ('geodesic', default): SE(2)-invariant hyperbolic CRL (depth = 4, gamma = 0.99) + egocentric
               Safe-CRL survival critics trained on geodesic oracle rollouts.
      Stage A ('crl'): pure RL hyperbolic CRL + smooth LiDAR doorway teacher.
      Stage B: 32x32 spatial-preserving recurrent VisionSimba([L, R, L - R]) + GRU(256) + residual MLP
               + onboard IMU dynamics (no localizer, world pose, or LiDAR at evaluation), trained via
               multi-goal DAgger with 360-deg stereo-LiDAR, hyperbolic CRL latent alignment, and Safe-CRL.
    """
    horizon, eval_horizon, val_routes = 180, 180, 36
    use_geo = (teacher_mode == 'geodesic') and not exists(teacher_ckpt)
    teacher = None

    if use_geo:
        crl_iters = min(14, max(4, teacher_iters))
        critics = ctx.critics(1, DIM_CRITIC_AUG, DIM_GOAL_FOURIER, gamma = 0.99, t_max = max(1, crl_iters), egocentric_surv = True)
        if exists(crl_ckpt):
            csaved = torch.load(crl_ckpt, map_location = ctx.dev, weights_only = False)
            if bool(csaved.get('egocentric_surv', False)):
                critics.crls[0].load_state_dict(csaved['crl'])
                critics.col_critic.load_state_dict(csaved['col_critic'])
                critics.fall_critic.load_state_dict(csaved['fall_critic'])
                critics.sync_ema()
                print(f'[Pixel-Only Stage A] Loaded cached SE(2)-invariant CRL & critics from {crl_ckpt}', flush = True)
                crl_iters = 0
        if crl_iters > 0:
            print(f'[Pixel-Only Stage A ({ctx.robot.display_name}): Hyperbolic CRL {ctx.geom_tag} (d=4, g=0.99, ego_surv=True) on 100% EpistemicVisionOracle] iters={crl_iters} layout={ctx.layout_path or f"#{ctx.layout_seed}"} device={ctx.dev}', flush = True)
            buf_crl = [make_replay_buffer(horizon, 1024, oracle = True)]
            vec_a = ctx.vec_env(10, horizon, seed_off = 1000, render_stereo = False, use_oracle = True)
            roll_a = RolloutState(vec_a, 10, horizon, ctx.rng, ctx.dev, robot = ctx.robot, world = ctx.world, collect_steps = 180, store_stereo = False, halo_m = ctx.robot.tuning.halo_m, use_oracle = True)
            try:
                with tqdm(range(1, crl_iters + 1), desc = '[Stage A Hyperbolic CRL]', unit = 'it') as pbar:
                    for it in pbar:
                        roll_a.collect(None, buf_crl, strict = it > 3, is_warmup = False, noise_std = 0.14 if it <= 6 else 0.06, eps_rand = 0.10 if it <= 6 else 0.03, teacher_beta = 1.0)
                        if buf_crl[0].num_episodes < 8:
                            continue
                        for m in (critics.crls, critics.col_critic, critics.fall_critic):
                            m.train()
                        cl, wm, scol = np.mean([critics.update(buf_crl[0], 0) for _ in range(40)], axis = 0)
                        critics.sched.step()
                        pbar.set_postfix(eps = buf_crl[0].num_episodes, len = f'{mean_episode_len(buf_crl):.0f}', cl = f'{cl:.2f}', wm = f'{wm:.3f}', scol = f'{scol:.2f}')
            finally:
                vec_a.close()
            ev_chk = ctx.env(eval_horizon, render_stereo = False)
            save_distance_map(critics.crls, ev_chk, ctx.dev, ctx.out_dir / 'geodesic_distance_map.png', f'Hyperbolic CRL {ctx.geom_tag} (d=4, g=0.99)')
            ev_chk.close()
            torch.save(dict(
                robot = ctx.robot.name, world_scale = ctx.world.scale,
                egocentric_surv = True, crl = critics.crls[0].state_dict(),
                col_critic = critics.ema_col.ema_model.state_dict(), fall_critic = critics.ema_fall.ema_model.state_dict(),
            ), ctx.out_dir / 'pixel_stageA_crl.pt')
    elif exists(teacher_ckpt):
        tsaved = torch.load(teacher_ckpt, map_location = ctx.dev, weights_only = False)
        ego_surv = bool(tsaved.get('egocentric_surv', False))
        critics = ctx.critics(1, DIM_CRITIC_AUG, DIM_GOAL_FOURIER, gamma = 0.99, t_max = 1, egocentric_surv = ego_surv)
        teacher = LidarDoorwayTeacher(
            1, dim_hidden = int(tsaved.get('dim_hidden', 320)), depth = 6,
            use_prev_act = bool(tsaved.get('use_prev_act', False)),
            smooth_alpha = float(tsaved.get('smooth_alpha', 1.0)),
            world = ctx.world,
        ).to(ctx.dev)
        teacher.load_state_dict(tsaved['teacher'])
        critics.crls[0].load_state_dict(tsaved['crl'])
        critics.col_critic.load_state_dict(tsaved['col_critic'])
        critics.fall_critic.load_state_dict(tsaved['fall_critic'])
        critics.sync_ema()
        print(f'[Pixel-Only Stage A] Loaded cached teacher & critic from {teacher_ckpt} (ego_surv={ego_surv})', flush = True)
    else:
        warm_crl = exists(crl_ckpt)
        warmup = min(3 if warm_crl else 8, max(1, teacher_iters - 2))
        strict_at = min(8 if warm_crl else 24, max(warmup + 1, teacher_iters // 3))
        eval_every_a = min(8 if warm_crl else 15, max(1, teacher_iters))
        ego_surv = True
        if warm_crl:
            csaved = torch.load(crl_ckpt, map_location = ctx.dev, weights_only = False)
            ego_surv = bool(csaved.get('egocentric_surv', False))
        critics = ctx.critics(1, DIM_CRITIC_AUG, DIM_GOAL_FOURIER, gamma = 0.99, t_max = max(1, teacher_iters - warmup), egocentric_surv = ego_surv)
        teacher = LidarDoorwayTeacher(1, dim_hidden = 384, depth = 6, use_prev_act = True, smooth_alpha = 0.65, world = ctx.world).to(ctx.dev)
        if warm_crl:
            critics.crls[0].load_state_dict(csaved['crl'])
            critics.col_critic.load_state_dict(csaved['col_critic'])
            critics.fall_critic.load_state_dict(csaved['fall_critic'])
            critics.sync_ema()
            for pg in critics.opt.param_groups:
                pg['lr'] = 2e-4
            critics.sched = CosineAnnealingLR(critics.opt, T_max = max(1, teacher_iters - warmup), eta_min = 5e-5)
        buffers_a = [make_replay_buffer(horizon, 2048)]

        def update_a(it, strict, ema_t, t_opt):
            ramp = clamp((it - strict_at) / 14., 0., 1.) if strict else 0.
            col_w, fall_w = lerp(2.0, 2.7, ramp), lerp(1.2, 1.8, ramp)
            n_c = 14 if (warm_crl and it >= strict_at) else (0 if warm_crl else 32)
            stats = np.mean([critics.update(buffers_a[0], 0) for _ in range(n_c)], axis = 0) if n_c > 0 else np.zeros(3)
            for _ in range(48):
                teacher_step(teacher, ema_t, critics, t_opt, buffers_a, col_w, fall_w, hinged = False, temp = 2.5, surv_w = (0.03, 0.015), mode_seeking = False, smooth_w = 0.0)
            return stats

        def eval_a(eval_env, it, ema_m, mean_len, cl, wm):
            ev = eval_policy(eval_env, ema_m, ctx.dev, num_routes = val_routes, max_steps = eval_horizon, video_dir = None)
            tqdm.write(f'  [Pixel Stage A Teacher] it {it:2d}/{teacher_iters} | len={mean_len:4.1f} | cl={cl:.2f} wm={wm:.3f} | reach={ev["reach"]:5.1f}% ({ev["steps"]:4.1f}st) col={ev["col"]:4.1f}% falls={ev["falls"]:4.1f}% ({val_routes}r) | {ctx.elapsed:5.1f}s')
            stop = it >= max(16 if warm_crl else 45, strict_at + 16) and ev['reach'] >= 94.4 and ev['col'] <= 5.6 and ev['falls'] == 0.
            return 2.5 * ev['reach'] - ev['col'] - ev['falls'], stop

        train_crl(
            ctx, teacher, critics, buffers_a, iters = teacher_iters, warmup = warmup, strict_at = strict_at, eval_every = eval_every_a,
            horizon = horizon, eval_horizon = eval_horizon, warmup_steps = 0 if warm_crl else 80, noise = (0.24, 0.09, 0.025), eps = (0.14, 0.025),
            update_fn = update_a, eval_fn = eval_a, desc = '[Pixel Stage A Teacher]', collect_steps = 180, store_stereo = False, halo_m = ctx.robot.tuning.halo_m,
        )
        ev_chk = ctx.env(eval_horizon, render_stereo = False)
        save_distance_map(critics.crls, ev_chk, ctx.dev, ctx.out_dir / 'geodesic_distance_map.png', f'Hyperbolic CRL {ctx.geom_tag} (d=4, g=0.99)')
        ev_chk.close()
        torch.save(dict(
            robot = ctx.robot.name, world_scale = ctx.world.scale,
            teacher = teacher.state_dict(), dim_hidden = 384, use_prev_act = teacher.use_prev_act, smooth_alpha = teacher.smooth_alpha,
            egocentric_surv = ego_surv, crl = critics.crls[0].state_dict(),
            col_critic = critics.ema_col.ema_model.state_dict(), fall_critic = critics.ema_fall.ema_model.state_dict(),
        ), ctx.out_dir / 'pixel_stageA_teacher.pt')

    if exists(teacher):
        teacher.eval().requires_grad_(False)
    for m in (critics.crls, critics.ema_col, critics.ema_fall):
        m.eval().requires_grad_(False)
    if student_iters <= 0 and exists(teacher):
        return eval_and_report(ctx.env(eval_horizon, render_stereo = False), teacher, ctx.dev, f'Stage A Teacher 50-Route Eval ({ctx.geom_tag})', None, blocked = False, show_routes = False, num_routes = 50)

    # Stage B: 32x32 Spatial-Preserving Pure-Pixel Recurrent Student (ZERO localizer, ZERO world pose, ZERO planner at eval!)
    px_vsz = ctx.vision_size
    t_alpha = float(getattr(teacher, 'smooth_alpha', ctx.robot.tuning.smooth_alpha)) if exists(teacher) else ctx.robot.tuning.smooth_alpha
    actor_kw = dict(
        pixel_only = True, recurrent = True, dim_mem = 256, dim_vis = 64, depth_vis = 3,
        vis_ds = 2, vis_dim_out = 192, vis_pool_w = 0., use_imu = True, smooth_alpha = t_alpha if t_alpha < 1.0 else 0.70,
        no_prev_act_head = True, vec_head = use_geo,
        dim_hidden = 320, head_depth = 6, res_head = True, use_disparity = True, vision_size = px_vsz,
    )
    mode_tag = '4-Goal Causal Epistemic Wrap-Free Vec' if use_geo else 'Multi-Goal Teacher Distill'
    print(f'\n[Pixel-Only Stage B ({ctx.robot.display_name}): {px_vsz}x{px_vsz} Spatial VisionSimba([L,R,L-R], ds=2, pool=0) + GRU(256) + {mode_tag} | ZERO Localizer] iters={student_iters} val={val_routes}r device={ctx.dev}', flush = True)
    actor = StereoVisionApartmentActor(**actor_kw, robot = ctx.robot, world = ctx.world).to(ctx.dev)
    resumed = False
    if exists(resume_actor):
        rsaved = torch.load(resume_actor, map_location = ctx.dev, weights_only = False)
        actor.load_state_dict(rsaved['actor'])
        resumed = True
        print(f'[Pixel Stage B] Warm-started pure-pixel actor from {resume_actor} (3-iter aux warmup + low-LR on-policy DAgger)', flush = True)
    ema_actor = make_ema(actor, 0.99, ctx.dev)
    aux_lidar_head, ray_w = _make_aux_lidar_head(actor.vision.dim_out, ctx.dev), _make_ray_weights(ctx.dev)
    aux_lidar_mem_head = _make_aux_lidar_head(actor.dim_mem, ctx.dev)
    dim_crl_h, dim_crl_phi = critics.crls[0].encoder.dim_hidden, critics.crls[0].dim_embed
    aux_latent_head = nn.Sequential(nn.Linear(actor.dim_mem, dim_crl_h), nn.SiLU(), nn.Linear(dim_crl_h, dim_crl_h)).to(ctx.dev)
    aux_phi_head = nn.Sequential(nn.Linear(actor.dim_mem, 128), nn.SiLU(), nn.Linear(128, dim_crl_phi)).to(ctx.dev)

    aux_params = [p for p in (*aux_lidar_head.parameters(), *aux_lidar_mem_head.parameters(), *aux_latent_head.parameters(), *aux_phi_head.parameters()) if p.requires_grad]
    act_params = [p for p in actor.parameters() if p.requires_grad]
    s_params = [*act_params, *aux_params]
    s_opt = AdamW(
        [dict(params = act_params, lr = 1.6e-4 if resumed else 4e-4), dict(params = aux_params, lr = 6e-4 if resumed else 4e-4)],
        weight_decay = 2e-4,
    )
    s_sched = CosineAnnealingLR(s_opt, T_max = max(1, student_iters), eta_min = 1.5e-5 if resumed else 3e-5)
    n_envs_b = 12
    buffers_b = [make_replay_buffer(horizon, 2048, stereo = True, vision_size = px_vsz, oracle = use_geo)]
    vec_env, eval_env = ctx.vec_env(n_envs_b, horizon, seed_off = 3000 + (777 if resumed else 0), use_oracle = use_geo), ctx.env(eval_horizon)
    rollouts, best_score, best_sd = RolloutState(vec_env, n_envs_b, horizon, ctx.rng, ctx.dev, robot = ctx.robot, world = ctx.world, collect_steps = 200, halo_m = ctx.robot.tuning.halo_m, use_oracle = use_geo), -1e9, None
    if resumed:
        ev0 = eval_policy(eval_env, ema_actor.ema_model, ctx.dev, num_routes = val_routes, max_steps = eval_horizon)
        best_score, best_sd = 2.5 * ev0['reach'] - ev0['col'] - ev0['falls'], copy.deepcopy(ema_actor.ema_model.state_dict())
        ctx.save_actor(best_sd, **actor_kw)
        print(f'  [Pixel Stage B] it  0/{student_iters} (resume baseline) | reach={ev0["reach"]:5.1f}% ({ev0["steps"]:4.1f}st) col={ev0["col"]:4.1f}% falls={ev0["falls"]:4.1f}% ({val_routes}r)', flush = True)
    polish_start = int(0.72 * student_iters)
    aux_warm_iters = 3 if resumed else 0

    use_dr_cutout = 0.10 if (exists(ctx.layout_path) and bool(json.loads(Path(ctx.layout_path).read_text()).get('sim2real_dr', False))) else 0.0
    try:
        with tqdm(range(1, student_iters + 1), desc = '[Pixel Stage B Student]', unit = 'it') as pbar:
            for it in pbar:
                if resumed:
                    beta = 0.0
                else:
                    beta = 1.0 if it <= 5 else (0.80 * max(0., 1. - (it - 5) / max(1, int(0.35 * student_iters))) if it <= (5 + int(0.35 * student_iters)) else 0.0)
                awr_w = 0.0 if use_geo else (0.45 if it > polish_start else 0.0)
                rollouts.collect(
                    actor, buffers_b, strict = True, is_warmup = False,
                    noise_std = 0.018 if resumed else (0.035 if beta > 0. else 0.02), eps_rand = 0.0, teacher = teacher, teacher_beta = beta,
                )
                if buffers_b[0].num_episodes < 4:
                    continue
                for mod in (actor, aux_lidar_head, aux_lidar_mem_head, aux_latent_head, aux_phi_head):
                    mod.train()
                if use_geo:
                    frz = (it <= aux_warm_iters)
                    amse, ldr, lat = np.mean([
                        pixel_only_oracle_step(actor, ema_actor, aux_lidar_head, aux_lidar_mem_head, aux_latent_head, aux_phi_head, ray_w, critics, s_opt, aux_params if frz else s_params, buffers_b[0], cutout_prob = use_dr_cutout, freeze_actor = frz)
                        for _ in range(28)
                    ], axis = 0)
                else:
                    amse, ldr, lat = np.mean([
                        pixel_only_distill_step(actor, ema_actor, aux_lidar_head, aux_lidar_mem_head, aux_latent_head, aux_phi_head, ray_w, teacher, critics, s_opt, s_params, buffers_b[0], awr_w = awr_w)
                        for _ in range(32)
                    ], axis = 0)
                if it > aux_warm_iters:
                    s_sched.step()
                mean_len = mean_episode_len(buffers_b)
                m_lbl = f'{amse:4.1f}°' if use_geo else f'{amse:.3f}'
                pbar.set_postfix(beta = f'{beta:.2f}', len = f'{mean_len:.0f}', err = m_lbl, ldr = f'{ldr:.3f}', lat = f'{lat:.3f}')

                do_eval = (divisible_by(it, 10) or it == student_iters) if resumed else (divisible_by(it, 15) if it < 30 else (divisible_by(it, 10) or it == student_iters))
                if do_eval:
                    ev = eval_policy(eval_env, ema_actor.ema_model, ctx.dev, num_routes = val_routes, max_steps = eval_horizon, video_dir = ctx.out_dir if ctx.render_video else None, video_tag = f'px_it{it}')
                    score = 2.5 * ev['reach'] - ev['col'] - ev['falls']
                    if score >= best_score:
                        best_score, best_sd = score, copy.deepcopy(ema_actor.ema_model.state_dict())
                        ctx.save_actor(best_sd, **actor_kw)
                    tqdm.write(
                        f'  [Pixel Stage B] it {it:2d}/{student_iters} (b={beta:.2f}) | eps={buffers_b[0].num_episodes} len={mean_len:4.1f} | err={m_lbl} ldr={ldr:.3f} lat={lat:.3f} '
                        f'| reach={ev["reach"]:5.1f}% ({ev["steps"]:4.1f}st) col={ev["col"]:4.1f}% falls={ev["falls"]:4.1f}% ({val_routes}r) | {ctx.elapsed:5.1f}s'
                    )
                    if it >= (20 if resumed else max(45, int(0.55 * student_iters))) and ev['reach'] >= 94.4 and ev['falls'] == 0.:
                        tqdm.write(f'  [Pixel Stage B] Early stop: >94% zero-col pure-pixel reach ({ev["reach"]:.1f}% on {val_routes}r)')
                        break
    finally:
        vec_env.close()
        eval_env.close()

    actor.load_state_dict(default(best_sd, ema_actor.ema_model.state_dict()))
    ctx.save_actor(actor.state_dict(), **actor_kw)
    hdr = f'Final 50-Route {ctx.robot.display_name} Pure-Pixel (no localizer) Zero-Col Eval ({ctx.geom_tag}) | {ctx.elapsed:.1f}s'
    return eval_and_report(ctx.env(eval_horizon), actor, ctx.dev, hdr, ctx.out_dir if ctx.render_video else None, blocked = False, show_routes = False, num_routes = 50)

# main

def main(
    robot: str = 'unitree_go2',
    distance_type: str = 'hyperbolic', hyperbolic_curvature: float = 0.5, hyperbolic_depth: int = 0, wm_horizon: int = 4,
    phase2_iters: int = 80, stage2a_iters: int = 70, stage2b_iters: int = 85, strict_col_start: int = 30, eval_every: int = 20,
    layout_seed: int = 10_000, layout_path: str | None = None, block_doorways: bool = False, door_block_prob: float = 0.8,
    one_way_doors: bool = False, office: bool | None = None, inhabitants: bool = False,
    vision_only: bool = False, pixel_only: bool = False, use_localizer: bool = False, aliased_maze: bool = False, localizer_iters: int = 1600, localizer_ckpt: str | None = None, localizer_only: bool = False,
    phase1_ckpt: str | None = None, auto_train_walker: bool = True, walker_iters: int = 220,
    teacher_ckpt: str | None = None, crl_ckpt: str | None = None, resume_actor: str | None = None, teacher_mode: str = 'geodesic', eval_ckpt: str | None = None,
    video_dir: str | None = None, render_video: bool = True, seed: int = 0, device: str | None = None,
):
    assert distance_type in DISTANCE_TYPES, f'unknown distance_type {distance_type!r}'
    assert not (aliased_maze and block_doorways), 'aliased_maze negative control uses open identical doorways (block_doorways=False)'
    assert not (one_way_doors and block_doorways), 'one_way_doors and block_doorways cannot be enabled simultaneously'
    assert not (one_way_doors and aliased_maze), 'one_way_doors is not supported on aliased_maze'
    layout_path, phase1_ckpt, teacher_ckpt, crl_ckpt, resume_actor, localizer_ckpt, eval_ckpt, device = (
        layout_path or None, phase1_ckpt or None, teacher_ckpt or None, crl_ckpt or None, resume_actor or None, localizer_ckpt or None, eval_ckpt or None, device or None,
    )
    if inhabitants:
        from train_inhabitants_apartment import train_inhabitants
        return train_inhabitants(
            robot = robot, layout_seed = layout_seed, stage2a_iters = stage2a_iters, stage2b_iters = stage2b_iters,
            phase1_ckpt = phase1_ckpt, teacher_ckpt = teacher_ckpt, eval_ckpt = eval_ckpt,
            video_dir = video_dir, render_video = render_video, seed = seed, device = device,
        )
    use_office = bool(office) if exists(office) else bool(one_way_doors and not exists(layout_path) and not aliased_maze)
    spec = get_robot(robot)
    # Localizer is disabled by default: --vision_only runs pure-pixel navigation unless --use_localizer is explicitly enabled
    effective_pixel_only = bool(pixel_only or (vision_only and not use_localizer and not block_doorways and not aliased_maze and not localizer_only))
    dev = select_device(device)
    prefix = f'videos/{spec.name}'
    default_dir = (
        f'{prefix}_office_one_way_doors' if (use_office and one_way_doors)
        else f'{prefix}_apartment_one_way_doors' if one_way_doors
        else f'{prefix}_office_hyperbolic' if use_office
        else f'{prefix}_apartment_pixel_only' if effective_pixel_only
        else f'{prefix}_aliased_maze_vision_only' if (aliased_maze and vision_only)
        else f'{prefix}_aliased_maze' if aliased_maze
        else f'{prefix}_apartment_vision_only_blocked_doors' if (vision_only and block_doorways)
        else f'{prefix}_apartment_vision_only' if vision_only
        else f'{prefix}_apartment_blocked_doors' if block_doorways
        else f'{prefix}_apartment_hyperbolic'
    )
    out_dir = Path(default(video_dir or None, default_dir))
    out_dir.mkdir(parents = True, exist_ok = True)

    if exists(eval_ckpt):
        saved = torch.load(eval_ckpt, map_location = dev, weights_only = False)
        eval_robot = get_robot(saved.get('robot', 'microduck'))
        blk = bool(block_doorways or saved.get('block_doorways', False))
        px = bool(pixel_only or saved.get('pixel_only', False))
        vo = bool(vision_only or saved.get('vision_only', False)) and not px and ('localizer' in saved)
        maze = bool(aliased_maze or saved.get('aliased_maze', False))
        ow = bool(one_way_doors or saved.get('one_way_doors', False))
        off = bool(office) if exists(office) else bool(saved.get('office', False))
        eval_world = eval_robot.world
        if off or 'base_half_w' in saved:
            eval_world = eval_world.with_extent(float(saved.get('base_half_w', OFFICE_HALF_W)), float(saved.get('base_half_h', OFFICE_HALF_H)))
        eval_env = ApartmentEnv(
            LearnedCommandWalker(Path(default(phase1_ckpt, saved['walker_ckpt'])), robot = eval_robot),
            int(saved.get('layout_seed', layout_seed)), default(layout_path, saved.get('layout_path')),
            260 if (off or ow) else (220 if blk else (200 if maze else 180)), seed + 9000,
            robot = eval_robot, block_doorways = blk, door_block_prob = float(saved.get('door_block_prob', door_block_prob)),
            aliased_maze = maze, office = off, one_way_doors = ow, world = eval_world,
            vision_size = int(saved.get('vision_shape', VISION_SHAPE)[-1]),
        )
        localizer = StereoVisualLocalizer.from_checkpoint(saved, dev) if vo else None
        if 'teacher' in saved and 'actor' not in saved:
            eval_policy_mod = LidarDoorwayTeacher(
                int(saved.get('num_topos', 1)), dim_hidden = int(saved.get('dim_hidden', 384)), depth = int(saved.get('depth', 6)),
                use_prev_act = bool(saved.get('use_prev_act', True)), smooth_alpha = float(saved.get('smooth_alpha', 0.65)),
                world = eval_world,
            ).to(dev)
            eval_policy_mod.load_state_dict(saved['teacher'])
        else:
            eval_policy_mod = StereoVisionApartmentActor.from_checkpoint(saved, dev)
        return eval_and_report(
            eval_env, eval_policy_mod, dev, f'Eval {eval_robot.display_name} ({eval_ckpt})',
            out_dir if render_video else None, blocked = blk, show_routes = False, localizer = localizer,
        )

    walker_ckpt = Path(phase1_ckpt) if exists(phase1_ckpt) else find_walker(out_dir, spec)
    if not walker_ckpt.exists():
        if auto_train_walker:
            target_walker = Path(f'videos/{spec.name}_walker/supermimic_cmd_walker.pt')
            print(f'[Phase 1] Walker not found for {spec.display_name}; training SuperMimic command walker -> {target_walker}', flush = True)
            walker_ckpt = train_phase1_walker(
                spec, target_walker, device = dev, iterations = walker_iters, render_video = render_video, seed = seed,
            )
        else:
            raise FileNotFoundError(
                f'Phase 1 walker for {spec.name} not found at {walker_ckpt}. '
                f'Run `uv run apartment_robots.py train_walker --robot {spec.name}` or pass --phase1_ckpt.'
            )

    torch.manual_seed(seed)
    np.random.seed(seed)
    ctx = RunCtx(
        walker_ckpt, out_dir, dev, np.random.default_rng(seed), robot = spec,
        layout_seed = layout_seed, layout_path = layout_path, block_doorways = block_doorways, door_block_prob = door_block_prob,
        vision_only = vision_only and not effective_pixel_only, pixel_only = effective_pixel_only, aliased_maze = aliased_maze,
        office = use_office, one_way_doors = one_way_doors,
        distance_type = distance_type, hyperbolic_curvature = hyperbolic_curvature, hyperbolic_depth = hyperbolic_depth,
        wm_horizon = wm_horizon, render_video = render_video, vision_size = 32 if effective_pixel_only else VISION_H, seed = seed,
    )
    if effective_pixel_only:
        return train_pixel_only(ctx, stage2a_iters, stage2b_iters, teacher_ckpt, crl_ckpt, teacher_mode = teacher_mode, resume_actor = resume_actor)
    localizer = train_visual_localizer(ctx, localizer_iters, localizer_ckpt) if ((vision_only and (use_localizer or aliased_maze or block_doorways)) or localizer_only) else None
    if localizer_only:
        return dict(localizer_ckpt = str(out_dir / 'visual_localizer.pt'))
    if one_way_doors and not vision_only:
        return train_one_way_doors(ctx, phase2_iters, strict_col_start, eval_every)
    if not block_doorways:
        return train_standard(ctx, phase2_iters, strict_col_start, eval_every, localizer = localizer)

    num_doors = int(resolve_layout(layout_seed, layout_path, clutter_seed = 0, block_doorways = True, door_block_prob = 1., world = spec.world).door_mask.shape[0])
    assert num_doors > 0, 'block_doorways=True requires a layout with at least one blockable doorway'
    teacher, critics = train_stage2a_teacher(ctx, num_doors, stage2a_iters, teacher_ckpt)
    return train_stage2b_vision(ctx, num_doors, teacher, critics, stage2b_iters, localizer = localizer)

if __name__ == '__main__':
    fire.Fire(main)
