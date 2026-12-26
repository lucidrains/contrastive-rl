#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "contrastive-rl-pytorch", "einops>=0.8.2", "ema-pytorch>=0.8.3", "fire",
#     "imageio", "imageio-ffmpeg", "matplotlib", "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.2.0", "numpy", "pillow", "scipy", "supermimic-pytorch>=0.4.4",
#     "torch>=2.5", "torch-einops-utils>=0.2.10", "tqdm",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# ///

"""
Asimov-1 3-story house navigation with ramps via Goal-Anchored Bellman Contrastive RL.
Parameterized by `num_houses` and `house_spacing` for multi-house extension.

Stages:
  1. `verify_env`        - Check 3-story ramp geometry, 3D connectivity, and physics speed.
  2. `train_ramp_skill`  - Level-1 SuperMimic omnidirectional + ±14 deg ramp skill.
  3. `train_local_skill` - Level-2 residual PPO anti-freeze local obstacle/doorway/ramp skill.
  4. `train_hier_crl`    - Level-3 Goal-Anchored Bellman CRL + 1-step ceiling (Wang et al. 2023).
  5. `compare`           - Controlled Bilinear vs Hyperbolic Goal-Anchored Bellman CRL benchmark.
"""

from __future__ import annotations

import copy, json, math, os, sys, tempfile, time, warnings
import multiprocessing as mp, multiprocessing.connection as mp_conn
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
if sys.platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL', 'egl')
warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')

import fire, imageio.v2 as imageio, matplotlib, mujoco, numpy as np
matplotlib.use('Agg')
import matplotlib.patches as patches, matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import torch, torch.nn.functional as F
from torch import Tensor, as_tensor, cat, nn
from torch.distributions import Normal
from torch.nn import Module, SiLU
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import einsum, rearrange, reduce, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import ReplayBuffer, StreamReplayBuffer
from torch_einops_utils import cast_tensor, frozen, safe_cat, temp_eval
from torch_einops_utils.shape import default, divisible_by, exists
from tqdm import tqdm

from supermimic_pytorch import AnticipatoryContactHead, Critic, SuperMimic, WorldModel, WorldModelTrainer
from supermimic_pytorch.contact_aux import actor_window_features

from contrastive_rl_pytorch import (
    HyperboloidHead, bellman_step_ceiling_loss, hyperboloid_geodesic_dist,
    multi_temp_infonce_loss, step_ceiling_loss,
)
from contrastive_rl_pytorch.latent_world_model import NormedResidualMLP

from realistic_apartment import (
    ASIMOV_CONTROL_HZ as CONTROL_HZ, ASIMOV_DIM_PROPRIO as DIM_PROPRIO, ASIMOV_DIM_STATE as DIM_STATE,
    ASIMOV_LEG_MASK as LEG_MASK, ASIMOV_LIDAR_MAX_RANGE, ASIMOV_N_SUBSTEPS as N_SUBSTEPS,
    ASIMOV_NUM_FEET as NUM_FEET, ASIMOV_NUM_JOINTS as NUM_JOINTS, ASIMOV_PELVIS_H_NOM,
    ASIMOV_PHYSICS_DT as PHYSICS_DT, ASIMOV_ROBOT_RADIUS, ASIMOV_STEP_DT as STEP_DT,
    _configure_asimov_actuators, compute_asimov_home_pose, ensure_asimov_mjcf,
)
from train_asimov_skills import (
    CLEAR_H, DIM_CMD, OMNI_ACTION_SCALE, OMNI_POSE_STDS, PELVIS_BODY, VX_MAX, VX_MIN, VY_MAX, W_MAX,
    AsimovSkillActor, AsimovSkillDeployer, PhysicsDR, cos_anneal, project_omni_cmd, quat_yaw,
    sample_omni_commands, scale_cmd, select_device,
)

# constants

WORLD_UP, FEET = np.array([0., 0., 1.], np.float64), ('left', 'right')
NUM_FLOORS, STORY_H, SLAB_T, WALL_T = 3, 1.55, 0.08, 0.10
WALL_H, TOP_WALL_H, GUARD_H = STORY_H - SLAB_T, 1.32, 0.92
HOUSE_W, HOUSE_X0, HOUSE_X1, HOUSE_Y0, HOUSE_Y1 = 12.0, -6.0, 6.0, -3.2, 4.7
RAMP_X0, RAMP_X1 = -4.4, 4.4
RAMP_RUN = RAMP_X1 - RAMP_X0
RAMP_ANGLE_DEG = math.degrees(math.atan2(STORY_H, RAMP_RUN))

DIM_RAMP_CMD, DIM_RAMP_CTX, RAMP_SLOPE_SCALE = 4, 7, 0.28
LOW_STEPS_PER_HIGH, HIGH_STEP_DT = 12, 12 * STEP_DT
DIM_POSE_3D, DIM_ONBOARD_3D, DIM_GOAL_3D = 5, 13, 3

N_RAYS = 36
RAY_ANGLES = np.linspace(0., 2. * math.pi, N_RAYS, endpoint = False, dtype = np.float64)
RAY_COS, RAY_SIN = np.cos(RAY_ANGLES), np.sin(RAY_ANGLES)
RAY_GROUPS_OBS = np.array([0, 0, 0, 0, 1, 0], dtype = np.uint8)
LIDAR_CLR_SCALE = float(ASIMOV_LIDAR_MAX_RANGE - ASIMOV_ROBOT_RADIUS)

DIM_CRITIC_OBS = DIM_ONBOARD_3D + N_RAYS
DIM_LOCAL_SCALAR = (DIM_ONBOARD_3D - DIM_POSE_3D) + DIM_CMD + 6
DIM_LOCAL_OBS = DIM_LOCAL_SCALAR + N_RAYS
LOCAL_R_MAX, LOCAL_REACH_R, LOCAL_RES_SCALE = 3.00, 0.34, 0.45

DIM_HI_CMD, HI_STEP_RANGE, HI_MACRO_STEPS = 2, 1.25, 2
CRL_METRIC_SCALE, CRL_VOXEL_M = 0.20, 0.35
GOAL_RADIUS_XY, GOAL_TOL_Z, HALO_M, MIN_UPRIGHT, MIN_PELVIS_REL_H = 0.52, 0.45, 0.025, 0.54, 0.38

SKILL_COLORS = dict(
    WALK_FWD = '#2563eb', RAMP_UP = '#e11d48', RAMP_DOWN = '#9333ea',
    STRAFE_L = '#06b6d4', STRAFE_R = '#14b8a6', TURN_L = '#f59e0b',
    TURN_R = '#d97706', WALK_BACK = '#d946ef', STAND = '#10b981',
)
SKILL_RGB = {k: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for k, h in SKILL_COLORS.items()}
FLOOR_PALETTES = (
    dict(floor = (0.64, 0.49, 0.34, 1.0), hall = (0.56, 0.43, 0.30, 1.0), furn = (0.44, 0.29, 0.19, 1.0)),
    dict(floor = (0.38, 0.50, 0.60, 1.0), hall = (0.32, 0.44, 0.54, 1.0), furn = (0.28, 0.36, 0.45, 1.0)),
    dict(floor = (0.42, 0.56, 0.44, 1.0), hall = (0.36, 0.49, 0.38, 1.0), furn = (0.48, 0.34, 0.26, 1.0)),
)
RAMP_COLORS = ((0.82, 0.44, 0.18, 1.0), (0.74, 0.28, 0.44, 1.0))
FLOOR_ROOM_SPECS = (
    (('living', 'F0 Living'), ('kitchen', 'F0 Kitchen'), ('dining', 'F0 Dining')),
    (('master', 'F1 Master'), ('office', 'F1 Office'), ('guest', 'F1 Guest')),
    (('studio', 'F2 Studio'), ('library', 'F2 Library'), ('lounge', 'F2 Lounge')),
)

# helpers

lerp = lambda a, b, t: a + (b - a) * t
clamp = lambda v, lo, hi: float(np.clip(v, lo, hi))
yaw_quat = lambda yaw: [math.cos(0.5 * yaw), 0., 0., math.sin(0.5 * yaw)]
pitch_quat_y = lambda rad: (math.cos(0.5 * rad), 0.0, math.sin(0.5 * rad), 0.0)
mj_id = lambda model, obj, nm: int(mujoco.mj_name2id(model, obj, nm))
wrap_ang = lambda a: math.atan2(math.sin(a), math.cos(a))
c3_min = lambda arr: np.minimum(np.minimum(np.roll(arr, 1), arr), np.roll(arr, -1))
norm_xyz = lambda xyz, lay: (xyz - xyz.new_tensor((lay.cx, lay.cy, lay.cz))) / xyz.new_tensor((lay.half_w, lay.half_h, lay.half_z))
unnorm_xyz = lambda xyz_n, lay: xyz_n * xyz_n.new_tensor((lay.half_w, lay.half_h, lay.half_z)) + xyz_n.new_tensor((lay.cx, lay.cy, lay.cz))
reached_goal_3d_np = lambda p, g: (float(np.linalg.norm(p[:2] - g[:2])) <= GOAL_RADIUS_XY) and (abs(float(p[2] - g[2])) <= GOAL_TOL_Z)

def _seed_all(seed: int) -> np.random.Generator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)

def step_opt(opt, loss: Tensor, params, max_norm: float = 1.):
    opt.zero_grad(set_to_none = True)
    loss.backward()
    clip_grad_norm_(params, max_norm)
    opt.step()

def largest_cc_indices(n: int, eu: np.ndarray, ev: np.ndarray) -> np.ndarray:
    _, labels = connected_components(csr_matrix((np.ones(len(eu), np.int8), (eu, ev)), shape = (n, n)), directed = False)
    return np.flatnonzero(labels == int(np.argmax(np.bincount(labels))))

def _pelvis_kinematics(model: mujoco.MjModel, data: mujoco.MjData, bid: int, vel_buf: np.ndarray):
    g = -(data.xmat[bid].reshape(3, 3).T @ WORLD_UP)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel_buf, 1)
    ang_local = vel_buf[:3].copy()
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel_buf, 0)
    lin_w, yaw = vel_buf[3:6].copy(), quat_yaw(data.qpos[3:7])
    cy, sy = math.cos(yaw), math.sin(yaw)
    return g, ang_local, np.array((cy * lin_w[0] + sy * lin_w[1], -sy * lin_w[0] + cy * lin_w[1], lin_w[2])), yaw, cy, sy

class SubprocPool:
    def __init__(self, target, worker_args: list[tuple]):
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        for args in worker_args:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target = target, args = (child, *args), daemon = True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)
        pending = list(self.conns)
        while pending:
            for c in mp_conn.wait(pending):
                assert c.recv() == 'ready'
                pending.remove(c)

    def __enter__(self): return self
    def __exit__(self, *_): self.close()

    def call(self, idx: int, cmd: str, payload = None):
        self.conns[idx].send((cmd, payload))
        return self.conns[idx].recv()

    def map(self, cmd: str, payloads) -> list:
        for c, p in zip(self.conns, payloads):
            c.send((cmd, p))
        return [c.recv() for c in self.conns]

    def close(self):
        for c in self.conns:
            try: c.send(('close', None))
            except Exception: pass
            c.close()
        for p in self.procs:
            p.join(timeout = 2.)
            if p.is_alive():
                p.terminate()

# 3-story house layout & geodesic oracle

Box3D = NamedTuple('Box3D', [('name', str), ('cx', float), ('cy', float), ('cz', float), ('hx', float), ('hy', float), ('hz', float), ('kind', str), ('rgba', tuple), ('floor', int)])
RoomDef = NamedTuple('RoomDef', [('name', str), ('display', str), ('house_id', int), ('floor', int), ('x0', float), ('x1', float), ('y0', float), ('y1', float), ('z', float), ('is_hall', bool)])
_WalkSurfaceBase = NamedTuple('_WalkSurfaceBase', [('name', str), ('house_id', int), ('floor', int), ('kind', str), ('x0', float), ('x1', float), ('y0', float), ('y1', float), ('z0', float), ('z1', float), ('slab_t', float), ('rgba', tuple)])

class WalkSurface(_WalkSurfaceBase):
    @property
    def normal(self) -> np.ndarray:
        ang = math.atan2(self.z1 - self.z0, self.x1 - self.x0)
        return np.array([-math.sin(ang), 0.0, math.cos(ang)], np.float64)

    def z_at(self, x: float) -> float:
        return self.z0 + clamp((x - self.x0) / max(self.x1 - self.x0, 1e-6), 0., 1.) * (self.z1 - self.z0)

class MultiStoryWorldLayout:
    def __init__(self, num_houses: int, house_spacing: float, house_offsets: tuple[float, ...], surfaces: tuple[WalkSurface, ...], obstacles: tuple[Box3D, ...], rooms: dict[str, RoomDef], cx: float, cy: float, cz: float, half_w: float, half_h: float, half_z: float, robot_radius: float = ASIMOV_ROBOT_RADIUS, grid_res: float = 0.10):
        self.num_houses, self.house_spacing, self.house_offsets = num_houses, house_spacing, house_offsets
        self.surfaces, self.obstacles, self.rooms = surfaces, obstacles, rooms
        self.cx, self.cy, self.cz, self.half_w, self.half_h, self.half_z = cx, cy, cz, half_w, half_h, half_z
        self.robot_radius, self.grid_res = robot_radius, grid_res
        self._obs_lo = np.array([[b.cx - b.hx, b.cy - b.hy, b.cz - b.hz] for b in obstacles], np.float32)
        self._obs_hi = np.array([[b.cx + b.hx, b.cy + b.hy, b.cz + b.hz] for b in obstacles], np.float32)

        pts_l, sid_l = [], []
        for si, s in enumerate(surfaces):
            gx, gy = np.meshgrid(np.arange(s.x0 + 0.05, s.x1 - 0.04, grid_res, np.float32), np.arange(s.y0 + 0.05, s.y1 - 0.04, grid_res, np.float32), indexing = 'ij')
            fx, fy = gx.ravel(), gy.ravel()
            t = np.clip((fx - s.x0) / max(s.x1 - s.x0, 1e-6), 0., 1.)
            cand = np.stack((fx, fy, (s.z0 + t * (s.z1 - s.z0)).astype(np.float32)), axis = -1)
            if (ok := self.clearance_3d(cand) >= robot_radius + (0.05 if s.kind == 'ramp' else 0.07)).any():
                pts_l.append(cand[ok])
                sid_l.append(np.full(int(ok.sum()), si, np.int32))
        all_pts, all_sidx = np.concatenate(pts_l), np.concatenate(sid_l)
        _, uniq = np.unique(np.round(all_pts / (0.5 * grid_res)).astype(np.int64), axis = 0, return_index = True)
        uniq.sort()
        self.free_points, self.free_surf_idx = all_pts[uniq], all_sidx[uniq]
        fp = self.free_points
        self.room_free_points = {
            rn: fp[(fp[:, 0] >= rd.x0 + 0.02) & (fp[:, 0] <= rd.x1 - 0.02) & (fp[:, 1] >= rd.y0 + 0.02) & (fp[:, 1] <= rd.y1 - 0.02) & (np.abs(fp[:, 2] - rd.z) <= 0.15)]
            for rn, rd in rooms.items()
        }
        self.ramp_free_points = fp[np.isin(self.free_surf_idx, [i for i, s in enumerate(surfaces) if s.kind == 'ramp'])]

    def clearance_3d(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, np.float32).reshape(-1, 3)
        px, py, pz, lo, hi = pts[:, 0:1], pts[:, 1:2], pts[:, 2:3], self._obs_lo[None], self._obs_hi[None]
        z_ov = (hi[:, :, 2] > pz + 0.08) & (lo[:, :, 2] < pz + 1.15)
        dx, dy = np.maximum(np.maximum(lo[:, :, 0] - px, px - hi[:, :, 0]), 0.), np.maximum(np.maximum(lo[:, :, 1] - py, py - hi[:, :, 1]), 0.)
        inside = (px >= lo[:, :, 0]) & (px <= hi[:, :, 0]) & (py >= lo[:, :, 1]) & (py <= hi[:, :, 1])
        return np.where(z_ov, np.where(inside, -0.5, np.hypot(dx, dy)), 99.).min(axis = -1)

    def surface_at(self, x: float, y: float, z_hint: float) -> tuple[float, np.ndarray, int]:
        best_i, best_err, best_z = -1, 1e9, 0.
        for i, s in enumerate(self.surfaces):
            if (s.x0 - 0.12 <= x <= s.x1 + 0.12) and (s.y0 - 0.12 <= y <= s.y1 + 0.12):
                sz = s.z_at(x)
                if sz <= z_hint + 0.45 and (err := abs(sz - z_hint)) < best_err:
                    best_err, best_i, best_z = err, i, sz
        return (best_z, self.surfaces[best_i].normal, best_i) if best_i >= 0 else (0., WORLD_UP.copy(), -1)

    def room_of(self, x: float, y: float, z: float) -> str:
        for rn, rd in self.rooms.items():
            if abs(z - rd.z) <= 0.55 and (rd.x0 - 0.08 <= x <= rd.x1 + 0.08) and (rd.y0 - 0.08 <= y <= rd.y1 + 0.08):
                return rn
        for s in self.surfaces:
            if s.kind == 'ramp' and (s.x0 - 0.10 <= x <= s.x1 + 0.10) and (s.y0 - 0.10 <= y <= s.y1 + 0.10) and abs(z - s.z_at(x)) <= 0.55:
                return s.name
        return min(self.rooms, key = lambda rn: (x - 0.5 * (self.rooms[rn].x0 + self.rooms[rn].x1)) ** 2 + (y - 0.5 * (self.rooms[rn].y0 + self.rooms[rn].y1)) ** 2 + (2.5 * (z - self.rooms[rn].z)) ** 2)

    def sample_point_in_room(self, room_name: str, rng: np.random.Generator, extra_pad: float = 0.10) -> np.ndarray:
        pts = self.room_free_points[room_name]
        clr = self.clearance_3d(pts)
        mask = (clr >= self.robot_radius + extra_pad) & (True if self.rooms[room_name].is_hall else (np.abs(pts[:, 1] - 0.2) >= 0.45))
        pool = pts[mask] if mask.any() else (pts[clr >= self.robot_radius + 0.05] if (clr >= self.robot_radius + 0.05).any() else pts)
        return pool[int(rng.integers(0, len(pool)))].copy()

def _add_wall_x(obs, name, x0, x1, y, z0, z1, *, kind = 'wall', rgba = (0.86, 0.84, 0.80, 1.0), floor = -1, thick = WALL_T):
    if x1 - x0 > 1e-4 and z1 - z0 > 1e-4:
        obs.append(Box3D(name, 0.5 * (x0 + x1), y, 0.5 * (z0 + z1), 0.5 * (x1 - x0), 0.5 * thick, 0.5 * (z1 - z0), kind, rgba, floor))

def _add_wall_y(obs, name, x, y0, y1, z0, z1, *, kind = 'wall', rgba = (0.86, 0.84, 0.80, 1.0), floor = -1, thick = WALL_T):
    if y1 - y0 > 1e-4 and z1 - z0 > 1e-4:
        obs.append(Box3D(name, x, 0.5 * (y0 + y1), 0.5 * (z0 + z1), 0.5 * thick, 0.5 * (y1 - y0), 0.5 * (z1 - z0), kind, rgba, floor))

def build_multistory_layout(num_houses: int = 1, house_spacing: float = 8.0) -> MultiStoryWorldLayout:
    assert num_houses >= 1
    surfaces, obstacles, rooms = [], [], {}
    offsets = tuple(i * (HOUSE_W + house_spacing) for i in range(num_houses))
    wc, cc, gc, pc = (0.80, 0.78, 0.74, 1.0), (0.82, 0.80, 0.76, 0.14), (0.42, 0.56, 0.68, 0.28), (0.40, 0.50, 0.62, 0.26)

    for hi, ox in enumerate(offsets):
        px = '' if num_houses == 1 else f'h{hi}_'
        x0, x1, rx0, rx1, z_top = ox + HOUSE_X0, ox + HOUSE_X1, ox + RAMP_X0, ox + RAMP_X1, 2 * STORY_H + TOP_WALL_H
        surfaces.extend((
            WalkSurface(f'{px}f0_main', hi, 0, 'floor', x0, x1, -3.2, 1.8, 0., 0., 0.12, FLOOR_PALETTES[0]['floor']),
            WalkSurface(f'{px}f0_west_bay', hi, 0, 'floor', x0, rx0, 1.8, 3.2, 0., 0., 0.12, FLOOR_PALETTES[0]['hall']),
            WalkSurface(f'{px}ramp_0_1', hi, 0, 'ramp', rx0, rx1, 1.8, 3.2, 0., STORY_H, SLAB_T, RAMP_COLORS[0]),
            WalkSurface(f'{px}f1_main', hi, 1, 'floor', x0, x1, -3.2, 1.8, STORY_H, STORY_H, SLAB_T, FLOOR_PALETTES[1]['floor']),
            WalkSurface(f'{px}f1_east_land', hi, 1, 'floor', rx1, x1, 1.8, 4.7, STORY_H, STORY_H, SLAB_T, FLOOR_PALETTES[1]['hall']),
            WalkSurface(f'{px}ramp_1_2', hi, 1, 'ramp', rx0, rx1, 3.3, 4.7, 2 * STORY_H, STORY_H, SLAB_T, RAMP_COLORS[1]),
            WalkSurface(f'{px}f2_main', hi, 2, 'floor', x0, x1, -3.2, 1.8, 2 * STORY_H, 2 * STORY_H, SLAB_T, FLOOR_PALETTES[2]['floor']),
            WalkSurface(f'{px}f2_west_land', hi, 2, 'floor', x0, rx0, 1.8, 4.7, 2 * STORY_H, 2 * STORY_H, SLAB_T, FLOOR_PALETTES[2]['hall']),
        ))
        for nm, a, b, y, z0, z1, kd, rgba, fl in (
            ('south_facade', x0 - 0.05, x1 + 0.05, HOUSE_Y0 - 0.05, 0., z_top, 'cutaway_wall', cc, -1),
            ('north_wall', x0 - 0.05, x1 + 0.05, HOUSE_Y1 + 0.05, 0., z_top, 'cutaway_wall', cc, -1),
            ('ramp_divider', rx0, rx1, 3.25, 0., 2 * STORY_H + GUARD_H, 'wall', pc, -1),
            ('f0_under_r01', rx0, x1, 1.80, 0., WALL_H, 'wall', wc, 0),
            ('f0_north_bay', x0, rx0, 3.25, 0., WALL_H, 'wall', wc, 0),
            ('f1_atrium_guard', x0, rx1, 1.80, STORY_H - SLAB_T, STORY_H + GUARD_H, 'guardrail', gc, 1),
            ('f2_atrium_guard', rx0, x1, 1.80, 2 * STORY_H - SLAB_T, 2 * STORY_H + GUARD_H, 'guardrail', gc, 2),
        ):
            _add_wall_x(obstacles, f'{px}{nm}', a, b, y, z0, z1, kind = kd, rgba = rgba, floor = fl)
        _add_wall_y(obstacles, f'{px}f2_west_land_guard', rx0, 1.80, 3.25, 2 * STORY_H - SLAB_T, 2 * STORY_H + GUARD_H, kind = 'guardrail', rgba = gc, floor = 2)
        for side, wx, has_door in (('west', x0 - 0.05, hi > 0), ('east', x1 + 0.05, hi < num_houses - 1)):
            parts = (('s', HOUSE_Y0, 0.40, 0.), ('n', 1.60, HOUSE_Y1, 0.), ('above', 0.40, 1.60, WALL_H)) if has_door else (('wall', HOUSE_Y0, HOUSE_Y1, 0.),)
            for tag, y0, y1, z0 in parts:
                _add_wall_y(obstacles, f'{px}{side}_{tag}', wx, y0, y1, z0, z_top, rgba = wc)

        room_xs = ((x0, ox - 2.0), (ox - 2.0, ox + 2.0), (ox + 2.0, x1))
        segs = ((x0, ox - 4.62), (ox - 3.38, ox - 2.0), (ox - 2.0, ox - 0.62), (ox + 0.62, ox + 2.0), (ox + 2.0, ox + 3.38), (ox + 4.62, x1))
        for f in range(NUM_FLOORS):
            zf, z_hi = f * STORY_H, f * STORY_H + (TOP_WALL_H if f == NUM_FLOORS - 1 else WALL_H)
            for sfx, wx in (('div_w', ox - 2.0), ('div_e', ox + 2.0)):
                _add_wall_y(obstacles, f'{px}f{f}_{sfx}', wx, -3.2, 0.2, zf, z_hi, rgba = wc, floor = f)
            for si, (sx0, sx1) in enumerate(segs):
                _add_wall_x(obstacles, f'{px}f{f}_hall_w{si}', sx0, sx1, 0.2, zf, z_hi, rgba = wc, floor = f)
            for (rx_a, rx_b), (rkey, rdisp) in zip(room_xs, FLOOR_ROOM_SPECS[f]):
                rooms[f'{px}f{f}_{rkey}'] = RoomDef(f'{px}f{f}_{rkey}', (f'H{hi} ' if num_houses > 1 else '') + rdisp, hi, f, rx_a, rx_b, -3.2, 0.2, zf, False)
            rooms[f'{px}f{f}_hall'] = RoomDef(f'{px}f{f}_hall', (f'H{hi} ' if num_houses > 1 else '') + f'F{f} Hallway', hi, f, x0, x1, 0.2, 1.8, zf, True)
            for sfx, dx, fy, hx, hy, hz in (('w', -4.15, -2.05, 0.52, 0.38, 0.26), ('c', 0.35, -1.85, 0.56, 0.36, 0.30), ('e', 4.10, -2.00, 0.52, 0.40, 0.27)):
                obstacles.append(Box3D(f'{px}f{f}_furn_{sfx}', ox + dx, fy, zf + hz, hx, hy, hz, 'furniture', FLOOR_PALETTES[f]['furn'], f))

    for hi in range(num_houses - 1):
        yx0, yx1 = offsets[hi] + HOUSE_X1, offsets[hi + 1] + HOUSE_X0
        surfaces.append(WalkSurface(f'yard_{hi}_{hi+1}', -1, 0, 'yard', yx0, yx1, -1.2, 3.2, 0., 0., 0.12, (0.48, 0.54, 0.44, 1.0)))
        for sfx, yy in (('s', -1.25), ('n', 3.25)):
            _add_wall_x(obstacles, f'yard_{hi}_{sfx}', yx0, yx1, yy, 0., 1.0, kind = 'guardrail', rgba = (0.45, 0.38, 0.32, 1.0), floor = 0)
        rooms[f'yard_{hi}_{hi+1}'] = RoomDef(f'yard_{hi}_{hi+1}', f'Yard {hi}-{hi+1}', -1, 0, yx0, yx1, -1.2, 3.2, 0., True)

    xmin, xmax, ymin, ymax, zmin, zmax = offsets[0] + HOUSE_X0 - 0.2, offsets[-1] + HOUSE_X1 + 0.2, HOUSE_Y0 - 0.2, HOUSE_Y1 + 0.2, -0.1, 2 * STORY_H + 0.2
    return MultiStoryWorldLayout(num_houses, house_spacing, offsets, tuple(surfaces), tuple(obstacles), rooms, 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax), 0.5 * (xmax - xmin), 0.5 * (ymax - ymin), 0.5 * (zmax - zmin))

class MultiStoryGeodesicOracle:
    def __init__(self, lay: MultiStoryWorldLayout):
        self.pts = np.asarray(lay.free_points, np.float64)
        self._tree = cKDTree(self.pts)
        u, v = self._tree.query_pairs(1.75 * lay.grid_res, output_type = 'ndarray').T
        ok = (np.abs(self.pts[v, 2] - self.pts[u, 2]) <= 0.06) & (lay.clearance_3d((0.5 * (self.pts[u] + self.pts[v])).astype(np.float32)) >= lay.robot_radius * 0.5)
        u, v = u[ok], v[ok]
        w = np.linalg.norm(self.pts[v] - self.pts[u], axis = -1)
        self.graph = csr_matrix((np.concatenate((w, w)), (np.concatenate((u, v)), np.concatenate((v, u)))), shape = (len(self.pts), len(self.pts)))
        self._dist_cache: dict[int, np.ndarray] = {}

    def connected_components(self) -> list[int]:
        return sorted(np.bincount(connected_components(self.graph, directed = False)[1]).tolist(), reverse = True)

    def all_distances_to(self, goal_xyz: np.ndarray) -> np.ndarray:
        idx = int(self._tree.query(goal_xyz)[1])
        return self._dist_cache.setdefault(idx, dijkstra(self.graph, directed = False, indices = idx))

    def shortest_path(self, start_xyz: np.ndarray, goal_xyz: np.ndarray) -> float:
        return float(self.all_distances_to(goal_xyz)[int(self._tree.query(start_xyz)[1])])

_ORACLE_CACHE: dict[int, MultiStoryGeodesicOracle] = {}
get_geodesic_oracle = lambda lay: _ORACLE_CACHE.setdefault(id(lay), MultiStoryGeodesicOracle(lay))

# MuJoCo XML builders & 3-story environment

def _prepare_asimov_xml_root(offwidth: int = 1280, offheight: int = 720):
    asimov_xml = ensure_asimov_mjcf()
    meshes = (asimov_xml.parent.parent / 'meshes').resolve()
    root = ET.parse(str(asimov_xml)).getroot()
    wb, asset = root.find('worldbody'), root.find('asset')
    for parent, tags in ((wb, ('light', 'geom')), (asset, ('texture',)), (root, ('visual',))):
        for tag in tags:
            for el in list(parent.findall(tag)):
                parent.remove(el)
    for el in list(asset.findall('material')):
        if el.get('name') == 'groundplane':
            asset.remove(el)
        elif el.get('name') == 'visual_grey':
            el.attrib.update(rgba = '0.82 0.85 0.90 1.0', specular = '0.55', shininess = '0.65')
    for el in asset.findall('mesh'):
        if exists(f := el.get('file')) and not os.path.isabs(f):
            el.set('file', str((meshes / f).resolve()))
    if exists(opt := root.find('option')):
        opt.set('timestep', f'{PHYSICS_DT:.6f}')
    _configure_asimov_actuators(root)
    vis = ET.SubElement(root, 'visual')
    ET.SubElement(vis, 'headlight', diffuse = '0.26 0.26 0.26', ambient = '0.24 0.24 0.24', specular = '0.12 0.12 0.12')
    ET.SubElement(vis, 'rgba', haze = '0.10 0.12 0.16 1.0')
    ET.SubElement(vis, 'global', azimuth = '135', elevation = '-35', fovy = '45', offwidth = str(offwidth), offheight = str(offheight))
    ET.SubElement(vis, 'quality', shadowsize = '2048')
    ET.SubElement(asset, 'texture', type = 'skybox', builtin = 'gradient', rgb1 = '0.18 0.22 0.28', rgb2 = '0.09 0.11 0.15', width = '64', height = '64')
    return root, wb, asset

def _compile_xml(root: ET.Element) -> mujoco.MjModel:
    with tempfile.NamedTemporaryFile(mode = 'w', suffix = '.xml', delete = True) as f:
        f.write(ET.tostring(root, encoding = 'unicode'))
        f.flush()
        model = mujoco.MjModel.from_xml_path(f.name)
    model.opt.timestep = PHYSICS_DT
    return model

def build_ramp_training_model(ramp_len: float = 8.0) -> mujoco.MjModel:
    root, wb, asset = _prepare_asimov_xml_root(960, 720)
    ET.SubElement(asset, 'texture', name = 'grid_tex', type = '2d', builtin = 'checker', rgb1 = '0.26 0.30 0.36', rgb2 = '0.32 0.36 0.42', width = '256', height = '256')
    ET.SubElement(asset, 'material', name = 'flat_mat', texture = 'grid_tex', texrepeat = '12 6', specular = '0.1', shininess = '0.1')
    ET.SubElement(asset, 'material', name = 'ramp_mat', rgba = '0.84 0.48 0.24 1.0', specular = '0.15', shininess = '0.2')
    ET.SubElement(wb, 'light', pos = '4 -6 10', dir = '0 0.4 -1', directional = 'true', diffuse = '0.65 0.63 0.60', castshadow = 'false')
    for nm, pos, sz, mat in (('flat_lo', '-6 0 -0.1', '6.0 4.0 0.1', 'flat_mat'), ('ramp_slab', f'{0.5 * ramp_len:.4f} 0 -0.1', f'{0.5 * ramp_len:.4f} 4.0 0.1', 'ramp_mat'), ('flat_hi', f'{ramp_len + 6.0:.4f} 0 -0.1', '6.0 4.0 0.1', 'flat_mat')):
        ET.SubElement(wb, 'geom', name = nm, type = 'box', pos = pos, size = sz, material = mat, friction = '1.2 0.5 0.1', condim = '3', contype = '1', conaffinity = '1')
    return _compile_xml(root)

def _xml_box(parent, name, pos, size, rgba, *, quat = None, group = '0', solid = False):
    kw = dict(name = name, type = 'box', pos = pos, size = size, rgba = rgba, group = group, contype = '1' if solid else '0', conaffinity = '1' if solid else '0')
    if exists(quat): kw['quat'] = quat
    if solid: kw.update(friction = '1.2 0.5 0.1', condim = '3')
    return ET.SubElement(parent, 'geom', **kw)

def build_multistory_house_model(lay: MultiStoryWorldLayout, *, include_visual: bool = True, offwidth: int = 1280, offheight: int = 720):
    root, wb, asset = _prepare_asimov_xml_root(offwidth, offheight)
    ET.SubElement(asset, 'material', name = 'exterior_ground', rgba = '0.15 0.18 0.21 1.0', specular = '0.05', shininess = '0.1')
    for pos, d, diff in ((f'{lay.cx:.2f} {lay.cy + 8.:.2f} 12.', '0 -0.45 -1', '0.46 0.45 0.43'), (f'{lay.cx - 8.:.2f} {lay.cy - 6.:.2f} 10.', '0.35 0.30 -1', '0.24 0.25 0.28'), (f'{lay.cx + 8.:.2f} {lay.cy + 2.:.2f} 8.', '-0.30 -0.10 -1', '0.18 0.18 0.17')):
        ET.SubElement(wb, 'light', pos = pos, dir = d, directional = 'true', diffuse = diff, castshadow = 'false')
    if include_visual:
        ET.SubElement(wb, 'geom', name = 'backdrop_ground', type = 'plane', pos = f'{lay.cx:.2f} {lay.cy:.2f} -0.12', size = '0 0 0.05', material = 'exterior_ground', contype = '0', conaffinity = '0', group = '0')
    for nm, sz, rgba in (('goal_marker', '0.36 0.012', '1.0 0.80 0.10 0.95'), ('goal_beacon', '0.05 0.65', '1.0 0.82 0.14 0.62')):
        ET.SubElement(wb, 'geom', name = nm, type = 'cylinder', pos = '0 0 -10', size = sz, rgba = rgba, contype = '0', conaffinity = '0', group = '5')

    walk_body = ET.SubElement(wb, 'body', name = 'walkable_surfaces', pos = '0 0 0')
    for s in lay.surfaces:
        run, dz, ht = s.x1 - s.x0, s.z1 - s.z0, 0.5 * s.slab_t
        ang = math.atan2(dz, run)
        q_str = ' '.join(f'{v:.6f}' for v in pitch_quat_y(-ang))
        sz_str = f'{0.5 * math.hypot(run, dz):.5f} {0.5 * (s.y1 - s.y0):.5f} {ht:.5f}'
        pos_str = f'{0.5 * (s.x0 + s.x1) + ht * math.sin(ang):.5f} {0.5 * (s.y0 + s.y1):.5f} {0.5 * (s.z0 + s.z1) - ht * math.cos(ang):.5f}'
        _xml_box(walk_body, f'walk_{s.name}', pos_str, sz_str, '0.5 0.5 0.5 1.0', quat = q_str, group = '1', solid = True)
        if include_visual:
            _xml_box(walk_body, f'vis_{s.name}', pos_str, sz_str, ' '.join(f'{v:.3f}' for v in s.rgba), quat = q_str)
            if s.kind == 'ramp':
                cy = 0.5 * (s.y0 + s.y1)
                for k in range(1, 12):
                    fr = k / 12.0
                    _xml_box(walk_body, f'vis_{s.name}_st{k}', f'{s.x0 + fr * run - 0.004 * math.sin(ang):.4f} {cy:.4f} {s.z0 + fr * dz + 0.004 * math.cos(ang):.4f}', f'0.03 {0.44 * (s.y1 - s.y0):.4f} 0.003', '0.96 0.92 0.85 0.85', quat = q_str)

    obs_body, obs_names = ET.SubElement(wb, 'body', name = 'house_obstacles', pos = '0 0 0'), []
    for idx, b in enumerate(lay.obstacles):
        gn = f'obs_{idx}_{b.name}'
        obs_names.append(gn)
        pos_str, sz_str = f'{b.cx:.4f} {b.cy:.4f} {b.cz:.4f}', f'{b.hx:.4f} {b.hy:.4f} {b.hz:.4f}'
        ET.SubElement(obs_body, 'geom', name = gn, type = 'box', pos = pos_str, size = sz_str, rgba = '0.6 0.6 0.6 1.0', contype = '1', conaffinity = '1', group = '4')
        if include_visual:
            if b.kind == 'cutaway_wall':
                for f in range(NUM_FLOORS):
                    _xml_box(obs_body, f'vis_{b.name}_f{f}', f'{b.cx:.4f} {b.cy:.4f} {f * STORY_H - 0.04:.4f}', f'{b.hx:.4f} 0.06 0.05', '0.32 0.35 0.40 1.0')
            else:
                _xml_box(obs_body, f'vis_{gn}', pos_str, sz_str, ' '.join(f'{v:.3f}' for v in b.rgba))

    model = _compile_xml(root)
    home_qpos, home_ctrl = compute_asimov_home_pose(model)
    pelvis_bid = mj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'pelvis_link')
    robot_bodies = {pelvis_bid}
    while (added := {bid for bid in range(1, model.nbody) if bid not in robot_bodies and int(model.body_parentid[bid]) in robot_bodies}):
        robot_bodies |= added
    handles = dict(
        pelvis_bid = pelvis_bid, robot_bodies = robot_bodies,
        obs_gids = {mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in obs_names},
        joint_lo = model.jnt_range[1:1 + NUM_JOINTS, 0].copy(), joint_hi = model.jnt_range[1:1 + NUM_JOINTS, 1].copy(),
        goal_marker = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'goal_marker'),
        goal_beacon = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'goal_beacon'),
    )
    return model, handles, home_qpos, home_ctrl

class AsimovMultiStoryEnv:
    def __init__(self, skill_ckpt: str | Path = './skills/asimov_multistory/ramp_omni.pt', horizon: int = 460, seed: int = 0, *, num_houses: int = 1, house_spacing: float = 8.0, include_visual: bool = False, layout: MultiStoryWorldLayout | None = None):
        self.horizon, self.rng = int(horizon), np.random.default_rng(seed)
        self.layout = default(layout, build_multistory_layout(num_houses = num_houses, house_spacing = house_spacing))
        self.controller = RampSkillController(skill_ckpt)
        self.action_scale = self.controller.action_scale.copy()
        self.model, self.handles, self.home_qpos, self.home_ctrl = build_multistory_house_model(self.layout, include_visual = include_visual)
        self.pelvis_bid, self.obs_gids, self.robot_bodies = int(self.handles['pelvis_bid']), self.handles['obs_gids'], self.handles['robot_bodies']
        self.joint_lo, self.joint_hi = self.handles['joint_lo'], self.handles['joint_hi']
        self.data, self._vel_buf = mujoco.MjData(self.model), np.zeros(6, np.float64)
        self._ray_gid, self._ray_dist, self._multiray_has_normal = np.full(N_RAYS, -1, np.int32), np.full(N_RAYS, -1., np.float64), True
        self._view_opt = mujoco.MjvOption()
        self._view_opt.geomgroup[:] = [1, 0, 1, 0, 0, 1]
        self.step_count, self.kin = 0, {}

    def _extract_kin(self) -> dict:
        d = self.data
        g, ang_local, lin_b, yaw, cy, sy = _pelvis_kinematics(self.model, d, self.pelvis_bid, self._vel_buf)
        px, py, pz = (float(d.xpos[self.pelvis_bid, i]) for i in range(3))
        gz, n_s, _ = self.layout.surface_at(px, py, pz - ASIMOV_PELVIS_H_NOM)
        _, n_a, _ = self.layout.surface_at(px + 0.25 * cy, py + 0.25 * sy, pz - ASIMOV_PELVIS_H_NOM)
        gx, gxa = -float(n_s[0]) / max(float(n_s[2]), 1e-4), -float(n_a[0]) / max(float(n_a[2]), 1e-4)
        proprio = np.concatenate((g, ang_local, d.qpos[7:7 + NUM_JOINTS] - self.home_qpos[7:7 + NUM_JOINTS], d.qvel[6:6 + NUM_JOINTS])).astype(np.float32)
        return dict(
            x = px, y = py, z = gz, pelvis_z = pz, pelvis_rel_h = pz - gz, yaw = yaw, cy = cy, sy = sy,
            upright = float(-g[2]), ang_local = ang_local, lin_b = lin_b,
            slope_fwd = 0.5 * (gx + gxa) * cy, slope_lat = -gx * sy, proprio = proprio,
        )

    def _observe(self) -> tuple[np.ndarray, np.ndarray]:
        k, lay = self.kin, self.layout
        dirs = np.stack((k['cy'] * RAY_COS - k['sy'] * RAY_SIN, k['sy'] * RAY_COS + k['cy'] * RAY_SIN, np.zeros_like(RAY_COS)), axis = -1).ravel()
        best = np.full(N_RAYS, ASIMOV_LIDAR_MAX_RANGE, np.float64)
        for z_off in (0.36, 0.74):
            args = (self.model, self.data, np.array((k['x'], k['y'], k['z'] + z_off), np.float64), dirs, RAY_GROUPS_OBS, 1, self.pelvis_bid, self._ray_gid, self._ray_dist)
            try:
                mujoco.mj_multiRay(*args, *((None,) if self._multiray_has_normal else ()), N_RAYS, ASIMOV_LIDAR_MAX_RANGE)
            except TypeError:
                self._multiray_has_normal = False
                mujoco.mj_multiRay(*args, N_RAYS, ASIMOV_LIDAR_MAX_RANGE)
            np.minimum(best, np.where(self._ray_dist >= 0., self._ray_dist, ASIMOV_LIDAR_MAX_RANGE), out = best)
        lidar = np.clip((best - ASIMOV_ROBOT_RADIUS) / LIDAR_CLR_SCALE, 0., 1.).astype(np.float32)
        pose = np.array((k['x'], k['y'], k['z'], k['cy'], k['sy']), np.float32)
        onboard = np.array((
            (k['x'] - lay.cx) / lay.half_w, (k['y'] - lay.cy) / lay.half_h, (k['z'] - lay.cz) / lay.half_z,
            k['cy'], k['sy'], k['lin_b'][0] / 0.80, k['lin_b'][1] / 0.50, k['lin_b'][2] / 0.30,
            float(k['ang_local'][2]) / 1.40, k['upright'], k['pelvis_rel_h'] / ASIMOV_PELVIS_H_NOM,
            k['slope_fwd'] / RAMP_SLOPE_SCALE, k['slope_lat'] / RAMP_SLOPE_SCALE,
        ), np.float32)
        return np.concatenate((onboard, lidar)).astype(np.float32), pose

    def sample_route_pair(self, rng: np.random.Generator | None = None, start_room: str | None = None, allow_ramp_start: bool = False):
        r, lay = default(rng, self.rng), self.layout
        all_r, non_h = list(lay.rooms), [rn for rn in lay.rooms if not lay.rooms[rn].is_hall]
        if allow_ramp_start and not exists(start_room) and len(lay.ramp_free_points) > 0 and r.random() < 0.18:
            s_xyz, gr = lay.ramp_free_points[int(r.integers(0, len(lay.ramp_free_points)))].copy(), non_h[int(r.integers(0, len(non_h)))]
            return lay.room_of(*s_xyz), s_xyz, gr, lay.sample_point_in_room(gr, r)
        sr = start_room if (exists(start_room) and start_room in lay.rooms) else (non_h[int(r.integers(0, len(non_h)))] if r.random() < 0.78 else all_r[int(r.integers(0, len(all_r)))])
        sf, u = lay.rooms[sr].floor, float(r.random())
        cand = ([rn for rn in non_h if abs(lay.rooms[rn].floor - sf) >= 2] or [rn for rn in non_h if lay.rooms[rn].floor != sf]) if u < 0.45 else ([rn for rn in non_h if abs(lay.rooms[rn].floor - sf) == 1] if u < 0.80 else [rn for rn in all_r if rn != sr and lay.rooms[rn].floor == sf])
        pool = cand or [rn for rn in all_r if rn != sr]
        gr = pool[int(r.integers(0, len(pool)))]
        return sr, lay.sample_point_in_room(sr, r), gr, lay.sample_point_in_room(gr, r)

    def reset(self, start_xyz = None, start_yaw: float | None = None, goal_xyz = None, *, allow_ramp_start: bool = False):
        sample_s, sample_g = (start_xyz, goal_xyz) if (exists(start_xyz) and exists(goal_xyz)) else self.sample_route_pair(allow_ramp_start = allow_ramp_start)[1::2]
        s_xyz, g_xyz = np.asarray(default(start_xyz, sample_s), np.float64), np.asarray(default(goal_xyz, sample_g), np.float32)
        gz, n_s, sidx = self.layout.surface_at(float(s_xyz[0]), float(s_xyz[1]), float(s_xyz[2]))
        s_yaw = float(start_yaw) if exists(start_yaw) else (((0. if self.rng.random() < 0.5 else math.pi) + float(self.rng.uniform(-0.25, 0.25))) if (sidx >= 0 and self.layout.surfaces[sidx].kind == 'ramp') else float(self.rng.uniform(-math.pi, math.pi)))
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:len(self.home_qpos)] = self.home_qpos
        self.data.qpos[0:3] = (float(s_xyz[0]), float(s_xyz[1]), float(self.home_qpos[2]) + gz + 0.01 + 0.025 * abs(float(n_s[0]) / max(float(n_s[2]), 1e-4)))
        self.data.qpos[3:7], self.data.qvel[:], self.data.ctrl[:] = yaw_quat(s_yaw), 0., self.home_ctrl
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset()
        self.step_count, self.kin = 0, self._extract_kin()
        return (*self._observe(), g_xyz)

    def step(self, action_cmd: np.ndarray, *, fail_on_collision: bool = True, on_substep_fn = None):
        act, fell, hit_obs, bid = np.clip(np.asarray(action_cmd, np.float32), -1., 1.), False, False, self.model.geom_bodyid
        for sub in range(LOW_STEPS_PER_HIGH):
            self.data.ctrl[:] = np.clip(self.home_ctrl + self.action_scale * self.controller.step(self.kin['proprio'], act, slope_fwd = self.kin['slope_fwd']).astype(np.float64), self.joint_lo, self.joint_hi)
            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(self.model, self.data)
                if any((int(c.geom1) in self.obs_gids and int(bid[int(c.geom2)]) in self.robot_bodies) or (int(c.geom2) in self.obs_gids and int(bid[int(c.geom1)]) in self.robot_bodies) for c in self.data.contact[:self.data.ncon]):
                    hit_obs = True
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                fell = True
                break
            self.kin = self._extract_kin()
            if exists(on_substep_fn): on_substep_fn(sub, self.kin, self.controller.active_label)
            if self.kin['upright'] < MIN_UPRIGHT or self.kin['pelvis_rel_h'] < MIN_PELVIS_REL_H or self.kin['pelvis_z'] < -0.2:
                fell = True
                break
            if hit_obs and fail_on_collision: break
        self.step_count += 1
        return (*self._observe(), fell, (self.step_count >= self.horizon) and not (fell or (hit_obs and fail_on_collision)), hit_obs, self.controller.active_label)

# stage 1: level-1 SuperMimic ramp locomotion skill

class AsimovRampSkillEnvs:
    def __init__(self, num_envs: int = 32, horizon: int = 380, ramp_len: float = 8.0, seed: int = 0, reset_noise_scale: float = 1.0, phys_dr: float = 0.7):
        self.num_envs, self.horizon, self.ramp_len, self.reset_noise_scale = num_envs, horizon, float(ramp_len), float(reset_noise_scale)
        self.action_scale, self.cur_max_slope_deg, self.cur_dr_scale = np.asarray(OMNI_ACTION_SCALE, np.float64), 10.0, 0.0
        self.models = [build_ramp_training_model(ramp_len) for _ in range(num_envs)]
        m0 = self.models[0]
        self.phys_dr = PhysicsDR(m0) if phys_dr > 0. else None
        gid = lambda nm: mj_id(m0, mujoco.mjtObj.mjOBJ_GEOM, nm)
        self.g_flat_lo, self.g_ramp, self.g_flat_hi = gid('flat_lo'), gid('ramp_slab'), gid('flat_hi')
        self.ground_gids = frozenset((self.g_flat_lo, self.g_ramp, self.g_flat_hi))
        self.foot_geoms = np.array([[gid(f'{s}_foot{k}_collision') for k in (1, 2, 3, 4)] for s in FEET], np.int64)
        self.foot_geom_sets = [frozenset(int(g) for g in row) for row in self.foot_geoms]
        self.all_foot_geoms = self.foot_geom_sets[0] | self.foot_geom_sets[1]
        self.foot_rads, self.foot_bodies = m0.geom_size[self.foot_geoms, 0].copy(), np.array([int(m0.geom_bodyid[row[0]]) for row in self.foot_geoms], np.int64)
        self.joint_names = tuple(mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_JOINT, i + 1) for i in range(NUM_JOINTS))
        self.joint_lo, self.joint_hi = m0.jnt_range[1:, 0].copy(), m0.jnt_range[1:, 1].copy()
        self.home_qpos, self.home_ctrl = compute_asimov_home_pose(m0)
        self.datas, self.rngs = [mujoco.MjData(m) for m in self.models], [np.random.default_rng(seed + i) for i in range(num_envs)]
        self.slope_rad, self.env_modes, self.steps = np.zeros(num_envs), np.zeros(num_envs, np.int64), np.zeros(num_envs, np.int64)
        self.dr_ctx, self.states, self.contacts, self.sim_contexts, self.slopes_body = (np.zeros((num_envs, d), np.float32) for d in (4, DIM_STATE, NUM_FEET, DIM_RAMP_CTX, 2))
        self._vel_buf = np.zeros(6, np.float64)
        for i in range(num_envs): self.reset_one(i)

    def _ground_z_and_grade(self, i: int, x: float) -> tuple[float, float, np.ndarray]:
        rad, L = self.slope_rad[i], self.ramp_len
        if x <= 0.0 or abs(rad) < 1e-6: return 0.0, 0.0, WORLD_UP
        if x >= L: return L * math.tan(rad), 0.0, WORLD_UP
        g = math.tan(rad)
        return x * g, g, np.array([-math.sin(rad), 0.0, math.cos(rad)], np.float64)

    def _scan_contacts(self, d: mujoco.MjData) -> tuple[np.ndarray, bool]:
        c, bad = np.zeros(NUM_FEET, np.float32), False
        for con in d.contact[:d.ncon]:
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self.ground_gids) == (g2 in self.ground_gids): continue
            other = g2 if g1 in self.ground_gids else g1
            if other in self.foot_geom_sets[0]: c[0] = 1.0
            elif other in self.foot_geom_sets[1]: c[1] = 1.0
            elif other not in self.all_foot_geoms: bad = True
        return c, bad

    def _extract_state(self, i: int):
        m, d = self.models[i], self.datas[i]
        g, ang_local, lin_h, _, cy, sy = _pelvis_kinematics(m, d, PELVIS_BODY, self._vel_buf)
        px = float(d.xpos[PELVIS_BODY, 0])
        gz_p, grade_p, _ = self._ground_z_and_grade(i, px)
        pelvis_rel_h = float(d.xpos[PELVIS_BODY, 2]) - gz_p
        slope_fwd, slope_lat, slope_ahead = grade_p * cy, -grade_p * sy, self._ground_z_and_grade(i, px + 0.25 * cy)[1] * cy
        foot_min_z, foot_flat, foot_vxy = np.empty(NUM_FEET), np.empty(NUM_FEET), np.empty(4)
        for fi in range(NUM_FEET):
            foot_min_z[fi] = min(float(d.geom_xpos[int(self.foot_geoms[fi, k]), 2]) - float(self.foot_rads[fi, k]) - self._ground_z_and_grade(i, float(d.geom_xpos[int(self.foot_geoms[fi, k]), 0]))[0] for k in range(4))
            fbid = int(self.foot_bodies[fi])
            foot_flat[fi] = clamp(np.dot(d.xmat[fbid].reshape(3, 3)[:, 2], self._ground_z_and_grade(i, float(d.xpos[fbid, 0]))[2]), 0., 1.)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, fbid, self._vel_buf, 0)
            foot_vxy[2 * fi : 2 * fi + 2] = (cy * self._vel_buf[3] + sy * self._vel_buf[4], -sy * self._vel_buf[3] + cy * self._vel_buf[4])
        state = np.concatenate((g, ang_local, d.qpos[7:] - self.home_qpos[7:], d.qvel[6:], lin_h, [pelvis_rel_h], foot_min_z, foot_flat, foot_vxy)).astype(np.float32)
        return state, float(-g[2]), pelvis_rel_h, np.array((*self.dr_ctx[i], slope_fwd / RAMP_SLOPE_SCALE, slope_lat / RAMP_SLOPE_SCALE, slope_ahead / RAMP_SLOPE_SCALE), np.float32), np.array((0.5 * (slope_fwd + slope_ahead), slope_lat), np.float32)

    def reset_one(self, i: int, *, clean: bool = False, fixed_spec: tuple[float, float, float] | None = None):
        m, d, rng, L, ht = self.models[i], self.datas[i], self.rngs[i], self.ramp_len, 0.10
        self.dr_ctx[i] = self.phys_dr.apply(m, d, rng, 0. if clean else self.cur_dr_scale) if exists(self.phys_dr) else 0.0
        if exists(fixed_spec):
            slope_deg, sx, syaw = fixed_spec
            self.env_modes[i] = 0 if abs(slope_deg) < 0.5 else (1 if math.cos(syaw) >= 0 else 2)
        elif (u := float(rng.random())) < 0.22:
            slope_deg, sx, syaw, self.env_modes[i] = 0.0, float(rng.uniform(-3., 2.)), float(rng.uniform(-math.pi, math.pi)), 0
        else:
            up = u < 0.62
            slope_deg = float(rng.uniform(max(5.0, self.cur_max_slope_deg - 6.0), self.cur_max_slope_deg))
            sx = float(rng.uniform(-1.2, 0.2) if rng.random() < 0.40 else rng.uniform(0.2, L - 1.5)) if up else float(rng.uniform(L - 0.2, L + 1.2) if rng.random() < 0.40 else rng.uniform(1.5, L - 0.2))
            syaw, self.env_modes[i] = (0.0 if up else math.pi) + float(rng.uniform(-0.32, 0.32)), (1 if up else 2)
        rad = math.radians(slope_deg)
        self.slope_rad[i], dz = rad, L * math.tan(rad)
        m.geom_pos[self.g_flat_lo], m.geom_quat[self.g_flat_lo], m.geom_size[self.g_flat_lo] = (-6., 0., -ht), (1., 0., 0., 0.), (6., 4., ht)
        m.geom_pos[self.g_ramp], m.geom_quat[self.g_ramp], m.geom_size[self.g_ramp] = (0.5 * L + ht * math.sin(rad), 0., 0.5 * dz - ht * math.cos(rad)), pitch_quat_y(-rad), (0.5 * L / math.cos(rad), 4., ht)
        m.geom_pos[self.g_flat_hi], m.geom_quat[self.g_flat_hi], m.geom_size[self.g_flat_hi] = (L + 6., 0., dz - ht), (1., 0., 0., 0.), (6., 4., ht)
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
        gz, grade, _ = self._ground_z_and_grade(i, sx)
        d.qpos[:], d.qvel[:], d.ctrl[:] = self.home_qpos, 0., self.home_ctrl
        d.qpos[0:3], d.qpos[3:7] = (sx, 0.0, float(self.home_qpos[2]) + gz + 0.015 + 0.025 * abs(grade)), yaw_quat(syaw)
        if (s := 0. if clean else self.reset_noise_scale) > 0.:
            d.qpos[7:] = np.clip(d.qpos[7:] + s * rng.uniform(-0.04, 0.04, size = NUM_JOINTS), self.joint_lo, self.joint_hi)
            d.qvel[:] = s * rng.uniform(-0.08, 0.08, size = m.nv)
        mujoco.mj_forward(m, d)
        self.steps[i] = 0
        self.states[i], _, _, self.sim_contexts[i], self.slopes_body[i] = self._extract_state(i)
        self.contacts[i], _ = self._scan_contacts(d)

    def step(self, actions: np.ndarray, *, auto_reset: bool = True):
        a = np.clip(np.asarray(actions, np.float64), -1., 1.)
        ns, nc, nctx, nsl = (np.empty_like(x) for x in (self.states, self.contacts, self.sim_contexts, self.slopes_body))
        terms, truncs = np.zeros(self.num_envs, bool), np.zeros(self.num_envs, bool)
        for i, d in enumerate(self.datas):
            d.ctrl[:] = np.clip(self.home_ctrl + self.action_scale * a[i], self.joint_lo, self.joint_hi)
            mujoco.mj_step(self.models[i], d, nstep = N_SUBSTEPS)
            self.steps[i] += 1
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                ns[i], nc[i], nctx[i], nsl[i], terms[i] = self.states[i], 0., self.sim_contexts[i], self.slopes_body[i], True
            else:
                ns[i], upright, rel_h, nctx[i], nsl[i] = self._extract_state(i)
                nc[i], bad = self._scan_contacts(d)
                terms[i] = (upright < 0.48) or (rel_h < 0.35) or bad
                truncs[i] = ((self.steps[i] >= self.horizon) or abs(float(d.qpos[1])) > 3.6 or not (-10.5 <= float(d.qpos[0]) <= self.ramp_len + 10.5)) and not terms[i]
            if auto_reset and (terms[i] or truncs[i]): self.reset_one(i)
            else: self.states[i], self.contacts[i], self.sim_contexts[i], self.slopes_body[i] = ns[i], nc[i], nctx[i], nsl[i]
        return ns, nc, nctx, nsl, terms, truncs

def sample_ramp_commands(modes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((len(modes), DIM_CMD), np.float32)
    if (flat := modes == 0).any():
        out[flat] = sample_omni_commands(int(flat.sum()), torch.device('cpu'), cmd_mix = 1.0).numpy()
    for i in np.flatnonzero(~flat):
        if (u := float(rng.random())) < 0.82:
            out[i] = project_omni_cmd(float(rng.uniform(0.55, 0.80)), float(rng.uniform(-0.08, 0.08)) if rng.random() < 0.15 else 0.0, float(rng.uniform(-0.30, 0.30)) if rng.random() < 0.30 else 0.0)
        elif u >= 0.91:
            out[i] = project_omni_cmd(float(rng.uniform(0.25, 0.60)), float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.75, 0.75)))
    return out

asimov_ramp_termination = lambda s, _ = None: (1. - (1. - torch.sigmoid((0.58 - (-s[..., 2])) * 16.)) * (1. - torch.sigmoid((0.40 - s[..., 59]) * 25.))).clamp(0., 1.)
scale_ramp_cmd = lambda cmd, slope_lead = None, dim_cmd = DIM_RAMP_CMD: scale_cmd(cmd) if dim_cmd == 3 else cat((scale_cmd(cmd), rearrange(default(slope_lead, cmd.new_zeros(cmd.shape[:-1])) / RAMP_SLOPE_SCALE, '... -> ... 1')), dim = -1)

class AsimovRampReward(Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('leg_stds', as_tensor(OMNI_POSE_STDS[LEG_MASK] * 1.35, dtype = torch.float32))
        self.register_buffer('upper_stds', as_tensor(OMNI_POSE_STDS[~LEG_MASK], dtype = torch.float32))
        self.register_buffer('leg_idx', as_tensor(np.flatnonzero(LEG_MASK), dtype = torch.long))
        self.register_buffer('upper_idx', as_tensor(np.flatnonzero(~LEG_MASK), dtype = torch.long))

    def forward(self, next_states: Tensor, references: Tensor, *, actions = None, past_actions = None, **_) -> Tensor:
        ang, q_rel, dq = next_states[..., 3:6], next_states[..., 6:31], next_states[..., 31:56]
        vx, vy, vz, pelvis_h = next_states[..., 56], next_states[..., 57], next_states[..., 58], next_states[..., 59]
        foot_min_z, foot_flat = next_states[..., 60:62], next_states[..., 62:64].clamp(0., 1.)
        foot_vxy = rearrange(next_states[..., 64:68], '... (f xy) -> ... f xy', f = 2)
        upright = (-next_states[..., 2]).clamp(-1., 1.)
        ref = rearrange(references, 'b d -> b 1 d') if references.ndim == 2 else references
        cmd_x, cmd_y, cmd_w, slope_f, slope_l = (ref[..., i] for i in range(5))

        stand = torch.sigmoid((upright - 0.80) * 15.) * torch.sigmoid((pelvis_h - 0.46) * 30.)
        moving = (((cmd_x / VX_MAX).square() + (cmd_y / VY_MAX).square() + 1e-8).sqrt() / 0.14 + cmd_w.abs() / 0.22).clamp(0., 1.)
        still = 1. - moving

        def track(val, tgt, gt, ss, sig, we, wt, ts, werr, wz, pad):
            gate, err = (tgt.abs() / gt).clamp(0., 1.), (val - tgt).square()
            return gate * (we * (torch.exp(-err / sig) - torch.exp(-tgt.square() / sig)) + wt * torch.tanh(torch.minimum(val * torch.tanh(tgt / ss), tgt.abs() + pad) / ts) - werr * err) - (1. - gate) * wz * val.square()

        up_f, sl_m = F.relu(slope_f / 0.21).clamp(0., 1.3), (slope_f.abs() / 0.21).clamp(0., 1.3)
        r_vx = (1.0 + 1.4 * up_f) * track(vx, cmd_x, 0.14, 0.08, 0.18, 9.0, 4.2, 0.65, 2.4, 3.2, 0.05)
        r_vy = track(vy, cmd_y, 0.12, 0.06, 0.14, 7.5, 3.0, 0.42, 2.2, 9.0, 0.05)
        r_w = track(ang[..., 2], cmd_w, 0.18, 0.12, 0.32, 6.5, 2.8, 1.10, 2.2, 7.5, 0.08)
        vxy_sq = vx.square() + vy.square()
        r_vel = stand * (moving * (r_vx + r_vy + r_w) + still * (5.0 * torch.exp(-vxy_sq / 0.025) + 3.0 * torch.exp(-ang[..., 2].square() / 0.10) - 4.5 * vxy_sq - 1.5 * ang[..., 2].square()))

        lean_err = (next_states[..., 0] - 0.45 * F.relu(slope_f)).square() + next_states[..., 1].square()
        leg_pen = reduce((q_rel.index_select(-1, self.leg_idx) / self.leg_stds).square(), '... d -> ...', 'mean')
        upper_pen = reduce((q_rel.index_select(-1, self.upper_idx) / self.upper_stds).square(), '... d -> ...', 'mean')
        r_stab = -1.4 * (vz - (vx * slope_f + vy * slope_l)).square() - 0.14 * (ang[..., 0].square() + ang[..., 1].square()) - (0.30 + 0.36 * still) * (1.0 - 0.45 * up_f.clamp(0., 1.)) * leg_pen - 0.60 * upper_pen
        r_alive = 0.9 * stand - 5.0 * lean_err - 8.0 * (F.relu(-next_states[..., 0]) * up_f).square() - 18.0 * F.relu(0.54 - pelvis_h).square() - 3.5 * asimov_ramp_termination(next_states)

        v_req = (cmd_x.square() + cmd_y.square() + 1e-6).sqrt()
        speed_gate = 0.35 + 0.65 * ((F.relu(vx * cmd_x + vy * cmd_y) / v_req.clamp(min = 0.08) + 0.28 * F.relu(ang[..., 2] * cmd_w) / cmd_w.abs().clamp(min = 0.20)) / (v_req + 0.28 * cmd_w.abs()).clamp(min = 0.12)).clamp(0., 1.)
        clear = (foot_min_z / CLEAR_H).clamp(0., 1.)
        sustained = rearrange(F.avg_pool1d(rearrange(clear * (1. - clear.flip(-1)), 'b t f -> b f t'), 9, stride = 1, padding = 4), 'b f t -> b t f')
        lr_mean = reduce(clear, 'b t f -> b 1 f', 'mean')
        r_stride = stand * moving * speed_gate * (5.0 * reduce(sustained, '... f -> ...', 'sum') + 4.0 * reduce(lr_mean, '... f -> ...', 'min') - 2.4 * (lr_mean[..., 0] - lr_mean[..., 1]).square())
        r_feet = -(0.45 + 2.15 * torch.exp(-(sl_m / 0.60).square())) * reduce(1. - foot_flat, '... f -> ...', 'sum') - 3.0 * clear[..., 0] * clear[..., 1] - 1.1 * einsum(1. - clear, einsum(foot_vxy, foot_vxy, '... f xy, ... f xy -> ... f'), '... f, ... f -> ...') - 2.4 * still * reduce(clear, '... f -> ...', 'sum')
        r_smooth = -(0.015 + 0.025 * still) * reduce(dq.square(), '... d -> ...', 'mean')
        if exists(actions):
            pad_prev = past_actions[:, -2:] if (exists(past_actions) and past_actions.shape[1] >= 2) else repeat(actions[:, :1], 'b 1 d -> b 2 d')
            a_seq = cat((pad_prev, actions), dim = 1)
            r_smooth = r_smooth - 2.6 * reduce((a_seq[:, 2:] - a_seq[:, 1:-1]).square(), '... d -> ...', 'mean') - 1.6 * reduce((a_seq[:, 2:] - 2. * a_seq[:, 1:-1] + a_seq[:, :-2]).square(), '... d -> ...', 'mean') - 0.025 * reduce(actions.square(), '... d -> ...', 'mean')
        return (r_vel + r_alive + r_stab + r_stride + r_feet + r_smooth) * 0.25

def _warm_start_from_omni(ck: dict, actor: Module, world_model: Module, critic: Module, contact_head: Module, supermimic: SuperMimic):
    for key, mod, rules in (
        ('actor', actor, {'cmd_enc.layers.0.0.weight': (3, 4, ((slice(0, 3), slice(0, 3)),))}),
        ('world_model', world_model, {'transition_mlp.layers.0.0.weight': (97, 100, ((slice(0, 97), slice(0, 97)),))}),
        ('critic', critic, {'net.layers.0.0.weight': (75, 79, ((slice(0, 68), slice(0, 68)), (slice(68, 71), slice(68, 71)), (slice(72, 76), slice(71, 75))))}),
    ):
        if not exists(ck.get(key)): continue
        dst = mod.state_dict()
        for k, v in ck[key].items():
            if k in dst and dst[k].shape == v.shape: dst[k].copy_(v)
            elif k in rules and v.shape[1] == rules[k][0] and dst[k].shape[1] == rules[k][1]:
                dst[k].zero_()
                for d_sl, s_sl in rules[k][2]: dst[k][:, d_sl].copy_(v[:, s_sl])
        mod.load_state_dict(dst)
    if exists(ck.get('contact_head')): contact_head.load_state_dict(ck['contact_head'])
    supermimic.obs_normalizer.load_state_dict(ck['obs_normalizer'])
    supermimic.ema_critic.copy_params_from_model_to_ema()

@torch.no_grad()
def evaluate_ramp_skill(actor: AsimovSkillActor, obs_normalizer, device: torch.device, *, horizon: int = 750) -> dict:
    specs = ((12., -1., 0., (0.72, 0., 0.)), (12., 9., math.pi, (0.72, 0., 0.)), (14., -1., 0., (0.70, 0., 0.)), (14., 9., math.pi, (0.70, 0., 0.)), (0., -1., 0., (0.74, 0., 0.)), (0., 0., 0., (0., 0.40, 0.)))
    n = len(specs)
    envs = AsimovRampSkillEnvs(num_envs = n, horizon = horizon, ramp_len = RAMP_RUN, seed = 88_000, reset_noise_scale = 0., phys_dr = 0.)
    for i, sp in enumerate(specs): envs.reset_one(i, clean = True, fixed_spec = sp[:3])
    deployer = AsimovSkillDeployer(actor, obs_normalizer, n, device)
    alive, surv, reached, vx_logs = np.ones(n, bool), np.zeros(n, np.int64), np.zeros(4, bool), [[] for _ in range(n)]
    with temp_eval(actor):
        for t in range(horizon):
            if not alive.any(): break
            cmds = np.array([sp[3] for sp in specs], np.float32)
            for ri in range(4): cmds[ri, 2] = clamp(1.4 * wrap_ang(specs[ri][2] - quat_yaw(envs.datas[ri].qpos[3:7])), -0.75, 0.75)
            next_st, _, _, _, term, trunc = envs.step(deployer(as_tensor(envs.states, device = device), scale_ramp_cmd(as_tensor(cmds, device = device), as_tensor(envs.slopes_body[:, 0], device = device), dim_cmd = actor.dim_cmd)).cpu().numpy(), auto_reset = False)
            surv[alive] += 1
            if t >= 40:
                for i in np.flatnonzero(alive): vx_logs[i].append(float(next_st[i, 56]))
            for ri in range(4):
                if alive[ri] and ((ri % 2 == 0 and float(envs.datas[ri].qpos[0]) >= RAMP_RUN + 0.3) or (ri % 2 == 1 and float(envs.datas[ri].qpos[0]) <= -0.3)):
                    reached[ri] = True
            alive &= ~(term | trunc)
    m = lambda xs: round(float(np.mean(xs)), 3) if xs else 0.
    return dict(surv = float(surv.mean() / horizon), up12_ok = bool(reached[0]), dn12_ok = bool(reached[1]), up14_ok = bool(reached[2]), dn14_ok = bool(reached[3]), vx_up12 = m(vx_logs[0]), vx_dn12 = m(vx_logs[1]), vx_flat = m(vx_logs[4]))

def train_ramp_skill(
    init_from: str = './skills/asimov/omni.pt', out_dir: str = './skills/asimov_multistory', seed: int = 42,
    num_iterations: int = 160, num_envs: int = 32, horizon: int = 360, wm_horizon: int = 16, imag_horizon: int = 32,
    batch_size: int = 384, warmup_steps: int = 240, collect_steps: int = 32, wm_updates: int = 16,
    actor_lr: float = 1.2e-4, phys_dr: float = 0.5, eval_every: int = 15, device: str | None = None,
):
    """Train Level-1 SuperMimic WM-BPTT + AnticipatoryContactHead ±14 deg ramp + omni skill."""
    dev, rng = select_device(device), _seed_all(seed)
    ckpt_file = Path(out_dir) / 'ramp_omni.pt'
    ckpt_file.parent.mkdir(parents = True, exist_ok = True)

    envs = AsimovRampSkillEnvs(num_envs = num_envs, horizon = horizon, ramp_len = RAMP_RUN, seed = seed, phys_dr = phys_dr)
    obs_w, act_w, dim_h = 6, 3, 384
    actor = AsimovSkillActor(obs_window = obs_w, action_window = act_w, dim_hidden = dim_h, dim_cmd = DIM_RAMP_CMD).to(dev)
    ema_actor = EMA(actor, beta = 0.98, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)
    world_model = WorldModel(
        dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = DIM_RAMP_CTX,
        dim_hiddens = (512, 512, 512), activation = SiLU(), normed_mlp = True, pred_residual_state = True,
        pred_terminal = False, pred_reward = False, num_contacts = NUM_FEET, contact_loss_weight = 0.1,
        rollout_loss_decay = 0.95, state_noise_scale = 0.01, state_normalizer = True,
    ).to(dev)
    critic = Critic(dim_state = DIM_STATE, dim_goal = DIM_RAMP_CMD, dim_sim_context = DIM_RAMP_CTX, dim_hiddens = (256, 256), activation = SiLU(), normed_mlp = True, state_normalizer = world_model.state_normalizer).to(dev)
    reward_fn = AsimovRampReward().to(dev)
    supermimic = SuperMimic(
        actor = actor, world_model = world_model, critic = critic, use_ema_critic = True, critic_ema_decay = 0.99,
        state_to_obs = lambda s, _: s[..., :DIM_PROPRIO], obs_history = actor.obs_history, action_history = actor.action_history,
        obs_normalizer = True, reward_fn = reward_fn, termination_fn = asimov_ramp_termination,
        discount_factor = 0.99, observation_noise_scale = 0.015, use_median_grad_clip = True, risk_aversion = 0.4,
    ).to(dev)
    contact_head = AnticipatoryContactHead.from_supermimic(supermimic, NUM_FEET, num_bins = 4, bin_width = 5, bin_mode = 'any', first_contact = True, num_feet = NUM_FEET).to(dev)

    if (warm_started := exists(init_from) and Path(init_from).exists()):
        _warm_start_from_omni(torch.load(init_from, map_location = dev, weights_only = False), actor, world_model, critic, contact_head, supermimic)
        ema_actor.ema_model.load_state_dict(actor.state_dict())
        if hasattr(ema_actor, 'initted'):
            ema_actor.initted.fill_(True)

    policy_config = dict(
        skill = 'ramp_omni', dim_cmd = DIM_RAMP_CMD, obs_window = obs_w, action_window = act_w, dim_hidden = dim_h,
        dim_cmd_emb = actor.dim_cmd_emb, dim_proprio = DIM_PROPRIO, dim_action = NUM_JOINTS, control_hz = CONTROL_HZ,
        vx_min = VX_MIN, vx_max = VX_MAX, vy_max = VY_MAX, w_max = W_MAX, slope_scale = RAMP_SLOPE_SCALE,
        joint_names = envs.joint_names, home_qpos = envs.home_qpos.tolist(), home_ctrl = envs.home_ctrl.tolist(), action_scale = OMNI_ACTION_SCALE.tolist(),
    )
    buffer = StreamReplayBuffer(num_streams = num_envs, capacity = 240_000, fields = dict(state = ('float', DIM_STATE), action = ('float', NUM_JOINTS), next_state = ('float', DIM_STATE), contacts = ('float', NUM_FEET), cmd = ('float', DIM_CMD), sim_context = ('float', DIM_RAMP_CTX), slopes = ('float', 2), terminal = 'float', is_real = ('bool', (), False)))
    real_only, recent_mix = dict(is_real = True), [(0.55, dict(max_age = 55_000)), (0.45, dict())]
    wm_kwargs = dict(batch_size = batch_size, horizon = wm_horizon, fields = ('state', 'action', 'next_state', 'contacts', 'sim_context'), sample_kwargs = dict(mixture = recent_mix))

    wm_trainer = WorldModelTrainer(world_model, lr = 5e-4, weight_decay = 1e-2, lr_end = 5e-5, total_steps = 240 + num_iterations * wm_updates)
    actor_opt = AdamW(actor.parameters(), lr = actor_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
    critic_opt, contact_opt = AdamW(critic.parameters(), lr = 3e-4, weight_decay = 1e-5), AdamW(contact_head.parameters(), lr = 3e-4, weight_decay = 0.)
    deploy, seed_h, real_h = AsimovSkillDeployer(actor, supermimic.obs_normalizer, num_envs, dev, noise = 0.14), max(obs_w, act_w + 1), min(24, max(wm_horizon, imag_horizon))
    env_cmds, cmd_timers, best_score = sample_ramp_commands(envs.env_modes, rng), rng.integers(45, 95, size = num_envs), -float('inf')

    def collect(n_steps: int, noise: float):
        deploy.noise, zero_act = noise, np.zeros(NUM_JOINTS, np.float32)
        with temp_eval(actor), torch.no_grad():
            for _ in range(n_steps):
                cur_s, cur_ctx, cur_sl = envs.states.copy(), envs.sim_contexts.copy(), envs.slopes_body.copy()
                if not warm_started: supermimic.obs_normalizer.init_stats(as_tensor(cur_s[:, :DIM_PROPRIO], device = dev))
                act_np = deploy(as_tensor(cur_s, device = dev), scale_ramp_cmd(as_tensor(env_cmds, device = dev), as_tensor(cur_sl[:, 0], device = dev))).cpu().numpy()
                next_s, next_c, _, _, term, trunc = envs.step(act_np, auto_reset = True)
                done = term | trunc
                for i in range(num_envs):
                    buffer.store_step(i, state = cur_s[i], action = act_np[i], next_state = next_s[i], contacts = next_c[i], cmd = env_cmds[i], sim_context = cur_ctx[i], slopes = cur_sl[i], terminal = float(term[i]), is_real = True)
                    for _ in range((wm_horizon - 1) if term[i] else 0):
                        buffer.store_step(i, state = next_s[i], action = zero_act, next_state = next_s[i], contacts = next_c[i], cmd = env_cmds[i], sim_context = cur_ctx[i], slopes = cur_sl[i], terminal = 1., is_real = False)
                    cmd_timers[i] -= 1
                    if done[i] or cmd_timers[i] <= 0:
                        if done[i]: buffer.end_episode(i)
                        env_cmds[i], cmd_timers[i] = sample_ramp_commands(envs.env_modes[i:i + 1], rng)[0], int(rng.integers(45, 95))
                if done.any(): deploy.reset(as_tensor(done, device = dev))

    save_ckpt = lambda eval_actor, **extra: torch.save(dict(actor = eval_actor.state_dict(), obs_normalizer = supermimic.obs_normalizer.state_dict(), critic = critic.state_dict(), contact_head = contact_head.state_dict(), world_model = world_model.state_dict(), state_normalizer = world_model.state_normalizer.state_dict(), config = policy_config, **extra), ckpt_file)

    def step_real_critic():
        rb = buffer.sample(batch_size, horizon = real_h, max_age = 30_000, fallback_on_empty = True, to_named_tuple = ('state', 'action', 'next_state', 'terminal', 'cmd', 'sim_context', 'slopes'), device = dev)
        with torch.no_grad(): r_rews = reward_fn(rb.next_state, cat((rb.cmd, rb.slopes), dim = -1), actions = rb.action)
        g_seq = scale_ramp_cmd(cat((rb.cmd, rb.cmd[:, -1:]), dim = 1), cat((rb.slopes[..., 0], rb.slopes[:, -1:, 0]), dim = 1))
        step_opt(critic_opt, supermimic.critic_loss(cat((rb.state, rb.next_state[:, -1:]), dim = 1), r_rews, goals = g_seq, sim_context = rb.sim_context[:, 0], pred_terminal = rb.terminal, lam = 0.95), critic.parameters())
        supermimic.update_ema()

    envs.cur_max_slope_deg = 12.0
    collect(warmup_steps, noise = 0.12)
    if not warm_started: supermimic.obs_normalizer.update(buffer.sample(2048, filter_fields = real_only, fields = ('state',), device = dev)['state'][:, :DIM_PROPRIO])
    wm_trainer.fit(buffer, 100 if warm_started else 240, **wm_kwargs)
    if warm_started:
        critic.train()
        for _ in range(80): step_real_critic()
        supermimic.ema_critic.copy_params_from_model_to_ema()

    for it in range(1, num_iterations + 1):
        frac = (it - 1) / max(1, num_iterations - 1)
        envs.cur_max_slope_deg, envs.cur_dr_scale = min(14.5, 11.5 + 3.0 * min(1., it / 35.)), phys_dr * min(1., max(0., (it - 25) / 45.))
        for pg in actor_opt.param_groups: pg['lr'] = min(1., it / 15.) * cos_anneal(frac, actor_lr, actor_lr * 0.15)
        collect(collect_steps, noise = lerp(0.14, 0.04, frac))
        wm_loss = wm_trainer.fit(buffer, wm_updates, **wm_kwargs)
        for mod in (actor, critic, contact_head): mod.train()
        cur_risk = 0.2 * (1. + math.cos(math.pi * frac))
        for _ in range(4):
            sb = buffer.sample(batch_size, horizon = seed_h, filter_fields = real_only, window_filter_mode = 'all', mixture = recent_mix, to_named_tuple = ('state', 'action', 'cmd', 'sim_context', 'slopes'), device = dev)
            s0, past_obs, past_act = sb.state[:, -1].contiguous(), sb.state[:, :-1, :DIM_PROPRIO].contiguous(), sb.action[:, -(act_w + 1):-1].contiguous()
            c_imag, sl_b = sb.sim_context[:, -1].contiguous(), sb.slopes[:, -1].contiguous()
            cmd = as_tensor(sample_ramp_commands(np.where((sl_b.abs().sum(dim = -1) > 0.03).cpu().numpy(), 1, 0), rng), device = dev)
            cmd_sc = scale_ramp_cmd(cmd, sl_b[:, 0])
            with torch.no_grad(), frozen(supermimic.target_critic, eval = True): v0 = supermimic.target_critic(s0, cmd_sc, sim_context = c_imag)
            ro = supermimic(s0, actor_cond = cmd_sc, references = cat((cmd, sl_b), dim = -1), sim_context = c_imag, past_obs = past_obs, past_actions = past_act, num_rollout_timesteps = imag_horizon)
            actor_opt.zero_grad()
            supermimic.actor_loss(ro.rewards, pred_terminal = ro.terminals, final_state = ro.states[:, -1], final_goal = cmd_sc, sim_context = c_imag, baseline_value = v0, risk_aversion = cur_risk).backward()
            clip_grad_norm_(actor.parameters(), 1.)
            clip_grad_value_(actor.parameters(), 0.1)
            actor_opt.step()
            ema_actor.update()
            for ci in range(4):
                if divisible_by(ci, 2):
                    step_opt(critic_opt, supermimic.critic_loss(ro.states, ro.rewards, goals = cmd_sc, sim_context = c_imag, pred_terminal = ro.terminals, lam = 0.95), critic.parameters())
                    supermimic.update_ema()
                else: step_real_critic()

        for _ in range(3):
            try: sb = buffer.sample(batch_size, horizon = seed_h - 1 + contact_head.horizon, filter_fields = real_only, window_filter_mode = 'all', to_named_tuple = ('state', 'action', 'contacts', 'cmd', 'sim_context', 'slopes'), mixture = recent_mix, device = dev)
            except ValueError: break
            t0_i = seed_h - 1
            cmd_sc = scale_ramp_cmd(sb.cmd[:, t0_i], sb.slopes[:, t0_i, 0])
            targets, mask = contact_head.targets(sb.contacts[:, t0_i : t0_i + contact_head.horizon])
            a_l = contact_head(actor.latent(safe_cat((actor_window_features(supermimic, sb.state, sb.action, t0_i), cmd_sc), dim = -1)), sb.action[:, t0_i], targets = targets, mask = mask)
            c_l = contact_head(critic.latent(sb.state[:, t0_i], goal = cmd_sc, sim_context = sb.sim_context[:, t0_i]), targets = targets, mask = mask, critic = True)
            for opt in (actor_opt, critic_opt, contact_opt): opt.zero_grad(set_to_none = True)
            (0.4 * (a_l + c_l)).backward()
            for mod, opt in ((actor, actor_opt), (critic, critic_opt), (contact_head, contact_opt)):
                clip_grad_norm_(mod.parameters(), 0.5)
                opt.step()

        if divisible_by(it, eval_every) or it == num_iterations:
            ev = evaluate_ramp_skill(ema_actor.ema_model, supermimic.obs_normalizer, dev)
            sc = 6.0 * ev['surv'] + 2.5 * (ev['up12_ok'] + ev['dn12_ok']) + 1.5 * (ev['up14_ok'] + ev['dn14_ok']) + 2.0 * min(1., max(0., ev['vx_up12']) / 0.65) + 1.5 * min(1., max(0., ev['vx_dn12']) / 0.72) + min(1., max(0., ev['vx_flat']) / 0.68)
            if sc > best_score:
                best_score, best_ev = sc, ev
                save_ckpt(ema_actor.ema_model, final_eval = ev)
            print(f'  [Ramp] it {it:3d}/{num_iterations} | wm={wm_loss:.4f} surv={ev["surv"]*100:.0f}% up12={int(ev["up12_ok"])}({ev["vx_up12"]:+.2f}) dn12={int(ev["dn12_ok"])}({ev["vx_dn12"]:+.2f}) up14={int(ev["up14_ok"])} dn14={int(ev["dn14_ok"])}', flush = True)
            if it >= 45 and ev['surv'] >= 0.99 and ev['up12_ok'] and ev['dn12_ok'] and ev['up14_ok'] and ev['dn14_ok'] and ev['vx_up12'] >= 0.56 and ev['vx_dn12'] >= 0.58: break
    return best_ev

def _cmd_label(vx: float, vy: float, w: float, slope_fwd: float) -> str:
    if math.hypot(vx, vy) < 0.06 and abs(w) < 0.14: return 'STAND'
    if abs(slope_fwd) >= 0.08 and vx >= 0.12: return 'RAMP_UP' if slope_fwd > 0. else 'RAMP_DOWN'
    if abs(vy) >= 0.14 and abs(vy) >= 0.48 * abs(vx): return 'STRAFE_L' if vy > 0 else 'STRAFE_R'
    if abs(vx) < 0.14 and abs(w) >= 0.16: return 'TURN_L' if w > 0 else 'TURN_R'
    return 'WALK_BACK' if vx < -0.10 else 'WALK_FWD'

class RampSkillController:
    """Inference wrapper for trained Level-1 `ramp_omni.pt` (3D or 4D slope_lead)."""
    def __init__(self, ckpt_path: Path | str = './skills/asimov_multistory/ramp_omni.pt'):
        p = Path(ckpt_path)
        assert p.exists(), f'Missing ramp skill checkpoint: {p}'
        ckpt = torch.load(p, map_location = 'cpu', weights_only = False)
        cfg = ckpt['config']
        self.obs_w, self.act_w, self.dim_cmd = int(cfg.get('obs_window', 6)), int(cfg.get('action_window', 3)), int(cfg.get('dim_cmd', DIM_CMD))
        self.vx_min, self.vx_max, self.vy_max, self.w_max, self.slope_scale = (float(cfg.get(k, d)) for k, d in (('vx_min', VX_MIN), ('vx_max', VX_MAX), ('vy_max', VY_MAX), ('w_max', W_MAX), ('slope_scale', RAMP_SLOPE_SCALE)))
        self.action_scale = np.asarray(cfg.get('action_scale', OMNI_ACTION_SCALE), np.float64)
        self.cmd_scale = torch.tensor((self.vx_max, self.vy_max, self.w_max, self.slope_scale)[:self.dim_cmd], dtype = torch.float32)

        self.actor = AsimovSkillActor(self.obs_w, self.act_w, dim_hidden = int(cfg.get('dim_hidden', 384)), dim_cmd_emb = int(cfg.get('dim_cmd_emb', 64)), dim_cmd = self.dim_cmd)
        self.actor.load_state_dict(ckpt['actor'])
        self.actor.eval()
        norm = ckpt['obs_normalizer']
        self.obs_mean = norm['mean'].float()
        std = (norm['m2'].float() / norm['count'].float().clamp_min(1.) + 1e-8).sqrt()
        self.obs_std = std.maximum(norm['min_std'].float()) if 'min_std' in norm else std
        self.reset()

    def reset(self):
        self.obs_buf, self.act_buf, self.active_label = None, torch.zeros((self.act_w, NUM_JOINTS)), 'STAND'

    @torch.no_grad()
    def step(self, proprio: np.ndarray, action: np.ndarray, slope_fwd: float = 0.0) -> np.ndarray:
        av, ay, aw = (clamp(action[i], -1., 1.) for i in range(3))
        if math.sqrt(av * av + ay * ay + aw * aw) < 0.08:
            self.active_label, cmd = 'STAND', np.zeros(3, np.float32)
        else:
            vx, vy, w = project_omni_cmd(av * (self.vx_max if av >= 0. else abs(self.vx_min)), ay * self.vy_max, aw * self.w_max, self.vx_max, self.vy_max, self.w_max)
            self.active_label, cmd = _cmd_label(vx, vy, w, slope_fwd), np.array((vx, vy, w), np.float32)

        obs = rearrange((torch.from_numpy(proprio).float() - self.obs_mean) / self.obs_std, 'd -> 1 d')
        self.obs_buf = repeat(obs, '1 d -> w d', w = self.obs_w) if not exists(self.obs_buf) else cat((self.obs_buf[1:], obs))
        c_vec = np.array((*cmd, slope_fwd), np.float32) if self.dim_cmd == 4 else cmd
        feat = safe_cat((rearrange(safe_cat((self.obs_buf.reshape(-1), self.act_buf.reshape(-1))), 'd -> 1 d'), rearrange(torch.from_numpy(c_vec) / self.cmd_scale, 'd -> 1 d')), dim = -1)
        act = self.actor(feat)[0].numpy()
        self.act_buf = cat((self.act_buf[1:], rearrange(torch.from_numpy(act).float(), 'd -> 1 d')))
        return act

# stage 2: level-2 residual PPO anti-freeze local navigation skill

LOCAL_COURSE_NAMES = ('TightDoor', 'TableDodge', 'Hairpin180', 'GuardRamp', 'DeadEnd', 'OpenStop')
NUM_LOCAL_COURSES = len(LOCAL_COURSE_NAMES)
_LOC_FWD_IDX, _LOC_FL_IDX, _LOC_FR_IDX = np.array((35, 0, 1), np.int64), np.arange(2, 10, dtype = np.int64), np.arange(34, 26, -1, dtype = np.int64)

def build_adversarial_local_layout() -> MultiStoryWorldLayout:
    surfaces, obstacles, rooms = [], [], {}
    wc, fc, gc, wh = (0.80, 0.78, 0.74, 1.0), (0.58, 0.42, 0.30, 1.0), (0.42, 0.56, 0.68, 0.35), 1.40
    for tag, disp, x0, x1, y0, y1, fcol in (
        ('c0_door', 'TightDoor', -3., 3., -3., 3., FLOOR_PALETTES[0]['floor']),
        ('c1_table', 'TableDodge', 9., 15., -3., 3., FLOOR_PALETTES[2]['floor']),
        ('c2_hairpin', 'Hairpin180', 20.2, 27.2, -1.60, 1.60, FLOOR_PALETTES[1]['hall']),
        ('c4_deadend', 'DeadEnd', 47., 53., -2.6, 2.6, FLOOR_PALETTES[1]['floor']),
        ('c5_open', 'OpenStop', 59., 65., -3., 3., FLOOR_PALETTES[0]['hall']),
    ):
        surfaces.append(WalkSurface(f'{tag}_fl', 0, 0, 'floor', x0, x1, y0, y1, 0., 0., 0.12, fcol))
        for sfx, y in (('s', y0 - 0.05), ('n', y1 + 0.05)):
            _add_wall_x(obstacles, f'{tag}_{sfx}', x0 - 0.05, x1 + 0.05, y, 0., wh, rgba = wc, floor = 0)
        for sfx, x in (('w', x0 - 0.05), ('e', x1 + 0.05)):
            _add_wall_y(obstacles, f'{tag}_{sfx}', x, y0 - 0.05, y1 + 0.05, 0., wh, rgba = wc, floor = 0)
        rooms[tag] = RoomDef(tag, disp, 0, 0, x0, x1, y0, y1, 0., False)

    for nm, a, b, y in (('c0_d0', -3., -1.91, 0.), ('c0_d1', -0.79, 0.74, 0.), ('c0_d2', 1.96, 3., 0.), ('c1_dw', 9., 11.39, 0.50), ('c1_de', 12.61, 15., 0.50), ('c2_div', 20.2, 25.55, 0.)):
        _add_wall_x(obstacles, nm, a, b, y, 0., wh, rgba = wc, floor = 0)
    for nm, x in (('c4_aw', 48.55), ('c4_ae', 51.45)):
        _add_wall_y(obstacles, nm, x, -2.6, -0.65, 0., wh, rgba = wc, floor = 0)
    obstacles.extend((Box3D('c1_tab', 12., -1.15, 0.30, 0.56, 0.36, 0.30, 'furniture', fc, 0), Box3D('c4_pil', 50., 0.95, 0.55, 0.42, 0.42, 0.55, 'furniture', fc, 0)))

    z_top = 8.0 * math.tan(math.radians(RAMP_ANGLE_DEG))
    surfaces.extend((
        WalkSurface('c3_wl', 0, 0, 'floor', 30.2, 32., -0.67, 0.67, 0., 0., 0.12, FLOOR_PALETTES[0]['hall']),
        WalkSurface('c3_rm', 0, 0, 'ramp', 32., 40., -0.67, 0.67, 0., z_top, SLAB_T, RAMP_COLORS[0]),
        WalkSurface('c3_el', 0, 1, 'floor', 40., 41.8, -0.67, 0.67, z_top, z_top, SLAB_T, FLOOR_PALETTES[1]['hall']),
    ))
    for nm, yy in (('c3_gs', -0.72), ('c3_gn', 0.72)):
        _add_wall_x(obstacles, nm, 30.15, 41.85, yy, 0., z_top + 1.2, kind = 'guardrail', rgba = gc)
    _add_wall_y(obstacles, 'c3_w', 30.15, -0.72, 0.72, 0., 1.4, rgba = wc)
    _add_wall_y(obstacles, 'c3_e', 41.85, -0.72, 0.72, z_top - 0.1, z_top + 1.4, rgba = wc)
    rooms['c3_ramp'] = RoomDef('c3_ramp', 'GuardRamp', 0, 0, 30.2, 41.8, -0.67, 0.67, 0., False)
    return MultiStoryWorldLayout(1, 0., (0.,), tuple(surfaces), tuple(obstacles), rooms, 31., 0., 0.7, 36., 3.5, 1.2)

def sample_local_course_task(lay: MultiStoryWorldLayout, oracle: MultiStoryGeodesicOracle, course_id: int, rng: np.random.Generator):
    def snap(x: float, y: float, z: float = 0.0, pad: float = 0.08):
        gz, _, sidx = lay.surface_at(x, y, z)
        pt = np.array((x, y, gz), np.float32) if sidx >= 0 else None
        return pt if (exists(pt) and float(lay.clearance_3d(pt[None])[0]) >= lay.robot_radius + pad) else None

    z_sc, u = 8.0 * math.tan(math.radians(RAMP_ANGLE_DEG)), rng.uniform
    for _ in range(80):
        sz, gz_h, pad, lo, hi, hold = 0., 0., 0.08, 0., 99., False
        if course_id == 0:
            flip, side = rng.random() < 0.5, -1.35 if rng.random() < 0.55 else 1.35
            sgn = -1. if flip else 1.
            sx, sy, tx, ty, s_yaw = (side + u(-0.14, 0.14), u(-0.38, 0.38), side + u(-1.1, 1.1), -sgn * u(1.3, 2.3), (0. if rng.random() < 0.5 else math.pi) + u(-0.55, 0.55)) if rng.random() < 0.35 else (u(-2.4, 2.4), sgn * u(0.65, 2.35), side + u(-0.9, 0.9), -sgn * u(0.75, 2.25), u(-math.pi, math.pi))
            lo, hi = 1.2, 5.2
        elif course_id == 1:
            mode, sgn = int(rng.integers(0, 3)), (1. if rng.random() < 0.5 else -1.)
            a, b = (12. + u(-1.8, 1.8), u(-2.55, -1.75)), (12. + u(-1.3, 1.3), u(1.10, 2.35))
            (sx, sy), (tx, ty) = ((12. - sgn * u(1.1, 2.3), u(-2.3, -0.3)), (12. + sgn * u(1.1, 2.3), u(-2.3, -0.3))) if mode == 2 else ((a, b) if mode == 0 else (b, a))
            s_yaw, lo, hi = u(-math.pi, math.pi), 1.4, 5.6
        elif course_id == 2:
            s_sgn = -1. if rng.random() < 0.5 else 1.
            sx, sy, tx, ty, s_yaw = (24. + u(0.1, 2.3), s_sgn * u(0.50, 1.15), 24. + u(-0.8, 1.4), -s_sgn * u(0.50, 1.15), u(-0.6, 0.6) if rng.random() < 0.65 else u(-math.pi, math.pi)) if rng.random() < 0.65 else (24. + u(1.85, 2.65), u(-1.1, 1.1), 24. + u(-1.4, 0.9), -s_sgn * u(0.50, 1.15), u(-0.7, 0.7))
            lo, hi = 1.5, 5.8
        elif course_id == 3:
            go_up, span = rng.random() < 0.5, u(1.8, 3.2)
            sx, base_y = (36. + u(-5.2, 2.2), 0.) if go_up else (36. + u(-2.2, 5.2), math.pi)
            tx, sy, ty, pad = (min(41.25, sx + span) if go_up else max(30.75, sx - span)), u(-0.24, 0.24), u(-0.24, 0.24), 0.06
            sz, gz_h = clamp((sx - 32.) / 8., 0., 1.) * z_sc, clamp((tx - 32.) / 8., 0., 1.) * z_sc
            s_yaw = base_y + (u(-math.pi, math.pi) if (sx < 32.1 or sx > 39.9 or rng.random() < 0.35) else u(-0.85, 0.85))
        elif course_id == 4:
            sx, sy, tx, ty = 50. + float(rng.choice((-2.25, 0., 2.25))) + u(-0.30, 0.30), u(-2.15, -1.25), 50. + u(-2.3, 2.3), u(0.45, 2.15)
            s_yaw, lo, hi = (-math.pi / 2 + u(-0.65, 0.65) if rng.random() < 0.70 else u(-math.pi, math.pi)), 1.6, 5.5
        else:
            sx, sy, s_yaw, hold, ang, rad = 62. + u(-2.1, 2.1), u(-2.1, 2.1), u(-math.pi, math.pi), rng.random() < 0.35, u(-math.pi, math.pi), u(0.55, 2.75)
            tx, ty = (sx, sy) if hold else (sx + rad * math.cos(ang), sy + rad * math.sin(ang))
        s_pt, g_pt = snap(sx, sy, sz, pad), snap(tx, ty, gz_h, pad)
        if exists(s_pt) and exists(g_pt) and (lo == 0. or lo <= oracle.shortest_path(s_pt, g_pt) <= hi):
            return s_pt, float(s_yaw), (s_pt.copy() if hold else g_pt), hold
    return np.array((62.0, 0.0, 0.0), np.float32), 0.0, np.array((63.5, 0.0, 0.0), np.float32), False

def build_local_obs_np(obs: np.ndarray, pose: np.ndarray, tgt_xy: np.ndarray, prev_cmd: np.ndarray) -> np.ndarray:
    cy, sy = float(pose[3]), float(pose[4])
    dx_w, dy_w = float(tgt_xy[0] - pose[0]), float(tgt_xy[1] - pose[1])
    dx_b, dy_b = cy * dx_w + sy * dy_w, -sy * dx_w + cy * dy_w
    dist = math.hypot(dx_b, dy_b)
    sc = min(dist, LOCAL_R_MAX) / max(dist * LOCAL_R_MAX, 1e-6)
    tgt_feat = np.array((dx_b * sc, dy_b * sc, dx_b / (dist + 0.08), dy_b / (dist + 0.08), math.tanh(dist / 2.5), float(dist <= LOCAL_REACH_R)), np.float32)
    return np.concatenate((obs[DIM_POSE_3D:DIM_ONBOARD_3D], prev_cmd, tgt_feat, obs[DIM_ONBOARD_3D:])).astype(np.float32)

def local_base_cmd_np(obs: np.ndarray, pose: np.ndarray, tgt_xy: np.ndarray) -> np.ndarray:
    cy, sy = float(pose[3]), float(pose[4])
    dx_w, dy_w = float(tgt_xy[0] - pose[0]), float(tgt_xy[1] - pose[1])
    dx_b, dy_b = cy * dx_w + sy * dy_w, -sy * dx_w + cy * dy_w
    if (dist := math.hypot(dx_b, dy_b)) <= 0.16:
        return np.zeros(DIM_CMD, np.float32)
    ang, ldr_m = math.atan2(dy_b, dx_b), obs[DIM_ONBOARD_3D:] * LIDAR_CLR_SCALE
    fc, lc, rc = float(ldr_m[_LOC_FWD_IDX].min()), float(ldr_m[_LOC_FL_IDX].min()), float(ldr_m[_LOC_FR_IDX].min())
    rep_diff = max(0., 0.58 - rc) / 0.58 - max(0., 0.58 - lc) / 0.58
    ay_rep, wz_rep = clamp(0.95 * rep_diff, -0.55, 0.55), clamp(0.55 * rep_diff, -0.38, 0.38)
    if abs(ang) > 0.58:
        return np.array((0.02, 0.25 * ay_rep, math.copysign(0.75, ang)), np.float32)
    wz = clamp(1.05 * ang + wz_rep, -0.62, 0.62)
    vx = min(clamp((fc - 0.14) / 0.48, 0., 0.85), 0.85 * math.cos(ang), 0.70 * dist + 0.12) * clamp(1.0 - 0.85 * abs(wz), 0.22, 1.0) * clamp((min(lc, rc) - 0.04) / 0.26, 0.35, 1.0)
    return np.array((vx, clamp(ay_rep - 0.13 * vx, -0.48, 0.48), wz), np.float32)

def apply_local_safety_envelope(raw: np.ndarray, prev_cmd: np.ndarray, slew_alpha: float = 0.72) -> np.ndarray:
    wz = clamp(float(raw[2]), -0.78, 0.78)
    vx = clamp(float(raw[0]), -0.35, 0.88) * clamp(1.0 - 0.82 * abs(wz), 0.18, 1.0)
    out = (slew_alpha * np.array((vx, clamp(float(raw[1]), -0.55, 0.55), wz), np.float32) + (1.0 - slew_alpha) * prev_cmd).astype(np.float32)
    return (out / max(1.0, math.sqrt(float(out[0] ** 2 + out[1] ** 2 + (0.52 * out[2]) ** 2)))).astype(np.float32)

class LocalNavActorCritic(nn.Module):
    def __init__(self, dim_hidden: int = 256, depth: int = 4, res_scale: float = LOCAL_RES_SCALE):
        super().__init__()
        self.res_scale = float(res_scale)
        self.lidar_conv = nn.Sequential(
            nn.Conv1d(3, 24, kernel_size = 5, padding = 2, padding_mode = 'circular'), nn.SiLU(),
            nn.Conv1d(24, 32, kernel_size = 5, stride = 2, padding = 2, padding_mode = 'circular'), nn.SiLU(),
            nn.Conv1d(32, 16, kernel_size = 3, stride = 2, padding = 1, padding_mode = 'circular'), nn.SiLU(),
        )
        lidar_dim = 16 * (N_RAYS // 4)
        self.lidar_norm = nn.RMSNorm(lidar_dim)
        in_dim = lidar_dim + DIM_LOCAL_SCALAR + 3 * N_RAYS
        self.actor_net = NormedResidualMLP(in_dim, dim_hidden, DIM_CMD, depth = depth)
        self.critic_net = NormedResidualMLP(in_dim, dim_hidden, 1, depth = depth)
        self.log_std = nn.Parameter(torch.full((DIM_CMD,), -2.1))
        with torch.no_grad():
            self.actor_net.proj_out.weight.mul_(0.02)
            self.actor_net.proj_out.bias.zero_()

    def forward(self, lobs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        scalar, ldr = lobs[..., :DIM_LOCAL_SCALAR], lobs[..., DIM_LOCAL_SCALAR:]
        clr = ldr * LIDAR_CLR_SCALE
        c1, c2 = torch.exp(-clr / 0.22), torch.exp(-clr / 0.75)
        l_feat = self.lidar_norm(self.lidar_conv(torch.stack((ldr, c1, c2), dim = -2)).flatten(1))
        feat = safe_cat((l_feat, scalar, ldr, c1, c2), dim = -1)
        mean = self.res_scale * self.actor_net(feat).tanh()
        return mean, self.log_std.clamp(-2.8, -1.2).exp().expand_as(mean), self.critic_net(feat).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, lobs: Tensor) -> Tensor:
        return self.forward(lobs)[0]

class LoadedLocalNavSkill:
    def __init__(self, ckpt_path: Path | str, device: torch.device | str = 'cpu'):
        p = Path(ckpt_path)
        assert p.exists(), f'Missing Level-2 checkpoint: {p}'
        self.device = torch.device(device)
        ck = torch.load(p, map_location = self.device, weights_only = False)
        cfg = ck.get('config', {})
        self.slew_alpha = float(cfg.get('slew_alpha', 0.72))
        self.net = LocalNavActorCritic(dim_hidden = int(cfg.get('dim_hidden', 256)), depth = int(cfg.get('depth', 4)), res_scale = float(cfg.get('res_scale', LOCAL_RES_SCALE))).to(self.device)
        self.net.load_state_dict(ck['model'])
        self.net.eval()
        self.prev_cmd = np.zeros(DIM_CMD, np.float32)

    def reset(self): self.prev_cmd[:] = 0.0

    @torch.no_grad()
    def step(self, obs: np.ndarray, pose: np.ndarray, tgt_xy: np.ndarray) -> np.ndarray:
        out = self.net.act_deterministic(torch.from_numpy(build_local_obs_np(obs, pose, tgt_xy, self.prev_cmd)[None]).to(self.device))[0].cpu().numpy().astype(np.float32)
        cmd = apply_local_safety_envelope(local_base_cmd_np(obs, pose, tgt_xy) + out, self.prev_cmd, slew_alpha = self.slew_alpha)
        self.prev_cmd[:] = cmd
        return cmd

def _local_skill_worker_loop(conn, ramp_ckpt: str, horizon: int, seed: int):
    torch.set_num_threads(1)
    rng, lay = np.random.default_rng(seed), build_adversarial_local_layout()
    oracle = MultiStoryGeodesicOracle(lay)
    pts_clr = lay.clearance_3d(oracle.pts.astype(np.float32))
    env = AsimovMultiStoryEnv(ramp_ckpt, horizon = horizon, seed = seed, include_visual = False, layout = lay)
    s = SimpleNamespace(cid = 0, tgt = np.zeros(3, np.float32), cmd_xy = np.zeros(2, np.float32), hold = False, prev_cmd = np.zeros(DIM_CMD, np.float32), d_geo = 0., dmap = None, dwell = 0, prev_xy = np.zeros(2, np.float32), steps = 0, obs = None, pose = None)

    def teacher_act() -> np.ndarray:
        d_euc = float(np.linalg.norm(s.pose[:2] - s.tgt[:2]))
        if s.hold or d_euc <= LOCAL_REACH_R:
            return np.zeros(DIM_CMD, np.float32)
        diff = oracle.pts - s.pose[:3][None]
        d_xy = np.hypot(diff[:, 0], diff[:, 1])
        cand = np.flatnonzero((d_xy >= 0.40) & (d_xy <= 1.00) & (np.abs(diff[:, 2]) <= 0.25) & np.isfinite(s.dmap) & (pts_clr >= lay.robot_radius + 0.08))
        wp = s.tgt[:2] if (d_euc <= 0.85 or cand.size == 0) else oracle.pts[cand[int(np.argmin(s.dmap[cand] + 0.60 * np.maximum(0., 0.55 - pts_clr[cand]) - 0.03 * np.tanh(-float(s.pose[4]) * diff[cand, 0] + float(s.pose[3]) * diff[cand, 1])))], :2]
        return np.clip(local_base_cmd_np(s.obs, s.pose, wp) - local_base_cmd_np(s.obs, s.pose, s.cmd_xy), -LOCAL_RES_SCALE, LOCAL_RES_SCALE).astype(np.float32)

    def do_reset(cid: int, fixed = None):
        s_pt, s_yaw, g_pt, is_hold = fixed if exists(fixed) else sample_local_course_task(lay, oracle, cid, rng)
        cmd_xy = np.asarray(g_pt[:2], np.float32)
        if not exists(fixed) and not is_hold and rng.random() < 0.15:
            ang, rad = rng.uniform(-math.pi, math.pi), rng.uniform(1.6, 2.7)
            cand_cmd = np.array((s_pt[0] + rng.choice((-1., 1.)) * rng.uniform(1.4, 2.6), s_pt[1] + rng.choice((-1., 1.)) * rng.uniform(0.9, 2.0)), np.float32) if cid == 3 else np.array((s_pt[0] + rad * math.cos(ang), s_pt[1] + rad * math.sin(ang)), np.float32)
            s_map = oracle.all_distances_to(s_pt)
            safe_m = np.isfinite(s_map) & (s_map <= 5.5) & (pts_clr >= lay.robot_radius + 0.06)
            if safe_m.any():
                idxs = np.flatnonzero(safe_m)
                g_pt, cmd_xy = oracle.pts[idxs[int(np.argmin(((oracle.pts[idxs, :2] - cand_cmd[None]) ** 2).sum(-1)))]].astype(np.float32), cand_cmd
                is_hold = float(np.linalg.norm(g_pt[:2] - s_pt[:2])) <= LOCAL_REACH_R + 0.05
        obs, pose, _ = env.reset(start_xyz = s_pt, start_yaw = s_yaw, goal_xyz = g_pt)
        s.dmap = None if is_hold else oracle.all_distances_to(g_pt)
        s.cid, s.tgt, s.cmd_xy, s.hold = int(cid), np.asarray(g_pt, np.float32), cmd_xy, bool(is_hold)
        s.prev_cmd, s.d_geo, s.dwell, s.prev_xy, s.steps, s.obs, s.pose = np.zeros(DIM_CMD, np.float32), (0. if is_hold else float(s.dmap[int(oracle._tree.query(pose[:3])[1])])), 0, pose[:2].copy(), 0, obs.copy(), pose.copy()
        return build_local_obs_np(obs, pose, s.cmd_xy, s.prev_cmd)

    conn.send('ready')
    try:
        while (msg := conn.recv())[0] != 'close':
            cmd, payload = msg
            if cmd in ('reset', 'reset_fixed'):
                conn.send(do_reset(int(payload)) if cmd == 'reset' else do_reset(int(payload[0]), fixed = payload[1:]))
            elif cmd == 'teacher':
                conn.send(teacher_act())
            elif cmd == 'step':
                act, next_cid = payload
                act_np = apply_local_safety_envelope(local_base_cmd_np(s.obs, s.pose, s.cmd_xy) + np.clip(np.asarray(act, np.float32), -LOCAL_RES_SCALE, LOCAL_RES_SCALE), s.prev_cmd)
                obs, pose, fell, _, hit, _ = env.step(act_np, fail_on_collision = True)
                s.obs, s.pose, s.steps = obs.copy(), pose.copy(), s.steps + 1
                col, d_euc, step_disp = bool(hit), float(np.linalg.norm(pose[:2] - s.tgt[:2])), float(np.linalg.norm(pose[:2] - s.prev_xy))
                s.prev_xy = pose[:2].copy()
                new_geo = 0.0 if (s.hold or not exists(s.dmap)) else float(s.dmap[int(oracle._tree.query(pose[:3])[1])])
                new_geo = new_geo if np.isfinite(new_geo) else s.d_geo
                clr_m = float(obs[DIM_ONBOARD_3D:].min()) * LIDAR_CLR_SCALE
                rew = (
                    (clamp(4.5 * (s.d_geo - new_geo), -1.2, 1.8) if not s.hold else 0.0)
                    - (0.35 if (not s.hold and d_euc > LOCAL_REACH_R + 0.04 and step_disp < 0.04) else 0.0)
                    - (0.38 * (((0.28 - clr_m) / 0.28) ** 2) if clr_m < 0.28 else 0.0)
                    - 0.15 * float((act_np[0] * act_np[2]) ** 2) - 0.08 * float((act_np[1] * act_np[2]) ** 2) - 0.04 * float(np.sum((act_np - s.prev_cmd) ** 2))
                )
                s.d_geo, s.prev_cmd = new_geo, act_np.copy()
                done = success = False
                if fell or col:
                    rew, done = rew - (12.0 if fell else 7.5), True
                elif s.hold:
                    if d_euc <= LOCAL_REACH_R + 0.08 and float(np.linalg.norm(act_np)) < 0.25:
                        rew, s.dwell = rew + 0.65, s.dwell + 1
                        if s.dwell >= 10: rew, done, success = rew + 4.0, True, True
                    else:
                        rew -= 0.45 * (d_euc + 0.5 * float(np.linalg.norm(act_np)))
                elif d_euc <= LOCAL_REACH_R + 0.06:
                    rew, done, success = rew + 10.0, True, True
                if not done and s.steps >= (16 if s.hold else horizon):
                    done, success = True, bool(s.hold and d_euc <= LOCAL_REACH_R + 0.08)
                next_lobs = do_reset(int(next_cid)) if (done and next_cid >= 0) else build_local_obs_np(obs, pose, s.cmd_xy, s.prev_cmd)
                conn.send((next_lobs, float(rew), bool(done), dict(done = done, success = success, col = col, fell = fell, cid = s.cid)))
    finally:
        conn.close()

@torch.no_grad()
def _eval_local_suite(net: LocalNavActorCritic, pool: SubprocPool, tasks: list[tuple], dev: torch.device, horizon: int = 56) -> dict:
    n_w, per_c = len(pool.conns), {c: [0, 0, 0, 0] for c in range(NUM_LOCAL_COURSES)}
    with temp_eval(net):
        for s_i in range(0, len(tasks), n_w):
            chunk = tasks[s_i : s_i + n_w]
            k = len(chunk)
            lobs = np.stack([pool.call(wi, 'reset_fixed', chunk[wi] if wi < k else chunk[0]) for wi in range(n_w)])
            active, done_info = np.array([wi < k for wi in range(n_w)], bool), [None] * k
            for _ in range(horizon):
                if not active.any(): break
                acts = net.act_deterministic(cast_tensor(lobs, device = dev)).cpu().numpy()
                acts[~active] = 0.0
                res = pool.map('step', [(acts[wi], -1) for wi in range(n_w)])
                lobs = np.stack([r[0] for r in res])
                for wi in np.flatnonzero(active):
                    if res[wi][2]:
                        done_info[wi], active[wi] = res[wi][3], False
            for wi in range(k):
                inf, v = done_info[wi] or dict(success = False, col = False, fell = False), per_c[int(chunk[wi][0])]
                for j, val in enumerate((int(inf['success']), int(inf['col']), int(inf['fell']), 1)): v[j] += val
    tot = max(sum(v[3] for v in per_c.values()), 1)
    return dict(
        reach = round(100. * sum(v[0] for v in per_c.values()) / tot, 1),
        col = round(100. * sum(v[1] for v in per_c.values()) / tot, 1),
        falls = round(100. * sum(v[2] for v in per_c.values()) / tot, 1),
        per_course = {LOCAL_COURSE_NAMES[c]: round(100. * v[0] / max(v[3], 1), 0) for c, v in per_c.items()},
    )

def train_local_skill(
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt', out_dir: str = './skills/asimov_multistory',
    iters: int = 80, rollout_steps: int = 160, horizon: int = 56, num_envs: int = 8, eval_every: int = 8, seed: int = 42, device: str | None = None,
):
    """Train Level-2 residual anti-freeze local obstacle skill (`local_nav.pt`) via DAgger + PPO."""
    dev, rng = select_device(device), _seed_all(seed)
    ckpt_file = Path(out_dir) / 'local_nav.pt'
    ckpt_file.parent.mkdir(parents = True, exist_ok = True)

    eval_lay = build_adversarial_local_layout()
    eval_oracle, eval_rng = MultiStoryGeodesicOracle(eval_lay), np.random.default_rng(2026)
    eval_tasks = [(c, *sample_local_course_task(eval_lay, eval_oracle, c, eval_rng)) for c in range(NUM_LOCAL_COURSES) for _ in range(6)]
    net = LocalNavActorCritic(dim_hidden = 256, depth = 4).to(dev)
    succ_ema, best_sc, best_ev = np.full(NUM_LOCAL_COURSES, 0.25), -1e9, None
    cfg_dict = dict(dim_hidden = 256, depth = 4, local_r_max = LOCAL_R_MAX, slew_alpha = 0.72, residual = True, res_scale = LOCAL_RES_SCALE)
    sample_cids = lambda n: rng.choice(NUM_LOCAL_COURSES, size = n, p = (w := np.power(np.clip(1.15 - succ_ema, 0.15, 1.15), 1.5)) / w.sum())

    def maybe_save(ev: dict):
        nonlocal best_sc, best_ev
        if (sc := ev['reach'] - 1.5 * ev['col'] - 2.5 * ev['falls']) >= best_sc:
            best_sc, best_ev = sc, ev
            torch.save(dict(model = copy.deepcopy(net.state_dict()), config = cfg_dict, eval = ev), ckpt_file)

    with SubprocPool(_local_skill_worker_loop, [(str(ramp_ckpt), horizon, seed + 7000 + 100 * i) for i in range(num_envs)]) as pool:
        bc_obs, bc_act, ws_opt = [], [], AdamW(net.parameters(), lr = 8e-4, weight_decay = 1e-4)
        for rnd, (n_st, beta_t) in enumerate(((520, 1.0), (360, 0.35), (320, 0.10))):
            lobs = np.stack(pool.map('reset', rng.integers(0, NUM_LOCAL_COURSES, size = num_envs).tolist()))
            net.eval()
            for _ in range(n_st):
                t_a = np.stack(pool.map('teacher', [None] * num_envs))
                bc_obs.append(lobs.copy())
                bc_act.append(t_a.copy())
                exec_a = t_a if beta_t >= 0.99 else np.where((rng.random(num_envs) < beta_t)[:, None], t_a, net.act_deterministic(cast_tensor(lobs, device = dev)).cpu().numpy())
                cids = rng.integers(0, NUM_LOCAL_COURSES, size = num_envs)
                lobs = np.stack([r[0] for r in pool.map('step', [(exec_a[i], int(cids[i])) for i in range(num_envs)])])
            x_bc, y_bc = cast_tensor(np.concatenate(bc_obs), device = dev), cast_tensor(np.concatenate(bc_act), device = dev)
            net.train()
            for _ in range(260 if rnd == 0 else 180):
                idx = torch.randint(0, x_bc.shape[0], (256,), device = dev)
                step_opt(ws_opt, F.mse_loss(net(x_bc[idx])[0], y_bc[idx]), net.parameters())
            ev = _eval_local_suite(net, pool, eval_tasks, dev, horizon = horizon)
            maybe_save(ev)
            succ_ema[:] = [float(ev['per_course'][cn]) / 100.0 for cn in LOCAL_COURSE_NAMES]
            print(f'  [L2 DAgger {rnd + 1}/3] reach={ev["reach"]:.1f}% col={ev["col"]:.1f}% fall={ev["falls"]:.1f}%', flush = True)

        opt = AdamW(net.parameters(), lr = 1.2e-4, weight_decay = 1e-4)
        sched = CosineAnnealingLR(opt, T_max = iters, eta_min = 2e-5)
        lobs = np.stack(pool.map('reset', sample_cids(num_envs).tolist()))
        for it in tqdm(range(1, iters + 1), desc = '[L2 PPO]', unit = 'it'):
            ent_coef = lerp(0.002, 0.0004, clamp((it - 1) / max(1, iters - 1), 0., 1.))
            b_o, b_a = np.empty((rollout_steps, num_envs, DIM_LOCAL_OBS), np.float32), np.empty((rollout_steps, num_envs, DIM_CMD), np.float32)
            b_lp, b_r, b_d, b_v = (np.empty((rollout_steps, num_envs), np.float32) for _ in range(4))
            net.eval()
            for t in range(rollout_steps):
                b_o[t] = lobs
                with torch.no_grad():
                    mean, std, val = net(cast_tensor(lobs, device = dev))
                    dist = Normal(mean, std)
                    raw_a = dist.sample()
                    b_a[t], b_lp[t], b_v[t] = raw_a.cpu().numpy(), dist.log_prob(raw_a).sum(-1).cpu().numpy(), val.cpu().numpy()
                env_a, cids = raw_a.clamp(-LOCAL_RES_SCALE, LOCAL_RES_SCALE).cpu().numpy(), sample_cids(num_envs)
                res = pool.map('step', [(env_a[i], int(cids[i])) for i in range(num_envs)])
                lobs, b_r[t], b_d[t] = np.stack([r[0] for r in res]), np.array([r[1] for r in res], np.float32), np.array([r[2] for r in res], np.float32)
                for r in res:
                    if r[3]['done']:
                        succ_ema[int(r[3]['cid'])] = 0.92 * succ_ema[int(r[3]['cid'])] + 0.08 * float(r[3]['success'])

            with torch.no_grad(): last_v = net(cast_tensor(lobs, device = dev))[2].cpu().numpy()
            adv, gae = np.zeros_like(b_r), np.zeros(num_envs, np.float32)
            for t in reversed(range(rollout_steps)):
                mask = 1.0 - b_d[t]
                gae = (b_r[t] + 0.97 * (last_v if t == rollout_steps - 1 else b_v[t + 1]) * mask - b_v[t]) + 0.97 * 0.95 * mask * gae
                adv[t] = gae
            obs_f, act_f, old_lp, ret_f, adv_f = (cast_tensor(x, device = dev) for x in (b_o.reshape(-1, DIM_LOCAL_OBS), b_a.reshape(-1, DIM_CMD), b_lp.reshape(-1), (adv + b_v).reshape(-1), adv.reshape(-1)))
            adv_f = (adv_f - adv_f.mean()) / adv_f.std().clamp(min = 1e-4)

            net.train()
            for _ in range(5):
                perm = torch.randperm(obs_f.shape[0], device = dev)
                for s0 in range(0, obs_f.shape[0], 256):
                    idx = perm[s0 : s0 + 256]
                    mean, std, val = net(obs_f[idx])
                    dist = Normal(mean, std)
                    ratio = (dist.log_prob(act_f[idx]).sum(-1) - old_lp[idx]).clamp(-4., 4.).exp()
                    loss = -torch.minimum(ratio * adv_f[idx], ratio.clamp(0.8, 1.2) * adv_f[idx]).mean() + 0.5 * F.smooth_l1_loss(val, ret_f[idx]) + 0.04 * mean.square().mean() - ent_coef * dist.entropy().sum(-1).mean()
                    step_opt(opt, loss, net.parameters())
            sched.step()

            if divisible_by(it, eval_every) or it == iters:
                ev = _eval_local_suite(net, pool, eval_tasks, dev, horizon = horizon)
                lobs = np.stack(pool.map('reset', sample_cids(num_envs).tolist()))
                maybe_save(ev)
                tqdm.write(f'  [L2 PPO] it {it:3d}/{iters} | reach={ev["reach"]:5.1f}% col={ev["col"]:4.1f}% fall={ev["falls"]:4.1f}%')
                if it >= 40 and ev['reach'] >= 97.0 and ev['col'] <= 2.8 and ev['falls'] == 0.0:
                    break
    return best_ev

# stage 3: level-3 Goal-Anchored Bellman CRL + 1-step ceiling

def lidar_safe_target(obs_np: np.ndarray, pose_np: np.ndarray, dx_w: float, dy_w: float, margin: float = 0.28) -> np.ndarray:
    if (mag := math.hypot(dx_w, dy_w)) < 1e-4:
        return pose_np[:2].copy()
    ang_b = math.atan2(dy_w, dx_w) - math.atan2(float(pose_np[4]), float(pose_np[3]))
    ldr_m = obs_np[DIM_ONBOARD_3D:] * LIDAR_CLR_SCALE
    k0 = int(round((ang_b % (2. * math.pi)) / (2. * math.pi) * N_RAYS)) % N_RAYS
    if (c_mid := min(float(ldr_m[(k0 + j) % N_RAYS]) for j in (-1, 0, 1))) >= 0.45:
        return np.array((pose_np[0] + dx_w, pose_np[1] + dy_w), np.float32)
    r_safe = min(mag, max(0., c_mid - margin))
    return np.array((pose_np[0] + dx_w * (r_safe / mag), pose_np[1] + dy_w * (r_safe / mag)), np.float32)

def _hier_worker_loop(conn, ramp_ckpt: str, local_ckpt: str, horizon_hi: int, seed: int, num_houses: int, house_spacing: float):
    torch.set_num_threads(1)
    env = AsimovMultiStoryEnv(ramp_ckpt, horizon = horizon_hi * HI_MACRO_STEPS + 8, seed = seed, num_houses = num_houses, house_spacing = house_spacing, include_visual = False)
    local_sk, halo_th = LoadedLocalNavSkill(local_ckpt, device = 'cpu'), HALO_M / LIDAR_CLR_SCALE
    s = SimpleNamespace(obs = None, pose = None, step_hi = 0)

    def do_reset(allow_ramp: bool = False, fixed = None):
        obs, pose, g = env.reset(start_xyz = fixed[0], start_yaw = fixed[1], goal_xyz = fixed[2]) if exists(fixed) else env.reset(allow_ramp_start = allow_ramp)
        local_sk.reset()
        s.obs, s.pose, s.step_hi = obs.copy(), pose.copy(), 0
        return obs, pose, g

    conn.send('ready')
    try:
        while (msg := conn.recv())[0] != 'close':
            cmd, payload = msg
            if cmd in ('reset', 'reset_fixed'):
                conn.send(do_reset(allow_ramp = bool(payload)) if cmd == 'reset' else do_reset(fixed = payload))
            elif cmd == 'next_goal':
                cur_r = env.layout.room_of(env.kin['x'], env.kin['y'], env.kin['z'])
                conn.send(env.sample_route_pair(start_room = cur_r if cur_r in env.layout.rooms else None)[3])
            elif cmd == 'step_macro':
                a_hi, strict = payload
                ux, uy = float(a_hi[0]), float(a_hi[1])
                if (mag := math.hypot(ux, uy)) > 1.0:
                    ux, uy, mag = ux / mag, uy / mag, 1.0
                is_hold = mag < 0.14
                tgt_raw = s.pose[:2].copy() if is_hold else np.array((s.pose[0] + HI_STEP_RANGE * ux, s.pose[1] + HI_STEP_RANGE * uy), np.float32)
                fell_any = hit_any = halo_any = False
                sub_xyz, sub_sk = [], []
                for _ in range(HI_MACRO_STEPS):
                    tgt_xy = s.pose[:2].copy() if is_hold else lidar_safe_target(s.obs, s.pose, float(tgt_raw[0] - s.pose[0]), float(tgt_raw[1] - s.pose[1]))
                    obs, pose, fell, _, hit, sk = env.step(local_sk.step(s.obs, s.pose, tgt_xy), fail_on_collision = bool(strict))
                    s.obs, s.pose = obs.copy(), pose.copy()
                    sub_xyz.append(pose[:3].copy())
                    sub_sk.append(sk)
                    fell_any, hit_any = fell_any or bool(fell), hit_any or bool(hit)
                    halo_any = halo_any or bool(hit) or (float(obs[DIM_ONBOARD_3D:].min()) < halo_th)
                    if fell or (hit and strict): break
                s.step_hi += 1
                conn.send((s.obs, s.pose, fell_any, (s.step_hi >= horizon_hi) and not (fell_any or (hit_any and strict)), hit_any, halo_any, sub_xyz, sub_sk))
    finally:
        conn.close()

class HierRolloutState:
    def __init__(self, pool: SubprocPool, lay: MultiStoryWorldLayout, num_envs: int, horizon_hi: int, rng: np.random.Generator, device: torch.device, *, collect_steps: int = 180):
        self.pool, self.lay, self.num_envs, self.horizon_hi, self.rng, self.device, self.collect_steps = pool, lay, num_envs, horizon_hi, rng, device, collect_steps
        self._ray_angs = RAY_ANGLES.astype(np.float32)
        self.reset_state(allow_ramp_start = True)

    def reset_state(self, *, allow_ramp_start: bool):
        self.obs, self.pose, self.ep_goals = (np.stack(x) for x in zip(*self.pool.map('reset', [allow_ramp_start] * self.num_envs)))
        self.bufs = [dict(o = [self.obs[i].copy()], p = [self.pose[i].copy()], a = [], g = [], h = []) for i in range(self.num_envs)]
        self.stay_cnt, self.since_goal, self.seg_left = (np.zeros(self.num_envs, np.int64) for _ in range(3))
        self.seg_ang, self.ou_noise = np.zeros(self.num_envs, np.float32), np.zeros((self.num_envs, DIM_HI_CMD), np.float32)

    def _reactive_explore_acts(self) -> np.ndarray:
        for k in np.flatnonzero(self.seg_left <= 0):
            yaw = math.atan2(float(self.pose[k, 4]), float(self.pose[k, 3]))
            if abs(float(self.obs[k, 11])) > 0.22:
                self.seg_left[k], self.seg_ang[k] = int(self.rng.integers(24, 42)), (0. if abs(yaw) < math.pi / 2 else math.pi) + float(self.rng.uniform(-0.18, 0.18))
            elif float(self.pose[k, 1]) > 1.75:
                self.seg_left[k], self.seg_ang[k] = int(self.rng.integers(14, 30)), float(self.rng.choice((0., math.pi / 2, math.pi, -math.pi / 2))) + float(self.rng.uniform(-0.25, 0.25))
            else:
                self.seg_left[k], self.seg_ang[k] = int(self.rng.integers(16, 34)), yaw + float(self.rng.uniform(-1.1, 1.1))
        self.seg_left -= 1
        out = np.empty((self.num_envs, DIM_HI_CMD), np.float32)
        for i in range(self.num_envs):
            yaw, ldr = math.atan2(float(self.pose[i, 4]), float(self.pose[i, 3])), self.obs[i, DIM_ONBOARD_3D:]
            w_angs = self._ray_angs + yaw
            ang = float(self.seg_ang[i]) if abs(float(self.obs[i, 11])) > 0.22 else float(w_angs[int(np.argmax(c3_min(ldr) - 0.16 * np.abs(np.arctan2(np.sin(w_angs - self.seg_ang[i]), np.cos(w_angs - self.seg_ang[i])))))])
            mag = float(self.rng.uniform(0.84, 1.0))
            out[i] = (mag * math.cos(ang), mag * math.sin(ang))
        return out

    @torch.no_grad()
    def collect(self, policy: nn.Module | None, buf: ReplayBuffer, *, strict: bool, is_warmup: bool, noise_std: float, eps_rand: float):
        if exists(policy): policy.eval()
        for _ in range(self.collect_steps):
            explore_acts = self._reactive_explore_acts()
            base_acts = explore_acts if (is_warmup or not exists(policy)) else policy(cast_tensor(self.obs, device = self.device), norm_xyz(cast_tensor(self.ep_goals, device = self.device), self.lay), deterministic = True).cpu().numpy()
            self.ou_noise = 0.55 * self.ou_noise + self.rng.normal(0., 0.12 if (is_warmup or not exists(policy)) else noise_std, base_acts.shape).astype(np.float32)
            raw = base_acts + self.ou_noise
            acts = (raw / np.maximum(1.0, np.linalg.norm(raw, axis = -1, keepdims = True))).astype(np.float32)
            if not is_warmup and exists(policy):
                rm = self.rng.random(self.num_envs) < eps_rand
                if eps_rand > 0.025: rm[:2 if eps_rand > 0.05 else 1] = True
                acts[rm] = explore_acts[rm]

            for i, (b, r) in enumerate(zip(self.bufs, self.pool.map('step_macro', [(acts[i], strict) for i in range(self.num_envs)]))):
                next_o, next_p, fell, trunc, hit, halo, _, _ = r
                b['a'].append(acts[i].copy())
                b['g'].append(self.ep_goals[i].copy())
                b['o'].append(next_o.copy())
                b['p'].append(next_p.copy())
                b['h'].append(bool(halo))
                self.obs[i], self.pose[i], self.since_goal[i] = next_o, next_p, self.since_goal[i] + 1
                term_col = bool(strict and hit)
                if fell or term_col or trunc or len(b['a']) >= self.horizon_hi:
                    if len(b['a']) >= 2:
                        buf.store_episode(obs = np.asarray(b['o'], np.float32), pose = np.asarray(b['p'], np.float32), action = np.vstack((b['a'], np.zeros((1, DIM_HI_CMD), np.float32))), cmd_goal = np.vstack((b['g'], b['g'][-1:])), hit_obs = np.asarray(b['h'] + [False], bool), fell = bool(fell), collided = term_col)
                    self.obs[i], self.pose[i], self.ep_goals[i] = self.pool.call(i, 'reset', is_warmup or (self.rng.random() < 0.22))
                    self.ou_noise[i], self.stay_cnt[i], self.since_goal[i], self.seg_left[i] = 0., 0, 0, 0
                    self.bufs[i] = dict(o = [self.obs[i].copy()], p = [self.pose[i].copy()], a = [], g = [], h = [])
                else:
                    near = reached_goal_3d_np(self.pose[i, :3], self.ep_goals[i])
                    self.stay_cnt[i] = (self.stay_cnt[i] + 1) if near else 0
                    if self.stay_cnt[i] >= 2 or (not near and self.since_goal[i] >= 125):
                        self.ep_goals[i], self.stay_cnt[i], self.since_goal[i] = self.pool.call(i, 'next_goal'), 0, 0

def _build_crl_voxel_transitions(s_cur: np.ndarray, s_nxt: np.ndarray, all_pts: np.ndarray, vox_m: float = CRL_VOXEL_M, scale: float = CRL_METRIC_SCALE):
    to_keys = lambda pts: (v := np.floor(pts / vox_m).astype(np.int64))[:, 0] * 1000003 + v[:, 1] * 1009 + v[:, 2]
    uniq_k, inv = np.unique(to_keys(all_pts), return_inverse = True)
    n_vox = len(uniq_k)
    cnts = np.maximum(np.bincount(inv).astype(np.float32), 1.0)
    centroids = np.stack([np.bincount(inv, weights = all_pts[:, d]) / cnts for d in range(3)], axis = -1).astype(np.float32)

    i_cur, i_nxt = np.searchsorted(uniq_k, to_keys(s_cur)), np.searchsorted(uniq_k, to_keys(s_nxt))
    diff = i_cur != i_nxt
    eu_raw, ev_raw = i_cur[diff], i_nxt[diff]
    _, first = np.unique(eu_raw.astype(np.int64) * n_vox + ev_raw.astype(np.int64), return_index = True)
    eu, ev = eu_raw[first], ev_raw[first]

    keep = largest_cc_indices(n_vox, eu, ev)
    remap = np.full(n_vox, -1, np.int64)
    remap[keep] = np.arange(len(keep))
    eu, ev = remap[eu], remap[ev]
    ok = (eu >= 0) & (ev >= 0)
    centroids, eu, ev = centroids[keep], eu[ok], ev[ok]
    return centroids, eu, ev, np.linalg.norm(centroids[ev] - centroids[eu], axis = -1).astype(np.float32) * scale

class MetricCRLRayPolicy(nn.Module):
    def __init__(self, lay: MultiStoryWorldLayout, centroids: np.ndarray, distance_type: str = 'bilinear', hyperbolic_curvature: float = 0.5, num_heads: int = 16, dim_embed: int = 6, metric_scale: float = CRL_METRIC_SCALE, hidden_dim: int = 256):
        super().__init__()
        self.lay, self.distance_type, self.hyperbolic_curvature = lay, distance_type, hyperbolic_curvature
        self.num_heads, self.dim_embed, self.metric_scale = num_heads, dim_embed, metric_scale
        self.centroids_np = np.asarray(centroids, np.float32)
        self.register_buffer('centroids_t', torch.from_numpy(self.centroids_np))
        self.register_buffer('freqs', torch.tensor((1., 2., 4., 8., 16.)) * math.pi)
        self.hyp = HyperboloidHead(dim_embed, curvature = hyperbolic_curvature, depth = 0) if distance_type == 'hyperbolic' else None
        in_d = 3 + 6 * len(self.freqs)
        self.net = nn.Sequential(
            nn.Linear(in_d, hidden_dim), nn.LayerNorm(hidden_dim), SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), SiLU(),
            nn.Linear(hidden_dim, 2 * num_heads * dim_embed),
        )
        self._z_cache = self._goal_key = self._goal_dist = None

    def invalidate_cache(self): self._z_cache = self._goal_key = self._goal_dist = None

    def encode_xyz(self, xyz: Tensor) -> tuple[Tensor, Tensor]:
        c = norm_xyz(xyz, self.lay)
        ang = c[..., None] * self.freqs
        raw = self.net(cat((c, ang.sin().flatten(1), ang.cos().flatten(1)), dim = -1))
        phi, psi = rearrange(raw, 'n (two k d) -> two k n d', two = 2, k = self.num_heads, d = self.dim_embed)
        return (self.hyp(phi), self.hyp(psi)) if exists(self.hyp) else (phi, psi)

    def encode_all(self) -> tuple[Tensor, Tensor]:
        return self.encode_xyz(self.centroids_t)

    def anchored_head_dist(self, phi_s: Tensor, phi_g: Tensor, psi_g: Tensor, *, all_pairs: bool = True) -> Tensor:
        if self.distance_type == 'bilinear':
            return (einsum(phi_g, psi_g, 'k j d, k j d -> k j')[:, None, :] - einsum(phi_s, psi_g, 'k i d, k j d -> k i j')) if all_pairs else einsum(phi_g - phi_s, psi_g, 'k e d, k e d -> k e')
        if self.distance_type == 'hyperbolic':
            d_sg = hyperboloid_geodesic_dist(phi_s, psi_g, curvature = self.hyperbolic_curvature, all_pairs = all_pairs)
            d_gg = hyperboloid_geodesic_dist(phi_g, psi_g, curvature = self.hyperbolic_curvature, all_pairs = False)
            return d_sg - (d_gg[:, None, :] if all_pairs else d_gg)
        d_sg = torch.cdist(phi_s, psi_g, p = 2.) if all_pairs else (phi_s - psi_g).norm(dim = -1)
        d_gg = (phi_g - psi_g).norm(dim = -1)
        return d_sg - (d_gg[:, None, :] if all_pairs else d_gg)

    @torch.no_grad()
    def dist_all_to_goal(self, goal_xyz: np.ndarray) -> np.ndarray:
        key = tuple(round(float(v), 3) for v in goal_xyz)
        if self._goal_key == key and exists(self._goal_dist):
            return self._goal_dist
        if not exists(self._z_cache) or self.training:
            self._z_cache = self.encode_all()[0].detach()
        phi_g, psi_g = self.encode_xyz(torch.as_tensor(goal_xyz, dtype = torch.float32, device = self.centroids_t.device)[None])
        dv = self.anchored_head_dist(self._z_cache, phi_g, psi_g, all_pairs = True).max(dim = 0).values[:, 0].cpu().numpy()
        self._goal_key, self._goal_dist = key, dv
        return dv

    @torch.no_grad()
    def eval_grid_distances(self, pts: np.ndarray, gxyz: np.ndarray) -> np.ndarray:
        dv = self.dist_all_to_goal(np.asarray(gxyz, np.float32))
        return dv[np.linalg.norm(pts[:, None, :] - self.centroids_np[None, :, :], axis = -1).argmin(axis = -1)]

    @torch.no_grad()
    def forward(self, obs: Tensor, goal_n: Tensor, *, deterministic: bool = True) -> Tensor:
        obs_np, g_xyz_np, cur_xyz_np = obs.detach().cpu().numpy(), unnorm_xyz(goal_n.detach().cpu(), self.lay).numpy(), unnorm_xyz(obs[..., :3].detach().cpu(), self.lay).numpy()
        out = np.zeros((obs_np.shape[0], DIM_HI_CMD), np.float32)

        for bi in range(obs_np.shape[0]):
            cur, g_xyz = cur_xyz_np[bi], g_xyz_np[bi]
            dxy_g, dz_g = float(np.linalg.norm(g_xyz[:2] - cur[:2])), abs(float(g_xyz[2] - cur[2]))
            if dxy_g <= 0.42 and dz_g <= GOAL_TOL_Z: continue
            cy, sy = float(obs_np[bi, 3]), float(obs_np[bi, 4])
            yaw, c3 = math.atan2(sy, cy), c3_min(obs_np[bi, DIM_ONBOARD_3D:] * LIDAR_CLR_SCALE)
            sf, sl = float(obs_np[bi, 11]) * RAMP_SLOPE_SCALE, float(obs_np[bi, 12]) * RAMP_SLOPE_SCALE
            gx_z, gy_z = cy * sf - sy * sl, sy * sf + cy * sl

            if dxy_g <= 2.10 and dz_g <= 0.35:
                ang_g = math.atan2(float(g_xyz[1] - cur[1]), float(g_xyz[0] - cur[0]))
                if dxy_g <= float(c3[int(round(((ang_g - yaw) % (2. * math.pi)) / (2. * math.pi) * N_RAYS)) % N_RAYS]) - 0.16:
                    mag = min(dxy_g, HI_STEP_RANGE) / HI_STEP_RANGE
                    out[bi] = (mag * math.cos(ang_g), mag * math.sin(ang_g))
                    continue

            d_vox = self.dist_all_to_goal(g_xyz)
            dx, dy, dz = self.centroids_np[:, 0] - cur[0], self.centroids_np[:, 1] - cur[1], self.centroids_np[:, 2] - cur[2]
            rv = np.hypot(dx, dy)
            idxs = np.flatnonzero((rv <= 2.20) & (np.abs(dz - (gx_z * dx + gy_z * dy)) <= 0.42))
            if idxs.size == 0 or (ok_k := np.flatnonzero(c3 >= 0.44)).size == 0: continue
            ks = np.round(((np.arctan2(dy[idxs], dx[idxs]) - yaw) % (2. * math.pi)) / (2. * math.pi) * N_RAYS).astype(np.int64) % N_RAYS
            vis = idxs[(rv[idxs] <= (c3[ks] - 0.14)) | (rv[idxs] <= 0.38)]
            vis = vis if vis.size > 0 else idxs
            vis_pts, vis_d = self.centroids_np[vis], d_vox[vis]

            r = np.minimum(np.array((0.65, 1.15, 1.65)), c3[ok_k, None] - 0.30)
            if not (m := r >= 0.34).any(): continue
            r_m, ang_m = r[m], np.broadcast_to(yaw + RAY_ANGLES[ok_k, None], r.shape)[m]
            ca, sa = np.cos(ang_m), np.sin(ang_m)
            ray_pts = np.stack((cur[0] + r_m * ca, cur[1] + r_m * sa, cur[2] + r_m * (gx_z * ca + gy_z * sa)), axis = -1).astype(np.float32)
            scores = vis_d[np.linalg.norm(ray_pts[:, None, :] - vis_pts[None, :, :], axis = -1).argmin(axis = -1)]
            best = int(np.argmin(scores)) if deterministic else int(np.random.choice(len(scores), p = (p := np.exp(np.clip(-(scores - scores.min()) / 0.10, -20., 0.))) / p.sum()))
            mag = min(float(r_m[best]), HI_STEP_RANGE) / HI_STEP_RANGE
            out[bi] = (mag * float(ca[best]), mag * float(sa[best]))
        return torch.from_numpy(out).to(obs.device)

def _extract_transitions(episodes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sc_l, sn_l, ap_l = [], [], []
    for p, h in episodes:
        ap_l.append(p)
        L = len(p) - 1
        for k in (1, 2):
            if L <= k or (idxs := np.flatnonzero((~h[:L]) if k == 1 else (~h[:L - 1] & ~h[1:L]))).size == 0: continue
            a, b = p[idxs], p[idxs + k]
            dist = np.linalg.norm(b - a, axis = -1) if k == 1 else (np.linalg.norm(p[idxs + 1] - a, axis = -1) + np.linalg.norm(b - p[idxs + 1], axis = -1))
            if (valid := (dist > 0.02) & (dist < 1.8)).any():
                sc_l.append(a[valid])
                sn_l.append(b[valid])
    return np.concatenate(sc_l).astype(np.float32), np.concatenate(sn_l).astype(np.float32), np.concatenate(ap_l).astype(np.float32)

def _buf_transitions(buf: ReplayBuffer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = next(iter(buf.dataloader(batch_size = buf.num_episodes, to_named_tuple = ('pose', 'hit_obs', '_lens'), shuffle = False)))
    return _extract_transitions((b.pose[i, :int(b.lens[i]), :3].numpy(), b.hit_obs[i, :int(b.lens[i]) - 1].numpy()) for i in range(buf.num_episodes))

# evaluation, plots & cutaway showcase MP4

def build_benchmark_routes(lay: MultiStoryWorldLayout, seed: int = 2026) -> list[dict]:
    rng, px = np.random.default_rng(seed), '' if lay.num_houses == 1 else 'h0_'
    specs = (
        ('f0_living', 'f0_dining'), ('f0_dining', 'f0_kitchen'), ('f1_master', 'f1_guest'), ('f1_guest', 'f1_office'), ('f2_studio', 'f2_lounge'), ('f2_lounge', 'f2_library'),
        ('f0_living', 'f1_master'), ('f0_dining', 'f1_office'), ('f1_master', 'f0_dining'), ('f1_guest', 'f0_living'), ('f1_master', 'f2_lounge'), ('f1_office', 'f2_studio'), ('f2_lounge', 'f1_master'), ('f2_studio', 'f1_guest'),
        ('f0_dining', 'f2_lounge'), ('f0_living', 'f2_studio'), ('f0_kitchen', 'f2_library'), ('f0_living', 'f2_lounge'), ('f0_dining', 'f2_studio'),
        ('f2_lounge', 'f0_dining'), ('f2_studio', 'f0_living'), ('f2_library', 'f0_kitchen'), ('f2_lounge', 'f0_living'), ('f2_studio', 'f0_dining'),
    )
    out = []
    for sr, gr in specs:
        rs, rg = lay.rooms[f'{px}{sr}'], lay.rooms[f'{px}{gr}']
        out.append(dict(
            route = f'{rs.display} -> {rg.display}', start_room = rs.name, goal_room = rg.name,
            start_floor = rs.floor, goal_floor = rg.floor, floor_delta = abs(rg.floor - rs.floor),
            start_xyz = lay.sample_point_in_room(rs.name, rng, extra_pad = 0.14),
            goal_xyz = lay.sample_point_in_room(rg.name, rng, extra_pad = 0.14),
            start_yaw = float(rng.uniform(-math.pi, math.pi)),
        ))
    return out

def _summarize_route(ep: dict, lay: MultiStoryWorldLayout, xyz_arr: np.ndarray, skills: list[str], reached: bool, first_reach: int, fell: bool, collided: bool, frames: list) -> dict:
    path_len = float(np.linalg.norm(np.diff(xyz_arr, axis = 0), axis = -1).sum()) if len(xyz_arr) > 1 else 0.
    opt_dist = get_geodesic_oracle(lay).shortest_path(np.asarray(ep['start_xyz'], np.float32), np.asarray(ep['goal_xyz'], np.float32))
    return {
        **ep, 'reached': bool(reached), 'first_reach': int(first_reach), 'arrival_s': round(float(first_reach * HIGH_STEP_DT), 2),
        'opt_dist': round(opt_dist, 2), 'path_len': round(path_len, 2),
        'spl': round(float(opt_dist / max(path_len, opt_dist, 1e-4)), 4) if reached else 0.,
        'fell': bool(fell), 'collided': bool(collided), 'traj_xyz': xyz_arr, 'traj_skills': skills, 'frames': frames,
    }

@torch.no_grad()
def eval_hier_suite(lay: MultiStoryWorldLayout, policy: nn.Module, device: torch.device, pool: SubprocPool, *, max_steps: int = 560, seed: int = 2026) -> dict:
    routes, n_w, results = build_benchmark_routes(lay, seed = seed), len(pool.conns), []
    with temp_eval(policy):
        for s_i in range(0, len(routes), n_w):
            chunk = routes[s_i : s_i + n_w]
            k = len(chunk)
            init = [pool.call(wi, 'reset_fixed', (ep['start_xyz'], ep['start_yaw'], ep['goal_xyz'])) for wi in range(n_w) for ep in (chunk[wi] if wi < k else chunk[0],)]
            obs_np, pose_np = np.stack([x[0] for x in init]), np.stack([x[1] for x in init])
            goals_np = np.stack([chunk[wi]['goal_xyz'] if wi < k else chunk[0]['goal_xyz'] for wi in range(n_w)]).astype(np.float32)
            goals_n = norm_xyz(cast_tensor(goals_np, device = device), lay)
            active, reached, fell_a, col_a = np.array([wi < k for wi in range(n_w)], bool), np.zeros(n_w, bool), np.zeros(n_w, bool), np.zeros(n_w, bool)
            first_reach, dwell, tick_cnt = np.full(n_w, max_steps, np.int64), np.zeros(n_w, np.int64), np.zeros(n_w, np.int64)
            trajs, skills = [[pose_np[wi, :3].copy()] for wi in range(n_w)], [[] for _ in range(n_w)]

            for _ in range(max_steps // HI_MACRO_STEPS):
                if not active.any(): break
                act_np = policy(cast_tensor(obs_np, device = device), goals_n, deterministic = True).cpu().numpy()
                act_np[~active] = 0.0
                res = pool.map('step_macro', [(act_np[wi], True) for wi in range(n_w)])
                obs_np, pose_np = np.stack([r[0] for r in res]), np.stack([r[1] for r in res])
                for wi in np.flatnonzero(active):
                    for p3, sk in zip(res[wi][6], res[wi][7]):
                        tick_cnt[wi] += 1
                        trajs[wi].append(p3)
                        skills[wi].append(sk)
                        if reached_goal_3d_np(p3, goals_np[wi]):
                            first_reach[wi] = int(tick_cnt[wi]) if not reached[wi] else first_reach[wi]
                            reached[wi], dwell[wi] = True, dwell[wi] + 1
                            if dwell[wi] >= 3:
                                active[wi] = False
                                break
                    if active[wi] and (res[wi][4] or res[wi][2]):
                        col_a[wi], fell_a[wi], active[wi] = bool(res[wi][4]), bool(res[wi][2] and not res[wi][4]), False
            for wi in range(k):
                results.append(_summarize_route(chunk[wi], lay, np.asarray(trajs[wi], np.float32), skills[wi], bool(reached[wi]), int(first_reach[wi]), bool(fell_a[wi]), bool(col_a[wi]), []))

    r0, r1, r2 = ([r for r in results if r['floor_delta'] == d] for d in (0, 1, 2))
    ok = [r for r in results if r['reached']]
    pct = lambda xs, key = 'reached': round(100. * float(np.mean([x[key] for x in xs])), 1) if xs else 0.
    return dict(
        num_routes = len(results), reach = pct(results), reach_0f = pct(r0), reach_1f = pct(r1), reach_2f = pct(r2),
        reach_2f_up = pct([r for r in r2 if r['goal_floor'] > r['start_floor']]),
        reach_2f_dn = pct([r for r in r2 if r['goal_floor'] < r['start_floor']]),
        col = pct(results, 'collided'), falls = pct(results, 'fell'),
        spl = round(float(np.mean([r['spl'] for r in results])), 4),
        arrival_s = round(float(np.mean([r['arrival_s'] for r in ok])), 2) if ok else 0.,
        results = results,
    )

format_suite_log = lambda tag, ev: f'{tag} | reach={ev["reach"]:5.1f}% (0F={ev["reach_0f"]:4.0f}% 1F={ev["reach_1f"]:4.0f}% 2F={ev["reach_2f"]:4.0f}% [up={ev["reach_2f_up"]:3.0f}% dn={ev["reach_2f_dn"]:3.0f}%]) SPL={ev["spl"]:.3f} t={ev["arrival_s"]:.1f}s col={ev["col"]:4.1f}% fall={ev["falls"]:4.1f}%'

@torch.no_grad()
def eval_distance_correlation_and_map(policy: MetricCRLRayPolicy, lay: MultiStoryWorldLayout, out_path: Path | None, title: str) -> dict:
    oracle, pts, px = get_geodesic_oracle(lay), lay.free_points[::3], '' if lay.num_houses == 1 else 'h0_'
    rhos, fig = {}, (plt.figure(figsize = (15.0, 8.6), dpi = 135) if exists(out_path) else None)
    for row, rn in enumerate((f'{px}f2_lounge', f'{px}f0_dining')):
        rpts = lay.room_free_points[rn]
        gxyz = rpts[int(np.argmin(((rpts - np.median(rpts, axis = 0)[None]) ** 2).sum(-1)))]
        pred_d, true_d = policy.eval_grid_distances(pts, gxyz), oracle.all_distances_to(gxyz)[::3]
        rho = float(spearmanr(pred_d[np.isfinite(true_d)], true_d[np.isfinite(true_d)]).statistic)
        rhos[rn] = round(rho, 4)
        if not exists(fig): continue
        vmin, vmax = float(np.percentile(pred_d, 2)), float(np.percentile(pred_d, 98))
        for f in range(NUM_FLOORS):
            ax, zf = fig.add_subplot(2, 3, row * 3 + f + 1), f * STORY_H
            ax.set_facecolor('#dde2e6')
            for s in lay.surfaces:
                if (s.kind == 'floor' and s.floor == f) or (s.kind == 'ramp' and s.floor in (f, f - 1)):
                    ax.add_patch(patches.Rectangle((s.x0, s.y0), s.x1 - s.x0, s.y1 - s.y0, facecolor = '#f4ede2' if s.kind == 'floor' else ('#fde6d2' if s.floor == 0 else '#f9dbe6'), edgecolor = '#888', lw = 0.5, zorder = 0))
                    if s.kind == 'ramp':
                        ax.text(0.5 * (s.x0 + s.x1), 0.5 * (s.y0 + s.y1), 'RAMP 0->1 ->' if s.floor == 0 else '<- RAMP 1->2', fontsize = 7.0, color = '#9f1239', ha = 'center', va = 'center', fontweight = 'bold', zorder = 5)
            for b in lay.obstacles:
                if b.cz - b.hz <= zf + 0.80 and b.cz + b.hz >= zf + 0.15:
                    ax.add_patch(patches.Rectangle((b.cx - b.hx, b.cy - b.hy), 2 * b.hx, 2 * b.hy, facecolor = '#a68769' if b.kind == 'furniture' else ('#475569' if b.kind == 'guardrail' else '#292524'), edgecolor = 'none', zorder = 4 if b.kind != 'furniture' else 3))
            for rd in lay.rooms.values():
                if rd.floor == f and not rd.is_hall:
                    ax.text(0.5 * (rd.x0 + rd.x1), rd.y0 + 0.45, rd.display.upper(), fontsize = 7.0, color = '#555', alpha = 0.75, ha = 'center', fontweight = 'bold', zorder = 1)
            m = (np.abs(pts[:, 2] - zf) <= 0.15) | ((pts[:, 2] > zf) & (pts[:, 2] < zf + STORY_H))
            sc = ax.scatter(pts[m, 0], pts[m, 1], c = pred_d[m], cmap = 'viridis_r', vmin = vmin, vmax = vmax, s = 18, alpha = 0.90, zorder = 2)
            if lay.rooms[rn].floor == f:
                ax.scatter([gxyz[0]], [gxyz[1]], c = '#fbbf24', edgecolors = '#111', s = 150, marker = '*', zorder = 8)
            ax.set(xlim = (lay.cx - lay.half_w, lay.cx + lay.half_w), ylim = (lay.cy - lay.half_h, lay.cy + lay.half_h), aspect = 'equal', xticks = [], yticks = [], title = f'Floor {f} (z={zf:.1f}m) -> {lay.rooms[rn].display} | rho={rho:.3f}')
            if f == 2: fig.colorbar(sc, ax = ax, fraction = 0.042, pad = 0.03)
    if exists(fig) and exists(out_path):
        fig.suptitle(f'{title} — Learned 3-Story Geodesic Distance (mean Spearman rho = {np.mean(list(rhos.values())):.3f})', fontsize = 12.0, fontweight = 'bold')
        fig.tight_layout(rect = [0, 0, 1, 0.96])
        out_path.parent.mkdir(parents = True, exist_ok = True)
        fig.savefig(str(out_path), bbox_inches = 'tight')
        plt.close(fig)
    return dict(per_room = rhos, mean_spearman = round(float(np.mean(list(rhos.values()))), 4))

def save_multistory_trajectory_gallery(lay: MultiStoryWorldLayout, results: list[dict], out_path: Path, title: str):
    picks = ([r for r in results if r['floor_delta'] == 2][:4] + [r for r in results if r['floor_delta'] == 1][:2])[:6]
    fig = plt.figure(figsize = (16.5, 9.5), dpi = 135)
    for idx, r in enumerate(picks):
        ax = fig.add_subplot(2, 3, idx + 1, projection = '3d')
        for s in lay.surfaces:
            ax.plot_surface(np.array([[s.x0, s.x1], [s.x0, s.x1]]), np.array([[s.y0, s.y0], [s.y1, s.y1]]), np.array([[s.z0, s.z1], [s.z0, s.z1]]), color = '#e5dccb' if s.kind == 'floor' else ('#f59e0b' if s.floor == 0 else '#ec4899'), alpha = 0.28 if s.kind == 'floor' else 0.45, edgecolor = '#888', linewidth = 0.3)
        xyz, g = r['traj_xyz'], r['goal_xyz']
        for i, sk in enumerate(r['traj_skills']):
            ax.plot(xyz[i:i + 2, 0], xyz[i:i + 2, 1], xyz[i:i + 2, 2] + 0.08, color = SKILL_COLORS.get(sk, '#2563eb'), lw = 2.2)
        ax.scatter([xyz[0, 0]], [xyz[0, 1]], [xyz[0, 2] + 0.12], c = '#111', s = 50, zorder = 10)
        ax.scatter([g[0]], [g[1]], [g[2] + 0.12], c = '#fbbf24', edgecolors = '#111', s = 140, marker = '*', zorder = 10)
        tag = f'OK ({r["arrival_s"]:.1f}s SPL={r["spl"]:.2f})' if r['reached'] else ('COL' if r['collided'] else ('FELL' if r['fell'] else 'TO'))
        ax.set_title(f'{r["route"]}\n{tag}', fontsize = 8.5, color = '#15803d' if r['reached'] else '#dc2626', fontweight = 'bold')
        ax.set(xlim = (lay.cx - lay.half_w, lay.cx + lay.half_w), ylim = (lay.cy - lay.half_h, lay.cy + lay.half_h), zlim = (0, 2 * STORY_H + 0.6), xticks = [], yticks = [], zticks = [0.0, STORY_H, 2 * STORY_H])
        ax.view_init(elev = 26, azim = -62)
    fig.legend(handles = [patches.Patch(color = c, label = k) for k, c in SKILL_COLORS.items()], loc = 'lower center', ncol = len(SKILL_COLORS), frameon = True, fontsize = 8.5)
    fig.suptitle(title, fontsize = 12.0, fontweight = 'bold', y = 0.99)
    fig.tight_layout(rect = [0, 0.04, 1, 0.96])
    out_path.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(str(out_path), bbox_inches = 'tight')
    plt.close(fig)

def _render_hud_frame(ren, vis_env, lay, cam_over, cam_follow, kin, sk_lbl, mode_tag, route, goal_xyz):
    if hasattr(ren, '_gl_context') and exists(ren._gl_context): ren._gl_context.make_current()
    ren.update_scene(vis_env.data, camera = cam_over, scene_option = vis_env._view_opt)
    left = ren.render().copy()
    ren.update_scene(vis_env.data, camera = cam_follow, scene_option = vis_env._view_opt)
    pil = Image.fromarray(np.concatenate((left, ren.render().copy()), axis = 1))
    draw = ImageDraw.Draw(pil)
    loc = lay.room_of(kin['x'], kin['y'], kin['z'])
    disp = lay.rooms[loc].display if loc in lay.rooms else loc.upper()
    d3 = float(np.linalg.norm(np.array((kin['x'], kin['y'], kin['z'])) - goal_xyz))
    draw.rectangle([0, 0, 1280, 36], fill = (15, 19, 25))
    draw.text((14, 10), f'ASIMOV-1 | {mode_tag} | {route} | At: {disp} (z={kin["z"]:.2f}m, slope={math.degrees(math.atan(kin["slope_fwd"])):+.0f}deg) | d3D={d3:.1f}m', fill = (238, 242, 248))
    draw.rectangle([1072, 6, 1268, 30], fill = SKILL_RGB.get(sk_lbl, (100, 200, 140)))
    draw.text((1084, 11), f'SKILL: {sk_lbl}', fill = (255, 255, 255))
    return np.asarray(pil)

@torch.no_grad()
def render_hier_showcase_video(ramp_ckpt: str | Path, local_ckpt: str | Path, policy: nn.Module, device: torch.device, results: list[dict], out_mp4: Path, *, lay: MultiStoryWorldLayout, num_clips: int = 4, max_steps: int = 560, mode_tag: str = 'HYPERBOLIC CRL'):
    ok = [r for r in results if r['reached'] and not r['collided'] and not r['fell']]
    by_sc = lambda xs, w: sorted(xs, key = lambda r: r['opt_dist'] + w * r['spl'], reverse = True)
    cands = list({r['route']: r for pool in (by_sc([r for r in ok if r['floor_delta'] == 2 and r['goal_floor'] > r['start_floor']], 10.)[:2], by_sc([r for r in ok if r['floor_delta'] == 2 and r['goal_floor'] < r['start_floor']], 10.)[:2], by_sc(ok, 5.)) for r in pool}.values())
    vis_env = AsimovMultiStoryEnv(ramp_ckpt, horizon = max_steps, seed = 7777, include_visual = True, layout = lay)
    local_sk, ren = LoadedLocalNavSkill(local_ckpt, device = 'cpu'), mujoco.Renderer(vis_env.model, height = 520, width = 640)
    cam_over, cam_follow = mujoco.MjvCamera(), mujoco.MjvCamera()
    cam_over.type = cam_follow.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_over.lookat[:], cam_over.distance, cam_over.azimuth, cam_over.elevation = (lay.cx, lay.cy + 0.5, 1.72), 14.4, -74., -22.

    all_frames, clips = [], 0
    try:
        with temp_eval(policy):
            for ep in cands:
                if clips >= num_clips: break
                obs, pose = vis_env.reset(start_xyz = ep['start_xyz'], start_yaw = ep['start_yaw'], goal_xyz = ep['goal_xyz'])[:2]
                local_sk.reset()
                goal_xyz = np.asarray(ep['goal_xyz'], np.float32)
                goal_n = norm_xyz(cast_tensor(goal_xyz, device = device)[None], lay)
                vis_env.model.geom_pos[vis_env.handles['goal_marker']] = (*goal_xyz[:2], float(goal_xyz[2]) + 0.015)
                vis_env.model.geom_pos[vis_env.handles['goal_beacon']] = (*goal_xyz[:2], float(goal_xyz[2]) + 0.65)
                s_xyz = np.asarray(ep['start_xyz'], np.float64)
                sm = SimpleNamespace(look = np.array((s_xyz[0], s_xyz[1], s_xyz[2] + 0.68)), az = -82. if s_xyz[1] >= 1.8 else (90. if s_xyz[1] < 0.2 else (0. if s_xyz[0] <= 0. else 180.)), dist = 2.6, el = -10., sub = 0, frames = [])

                def on_sub(_s, kin, sk_lbl):
                    cur, sm.sub = sm.sub, sm.sub + 1
                    if not divisible_by(cur, 4): return
                    sm.look = 0.82 * sm.look + 0.18 * np.array((kin['x'], kin['y'], kin['z'] + 0.68))
                    az_t, d_t, el_t = (-78., 3.0, -14.) if kin['y'] >= 1.75 else ((90., 2.6, -9.) if kin['y'] < 0.25 else (math.degrees(kin['yaw']), 2.15, -10.))
                    sm.az, sm.dist, sm.el = sm.az + 0.15 * (((az_t - sm.az + 180.) % 360.) - 180.), sm.dist + 0.15 * (d_t - sm.dist), sm.el + 0.15 * (el_t - sm.el)
                    cam_follow.lookat[:], cam_follow.distance, cam_follow.azimuth, cam_follow.elevation = sm.look, sm.dist, sm.az, sm.el
                    sm.frames.append(_render_hud_frame(ren, vis_env, lay, cam_over, cam_follow, kin, sk_lbl, mode_tag, ep['route'], goal_xyz))

                traj_xyz, traj_sk, reached, first_reach, dwell, fell, col, tgt_raw, is_hold = [pose[:3].copy()], [], False, max_steps, 0, False, False, pose[:2].copy(), True
                for st in range(1, max_steps + 1):
                    if (st - 1) % HI_MACRO_STEPS == 0:
                        a_hi = policy(cast_tensor(obs, device = device)[None], goal_n, deterministic = True)[0].cpu().numpy()
                        is_hold = math.hypot(float(a_hi[0]), float(a_hi[1])) < 0.14
                        tgt_raw = pose[:2].copy() if is_hold else np.array((pose[0] + HI_STEP_RANGE * a_hi[0], pose[1] + HI_STEP_RANGE * a_hi[1]), np.float32)
                    tgt_xy = pose[:2].copy() if is_hold else lidar_safe_target(obs, pose, float(tgt_raw[0] - pose[0]), float(tgt_raw[1] - pose[1]))
                    obs, pose, tfell, _, hit, sk = vis_env.step(local_sk.step(obs, pose, tgt_xy), fail_on_collision = True, on_substep_fn = on_sub)
                    traj_xyz.append(pose[:3].copy())
                    traj_sk.append(sk)
                    if hit or tfell:
                        col, fell = bool(hit), bool(tfell and not hit)
                        break
                    if reached_goal_3d_np(pose[:3], goal_xyz):
                        first_reach, reached, dwell = (st if not reached else first_reach), True, dwell + 1
                        if dwell >= 3: break
                ev = _summarize_route(ep, lay, np.asarray(traj_xyz, np.float32), traj_sk, reached, first_reach, fell, col, sm.frames)
                if ev['reached'] and not ev['collided'] and not ev['fell'] and ev['frames']:
                    all_frames.extend(ev['frames'] + [ev['frames'][-1]] * 12)
                    clips += 1
                    print(f'  [Clip {clips}/{num_clips}] {ep["route"]} | t={ev["arrival_s"]:.1f}s opt={ev["opt_dist"]:.1f}m SPL={ev["spl"]:.2f}', flush = True)
    finally:
        if hasattr(ren, '_gl_context') and exists(ren._gl_context): ren._gl_context.make_current()
        ren.close()
    if all_frames:
        out_mp4.parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(str(out_mp4), all_frames, fps = 22, codec = 'libx264', quality = 8, macro_block_size = 1)
        imageio.mimsave(str(out_mp4.with_suffix('.webp')), [np.asarray(Image.fromarray(fr).resize((760, 309), Image.Resampling.LANCZOS)) for fr in all_frames[::3]], fps = 8, loop = 0)

# CLI entrypoints

def verify_env(num_houses: int = 1, house_spacing: float = 8.0):
    lay = build_multistory_layout(num_houses = num_houses, house_spacing = house_spacing)
    comps = get_geodesic_oracle(lay).connected_components()
    print(f'[3-Story House] houses={num_houses} rooms={len(lay.rooms)} free_pts={len(lay.free_points)} ramp={RAMP_ANGLE_DEG:.2f}deg comps={comps[:3]}', flush = True)
    assert len(comps) == 1 or comps[0] >= 0.995 * len(lay.free_points)
    model, _, home_qpos, home_ctrl = build_multistory_house_model(lay, include_visual = False)
    data = mujoco.MjData(model)
    data.qpos[:len(home_qpos)], data.ctrl[:] = home_qpos, home_ctrl
    t0 = time.perf_counter()
    for _ in range(250): mujoco.mj_step(model, data, nstep = N_SUBSTEPS)
    dt = time.perf_counter() - t0
    print(f'[Physics] 250 steps (5.0s sim) in {dt:.2f}s ({5.0 / dt:.2f}x realtime)', flush = True)

def train_hier_crl(
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt', local_ckpt: str = './skills/asimov_multistory/local_nav.pt',
    out_dir: str = './videos/asimov_multistory_crl_bellman', distance_type: str = 'bilinear', hyperbolic_curvature: float = 0.5,
    infonce_pos_weight: float = 0.0, num_heads: int = 16, dim_embed: int = 6, num_houses: int = 1, house_spacing: float = 8.0,
    explore_iters: int = 36, crl_steps: int = 3500, rounds: int = 2, closed_loop_iters: int = 12, target_reach: float = 90.0,
    num_envs: int = 8, horizon_hi: int = 340, collect_steps: int = 180, cache_buf: str | None = None, seed: int = 42,
    skip_video: bool = False, device: str | None = None,
):
    """Train Level-3 Goal-Anchored Bellman CRL + 1-step ceiling (Wang et al., ICML 2023)."""
    assert distance_type in ('bilinear', 'hyperbolic', 'euclidean') and infonce_pos_weight >= 0.
    dev, rng, t0, out_path = select_device(device), _seed_all(seed), time.perf_counter(), Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    lay = build_multistory_layout(num_houses = num_houses, house_spacing = house_spacing)

    temps = (2.0, 10.0) if infonce_pos_weight == 0. else (1.5, 8.0)
    nce_weights = (0.16, 0.75) if infonce_pos_weight == 0. else (0.14, 0.55)
    meta = dict(
        hierarchical = True, algorithm = f'{distance_type}_crl_goal_anchored_bellman',
        step_ceiling_aux_loss = True, step_ceiling_mode = 'bellman', goal_anchored = True,
        infonce_pos_weight = infonce_pos_weight, temps = temps, nce_weights = nce_weights, num_heads = num_heads,
        dim_embed = dim_embed, distance_type = distance_type, hyperbolic_curvature = hyperbolic_curvature,
        num_houses = num_houses, house_spacing = house_spacing,
    )
    buf = ReplayBuffer(None, max_episodes = 800, max_timesteps = horizon_hi + 1, fields = dict(obs = ('float', DIM_CRITIC_OBS), pose = ('float', DIM_POSE_3D), action = ('float', DIM_HI_CMD), cmd_goal = ('float', DIM_GOAL_3D), hit_obs = 'bool'), meta_fields = dict(fell = 'bool', collided = 'bool'), circular = True)
    ckpt_file, best_sc, best_pol, history, base_tr = out_path / f'asimov_multistory_crl_{distance_type}.pt', -1e9, None, [], None
    suite_score = lambda ev: ev['reach'] + 0.50 * ev['reach_2f'] + 22.0 * ev['spl'] - 0.50 * ev['col'] - 0.80 * ev['falls']
    print(f'[Level-3 CRL] goal-anchored {distance_type} + bellman ceiling (posw={infonce_pos_weight:g}, K={num_heads}, d={dim_embed}) -> {out_path}', flush = True)

    with SubprocPool(_hier_worker_loop, [(str(ramp_ckpt), str(local_ckpt), horizon_hi, seed + 4000 + 100 * i, num_houses, house_spacing) for i in range(num_envs)]) as pool:
        rollouts = HierRolloutState(pool, lay, num_envs, horizon_hi, rng, dev, collect_steps = collect_steps)
        if exists(cache_buf) and Path(cache_buf).exists():
            saved = torch.load(cache_buf, map_location = 'cpu', weights_only = False)
            base_tr = (saved['s_cur'].numpy(), saved['s_nxt'].numpy(), saved['all_pts'].numpy()) if 's_cur' in saved else _extract_transitions((ep['pose'], ep['hit']) for ep in saved['eps'])
            print(f'  [CRL Seed] Loaded {len(base_tr[0])} transitions from {cache_buf}', flush = True)
        else:
            for _ in tqdm(range(explore_iters), desc = '[L3 CRL Explore]', unit = 'it'):
                rollouts.collect(None, buf, strict = False, is_warmup = True, noise_std = 0.12, eps_rand = 1.0)
            if exists(cache_buf) and buf.num_episodes > 0:
                sc0, sn0, ap0 = _buf_transitions(buf)
                Path(cache_buf).parent.mkdir(parents = True, exist_ok = True)
                torch.save(dict(s_cur = torch.from_numpy(sc0), s_nxt = torch.from_numpy(sn0), all_pts = torch.from_numpy(ap0)), cache_buf)

        for rnd in range(1, rounds + 1):
            parts = ([base_tr] if exists(base_tr) else []) + ([_buf_transitions(buf)] if buf.num_episodes > 0 else [])
            s_cur_np, s_nxt_np, all_pts_np = (np.concatenate(xs, axis = 0) for xs in zip(*parts))
            centroids, eu_np, ev_np, ec_np = _build_crl_voxel_transitions(s_cur_np, s_nxt_np, all_pts_np)
            n_vox, e_u, e_v, e_c = len(centroids), torch.from_numpy(eu_np).to(dev), torch.from_numpy(ev_np).to(dev), torch.from_numpy(ec_np).to(dev)

            torch.manual_seed(seed + rnd - 1)
            policy = MetricCRLRayPolicy(lay, centroids, distance_type = distance_type, hyperbolic_curvature = hyperbolic_curvature, num_heads = num_heads, dim_embed = dim_embed).to(dev)
            opt = AdamW(policy.parameters(), lr = 2.5e-3, weight_decay = 1e-4)
            sched = CosineAnnealingLR(opt, T_max = crl_steps, eta_min = 8e-5)
            policy.train()
            viol_mean = 0.0
            for step in range(crl_steps):
                phi, psi = policy.encode_all()
                stiff = 0.15 + 2.85 * ((step / max(1, crl_steps - 1)) ** 1.5)
                d_edge = policy.anchored_head_dist(phi[:, e_u], phi[:, e_v], psi[:, e_v], all_pairs = False)
                ei, gi = torch.randint(0, len(e_u), (min(512, len(e_u)),), device = dev), torch.randint(0, n_vox, (min(96, n_vox),), device = dev)
                d_ug = policy.anchored_head_dist(phi[:, e_u[ei]], phi[:, gi], psi[:, gi], all_pairs = True)
                d_vg = policy.anchored_head_dist(phi[:, e_v[ei]], phi[:, gi], psi[:, gi], all_pairs = True)
                l_ceil = stiff * (
                    step_ceiling_loss(d_edge, step_cost = e_c[None, :], quad_weight = 400., lin_weight = 8.) +
                    bellman_step_ceiling_loss(d_ug, d_vg, step_cost = e_c[ei], quad_weight = 400., lin_weight = 8.)
                )
                if step == crl_steps - 1: viol_mean = float(F.relu(d_ug - d_vg - e_c[ei][None, :, None]).detach().mean().item())
                s_idx, g_idx = torch.randint(0, n_vox, (160,), device = dev), torch.randint(0, n_vox, (160,), device = dev)
                dk = policy.anchored_head_dist(phi[:, s_idx], phi[:, g_idx], psi[:, g_idx], all_pairs = True)
                dist_mat = dk[0] if num_heads == 1 else (0.12 * torch.logsumexp(dk / 0.12, dim = 0) - 0.12 * math.log(num_heads))
                l_nce = multi_temp_infonce_loss(dist_mat, temps = temps, weights = nce_weights, pos_weight = infonce_pos_weight, symmetric = True)
                step_opt(opt, l_nce + l_ceil + 1e-3 * (phi.square().mean() + psi.square().mean()), policy.parameters(), max_norm = 2.0)
                sched.step()

            policy.eval()
            policy.invalidate_cache()
            ev = eval_hier_suite(lay, policy, dev, pool)
            rho = eval_distance_correlation_and_map(policy, lay, None, '')['mean_spearman']
            history.append(dict(round = rnd, elapsed_s = round(time.perf_counter() - t0, 1), voxels = n_vox, edges = len(eu_np), viol = round(viol_mean, 5), rho = rho, **{k: ev[k] for k in ('reach', 'reach_0f', 'reach_1f', 'reach_2f', 'reach_2f_up', 'reach_2f_dn', 'spl', 'col', 'falls')}))
            if (sc := suite_score(ev)) >= best_sc:
                best_sc, best_pol, ev_final = sc, copy.deepcopy(policy).cpu(), ev
                torch.save(dict(policy = best_pol.state_dict(), centroids = best_pol.centroids_np, meta = meta, history = history), ckpt_file)
            print(format_suite_log(f'  [L3 CRL-{distance_type[:3].upper()} R{rnd}/{rounds}] ({time.perf_counter()-t0:4.0f}s) | vox={n_vox} rho={rho:.4f}', ev), flush = True)
            if ev['reach'] >= target_reach and ev['falls'] <= 8.5: break
            if rnd < rounds:
                rollouts.reset_state(allow_ramp_start = False)
                for _ in range(closed_loop_iters):
                    rollouts.collect(policy, buf, strict = False, is_warmup = False, noise_std = 0.14, eps_rand = 0.25)

    policy = best_pol.to(dev).eval()
    policy.invalidate_cache()

    geom_lbl = dict(bilinear = f'Goal-Anchored Bilinear R^{dim_embed}', hyperbolic = f'Goal-Anchored Hyperbolic H^{dim_embed}_{{{hyperbolic_curvature}}}', euclidean = f'Goal-Anchored Euclidean R^{dim_embed}')[distance_type]
    tag = f'{geom_lbl} CRL + Bellman Ceiling (K={num_heads})'
    rho_final = eval_distance_correlation_and_map(policy, lay, out_path / 'geodesic_distance_map.png', tag)
    print('\n' + format_suite_log(f'[FINAL {tag}]', ev_final) + f' | rho={rho_final["mean_spearman"]:.4f}', flush = True)
    save_multistory_trajectory_gallery(lay, ev_final['results'], out_path / 'multistory_trajectories.png', f'Asimov-1 3-Story House — {tag} (reach={ev_final["reach"]:.1f}%, 2F={ev_final["reach_2f"]:.0f}%, SPL={ev_final["spl"]:.3f})')
    if not skip_video:
        render_hier_showcase_video(ramp_ckpt, local_ckpt, policy, dev, ev_final['results'], out_path / f'asimov_multistory_crl_{distance_type}.mp4', lay = lay, mode_tag = tag.upper())

    summary = dict(
        meta = meta, geodesic_spearman = rho_final, final = {k: v for k, v in ev_final.items() if k != 'results'},
        routes = [dict(route = r['route'], floor_delta = r['floor_delta'], reached = r['reached'], opt_dist = r['opt_dist'], path_len = r['path_len'], spl = r['spl'], arrival_s = r['arrival_s'], col = r['collided'], fell = r['fell']) for r in ev_final['results']],
        history = history, total_s = round(time.perf_counter() - t0, 1),
    )
    (out_path / 'metrics.json').write_text(json.dumps(summary, indent = 2))
    return summary

def compare(ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt', local_ckpt: str = './skills/asimov_multistory/local_nav.pt', out_root: str = './videos/asimov_multistory_compare', cache_buf: str | None = None, seed: int = 42, device: str | None = None):
    """Controlled Bilinear vs Hyperbolic Goal-Anchored Bellman CRL benchmark on identical seed & data."""
    buf_path = default(cache_buf, f'{out_root}/explore_cache.pt')
    res_bil = train_hier_crl(ramp_ckpt = ramp_ckpt, local_ckpt = local_ckpt, out_dir = f'{out_root}/bilinear', distance_type = 'bilinear', cache_buf = buf_path, seed = seed, skip_video = True, device = device)
    res_hyp = train_hier_crl(ramp_ckpt = ramp_ckpt, local_ckpt = local_ckpt, out_dir = f'{out_root}/hyperbolic', distance_type = 'hyperbolic', cache_buf = buf_path, seed = seed, skip_video = True, device = device)
    for name, r in (('Bilinear (R^6)    ', res_bil), ('Hyperbolic (c=0.5)', res_hyp)):
        print(format_suite_log(f'  {name}', r['final']) + f' | rho={r["geodesic_spearman"]["mean_spearman"]:.4f}', flush = True)
    return dict(bilinear = res_bil, hyperbolic = res_hyp)

if __name__ == '__main__':
    fire.Fire(dict(verify_env = verify_env, train_ramp_skill = train_ramp_skill, train_local_skill = train_local_skill, train_hier_crl = train_hier_crl, compare = compare))
