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
#     "pillow",
#     "supermimic-pytorch>=0.4.4",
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
Hyperbolic Geodesic Contrastive RL + 2-Segment Latent CEM-AWR + Safe-CRL for Asimov-1 (25-DOF humanoid)
navigation in a 5-room SceneSmith apartment (House/scene_195).

  - Low-level locomotion (`omni.pt`): unified adversarially-hardened 3D `(vx, vy, wz)` policy.
  - Stage 2A: 4.2 Hz Hyperbolic Geodesic `LatentRolloutContrastiveRL` + dual-scale proximity encoding
    + circular-conv 360° LiDAR `prev_act`-conditioned actor + 2-segment Latent CEM-AWR.
  - Stage 2B: Recurrent 4-camera permutation-equivariant `VGGTAggregator (pi^3) + GRU` policy
    distilled via DAgger + latent alignment with zero LiDAR at eval.
"""

from __future__ import annotations

import os
import sys
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
if sys.platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

import copy
import heapq
import json
import math
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')

import fire
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import einsum, rearrange, reduce, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import ReplayBuffer
from torch_einops_utils import cast_tensor, frozen, safe_cat, shift_right, temp_eval, tree_map_tensor_to_device
from torch_einops_utils.shape import default, divisible_by, exists
from tqdm import tqdm
from vit_pytorch.vggt import VGGTAggregator
from x_mlps_pytorch import MLP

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

from realistic_apartment import (
    ASIMOV_CAM_HEIGHT,
    ASIMOV_LIDAR_MAX_RANGE,
    ASIMOV_N_SUBSTEPS,
    ASIMOV_NUM_JOINTS,
    ASIMOV_PELVIS_H_NOM,
    ASIMOV_ROBOT_RADIUS,
    ASIMOV_STEP_DT,
    ROOM_DISPLAY_NAMES,
    RealisticApartmentLayout,
    build_asimov_apartment_model,
    load_realistic_apartment_layout,
)
from train_asimov_skills import AsimovSkillController, quat_yaw, select_device

# constants

WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)

LOW_STEPS_PER_HIGH = 12          # 0.24 s (~4.17 Hz) per high-level decision
STEP_DT = LOW_STEPS_PER_HIGH * ASIMOV_STEP_DT
DIM_CMD = 3                      # (a_vx, a_vy, a_w) in [-1, 1]^3
DIM_POSE = 4                     # (x, y, cos_yaw, sin_yaw)
DIM_ONBOARD = 9                  # (x_n, y_n, cos, sin, vx_n, vy_n, wz_n, upright, pelvis_h_n)
DIM_EVENT = 7
DIM_GOAL_FOURIER = 14

N_RAYS = 36
RAY_ANGLES = np.linspace(0., 2. * math.pi, N_RAYS, endpoint = False, dtype = np.float64)
RAY_COS, RAY_SIN = np.cos(RAY_ANGLES), np.sin(RAY_ANGLES)
RAY_GROUPS = np.array([0, 0, 0, 0, 1, 0], dtype = np.uint8)      # group 4 apartment colliders
CAM_RAY_GROUPS = np.array([1, 0, 0, 0, 1, 0], dtype = np.uint8)  # visual walls + colliders

DIM_CRITIC_OBS = DIM_ONBOARD + N_RAYS        # 45
DIM_CRITIC_AUG = DIM_ONBOARD + 3 * N_RAYS    # 117 (lidar + 0.22m & 0.75m proximity)
DIM_SURV = DIM_CRITIC_AUG - DIM_POSE         # 113 egocentric safety state

GOAL_RADIUS = 0.48
GOAL_SCALE = 3.20
HALO_M = 0.035
MIN_UPRIGHT = 0.58
MIN_PELVIS_H = 0.40

VISION_VIEWS, VISION_C, VISION_SIZE = 4, 3, 32
CAMERA_NAMES = ('stereo_left', 'stereo_right', 'body_left', 'body_right')

SKILL_COLORS = dict(WALK_FWD = '#2563eb', STRAFE_L = '#06b6d4', STRAFE_R = '#14b8a6', TURN_L = '#f59e0b', TURN_R = '#d97706', WALK_BACK = '#d946ef', STAND = '#10b981')
SKILL_RGB = dict(WALK_FWD = (59, 130, 246), STRAFE_L = (6, 182, 212), STRAFE_R = (20, 184, 166), TURN_L = (245, 158, 11), TURN_R = (234, 138, 10), WALK_BACK = (217, 70, 239), STAND = (16, 185, 129))

# 2-segment omnidirectional maneuver anchor bank: (a0 for seg1, a1 for seg2)
OMNI_ANCHOR_PAIRS = (
    (( 0.96,  0.00,  0.00), ( 0.96,  0.00,  0.00)),
    (( 0.86,  0.00,  0.55), ( 0.94,  0.00,  0.15)),
    (( 0.86,  0.00, -0.55), ( 0.94,  0.00, -0.15)),
    (( 0.55,  0.00,  0.95), ( 0.92,  0.00,  0.20)),
    (( 0.55,  0.00, -0.95), ( 0.92,  0.00, -0.20)),
    (( 0.65,  0.82, -0.22), ( 0.95,  0.00,  0.00)),
    (( 0.65, -0.82,  0.22), ( 0.95,  0.00,  0.00)),
    (( 0.12,  0.95,  0.00), ( 0.92,  0.00,  0.00)),
    (( 0.12, -0.95,  0.00), ( 0.92,  0.00,  0.00)),
    (( 0.00,  0.00,  0.98), ( 0.92,  0.00,  0.25)),
    (( 0.00,  0.00, -0.98), ( 0.92,  0.00, -0.25)),
    (( 0.00,  0.00,  1.00), ( 0.00,  0.00,  1.00)),
    (( 0.00,  0.00, -1.00), ( 0.00,  0.00, -1.00)),
    ((-0.85,  0.00,  0.00), ( 0.00,  0.00,  0.95)),
    ((-0.85,  0.00,  0.00), ( 0.00,  0.00, -0.95)),
    (( 0.00,  0.00,  0.00), ( 0.00,  0.00,  0.00)),
)

# helpers

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def clamp(v: float, lo: float, hi: float) -> float:
    return float(np.clip(v, lo, hi))

def make_ema(model: nn.Module, beta: float, device: torch.device) -> EMA:
    return EMA(model, beta = beta, include_online_model = False, update_after_step = 0, update_every = 1).to(device)

def step_opt(opt, loss: Tensor, params, max_norm: float = 1.):
    opt.zero_grad(set_to_none = True)
    loss.backward()
    clip_grad_norm_(params, max_norm)
    opt.step()

def yaw_quat(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0., 0., math.sin(0.5 * yaw)]

def bind_gl_ctx(renderer):
    if exists(gl_ctx := getattr(renderer, '_gl_context', None)):
        gl_ctx.make_current()

def close_renderer(renderer):
    if exists(renderer):
        bind_gl_ctx(renderer)
        renderer.close()

def norm_xy(xy: Tensor, lay: RealisticApartmentLayout) -> Tensor:
    return (xy - xy.new_tensor((lay.cx, lay.cy))) / xy.new_tensor((lay.half_w, lay.half_h))

def unnorm_xy(xy_n: Tensor, lay: RealisticApartmentLayout) -> Tensor:
    return xy_n * xy_n.new_tensor((lay.half_w, lay.half_h)) + xy_n.new_tensor((lay.cx, lay.cy))

def goal_fourier(g_norm: Tensor) -> Tensor:
    return safe_cat((g_norm, *(fn(f * g_norm) for f in (math.pi, 2. * math.pi, 4. * math.pi) for fn in (torch.sin, torch.cos))), dim = -1)

def augment_obs(obs: Tensor) -> Tensor:
    clearance = obs[..., DIM_ONBOARD:] * (ASIMOV_LIDAR_MAX_RANGE - ASIMOV_ROBOT_RADIUS)
    return safe_cat((obs, torch.exp(-clearance / 0.22), torch.exp(-clearance / 0.75)), dim = -1)

def resolve_event(obs: Tensor, goal_n: Tensor, lay: RealisticApartmentLayout) -> Tensor:
    xy, goal_xy = unnorm_xy(obs[..., :2], lay), unnorm_xy(goal_n, lay)
    cy, sy = obs[..., 2:3], obs[..., 3:4]
    rot = rearrange(safe_cat((cy, sy, -sy, cy), dim = -1), '... (i j) -> ... i j', i = 2, j = 2)
    dxy_b = einsum(rot, goal_xy - xy, '... i j, ... j -> ... i')
    dist = (reduce(dxy_b.square(), '... d -> ... 1', 'sum') + 1e-8).sqrt()
    return safe_cat((goal_n, (dxy_b / GOAL_SCALE).tanh(), (dist / GOAL_SCALE).tanh(), dxy_b / (dist + 1e-4)), dim = -1)

def surv_penalty(prob: Tensor, tol: float | None = None, eps: float = 1e-3) -> Tensor:
    pen = survival_distance_penalty(prob, eps = eps)
    return F.relu(pen - (-math.log(tol))) if exists(tol) else pen

def stereo_to_float(u8: Tensor, augment: bool = False, noise_std: float = 0.) -> Tensor:
    x = u8.float() * (2. / 255.) - 1.
    if not augment:
        return x
    c_sh = (x.shape[0], *((1,) * max(0, x.ndim - 4)), x.shape[-3], 1, 1)
    b_sh = (x.shape[0], *((1,) * (x.ndim - 1)))
    s = torch.empty(c_sh, device = x.device, dtype = x.dtype).uniform_(0.90, 1.10)
    t = torch.empty(c_sh, device = x.device, dtype = x.dtype).uniform_(-0.08, 0.08)
    sat = torch.empty(b_sh, device = x.device, dtype = x.dtype).uniform_(0.85, 1.15)
    gray = x.mean(dim = -3, keepdim = True)
    x = (gray + (x - gray) * sat) * s + t
    return (x + torch.randn_like(x) * noise_std if noise_std > 0. else x).clamp(-1., 1.)

# exact post-hoc shortest-path oracle for SPL evaluation (never seen by any policy)

class GridGeodesicOracle:
    def __init__(self, lay: RealisticApartmentLayout):
        pts = np.asarray(lay.free_points, dtype = np.float64)
        self.pts = pts
        xs = np.unique(np.round(pts[:, 0], 4))
        rad = 1.65 * (float(np.median(np.diff(xs))) if len(xs) > 1 else 0.05)
        rad2 = rad * rad

        bx = np.array([b.cx for b in lay.all_boxes], dtype = np.float64)
        by = np.array([b.cy for b in lay.all_boxes], dtype = np.float64)
        bhx = np.array([b.hx for b in lay.all_boxes], dtype = np.float64) + 0.015
        bhy = np.array([b.hy for b in lay.all_boxes], dtype = np.float64) + 0.015

        buckets: dict[tuple[int, int], list[int]] = {}
        cxy = np.floor(pts / rad).astype(np.int64)
        for idx in range(len(pts)):
            buckets.setdefault((int(cxy[idx, 0]), int(cxy[idx, 1])), []).append(idx)

        self.adj: list[list[tuple[int, float]]] = [[] for _ in range(len(pts))]
        for idx in range(len(pts)):
            cx, cy = int(cxy[idx, 0]), int(cxy[idx, 1])
            x0, y0 = float(pts[idx, 0]), float(pts[idx, 1])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in buckets.get((cx + dx, cy + dy), ()):
                        if j <= idx:
                            continue
                        x1, y1 = float(pts[j, 0]), float(pts[j, 1])
                        d2 = (x1 - x0) ** 2 + (y1 - y0) ** 2
                        if 0. < d2 <= rad2 and not np.any((np.abs(0.5 * (x0 + x1) - bx) <= bhx) & (np.abs(0.5 * (y0 + y1) - by) <= bhy)):
                            d = math.sqrt(d2)
                            self.adj[idx].append((j, d))
                            self.adj[j].append((idx, d))
        self._cache: dict[tuple[float, float, float, float], float] = {}

    def shortest_path(self, start_xy: np.ndarray, goal_xy: np.ndarray) -> float:
        key = tuple(round(float(v), 3) for v in (*start_xy, *goal_xy))
        if key in self._cache:
            return self._cache[key]
        s_idx = int(np.argmin(((self.pts - start_xy[None]) ** 2).sum(-1)))
        g_idx = int(np.argmin(((self.pts - goal_xy[None]) ** 2).sum(-1)))
        dist = np.full(len(self.pts), float('inf'), dtype = np.float64)
        dist[s_idx], pq = 0.0, [(0.0, s_idx)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == g_idx:
                self._cache[key] = float(d)
                return float(d)
            if d > dist[u]:
                continue
            for v, w in self.adj[u]:
                if (nd := d + w) < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        val = float(np.linalg.norm(goal_xy - start_xy))
        self._cache[key] = val
        return val

_GEODESIC_CACHE: dict[int, GridGeodesicOracle] = {}

def get_geodesic_oracle(lay: RealisticApartmentLayout) -> GridGeodesicOracle:
    return _GEODESIC_CACHE.setdefault(id(lay), GridGeodesicOracle(lay))

# MuJoCo apartment environment & subprocess workers

class AsimovApartmentEnv:
    def __init__(
        self,
        skills_dir: str | Path = './skills/asimov',
        horizon: int = 260,
        seed: int = 0,
        *,
        include_visual: bool = False,
        render_stereo: bool = False,
        vision_size: int = VISION_SIZE,
        layout: RealisticApartmentLayout | None = None,
    ):
        self.horizon, self.vision_size = int(horizon), int(vision_size)
        self.render_stereo = bool(render_stereo)
        self.include_visual = bool(include_visual or render_stereo)
        self.rng = np.random.default_rng(seed)

        self.controller = AsimovSkillController(skills_dir)
        self.action_scale = self.controller.action_scale.copy()
        self.model, self.handles, self.home_qpos, self.home_ctrl, self.layout = build_asimov_apartment_model(layout, include_visual = self.include_visual)
        self.pelvis_bid = int(self.handles['pelvis_bid'])
        self.joint_lo, self.joint_hi = self.handles['joint_lo'], self.handles['joint_hi']
        self.obs_gids, self.robot_bodies = self.handles['obs_gids'], self.handles['robot_bodies']
        self.stereo_rig_mid = int(self.handles['stereo_rig_mid'])

        self.data = mujoco.MjData(self.model)
        self._vel_buf = np.zeros(6, dtype = np.float64)
        self._ray_gid = np.full(N_RAYS, -1, dtype = np.int32)
        self._ray_dist = np.full(N_RAYS, -1., dtype = np.float64)
        self._multiray_has_normal = True
        self._wrench_f, self._wrench_steps = np.zeros(3, dtype = np.float64), 0

        self._stereo_opt = mujoco.MjvOption()
        self._stereo_opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
        self._view_opt = mujoco.MjvOption()
        self._view_opt.geomgroup[:] = [1, 0, 1, 0, 0, 1]

        self._stereo_renderer = mujoco.Renderer(self.model, height = self.vision_size, width = self.vision_size) if self.render_stereo else None
        if exists(self._stereo_renderer):
            self._stereo_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self._stereo_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

        self.step_count, self.kin = 0, {}

    def close(self):
        close_renderer(self._stereo_renderer)
        self._stereo_renderer = None

    def apply_push(self, *, impulse_v: float = 0., impulse_w: float = 0., wrench_n: float = 0., wrench_steps: int = 10, angle: float | None = None):
        ang = float(default(angle, lambda: float(self.rng.uniform(-math.pi, math.pi))))
        ca, sa = math.cos(ang), math.sin(ang)
        if impulse_v > 0. or impulse_w > 0.:
            self.data.qvel[0] += impulse_v * ca
            self.data.qvel[1] += impulse_v * sa
            self.data.qvel[3] += impulse_w * ca
            self.data.qvel[4] += impulse_w * sa
        if wrench_n > 0.:
            self._wrench_f[:] = (wrench_n * ca, wrench_n * sa, 0.)
            self._wrench_steps = max(1, int(wrench_steps))

    def _extract_kin(self) -> dict:
        d = self.data
        g = -(d.xmat[self.pelvis_bid].reshape(3, 3).T @ WORLD_UP)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, self.pelvis_bid, self._vel_buf, 1)
        ang_local = self._vel_buf[:3].copy()
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, self.pelvis_bid, self._vel_buf, 0)
        lin_w = self._vel_buf[3:6].copy()

        yaw = quat_yaw(d.qpos[3:7])
        cy, sy = math.cos(yaw), math.sin(yaw)
        lin_b = np.array((cy * lin_w[0] + sy * lin_w[1], -sy * lin_w[0] + cy * lin_w[1], lin_w[2]))
        proprio = np.concatenate((g, ang_local, d.qpos[7:7 + ASIMOV_NUM_JOINTS] - self.home_qpos[7:7 + ASIMOV_NUM_JOINTS], d.qvel[6:6 + ASIMOV_NUM_JOINTS])).astype(np.float32)
        return dict(x = float(d.qpos[0]), y = float(d.qpos[1]), yaw = yaw, cy = cy, sy = sy, upright = float(-g[2]), pelvis_h = float(d.xpos[self.pelvis_bid, 2]), ang_local = ang_local, lin_b = lin_b, proprio = proprio)

    def _lidar(self) -> np.ndarray:
        k = self.kin
        dirs = np.stack((k['cy'] * RAY_COS - k['sy'] * RAY_SIN, k['sy'] * RAY_COS + k['cy'] * RAY_SIN, np.zeros_like(RAY_COS)), axis = -1).ravel()
        best = np.full(N_RAYS, ASIMOV_LIDAR_MAX_RANGE, dtype = np.float64)
        for z_ray in (0.24, 0.72):
            args = (self.model, self.data, np.array((k['x'], k['y'], z_ray), dtype = np.float64), dirs, RAY_GROUPS, 1, self.pelvis_bid, self._ray_gid, self._ray_dist)
            try:
                mujoco.mj_multiRay(*args, *((None,) if self._multiray_has_normal else ()), N_RAYS, ASIMOV_LIDAR_MAX_RANGE)
            except TypeError:
                self._multiray_has_normal = False
                mujoco.mj_multiRay(*args, N_RAYS, ASIMOV_LIDAR_MAX_RANGE)
            np.minimum(best, np.where(self._ray_dist >= 0., self._ray_dist, ASIMOV_LIDAR_MAX_RANGE), out = best)
        return np.clip((best - ASIMOV_ROBOT_RADIUS) / (ASIMOV_LIDAR_MAX_RANGE - ASIMOV_ROBOT_RADIUS), 0., 1.).astype(np.float32)

    def _observe(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k, lay = self.kin, self.layout
        pose = np.array((k['x'], k['y'], k['cy'], k['sy']), dtype = np.float32)
        onboard = np.array(((k['x'] - lay.cx) / lay.half_w, (k['y'] - lay.cy) / lay.half_h, k['cy'], k['sy'], k['lin_b'][0] / 0.80, k['lin_b'][1] / 0.50, float(k['ang_local'][2]) / 1.40, k['upright'], k['pelvis_h'] / ASIMOV_PELVIS_H_NOM), dtype = np.float32)
        obs = np.concatenate((onboard, self._lidar())).astype(np.float32)

        if not exists(self._stereo_renderer):
            return obs, pose, np.zeros((0,), dtype = np.uint8)
        self.data.mocap_pos[self.stereo_rig_mid] = (k['x'], k['y'], ASIMOV_CAM_HEIGHT)
        self.data.mocap_quat[self.stereo_rig_mid] = yaw_quat(k['yaw'])
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        bind_gl_ctx(self._stereo_renderer)
        views = []
        for cam in CAMERA_NAMES:
            self._stereo_renderer.update_scene(self.data, camera = cam, scene_option = self._stereo_opt)
            views.append(self._stereo_renderer.render().transpose(2, 0, 1))
        return obs, pose, np.stack(views).astype(np.uint8, copy = True)

    def kinematic_obs_at(self, x: float, y: float, yaw: float) -> np.ndarray:
        qpos_bak, kin_bak = self.data.qpos.copy(), self.kin
        try:
            self.data.qpos[:len(self.home_qpos)] = self.home_qpos
            self.data.qpos[:2], self.data.qpos[3:7] = (x, y), yaw_quat(yaw)
            mujoco.mj_kinematics(self.model, self.data)
            cy, sy = math.cos(yaw), math.sin(yaw)
            self.kin = dict(x = float(x), y = float(y), yaw = yaw, cy = cy, sy = sy)
            lay = self.layout
            onboard = np.array(((x - lay.cx) / lay.half_w, (y - lay.cy) / lay.half_h, cy, sy, 0.50, 0., 0., 0.99, 1.0), dtype = np.float32)
            return np.concatenate((onboard, self._lidar())).astype(np.float32)
        finally:
            self.data.qpos[:], self.kin = qpos_bak, kin_bak
            mujoco.mj_kinematics(self.model, self.data)

    def _has_obstacle_contact(self) -> bool:
        obs_gids, rob_bodies, bid = self.obs_gids, self.robot_bodies, self.model.geom_bodyid
        for ci in range(self.data.ncon):
            g1, g2 = int(self.data.contact[ci].geom1), int(self.data.contact[ci].geom2)
            if (g1 in obs_gids and int(bid[g2]) in rob_bodies) or (g2 in obs_gids and int(bid[g1]) in rob_bodies):
                return True
        return False

    def sample_cross_room_pair(self, rng: np.random.Generator | None = None, start_room: str | None = None):
        r = default(rng, self.rng)
        rnames = list(self.layout.rooms)
        outer = [rn for rn in rnames if rn != 'hallway']
        if exists(start_room):
            sr = start_room
            others = [rn for rn in rnames if rn != sr]
            far = [rn for rn in others if rn != 'hallway'] if sr != 'hallway' else others
            gr = far[int(r.integers(0, len(far)))] if (far and r.random() < 0.78) else others[int(r.integers(0, len(others)))]
        else:
            pool = outer if r.random() < 0.75 else rnames
            sr = pool[int(r.integers(0, len(pool)))]
            others = [rn for rn in pool if rn != sr]
            gr = others[int(r.integers(0, len(others)))]
        return sr, self.layout.sample_point_in_room(sr, r), gr, self.layout.sample_point_in_room(gr, r)

    def reset(self, start_xy = None, start_yaw: float | None = None, goal_xy = None):
        _, sample_s, _, sample_g = self.sample_cross_room_pair()
        s_xy = np.asarray(default(start_xy, sample_s), dtype = np.float64)
        g_xy = np.asarray(default(goal_xy, sample_g), dtype = np.float32)
        s_yaw = float(default(start_yaw, lambda: float(self.rng.uniform(-math.pi, math.pi))))

        mujoco.mj_resetData(self.model, self.data)
        self.data.xfrc_applied[:] = 0.
        self._wrench_f[:], self._wrench_steps = 0., 0
        self.data.qpos[:len(self.home_qpos)] = self.home_qpos
        self.data.qpos[:2], self.data.qpos[3:7] = s_xy, yaw_quat(s_yaw)
        self.data.qvel[:], self.data.ctrl[:] = 0., self.home_ctrl
        mujoco.mj_forward(self.model, self.data)

        self.controller.reset()
        self.step_count = 0
        self.kin = self._extract_kin()
        return (*self._observe(), g_xy)

    def step(self, action_cmd: np.ndarray, *, fail_on_collision: bool = True, on_substep_fn = None, train_push_prob: float = 0.):
        act = np.clip(np.asarray(action_cmd, dtype = np.float32), -1., 1.)
        fell, hit_obs = False, False

        if train_push_prob > 0. and self.rng.random() < train_push_prob:
            if self.rng.random() < 0.55:
                self.apply_push(impulse_v = float(self.rng.uniform(0.14, 0.28)), impulse_w = float(self.rng.uniform(0.15, 0.35)))
            else:
                self.apply_push(wrench_n = float(self.rng.uniform(35., 65.)), wrench_steps = int(self.rng.integers(5, 10)))

        for sub in range(LOW_STEPS_PER_HIGH):
            if self._wrench_steps > 0:
                self.data.xfrc_applied[self.pelvis_bid, :3] = self._wrench_f
                self._wrench_steps -= 1
            else:
                self.data.xfrc_applied[self.pelvis_bid, :3] = 0.

            joint_act = self.controller.step(self.kin['proprio'], act)
            self.data.ctrl[:] = np.clip(self.home_ctrl + self.action_scale * joint_act.astype(np.float64), self.joint_lo, self.joint_hi)
            for _ in range(ASIMOV_N_SUBSTEPS):
                mujoco.mj_step(self.model, self.data)
                if self._has_obstacle_contact():
                    hit_obs = True

            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                fell = True
                break

            self.kin = self._extract_kin()
            if exists(on_substep_fn):
                on_substep_fn(sub, self.kin, self.controller.active_label)
            if self.kin['upright'] < MIN_UPRIGHT or self.kin['pelvis_h'] < MIN_PELVIS_H:
                fell = True
                break
            if hit_obs and fail_on_collision:
                break

        self.step_count += 1
        trunc = (self.step_count >= self.horizon) and not (fell or (hit_obs and fail_on_collision))
        return (*self._observe(), fell, trunc, hit_obs, self.controller.active_label)

def _worker_loop(conn, skills_dir: str, horizon: int, seed: int, render_stereo: bool, vision_size: int):
    torch.set_num_threads(1)
    env = AsimovApartmentEnv(skills_dir, horizon = horizon, seed = seed, include_visual = render_stereo, render_stereo = render_stereo, vision_size = vision_size)
    conn.send('ready')
    try:
        while (msg := conn.recv())[0] != 'close':
            cmd, payload = msg
            if cmd == 'reset':
                conn.send(env.reset())
            elif cmd == 'step':
                act, strict, push_p = payload
                conn.send(env.step(act, fail_on_collision = strict, train_push_prob = push_p))
            elif cmd == 'next_goal':
                conn.send(env.sample_cross_room_pair(start_room = env.layout.room_of(env.kin['x'], env.kin['y']))[3])
    finally:
        env.close()
        conn.close()

class SubprocAsimovVecEnv:
    def __init__(self, skills_dir: str | Path, num_envs: int, horizon: int, seed: int, *, render_stereo: bool = False, vision_size: int = VISION_SIZE):
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target = _worker_loop, args = (child, str(skills_dir), horizon, seed + 100 * i, render_stereo, vision_size), daemon = True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)
            if render_stereo and i + 1 < num_envs:
                time.sleep(0.4)
        pending = list(self.conns)
        while pending:
            for conn in mp_conn.wait(pending):
                assert conn.recv() == 'ready'
                pending.remove(conn)

    def call(self, idx: int, cmd: str, payload = None):
        self.conns[idx].send((cmd, payload))
        return self.conns[idx].recv()

    def reset_all(self):
        for conn in self.conns:
            conn.send(('reset', None))
        return tuple(np.stack(x) for x in zip(*(conn.recv() for conn in self.conns)))

    def step(self, actions: np.ndarray, fail_on_collision: bool = True, train_push_prob: float = 0.):
        for conn, act in zip(self.conns, actions):
            conn.send(('step', (act, fail_on_collision, train_push_prob)))
        obs, poses, stereos, fells, truncs, hits, sks = zip(*(conn.recv() for conn in self.conns))
        return np.stack(obs), np.stack(poses), np.stack(stereos), np.asarray(fells, bool), np.asarray(truncs, bool), np.asarray(hits, bool), list(sks)

    def close(self):
        for conn in self.conns:
            try:
                conn.send(('close', None))
                conn.close()
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout = 3.)

# models: TwinSurvivalCritic, Circular-Conv Hyperbolic Nav Policy, 4-Cam VGGT-pi3 Vision Actor

class TwinSurvivalCritic(nn.Module):
    def __init__(self, dim_state: int = DIM_SURV, dim_action: int = DIM_CMD, dim_act_embed: int = 64, dim_hidden: int = 256, depth: int = 3):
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

class AsimovHyperbolicNavPolicy(nn.Module):
    """Circular-conv 360° LiDAR + prev_act-conditioned omnidirectional navigation policy."""
    def __init__(self, lay: RealisticApartmentLayout, dim_hidden: int = 384, depth: int = 6):
        super().__init__()
        self.lay = lay
        self.lidar_conv = nn.Sequential(
            nn.Conv1d(3, 24, kernel_size = 5, padding = 2, padding_mode = 'circular'), nn.SiLU(),
            nn.Conv1d(24, 32, kernel_size = 5, stride = 2, padding = 2, padding_mode = 'circular'), nn.SiLU(),
            nn.Conv1d(32, 16, kernel_size = 3, stride = 2, padding = 1, padding_mode = 'circular'), nn.SiLU(),
        )
        lidar_dim = 16 * (N_RAYS // 4)
        self.lidar_norm = nn.RMSNorm(lidar_dim)
        self.net = NormedResidualMLP(DIM_CRITIC_AUG + lidar_dim + DIM_EVENT + DIM_GOAL_FOURIER + DIM_CMD, dim_hidden, DIM_CMD, depth = depth)

    def forward(self, obs: Tensor, goal_n: Tensor, prev_act: Tensor | None = None) -> Tensor:
        obs_c = augment_obs(obs)
        ring = rearrange(obs_c[..., DIM_ONBOARD:], 'b (c r) -> b c r', c = 3, r = N_RAYS)
        l_feat = self.lidar_norm(self.lidar_conv(ring).flatten(1))
        pa = prev_act if exists(prev_act) else obs.new_zeros((obs.shape[0], DIM_CMD))
        return self.net(safe_cat((l_feat, obs_c, resolve_event(obs, goal_n, self.lay), goal_fourier(goal_n), pa), dim = -1)).tanh()

class StereoVisionAsimovActor(nn.Module):
    """Recurrent 4-camera permutation-equivariant VGGT (pi^3) + GRU actor (zero LiDAR at eval)."""
    def __init__(self, lay: RealisticApartmentLayout, *, dim_vis: int = 64, depth_vis: int = 3, dim_mem: int = 256, dim_hidden: int = 384, head_depth: int = 5, vision_size: int = VISION_SIZE):
        super().__init__()
        self.lay, self.dim_mem, self.vision_size, self.dim_vis_out = lay, dim_mem, int(vision_size), 256
        self.vggt = VGGTAggregator(
            patch_size = 8, dim = dim_vis, depth = depth_vis, heads = 4, dim_head = dim_vis // 4,
            mlp_mult = 2., channels = VISION_C, num_register_tokens = 2, num_scales = 2,
            attn_res = True, permutation_equivariant = True,
        )
        self.view_proj = nn.Sequential(nn.Linear(4 * dim_vis, self.dim_vis_out // VISION_VIEWS), nn.SiLU(), nn.RMSNorm(self.dim_vis_out // VISION_VIEWS))
        self.vis_norm = nn.RMSNorm(self.dim_vis_out)
        self.mem_in = nn.Sequential(nn.Linear(self.dim_vis_out + DIM_ONBOARD + DIM_CMD, dim_mem), nn.SiLU(), nn.RMSNorm(dim_mem))
        self.gru = nn.GRU(dim_mem, dim_mem, batch_first = True)
        self.mem_norm = nn.RMSNorm(dim_mem)
        self.state_enc = nn.Sequential(nn.Linear(DIM_ONBOARD + DIM_EVENT + DIM_GOAL_FOURIER + DIM_CMD, 160), nn.SiLU(), nn.RMSNorm(160))
        self.net = NormedResidualMLP(self.dim_vis_out + dim_mem + 160, dim_hidden, DIM_CMD, depth = head_depth)

    def _encode_views(self, views_f: Tensor) -> Tensor:
        multi_scale, cam_tokens = self.vggt(views_f)
        per_view = self.view_proj(safe_cat((cam_tokens, multi_scale[-1].mean(dim = 2)), dim = -1))
        return self.vis_norm(rearrange(per_view, 'n s d -> n (s d)'))

    def encode_sequence(self, onboard_seq: Tensor, prev_act_seq: Tensor, stereo_valid: Tensor, valid_mask: Tensor):
        vis_flat = self._encode_views(stereo_valid)
        vis_seq = vis_flat.new_zeros((*valid_mask.shape, self.dim_vis_out))
        vis_seq[valid_mask] = vis_flat
        mem_seq = self.mem_norm(self.gru(self.mem_in(safe_cat((vis_seq, onboard_seq, prev_act_seq), dim = -1)))[0])
        return vis_flat, vis_seq, mem_seq

    def act_from_features(self, onboard: Tensor, prev_act: Tensor, vis: Tensor, mem: Tensor, goal_n: Tensor) -> Tensor:
        st = self.state_enc(safe_cat((onboard, resolve_event(onboard, goal_n, self.lay), goal_fourier(goal_n), prev_act), dim = -1))
        return self.net(safe_cat((vis, mem, st), dim = -1)).tanh()

    def step_recurrent(self, onboard: Tensor, prev_act: Tensor, stereo_f: Tensor, goal_n: Tensor, h_prev: Tensor | None = None):
        vis = self._encode_views(stereo_f)
        mem_out, h_next = self.gru(rearrange(self.mem_in(safe_cat((vis, onboard, prev_act), dim = -1)), 'b d -> b 1 d'), h_prev)
        return self.act_from_features(onboard, prev_act, vis, self.mem_norm(mem_out[:, 0]), goal_n), h_next

# replay & survival helpers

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

def make_replay_buffer(horizon: int, max_episodes: int, *, stereo: bool = False, vision_size: int = VISION_SIZE) -> ReplayBuffer:
    fields = dict(obs = ('float', DIM_CRITIC_OBS), pose = ('float', DIM_POSE), action = ('float', DIM_CMD), cmd_goal = ('float', 2), hit_obs = 'bool')
    if stereo:
        fields['stereo'] = ('uint8', (VISION_VIEWS, VISION_C, vision_size, vision_size))
    return ReplayBuffer(None, max_episodes = max_episodes, max_timesteps = horizon + 1, fields = fields, meta_fields = dict(fell = 'bool', collided = 'bool'), circular = True)

def fetch_episodes(buf: ReplayBuffer, n_ep: int, extra: tuple[str, ...], device: torch.device):
    batch = next(iter(buf.dataloader(batch_size = n_ep, to_named_tuple = ('obs', 'pose', 'cmd_goal', 'fell', 'collided', '_lens', *extra), shuffle = True)))
    obs_b, pose_b, fell_b, col_b, lens = tree_map_tensor_to_device((batch.obs, batch.pose, batch.fell, batch.collided, (batch.lens - 1).long().clamp(min = 1)), device)
    return batch, obs_b, pose_b[..., :2], fell_b, lens, torch.where(col_b | fell_b, (lens - 1).clamp(min = 1), lens)

def sample_goal_batch(pos: Tensor, cmd_goal: Tensor, lens: Tensor, safe_max: Tensor, q: int, gamma: float):
    b_sz, dev = pos.shape[0], pos.device
    b_idx = repeat(torch.arange(b_sz, device = dev), 'b -> b q', q = q)
    t_idx = sample_t(lens, q).clamp(max = rearrange(lens - 1, 'b -> b 1'))
    fut_g = pos[b_idx, sample_future_t(t_idx, rearrange(safe_max, 'b -> b 1'), gamma)]
    stay_g, coin = pos[b_idx, t_idx], torch.rand((b_sz, q), device = dev)
    rand_g = torch.where(rearrange(coin < 0.96, 'b q -> b q 1'), fut_g.roll(1, dims = 0), stay_g)
    goal = torch.where(rearrange(coin < 0.25, 'b q -> b q 1'), fut_g, torch.where(rearrange(coin < 0.68, 'b q -> b q 1'), cmd_goal[b_idx, t_idx], rand_g))
    return b_idx, t_idx, goal, ~(((goal - stay_g).norm(dim = -1) <= GOAL_RADIUS) & (coin < 0.96)).reshape(-1)

# Hyperbolic Geodesic CRL + 2-segment Latent CEM-AWR + Twin Survival Critics

class AsimovSafeCRLCritics:
    def __init__(self, lay: RealisticApartmentLayout, *, wm_horizon: int = 6, seg1_steps: int = 2, distance_type: str = 'hyperbolic', hyperbolic_curvature: float = 0.5, gamma: float = 0.992, hazard_gamma: float = 0.80, dim_hidden: int = 320, t_max: int = 100, device: torch.device):
        self.lay, self.wm_horizon, self.seg1_steps = lay, wm_horizon, min(seg1_steps, wm_horizon)
        self.gamma, self.hazard_gamma, self.device = gamma, hazard_gamma, device

        self.crl = LatentRolloutContrastiveRL(
            dim_state = DIM_CRITIC_AUG, dim_action = DIM_CMD, dim_goal = DIM_GOAL_FOURIER,
            model_based = True, horizon = wm_horizon, dim_hidden = dim_hidden, dim_embed = 64, depth = 4,
            distance_type = distance_type, lse_reg_weight = 0.05, hyperbolic_curvature = hyperbolic_curvature,
            wm_loss_weight = 32., rollout_crl_weight = 1., predict_survival = True,
            survival_loss_weight = 1., survival_depth = 3, detach_survival_hidden = True,
        ).to(device)
        self.col_critic = TwinSurvivalCritic().to(device)
        self.fall_critic = TwinSurvivalCritic().to(device)
        self.ema_col = make_ema(self.col_critic, 0.985, device)
        self.ema_fall = make_ema(self.fall_critic, 0.985, device)

        self.params = [p for p in (*self.crl.parameters(), *self.col_critic.parameters(), *self.fall_critic.parameters()) if p.requires_grad]
        self.opt = AdamW(self.params, lr = 1e-3, weight_decay = 1e-4)
        self.sched = CosineAnnealingLR(self.opt, T_max = max(1, t_max), eta_min = 2e-4)
        self.roll_weights = calc_step_weights(wm_horizon, mode = 'linear_grow', device = device)
        self.anchor_a0 = torch.tensor([p[0] for p in OMNI_ANCHOR_PAIRS], dtype = torch.float32, device = device)
        self.anchor_a1 = torch.tensor([p[1] for p in OMNI_ANCHOR_PAIRS], dtype = torch.float32, device = device)

    def sync_ema(self):
        self.ema_col.copy_params_from_model_to_ema()
        self.ema_fall.copy_params_from_model_to_ema()

    def survival_penalty(self, obs: Tensor, act: Tensor, *, weights: tuple[float, float] = (0.04, 0.02)) -> Tensor:
        obs_s = augment_obs(obs)[..., DIM_POSE:]
        with frozen(self.ema_col), frozen(self.ema_fall):
            return weights[0] * surv_penalty(self.ema_col.ema_model.min_prob(obs_s, act), 0.93).mean() + weights[1] * surv_penalty(self.ema_fall.ema_model.min_prob(obs_s, act), 0.96).mean()

    def update(self, buf: ReplayBuffer, *, update_surv_ema: bool = True) -> tuple[float, float, float]:
        q, H, dev, lay = 2, self.wm_horizon, self.device, self.lay
        batch, obs_b, pos, fell_b, lens, safe_max = fetch_episodes(buf, min(128, buf.num_episodes), ('action', 'hit_obs'), dev)
        act_b, hit_b, col_b = tree_map_tensor_to_device((batch.action[:, :-1], batch.hit_obs[:, :-1], batch.collided), dev)
        b_sz = act_b.shape[0]
        b_idx = repeat(torch.arange(b_sz, device = dev), 'b -> b q', q = q)
        lens_q, safe_q = rearrange(lens, 'b -> b 1'), rearrange(safe_max, 'b -> b 1')
        lens_h, safe_h, safe_last = rearrange(lens, 'b -> b 1 1'), rearrange(safe_max, 'b -> b 1 1'), (safe_q - 1).clamp(min = 0)

        t_idx = sample_t(lens, q).clamp(max = lens_q - 1)
        t_safe = t_idx.clamp(max = safe_last)
        fut_pos = pos[b_idx, sample_future_t(t_safe, safe_q, self.gamma)]
        any_t = any_fail_targets(hit_b, fell_b, lens, t_safe, self.hazard_gamma)

        tail_lo = (lens_q - 10).clamp(min = 0)
        t_tail = tail_lo + (torch.rand((b_sz, q), device = dev) * (lens_q - tail_lo).float()).floor().long()
        t_col = torch.where((torch.rand((b_sz, q), device = dev) < 0.35) & rearrange(col_b | hit_b.any(dim = -1), 'b -> b 1'), t_tail, t_idx).clamp(max = lens_q - 1)
        t_fall = torch.where((torch.rand((b_sz, q), device = dev) < 0.35) & rearrange(fell_b, 'b -> b 1'), t_tail, t_idx).clamp(max = lens_q - 1)
        col_t = surv_targets(*first_hit_steps(hit_b, lens, t_col), self.hazard_gamma)
        fall_t = surv_targets((lens_q - t_fall).clamp(min = 1), repeat(fell_b, 'b -> b q', q = q), self.hazard_gamma)

        t0 = torch.where(torch.rand((b_sz, q), device = dev) < 0.25, sample_t(lens, q).clamp(max = lens_q - 1), sample_t((lens - H).clamp(min = 0) + 1, q)).clamp(max = safe_last)
        offs = rearrange(torch.arange(H + 1, device = dev), 'h -> 1 1 h')
        t_seq_raw = rearrange(t0, 'b q -> b q 1') + offs
        t_seq, t_act = t_seq_raw.minimum(lens_h), (rearrange(t0, 'b q -> b q 1') + offs[..., :-1]).minimum((lens_h - 1).clamp(min = 0))
        seq_fut_t = sample_future_t(t0, safe_q, self.gamma)
        seq_t = any_fail_targets(hit_b, fell_b, lens, rearrange(t_act, 'b q h -> b (q h)'), self.hazard_gamma)

        b_seq, next_t, obs_c = rearrange(b_idx, 'b q -> b q 1'), t_seq_raw[..., 1:], augment_obs(obs_b)
        rl = self.crl.representation_loss(
            obs_c[b_idx, t_safe].reshape(-1, DIM_CRITIC_AUG),
            goal_fourier(norm_xy(fut_pos, lay)).reshape(-1, DIM_GOAL_FOURIER),
            obs_c[b_seq, t_seq].reshape(-1, H + 1, DIM_CRITIC_AUG),
            act_b[b_seq, t_act].reshape(-1, H, DIM_CMD),
            goal_fourier(norm_xy(pos[b_idx, seq_fut_t], lay)).reshape(-1, DIM_GOAL_FOURIER),
            valid_wm = (next_t <= lens_h).reshape(-1, H),
            valid_crl = ((next_t < rearrange(seq_fut_t, 'b q -> b q 1')) & (next_t <= safe_h)).reshape(-1, H),
            survival_target = any_t.survival_target, survival_weight = any_t.survival_weight,
            seq_survival_target = seq_t.survival_target.reshape(-1, H), seq_survival_weight = seq_t.survival_weight.reshape(-1, H),
        )
        obs_s = obs_c[..., DIM_POSE:]
        col_loss = self.col_critic.loss(obs_s[b_idx, t_col].reshape(-1, DIM_SURV), act_b[b_idx, t_col].reshape(-1, DIM_CMD), col_t)
        fall_loss = self.fall_critic.loss(obs_s[b_idx, t_fall].reshape(-1, DIM_SURV), act_b[b_idx, t_fall].reshape(-1, DIM_CMD), fall_t)
        step_opt(self.opt, rl.total + col_loss + fall_loss, self.params)
        self.crl.update_ema()
        if update_surv_ema:
            self.ema_col.update()
            self.ema_fall.update()
        return rl.crl.item(), rl.wm.item(), 0.5 * col_loss.item()

    @torch.no_grad()
    def score_segments(self, obs: Tensor, a0: Tensor, a1: Tensor, goal_n: Tensor, *, h_init: Tensor, zg_init: Tensor, obs_s_init: Tensor, prev_act: Tensor | None = None, col_weight: float = 3.2, fall_weight: float = 1.8, smooth_weight: float = 0.20) -> Tensor:
        b_sz, k, _ = a0.shape
        h = repeat(h_init, 'b d -> (b k) d', k = k)
        a0_f, a1_f = rearrange(a0, 'b k d -> (b k) d'), rearrange(a1, 'b k d -> (b k) d')
        zg_f = repeat(zg_init, 'b d -> (b k) 1 d', k = k)
        all_h = torch.stack([h := self.crl.encoder.step(h, a0_f if i < self.seg1_steps else a1_f) for i in range(self.wm_horizon)], dim = 1)

        gs = rearrange(-einsum(self.crl.goal_distance(all_h, zg_f), self.roll_weights, 'n h, h -> n'), '(b k) -> b k', b = b_sz)
        gs_norm = (gs - gs.mean(dim = -1, keepdim = True)) / gs.std(dim = -1, keepdim = True).clamp(min = 0.05)

        o_f = repeat(obs_s_init, 'b d -> (b k) d', k = k)
        p_lat = rearrange(self.crl.predict_survival(all_h).clamp(0., 1.).min(dim = -1).values, '(b k) -> b k', b = b_sz)
        p_col = rearrange(self.ema_col.ema_model.min_prob(o_f, a0_f), '(b k) -> b k', b = b_sz)
        p_fall = rearrange(self.ema_fall.ema_model.min_prob(o_f, a0_f), '(b k) -> b k', b = b_sz)

        sc = gs_norm - col_weight * surv_penalty(p_col, 0.93) - 1.5 * surv_penalty(p_lat, 0.92) - fall_weight * surv_penalty(p_fall, 0.96)
        if exists(prev_act) and smooth_weight > 0.:
            sc = sc - smooth_weight * (a0 - rearrange(prev_act, 'b d -> b 1 d')).pow(2).mean(dim = -1)
        sc = sc - 0.22 * F.relu(-a0[..., 0]).pow(2) - 0.35 * F.relu(-a1[..., 0]).pow(2) - 0.24 * a1[..., 1].pow(2)
        far = ((unnorm_xy(obs[:, :2], self.lay) - unnorm_xy(goal_n, self.lay)).norm(dim = -1, keepdim = True) > GOAL_RADIUS).to(a0.dtype)
        return sc - 6.5 * far * F.relu(0.20 - a0.norm(dim = -1)) * 5.5

    @torch.no_grad()
    def plan_cem(self, obs: Tensor, goal_n: Tensor, init_act: Tensor, *, prev_act: Tensor | None = None, num_cands: int = 56, cem_iters: int = 2, elites: int = 10, temp: float = 4.0, col_weight: float = 3.2, fall_weight: float = 1.8, smooth_weight: float = 0.20, return_best: bool = False) -> Tensor:
        b_sz, d, dev = *init_act.shape, init_act.device
        obs_c = augment_obs(obs)
        h_init, obs_s_init, zg_init = self.crl.encode_state(obs_c), obs_c[..., DIM_POSE:], self.crl.encode_goal(goal_fourier(goal_n))
        n_rand = max(8, num_cands - len(self.anchor_a0) - 1)

        a0_r = sample_action_candidates(init_act, num_candidates = n_rand, noise_std = 0.38, uniform_frac = 0.35, bounds = (-1., 1.))
        a1_base = torch.stack((torch.full((b_sz,), 0.85, device = dev), torch.zeros(b_sz, device = dev), init_act[:, 2] * 0.5), dim = -1)
        a1_r = sample_action_candidates(a1_base, num_candidates = n_rand, noise_std = 0.45, uniform_frac = 0.45, bounds = (-1., 1.))
        a0 = safe_cat((rearrange(init_act, 'b d -> b 1 d'), repeat(self.anchor_a0, 'a d -> b a d', b = b_sz), a0_r), dim = 1)
        a1 = safe_cat((rearrange(init_act, 'b d -> b 1 d'), repeat(self.anchor_a1, 'a d -> b a d', b = b_sz), a1_r), dim = 1)

        kw = dict(h_init = h_init, zg_init = zg_init, obs_s_init = obs_s_init, prev_act = prev_act, col_weight = col_weight, fall_weight = fall_weight, smooth_weight = smooth_weight)
        scores = self.score_segments(obs, a0, a1, goal_n, **kw)

        e_k = min(elites, a0.shape[1])
        for _ in range(max(0, cem_iters - 1)):
            top_idx = scores.topk(e_k, dim = -1).indices
            b_idx = repeat(torch.arange(b_sz, device = dev), 'b -> b e', e = e_k)
            e_a0, e_a1, e_sc = a0[b_idx, top_idx], a1[b_idx, top_idx], scores[b_idx, top_idx]
            w_e = rearrange((2.5 * (e_sc - e_sc.max(dim = -1, keepdim = True).values)).softmax(dim = -1), 'b e -> b e 1')
            mu0, mu1 = (w_e * e_a0).sum(dim = 1, keepdim = True), (w_e * e_a1).sum(dim = 1, keepdim = True)
            sd0 = ((w_e * (e_a0 - mu0).pow(2)).sum(dim = 1, keepdim = True) + 1e-4).sqrt().clamp(0.12, 0.48)
            sd1 = ((w_e * (e_a1 - mu1).pow(2)).sum(dim = 1, keepdim = True) + 1e-4).sqrt().clamp(0.12, 0.52)
            n_new = max(8, num_cands - e_k)
            a0 = safe_cat((e_a0, (mu0 + sd0 * torch.randn((b_sz, n_new, d), device = dev)).clamp(-1., 1.)), dim = 1)
            a1 = safe_cat((e_a1, (mu1 + sd1 * torch.randn((b_sz, n_new, d), device = dev)).clamp(-1., 1.)), dim = 1)
            scores = self.score_segments(obs, a0, a1, goal_n, **kw)

        best_a0 = a0[torch.arange(b_sz, device = dev), scores.argmax(dim = -1)]
        if return_best:
            return best_a0
        scores = scores - 2.5 * (a0 - rearrange(best_a0, 'b d -> b 1 d')).pow(2).sum(dim = -1)
        return einsum((temp * scores).softmax(dim = -1), a0, 'b k, b k d -> b d')

    def awr_loss(self, pred_act: Tensor, obs_v: Tensor, goal_n: Tensor, *, prev_act: Tensor | None = None, col_weight: float = 3.2, fall_weight: float = 1.8, temp: float = 4.0) -> Tensor:
        with frozen(self.crl), frozen(self.ema_col), frozen(self.ema_fall):
            tgt = self.plan_cem(obs_v, goal_n, pred_act.detach(), prev_act = prev_act, col_weight = col_weight, fall_weight = fall_weight, temp = temp)
        return F.mse_loss(pred_act, tgt) + self.survival_penalty(obs_v, pred_act)

# rollout collector (reactive omnidirectional exploration + closed-loop collection)

class AsimovRolloutState:
    def __init__(self, vec_env: SubprocAsimovVecEnv, lay: RealisticApartmentLayout, num_envs: int, horizon: int, rng: np.random.Generator, device: torch.device, *, collect_steps: int = 220, store_stereo: bool = False):
        self.vec_env, self.lay, self.num_envs, self.horizon, self.rng, self.device = vec_env, lay, num_envs, horizon, rng, device
        self.collect_steps, self.store_stereo = collect_steps, store_stereo
        self.halo_thresh = HALO_M / (ASIMOV_LIDAR_MAX_RANGE - ASIMOV_ROBOT_RADIUS)

        self.obs, self.pose, self.stereo, self.ep_goals = vec_env.reset_all()
        self.bufs = [self._new_buf(i) for i in range(num_envs)]
        self.stay_cnt, self.since_goal, self.seg_left, self.seg_mode = (np.zeros(num_envs, dtype = np.int64) for _ in range(4))
        self.seg_bias = np.zeros(num_envs, dtype = np.float32)
        self.seg_act, self.prev_act, self.ou_noise = (np.zeros((num_envs, DIM_CMD), dtype = np.float32) for _ in range(3))
        self.use_teacher, self.actor_h = np.ones(num_envs, dtype = bool), None

        self._cand_idx = np.array((*range(0, 13), *range(24, 36)), dtype = np.int64)
        self._cand_angs = np.array([math.atan2(math.sin(RAY_ANGLES[k]), math.cos(RAY_ANGLES[k])) for k in self._cand_idx], dtype = np.float32)
        self._fwd_idx = np.array((33, 34, 35, 0, 1, 2, 3), dtype = np.int64)
        self._left_idx, self._right_idx = np.arange(4, 11, dtype = np.int64), np.arange(26, 33, dtype = np.int64)

    def _new_buf(self, i: int) -> dict:
        return dict(o = [self.obs[i].copy()], p = [self.pose[i].copy()], a = [], g = [], h = [], s = [self.stereo[i].copy()] if self.store_stereo else [])

    def _sample_explore(self, idxs: np.ndarray):
        for k in idxs:
            u = float(self.rng.random())
            sgn = 1.0 if self.rng.random() < 0.5 else -1.0
            if u < 0.72:
                self.seg_mode[k], self.seg_left[k], self.seg_bias[k] = 0, int(self.rng.integers(18, 38)), float(self.rng.uniform(-0.85, 0.85))
            elif u < 0.86:
                self.seg_mode[k], self.seg_left[k] = 1, int(self.rng.integers(4, 10))
                self.seg_act[k] = (float(self.rng.uniform(-0.10, 0.65)) if self.rng.random() < 0.5 else 0.05, sgn * float(self.rng.uniform(0.55, 1.0)), float(self.rng.uniform(-0.35, 0.35)))
            elif u < 0.94:
                self.seg_mode[k], self.seg_left[k], self.seg_act[k] = 1, int(self.rng.integers(4, 9)), (0., 0., sgn * float(self.rng.uniform(0.70, 1.0)))
            elif u < 0.98:
                self.seg_mode[k], self.seg_left[k] = 1, int(self.rng.integers(4, 9))
                self.seg_act[k] = (float(self.rng.uniform(-0.95, -0.45)), float(self.rng.uniform(-0.35, 0.35)), float(self.rng.uniform(-0.40, 0.40)))
            else:
                self.seg_mode[k], self.seg_left[k], self.seg_act[k] = 1, int(self.rng.integers(3, 6)), (0., 0., 0.)

    def _reactive_acts(self) -> np.ndarray:
        out = self.seg_act.copy()
        for i in range(self.num_envs):
            if self.seg_mode[i] != 0:
                continue
            ldr = self.obs[i, DIM_ONBOARD:]
            smooth_r = np.minimum(np.minimum(ldr[(self._cand_idx - 1) % N_RAYS], ldr[self._cand_idx]), ldr[(self._cand_idx + 1) % N_RAYS])
            tgt_ang = float(self._cand_angs[int(np.argmax(smooth_r - 0.10 * np.abs(self._cand_angs - self.seg_bias[i])))])
            front_clr, left_clr, right_clr = float(ldr[self._fwd_idx].min()), float(ldr[self._left_idx].min()), float(ldr[self._right_idx].min())
            ay_rep = clamp(1.4 * (max(0., 0.16 - right_clr) - max(0., 0.16 - left_clr)) / 0.16, -0.85, 0.85)

            if front_clr < 0.08:
                if abs(right_clr - left_clr) > 0.08 and self.rng.random() < 0.35:
                    out[i] = (0.05, 0.90 if left_clr > right_clr else -0.90, 0.)
                elif self.rng.random() < 0.15:
                    out[i] = (-0.75, ay_rep * 0.5, 0.)
                else:
                    sgn = math.copysign(1., tgt_ang) if abs(tgt_ang) > 0.20 else (1. if self.rng.random() < 0.5 else -1.)
                    out[i] = (0., 0., sgn * 0.95)
            elif abs(tgt_ang) > 0.65:
                out[i] = (0.10, ay_rep * 0.4, math.copysign(0.95, tgt_ang))
            else:
                out[i] = (float(self.rng.uniform(0.78, 1.0)), ay_rep, clamp(tgt_ang * 1.15, -0.95, 0.95))
        return out

    def _flush(self, i: int, buf: ReplayBuffer, fell: bool, term_col: bool, teacher_beta: float):
        b = self.bufs[i]
        if len(b['a']) >= 2:
            ep = dict(obs = np.asarray(b['o'], np.float32), pose = np.asarray(b['p'], np.float32), action = np.vstack((b['a'], np.zeros((1, DIM_CMD), np.float32))), cmd_goal = np.vstack((b['g'], b['g'][-1:])), hit_obs = np.asarray(b['h'] + [False], bool), fell = fell, collided = term_col)
            if self.store_stereo:
                ep['stereo'] = np.asarray(b['s'], np.uint8)
            buf.store_episode(**ep)

        self.obs[i], self.pose[i], self.stereo[i], self.ep_goals[i] = self.vec_env.call(i, 'reset')
        if exists(self.actor_h):
            self.actor_h[:, i].zero_()
        self.prev_act[i], self.ou_noise[i] = 0., 0.
        self.stay_cnt[i] = self.since_goal[i] = self.seg_left[i] = 0
        self.use_teacher[i] = bool(self.rng.random() < teacher_beta)
        self.bufs[i] = self._new_buf(i)

    @torch.no_grad()
    def collect(self, policy, buf: ReplayBuffer, *, strict: bool, is_warmup: bool, noise_std: float, eps_rand: float, teacher = None, teacher_beta: float = 0., train_push_prob: float = 0.):
        for m in (policy, teacher):
            if exists(m):
                m.eval()
        if teacher_beta >= 1. or teacher_beta <= 0.:
            self.use_teacher[:] = teacher_beta >= 1.

        for _ in range(self.collect_steps):
            if (expired := np.flatnonzero(self.seg_left <= 0)).size > 0:
                self._sample_explore(expired)
            self.seg_left -= 1
            explore_acts = self._reactive_acts()

            if is_warmup:
                acts = explore_acts
            else:
                goal_n = norm_xy(cast_tensor(self.ep_goals, device = self.device), self.lay)
                prev_t, obs_t = cast_tensor(self.prev_act, device = self.device), cast_tensor(self.obs, device = self.device)
                t_acts = teacher(obs_t, goal_n, prev_act = prev_t).cpu().numpy() if (exists(teacher) and self.use_teacher.any()) else None
                s_acts = None
                if exists(policy) and (not exists(teacher) or (~self.use_teacher).any()):
                    if isinstance(policy, StereoVisionAsimovActor):
                        s_t, self.actor_h = policy.step_recurrent(obs_t[:, :DIM_ONBOARD], prev_t, stereo_to_float(cast_tensor(self.stereo, dtype = torch.uint8, device = self.device)), goal_n, h_prev = self.actor_h)
                        s_acts = s_t.cpu().numpy()
                    else:
                        s_acts = policy(obs_t, goal_n, prev_act = prev_t).cpu().numpy()
                acts = np.where(self.use_teacher[:, None], t_acts, s_acts) if (exists(t_acts) and exists(s_acts)) else default(t_acts, s_acts)
                self.ou_noise = 0.72 * self.ou_noise + self.rng.normal(0., noise_std, acts.shape).astype(np.float32)
                acts = np.clip(acts + self.ou_noise, -1., 1.)
                rm = self.rng.random(self.num_envs) < eps_rand
                acts[rm] = explore_acts[rm]

            self.prev_act[:] = acts
            next_o, next_p, next_s, fells, truncs, hits, _ = self.vec_env.step(acts, fail_on_collision = strict, train_push_prob = train_push_prob)

            for i, b in enumerate(self.bufs):
                b['a'].append(acts[i].copy())
                b['g'].append(self.ep_goals[i].copy())
                b['o'].append(next_o[i].copy())
                b['p'].append(next_p[i].copy())
                if self.store_stereo:
                    b['s'].append(next_s[i].copy())
                b['h'].append(bool(hits[i]) or (float(next_o[i, DIM_ONBOARD:].min()) < self.halo_thresh))
                self.obs[i], self.pose[i], self.stereo[i] = next_o[i], next_p[i], next_s[i]
                self.since_goal[i] += 1

                term_col = bool(strict and hits[i])
                if fells[i] or term_col or truncs[i] or len(b['a']) >= self.horizon:
                    self._flush(i, buf, bool(fells[i]), term_col, teacher_beta)
                else:
                    near = float(np.linalg.norm(self.pose[i, :2] - self.ep_goals[i])) <= GOAL_RADIUS
                    self.stay_cnt[i] = (self.stay_cnt[i] + 1) if near else 0
                    if self.stay_cnt[i] >= 4 or (not near and self.since_goal[i] >= 160):
                        self.ep_goals[i] = self.vec_env.call(i, 'next_goal')
                        self.stay_cnt[i] = self.since_goal[i] = 0

# evaluation, video recorder, geodesic maps & galleries

def build_benchmark_routes(lay: RealisticApartmentLayout, seed: int = 2026) -> list[dict]:
    rng = np.random.default_rng(seed)
    outer = ['living_room', 'bedroom', 'bedroom_2', 'bathroom']
    pairs = [(a, b) for a in outer for b in outer if a != b] + [(a, 'hallway') for a in outer] + [('hallway', b) for b in outer]
    return [
        dict(route = f'{sr} -> {gr}', start_room = sr, goal_room = gr, hops = 2 if (sr != 'hallway' and gr != 'hallway') else 1, start_xy = lay.sample_point_in_room(sr, rng, extra_pad = 0.12), goal_xy = lay.sample_point_in_room(gr, rng, extra_pad = 0.12), start_yaw = float(rng.uniform(-math.pi, math.pi)))
        for sr, gr in pairs
    ]

class ShowcaseRecorder:
    """Split-screen overview + wall-avoiding follow cam + 4-camera PIP + HUD recorder."""
    def __init__(self, env: AsimovApartmentEnv, ep: dict, renderer: mujoco.Renderer, *, is_vis: bool, use_cem: bool, stride: int = 3):
        self.env, self.ren, self.stride = env, renderer, stride
        self.goal_xy = np.asarray(ep['goal_xy'], dtype = np.float32)
        self.mode_tag = 'OMNI + 4-CAM VGGT-PI3' if is_vis else ('OMNI HYPERBOLIC CRL + CEM' if use_cem else 'OMNI HYPERBOLIC CRL')
        self.route_title = f'{ROOM_DISPLAY_NAMES.get(ep["start_room"], ep["start_room"])} -> {ROOM_DISPLAY_NAMES.get(ep["goal_room"], ep["goal_room"])}'
        self.cam_over, self.cam_follow = mujoco.MjvCamera(), mujoco.MjvCamera()
        self.cam_over.type = self.cam_follow.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam_over.lookat[:] = (env.layout.cx, env.layout.cy, 0.45)
        self.cam_over.distance, self.cam_over.azimuth, self.cam_over.elevation = 12.6, 128., -52.
        self.smooth_look = np.array((float(ep['start_xy'][0]), float(ep['start_xy'][1]), 0.72), dtype = np.float64)
        self.smooth_elev, self.smooth_dist = -54.0, 3.25
        self.frames, self.sub_g, self.banner_steps, self.banner_txt = [], 0, 0, ''

    def set_banner(self, txt: str, steps: int):
        self.banner_txt, self.banner_steps = txt, steps

    def __call__(self, _sub: int, kin: dict, sk_lbl: str):
        cur, self.sub_g = self.sub_g, self.sub_g + 1
        if not divisible_by(cur, self.stride):
            return
        env, lay = self.env, self.env.layout
        target_look = np.array((kin['x'], kin['y'], 0.72), dtype = np.float64)
        self.smooth_look = 0.85 * self.smooth_look + 0.15 * target_look

        az = math.radians(130.0)
        t_el, t_dist = -80.0, 2.35
        for cd, ce in ((3.25, -52.), (3.25, -60.), (3.10, -68.), (2.85, -74.), (2.55, -78.), (2.30, -82.)):
            el = math.radians(-ce)
            cdir = np.array((-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el)), dtype = np.float64)
            hit_d = mujoco.mj_ray(env.model, env.data, target_look, cdir, CAM_RAY_GROUPS, 1, env.pelvis_bid, np.array([-1], dtype = np.int32))
            if hit_d < 0. or hit_d > cd + 0.25:
                t_el, t_dist = ce, cd
                break
        self.smooth_elev = 0.82 * self.smooth_elev + 0.18 * t_el
        self.smooth_dist = 0.82 * self.smooth_dist + 0.18 * t_dist
        self.cam_follow.lookat[:] = self.smooth_look
        self.cam_follow.distance, self.cam_follow.azimuth, self.cam_follow.elevation = self.smooth_dist, 130., self.smooth_elev

        env.data.mocap_pos[env.stereo_rig_mid] = (kin['x'], kin['y'], ASIMOV_CAM_HEIGHT)
        env.data.mocap_quat[env.stereo_rig_mid] = yaw_quat(kin['yaw'])
        mujoco.mj_kinematics(env.model, env.data)
        mujoco.mj_camlight(env.model, env.data)
        bind_gl_ctx(self.ren)

        self.ren.update_scene(env.data, camera = self.cam_over, scene_option = env._view_opt)
        left_img = self.ren.render().copy()
        self.ren.update_scene(env.data, camera = self.cam_follow, scene_option = env._view_opt)
        right_img = self.ren.render().copy()

        pips = []
        for cname in CAMERA_NAMES:
            self.ren.update_scene(env.data, camera = cname, scene_option = env._stereo_opt)
            pips.append(np.asarray(Image.fromarray(self.ren.render()[:, 60:580]).resize((76, 76), Image.Resampling.BILINEAR)))
        pip = rearrange(np.stack(pips), '(r c) h w ch -> (r h) (c w) ch', r = 2, c = 2)
        ph, pw = pip.shape[:2]
        right_img[38:42 + ph, 640 - pw - 14:640 - 10] = 24
        right_img[40:40 + ph, 640 - pw - 12:640 - 12] = pip

        pil = Image.fromarray(np.concatenate((left_img, right_img), axis = 1))
        draw = ImageDraw.Draw(pil)
        dist_m = math.hypot(kin['x'] - float(self.goal_xy[0]), kin['y'] - float(self.goal_xy[1]))
        cur_rn = ROOM_DISPLAY_NAMES.get(lay.room_of(kin['x'], kin['y']), '')
        draw.rectangle([0, 0, 1280, 34], fill = (16, 20, 26))
        draw.text((14, 9), f'ASIMOV-1 (25-DOF) | {self.mode_tag} | {self.route_title} | In: {cur_rn} | Dist: {dist_m:.2f}m', fill = (238, 242, 248))
        draw.rectangle([1078, 5, 1266, 29], fill = SKILL_RGB.get(sk_lbl, (100, 200, 140)))
        draw.text((1090, 10), f'MODE: {sk_lbl}', fill = (255, 255, 255))
        draw.rectangle([1280 - pw - 14, 40 + ph + 2, 1270, 40 + ph + 20], fill = (16, 20, 26))
        draw.text((1280 - pw - 8, 40 + ph + 5), '4-CAM: HEAD | BODY', fill = (230, 235, 240))
        if self.banner_steps > 0:
            draw.rectangle([656, 44, 960, 74], fill = (220, 38, 38))
            draw.text((668, 52), f'ADVERSARIAL {self.banner_txt}', fill = (255, 255, 255))
        self.frames.append(np.asarray(pil))

@torch.no_grad()
def eval_episode(env: AsimovApartmentEnv, policy: nn.Module, device: torch.device, ep: dict, max_steps: int = 260, *, critics: AsimovSafeCRLCritics | None = None, use_cem: bool = False, blind_stereo: bool = False, push_spec: dict | None = None, shared_renderer: mujoco.Renderer | None = None) -> dict:
    lay = env.layout
    obs, pose, stereo, _ = env.reset(start_xy = ep['start_xy'], start_yaw = ep['start_yaw'], goal_xy = ep['goal_xy'])
    goal_xy = np.asarray(ep['goal_xy'], dtype = np.float32)
    goal_n = norm_xy(cast_tensor(goal_xy, device = device)[None], lay)
    prev_act, h_state = torch.zeros((1, DIM_CMD), device = device), None
    is_vis = isinstance(policy, StereoVisionAsimovActor)
    render = exists(shared_renderer)

    env.model.geom_pos[env.handles['goal_marker']] = (float(goal_xy[0]), float(goal_xy[1]), 0.012) if render else (0., 0., -10.)
    env.model.geom_pos[env.handles['goal_beacon']] = (float(goal_xy[0]), float(goal_xy[1]), 0.55) if render else (0., 0., -10.)
    rec = ShowcaseRecorder(env, ep, shared_renderer, is_vis = is_vis, use_cem = use_cem) if render else None

    push_rng = np.random.default_rng(int(push_spec.get('seed', 99)) if exists(push_spec) else 0)
    push_every = int(round(float(push_spec.get('every_s', 4.5)) / STEP_DT)) if exists(push_spec) else 0
    num_pushes = 0

    traj_xy, traj_skills, traj_acts = [pose[:2].copy()], [], []
    skill_counts = {k: 0 for k in SKILL_COLORS}
    rooms_visited = [lay.room_of(float(pose[0]), float(pose[1]))]
    reached, first_reach, dwell, fell, collided = False, max_steps, 0, False, False

    for st in range(1, max_steps + 1):
        if exists(rec) and rec.banner_steps > 0:
            rec.banner_steps -= 1
        if exists(push_spec) and push_every > 0 and st >= 8 and divisible_by(st - 8, push_every) and float(np.linalg.norm(pose[:2] - goal_xy)) > 0.90:
            pv, pw, wf = float(push_spec.get('impulse_v', 0.)), float(push_spec.get('impulse_w', 0.)), float(push_spec.get('wrench_n', 0.))
            env.apply_push(impulse_v = pv, impulse_w = pw, wrench_n = wf, wrench_steps = int(push_spec.get('wrench_steps', 10)), angle = float(push_rng.uniform(-math.pi, math.pi)))
            num_pushes += 1
            if exists(rec):
                rec.set_banner(f'WRENCH: {wf:.0f}N' if wf > 0. else f'SHOVE: {pv:.2f} m/s', max(4, int(round(1.0 / STEP_DT))))

        obs_t = cast_tensor(obs, device = device)[None]
        if is_vis:
            st_f = stereo_to_float(cast_tensor(stereo, dtype = torch.uint8, device = device)[None])
            act_t, h_state = policy.step_recurrent(obs_t[:, :DIM_ONBOARD], prev_act, torch.zeros_like(st_f) if blind_stereo else st_f, goal_n, h_prev = h_state)
        else:
            act_t = policy(obs_t, goal_n, prev_act = prev_act)
            if use_cem and exists(critics):
                act_t = critics.plan_cem(obs_t, goal_n, act_t, prev_act = prev_act, num_cands = 64, return_best = True)
        prev_act = act_t
        act_np = act_t[0].cpu().numpy()
        traj_acts.append(act_np.copy())

        obs, pose, stereo, term_fell, _, hit, sk_lbl = env.step(act_np, fail_on_collision = True, on_substep_fn = rec)
        traj_xy.append(pose[:2].copy())
        traj_skills.append(sk_lbl)
        skill_counts[sk_lbl] = skill_counts.get(sk_lbl, 0) + 1
        if (cur_r := lay.room_of(float(pose[0]), float(pose[1]))) != rooms_visited[-1]:
            rooms_visited.append(cur_r)

        if hit or term_fell:
            collided, fell = bool(hit), bool(term_fell and not hit)
            break
        if float(np.linalg.norm(pose[:2] - goal_xy)) <= GOAL_RADIUS:
            if not reached:
                first_reach = st
            reached, dwell = True, dwell + 1
            if dwell >= 4:
                break

    if exists(env._stereo_renderer):
        bind_gl_ctx(env._stereo_renderer)

    xy_arr = np.asarray(traj_xy, dtype = np.float32)
    path_len = float(np.linalg.norm(np.diff(xy_arr, axis = 0), axis = -1).sum()) if len(xy_arr) > 1 else 0.
    opt_dist = get_geodesic_oracle(lay).shortest_path(np.asarray(ep['start_xy'], np.float32), goal_xy)
    arrival_s = float(first_reach * STEP_DT)
    act_arr = np.asarray(traj_acts, dtype = np.float32)
    return {
        **ep, 'reached': reached, 'first_reach': first_reach, 'arrival_s': round(arrival_s, 2),
        'opt_dist': round(opt_dist, 2), 'path_len': round(path_len, 2),
        'path_ratio': round(path_len / max(opt_dist, 1e-3), 3) if reached else 0.,
        'spl': round(float(opt_dist / max(path_len, opt_dist, 1e-4)), 4) if reached else 0.,
        'net_speed': round(float(opt_dist / max(arrival_s, 1e-3)), 3) if reached else 0.,
        'act_smooth': round(float(np.linalg.norm(np.diff(act_arr, axis = 0), axis = -1).mean()), 3) if len(act_arr) > 1 else 0.,
        'num_pushes': num_pushes, 'fell': fell, 'collided': collided, 'rooms_visited': rooms_visited,
        'traj_xy': xy_arr, 'traj_skills': traj_skills, 'skill_counts': skill_counts, 'frames': rec.frames if exists(rec) else [],
    }

@torch.no_grad()
def eval_policy_suite(env: AsimovApartmentEnv, policy: nn.Module, device: torch.device, *, max_steps: int = 260, num_routes: int = 20, critics: AsimovSafeCRLCritics | None = None, use_cem: bool = False, blind_stereo: bool = False, push_spec: dict | None = None) -> dict:
    seeds = (2026, 7777, 8888) if num_routes > 20 else (2026,)
    routes = [r for sd in seeds for r in build_benchmark_routes(env.layout, seed = sd)][:num_routes]
    with temp_eval(policy):
        results = [eval_episode(env, policy, device, ep, max_steps, critics = critics, use_cem = use_cem, blind_stereo = blind_stereo, push_spec = {**push_spec, 'seed': 100 + i} if exists(push_spec) else None) for i, ep in enumerate(routes)]

    two_h, one_h, ok = [r for r in results if r['hops'] == 2], [r for r in results if r['hops'] == 1], [r for r in results if r['reached']]
    tot_sk = {k: sum(r['skill_counts'].get(k, 0) for r in results) for k in SKILL_COLORS}
    sk_sum = max(1, sum(tot_sk.values()))
    return dict(
        num_routes = len(results),
        reach = round(100. * float(np.mean([r['reached'] for r in results])), 1),
        reach_2hop = round(100. * float(np.mean([r['reached'] for r in two_h])), 1) if two_h else 0.,
        reach_1hop = round(100. * float(np.mean([r['reached'] for r in one_h])), 1) if one_h else 0.,
        col = round(100. * float(np.mean([r['collided'] for r in results])), 1),
        falls = round(100. * float(np.mean([r['fell'] for r in results])), 1),
        spl = round(float(np.mean([r['spl'] for r in results])), 4),
        path_ratio = round(float(np.mean([r['path_ratio'] for r in ok])), 3) if ok else 0.,
        arrival_s = round(float(np.mean([r['arrival_s'] for r in ok])), 2) if ok else 0.,
        net_speed = round(float(np.mean([r['net_speed'] for r in ok])), 3) if ok else 0.,
        act_smooth = round(float(np.mean([r['act_smooth'] for r in results])), 3),
        skill_pct = {k: round(100. * v / sk_sum, 1) for k, v in tot_sk.items()},
        results = results,
    )

def _draw_floorplan(ax, lay: RealisticApartmentLayout, facecolor: str = '#ece8e1'):
    ax.set_facecolor(facecolor)
    cols = dict(living_room = '#f6efe4', hallway = '#efe7d8', bedroom = '#edeaf4', bedroom_2 = '#eaf1ec', bathroom = '#e3f1f6')
    for rn, (x0, x1, y0, y1) in lay.rooms.items():
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor = cols.get(rn, '#eee'), edgecolor = 'none', zorder = 0))
        ax.text(0.5 * (x0 + x1), 0.5 * (y0 + y1), ROOM_DISPLAY_NAMES.get(rn, rn).upper(), fontsize = 7.5, color = '#666', alpha = 0.65, ha = 'center', va = 'center', fontweight = 'bold', zorder = 1)
    for b in lay.wall_boxes:
        ax.add_patch(patches.Rectangle((b.cx - b.hx, b.cy - b.hy), 2 * b.hx, 2 * b.hy, facecolor = '#3b3530', edgecolor = '#1c1917', lw = 0.4, zorder = 4))
    for b in lay.furniture_boxes:
        ax.add_patch(patches.Rectangle((b.cx - b.hx, b.cy - b.hy), 2 * b.hx, 2 * b.hy, facecolor = '#a68769', edgecolor = '#4a3b2c', lw = 0.5, alpha = 0.88, zorder = 3))
    ax.set(xlim = (lay.cx - lay.half_w, lay.cx + lay.half_w), ylim = (lay.cy - lay.half_h, lay.cy + lay.half_h), aspect = 'equal', xticks = [], yticks = [])

@torch.no_grad()
def save_hyperbolic_distance_map(crl: LatentRolloutContrastiveRL, env: AsimovApartmentEnv, device: torch.device, out_path: Path, title: str):
    lay, pts = env.layout, env.layout.free_points[::2]
    base = np.stack([env.kinematic_obs_at(float(p[0]), float(p[1]), 0.0) for p in pts], axis = 0)
    obs_4 = np.empty((len(pts), 4, DIM_CRITIC_OBS), dtype = np.float32)
    for k, (cy, sy) in enumerate(((1., 0.), (0., 1.), (-1., 0.), (0., -1.))):
        obs_4[:, k] = base
        obs_4[:, k, 2], obs_4[:, k, 3] = cy, sy
        if k > 0:
            obs_4[:, k, DIM_ONBOARD:] = np.roll(base[:, DIM_ONBOARD:], -(N_RAYS // 4) * k, axis = -1)

    with temp_eval(crl):
        hs = crl.encode_state(augment_obs(cast_tensor(obs_4.reshape(-1, DIM_CRITIC_OBS), device = device)))
        fig, axes = plt.subplots(2, 2, figsize = (11.5, 11.8), dpi = 135)
        for ax, rn in zip(axes.flat, ('living_room', 'bedroom', 'bedroom_2', 'bathroom')):
            rpts = lay.room_free_points[rn]
            gxy = rpts[int(np.argmin(((rpts - np.median(rpts, axis = 0)[None]) ** 2).sum(-1)))]
            zg = crl.encode_goal(goal_fourier(norm_xy(cast_tensor(gxy[None], device = device), lay))).expand(hs.shape[0], -1)
            dists = crl.goal_distance(hs, zg).reshape(len(pts), 4).mean(dim = 1).cpu().numpy()
            _draw_floorplan(ax, lay, '#d8dce0')
            ax.scatter(pts[:, 0], pts[:, 1], c = dists, cmap = 'viridis_r', s = 18, alpha = 0.88, zorder = 2)
            ax.scatter([gxy[0]], [gxy[1]], c = '#fbbf24', edgecolors = '#111', s = 130, marker = '*', zorder = 8)
            ax.set_title(f'{title} -> {ROOM_DISPLAY_NAMES[rn]}', fontsize = 10.5, fontweight = 'bold')
    fig.tight_layout()
    out_path.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(str(out_path), bbox_inches = 'tight')
    plt.close(fig)

def save_route_gallery(lay: RealisticApartmentLayout, results: list[dict], out_path: Path, title: str):
    fig, axes = plt.subplots(3, 4, figsize = (15.5, 13.0), dpi = 130)
    for ax, r in zip(axes.flat, [r for r in results if r['hops'] == 2][:12]):
        _draw_floorplan(ax, lay)
        xy = r['traj_xy']
        for i, sk in enumerate(r['traj_skills']):
            ax.plot(xy[i:i + 2, 0], xy[i:i + 2, 1], color = SKILL_COLORS.get(sk, '#2563eb'), lw = 2.4, zorder = 6)
        ax.scatter([xy[0, 0]], [xy[0, 1]], c = '#111827', s = 45, zorder = 7)
        ax.scatter([r['goal_xy'][0]], [r['goal_xy'][1]], c = '#fbbf24', edgecolors = '#111', s = 110, marker = '*', zorder = 8)
        tag = f'OK ({r["arrival_s"]:.1f}s | SPL={r["spl"]:.2f})' if r['reached'] else ('COL' if r['collided'] else ('FELL' if r['fell'] else 'TO'))
        ax.set_title(f'{r["start_room"]}->{r["goal_room"]} | {tag}', fontsize = 8.2, color = '#15803d' if r['reached'] else '#dc2626', fontweight = 'bold')
    fig.legend(handles = [patches.Patch(color = c, label = k) for k, c in SKILL_COLORS.items()], loc = 'lower center', ncol = len(SKILL_COLORS), frameon = True, fontsize = 9.0)
    fig.suptitle(title, fontsize = 12.2, fontweight = 'bold', y = 0.995)
    fig.tight_layout(rect = [0, 0.03, 1, 0.98])
    out_path.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(str(out_path), bbox_inches = 'tight')
    plt.close(fig)

def render_showcase_video(skills_dir: str | Path, policy: nn.Module, device: torch.device, results: list[dict], out_mp4: Path, *, critics: AsimovSafeCRLCritics | None = None, use_cem: bool = False, push_spec: dict | None = None, num_clips: int = 4, max_steps: int = 260):
    ok_2h = [r for r in results if r['hops'] == 2 and r['reached'] and not r['collided'] and not r['fell']]
    ok_2h.sort(key = lambda r: 4. * bool(({r['start_room'], r['goal_room']} & {'living_room', 'bedroom'}) and ({r['start_room'], r['goal_room']} & {'bedroom_2', 'bathroom'})) + 3. * r['spl'] + 0.3 * min(r['opt_dist'], 10.), reverse = True)
    cands, seen = [], set()
    for r in ok_2h + [x for x in results if x['reached'] and not x['collided'] and not x['fell']]:
        if (k := frozenset((r['start_room'], r['goal_room']))) not in seen:
            cands.append(r)
            seen.add(k)

    vis_env = AsimovApartmentEnv(skills_dir, horizon = max_steps, seed = 7777, include_visual = True, render_stereo = isinstance(policy, StereoVisionAsimovActor))
    ren = mujoco.Renderer(vis_env.model, height = 520, width = 640)
    all_frames, clips = [], 0
    try:
        with temp_eval(policy):
            for idx, ep in enumerate(cands):
                if clips >= num_clips:
                    break
                ev = eval_episode(vis_env, policy, device, ep, max_steps, critics = critics, use_cem = use_cem, push_spec = {**push_spec, 'seed': 300 + idx} if exists(push_spec) else None, shared_renderer = ren)
                if ev['reached'] and not ev['collided'] and not ev['fell'] and ev['frames']:
                    all_frames.extend(ev['frames'] + [ev['frames'][-1]] * 10)
                    clips += 1
                    print(f'  [Clip {clips}/{num_clips}] {ep["route"]} | t={ev["arrival_s"]:.1f}s SPL={ev["spl"]:.2f} spd={ev["net_speed"]:.2f}m/s pushes={ev["num_pushes"]}', flush = True)
    finally:
        close_renderer(ren)
        vis_env.close()

    if all_frames:
        out_mp4.parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(str(out_mp4), all_frames, fps = 16, codec = 'libx264', quality = 8, macro_block_size = 1)
        webp_frames = [np.asarray(Image.fromarray(fr).resize((760, 309), Image.Resampling.LANCZOS)) for fr in all_frames[::2]]
        imageio.mimsave(str(out_mp4.with_suffix('.webp')), webp_frames, fps = 8, loop = 0)
        print(f'[Showcase] Saved {len(all_frames)} frames -> {out_mp4}', flush = True)

# Stage 2A & Stage 2B training

def format_suite_log(tag: str, ev: dict) -> str:
    return (
        f'{tag} | reach={ev["reach"]:5.1f}% (2h={ev["reach_2hop"]:5.1f}%) '
        f'SPL={ev["spl"]:.3f} t={ev["arrival_s"]:.1f}s spd={ev["net_speed"]:.2f}m/s '
        f'col={ev["col"]:4.1f}% fall={ev["falls"]:4.1f}%'
    )

def feature_align_loss(pred: Tensor, target: Tensor) -> Tensor:
    return F.smooth_l1_loss(pred, target) + 0.5 * (1. - F.cosine_similarity(pred, target, dim = -1)).mean()

def dagger_beta(it: int, total_iters: int, resuming: bool) -> float:
    if resuming:
        return 0.15 if it <= 4 else 0.
    if it <= 6:
        return 1.0
    decay_len = max(1, int(0.45 * total_iters))
    if it <= 6 + decay_len:
        return 0.75 * max(0., 1. - (it - 6) / decay_len)
    return 0.

def save_stage2a_ckpt(path: Path, policy_sd: dict, critics: AsimovSafeCRLCritics, meta: dict, history: list[dict]):
    torch.save(dict(
        policy = policy_sd,
        crl = critics.crl.state_dict(),
        col_critic = critics.ema_col.ema_model.state_dict(),
        fall_critic = critics.ema_fall.ema_model.state_dict(),
        meta = meta,
        distance_type = meta['distance_type'],
        hyperbolic_curvature = meta['hyperbolic_curvature'],
        history = history,
    ), path)

def save_stage2b_ckpt(path: Path, actor_sd: dict, meta: dict):
    torch.save(dict(
        actor = actor_sd,
        meta = meta,
        vision_size = VISION_SIZE,
        vision_views = VISION_VIEWS,
        permutation_equivariant = True,
        distance_type = meta['distance_type'],
    ), path)

def _suite_score(ev: dict) -> float:
    return (
        2.0 * ev['reach']
        + 1.2 * ev['reach_2hop']
        + 120.0 * ev['spl']
        + 35.0 * ev['net_speed']
        - 1.5 * ev['col']
        - 2.0 * ev['falls']
    )

def _route_summary(results: list[dict]) -> list[dict]:
    return [
        dict(
            route = r['route'], hops = r['hops'], reached = r['reached'],
            arrival_s = r['arrival_s'], opt_dist = r['opt_dist'], path_len = r['path_len'],
            spl = r['spl'], net_speed = r['net_speed'], col = r['collided'],
            fell = r['fell'], skills = r['skill_counts'],
        )
        for r in results
    ]

def train_stage2a(
    lay: RealisticApartmentLayout,
    policy: AsimovHyperbolicNavPolicy,
    critics: AsimovSafeCRLCritics,
    *,
    skills_dir: str,
    out_path: Path,
    meta: dict,
    iters: int,
    warmup: int,
    strict_start: int,
    eval_every: int,
    num_envs: int,
    horizon: int,
    collect_steps: int,
    push_prob: float,
    resume_2a: str | None,
    seed: int,
    rng: np.random.Generator,
    dev: torch.device,
    t0: float,
):
    resuming = exists(resume_2a) and Path(resume_2a).exists()
    ema_pol = make_ema(policy, 0.99, dev)
    if resuming:
        ck = torch.load(resume_2a, map_location = dev, weights_only = False)
        policy.load_state_dict(ck['policy'])
        ema_pol.ema_model.load_state_dict(ck['policy'])
        if hasattr(ema_pol, 'initted'):
            ema_pol.initted.fill_(True)
        critics.crl.load_state_dict(ck['crl'])
        critics.col_critic.load_state_dict(ck['col_critic'])
        critics.fall_critic.load_state_dict(ck['fall_critic'])
        critics.sync_ema()
        critics.crl.eval().requires_grad_(False)

    p_opt = AdamW(policy.parameters(), lr = 8e-5 if resuming else 3e-4, weight_decay = 1e-4)
    p_sched = CosineAnnealingLR(p_opt, T_max = max(1, iters - warmup), eta_min = 2e-5 if resuming else 4e-5)
    buf = make_replay_buffer(horizon, 2400)
    vec_env = SubprocAsimovVecEnv(skills_dir, num_envs, horizon, seed + 1000)
    eval_env = AsimovApartmentEnv(skills_dir, horizon = 260, seed = seed + 9000, layout = lay)
    rollouts = AsimovRolloutState(vec_env, lay, num_envs, horizon, rng, dev, collect_steps = collect_steps)

    best_sc, best_sd, history = -1e9, copy.deepcopy(policy.state_dict()) if resuming else None, []
    if resuming:
        best_sc = _suite_score(eval_policy_suite(eval_env, ema_pol.ema_model, dev))
    ckpt_2a = out_path / 'asimov_crl_policy.pt'

    try:
        for it in tqdm(range(1, iters + 1), desc = '[Stage 2A Hyperbolic CRL]', unit = 'it'):
            strict = (it >= strict_start) or resuming
            prog = clamp((it - warmup) / max(1, iters - warmup), 0., 1.)
            rollouts.collect(policy, buf, strict = strict, is_warmup = (it <= warmup) and not resuming, noise_std = lerp(0.06 if resuming else (0.11 if strict else 0.22), 0.02, prog), eps_rand = 0.02 if strict else lerp(0.16, 0.03, prog), train_push_prob = push_prob if strict else 0.)
            if it < warmup or buf.num_episodes < 16:
                continue
            if it == warmup and not resuming:
                for m in (critics.crl, critics.col_critic, critics.fall_critic):
                    m.train()
                for _ in range(180):
                    critics.update(buf, update_surv_ema = False)
                critics.sync_ema()
                ema_pol.copy_params_from_model_to_ema()
                continue

            ramp = 1.0 if resuming else (clamp((it - strict_start) / 14., 0., 1.) if strict else 0.)
            col_w, fall_w = (3.6, 1.8) if resuming else (lerp(2.2, 3.6, ramp), lerp(1.0, 2.0, ramp))

            if resuming:
                policy.train()
                cl = wm = 0.
            else:
                for m in (critics.crl, critics.col_critic, critics.fall_critic, policy):
                    m.train()
                cl, wm, _ = np.mean([critics.update(buf) for _ in range(36)], axis = 0)

            for _ in range(36 if resuming else 44):
                batch, obs_b, pos, _, lens, safe_max = fetch_episodes(buf, min(16, buf.num_episodes), ('action',), dev)
                prev_b = shift_right(batch.action[:, :-1].to(dev), 1, dim = 1)
                b_idx, t_idx, goal, valid = sample_goal_batch(pos, batch.cmd_goal[:, :-1].to(dev), lens, safe_max, 16, critics.gamma)
                if int(valid.sum()) < 4:
                    continue
                obs_v, prev_v = obs_b[b_idx, t_idx].reshape(-1, DIM_CRITIC_OBS)[valid], prev_b[b_idx, t_idx].reshape(-1, DIM_CMD)[valid]
                goal_n = norm_xy(goal, lay).reshape(-1, 2)[valid]
                pa_in = ((prev_v + 0.06 * torch.randn_like(prev_v)) * (torch.rand((prev_v.shape[0], 1), device = dev) >= 0.15).to(prev_v.dtype)).clamp(-1., 1.)
                step_opt(p_opt, critics.awr_loss(policy(obs_v, goal_n, prev_act = pa_in), obs_v, goal_n, prev_act = prev_v, col_weight = col_w, fall_weight = fall_w, temp = 3.8 if resuming else 4.2), policy.parameters())
                ema_pol.update()

            if not resuming:
                critics.sched.step()
            p_sched.step()

            if divisible_by(it, eval_every) or it == iters:
                ev = eval_policy_suite(eval_env, ema_pol.ema_model, dev)
                history.append(dict(it = it, elapsed_s = round(time.perf_counter() - t0, 1), cl = round(cl, 3), wm = round(wm, 4), reach = ev['reach'], spl = ev['spl'], col = ev['col'], falls = ev['falls'], net_speed = ev['net_speed']))
                if (sc := _suite_score(ev)) >= best_sc:
                    best_sc, best_sd = sc, copy.deepcopy(ema_pol.ema_model.state_dict())
                    save_stage2a_ckpt(ckpt_2a, best_sd, critics, meta, history)
                tqdm.write(format_suite_log(f'  [S2A] it {it:2d}/{iters} | cl={cl:.2f} wm={wm:.3f}', ev))
                if not resuming and it >= max(50, strict_start + 26) and ev['reach'] >= 95.0 and ev['spl'] >= 0.88 and ev['col'] <= 5.0 and ev['falls'] == 0.:
                    break
    finally:
        vec_env.close()
        save_hyperbolic_distance_map(
            critics.crl, eval_env, dev,
            out_path / 'geodesic_distance_map.png',
            f'Hyperbolic CRL (c={meta["hyperbolic_curvature"]})',
        )
        eval_env.close()

    policy.load_state_dict(default(best_sd, ema_pol.ema_model.state_dict))
    save_stage2a_ckpt(ckpt_2a, policy.state_dict(), critics, meta, history)

def train_stage2b(
    lay: RealisticApartmentLayout,
    teacher: AsimovHyperbolicNavPolicy,
    critics: AsimovSafeCRLCritics,
    *,
    skills_dir: str,
    out_path: Path,
    meta: dict,
    iters: int,
    num_envs: int,
    horizon: int,
    resume_2b: str | None,
    seed: int,
    rng: np.random.Generator,
    dev: torch.device,
) -> tuple[StereoVisionAsimovActor, dict, dict]:
    for m in (teacher, critics.crl, critics.ema_col, critics.ema_fall):
        m.eval().requires_grad_(False)

    vis_actor = StereoVisionAsimovActor(lay).to(dev)
    ema_vis = make_ema(vis_actor, 0.99, dev)
    resuming = exists(resume_2b) and Path(resume_2b).exists()
    if resuming:
        ck = torch.load(resume_2b, map_location = dev, weights_only = False)
        vis_actor.load_state_dict(ck['actor'])
        ema_vis.ema_model.load_state_dict(ck['actor'])
        if hasattr(ema_vis, 'initted'):
            ema_vis.initted.fill_(True)

    fwd_w = np.where(np.abs(np.arctan2(np.sin(RAY_ANGLES), np.cos(RAY_ANGLES))) <= math.radians(65.), 2.0, 1.0).astype(np.float32)
    ray_w = repeat(cast_tensor(fwd_w / fwd_w.mean(), device = dev), 'r -> (ch r)', ch = 3)
    aux_lidar = nn.Sequential(nn.Linear(vis_actor.dim_vis_out, 192), nn.SiLU(), nn.Linear(192, 3 * N_RAYS)).to(dev)
    aux_mem_lidar = nn.Sequential(nn.Linear(vis_actor.dim_mem, 192), nn.SiLU(), nn.Linear(192, 3 * N_RAYS)).to(dev)
    dim_h, dim_phi = critics.crl.encoder.dim_hidden, critics.crl.dim_embed
    aux_lat = nn.Sequential(nn.Linear(vis_actor.dim_mem, dim_h), nn.SiLU(), nn.Linear(dim_h, dim_h)).to(dev)
    aux_phi = nn.Sequential(nn.Linear(vis_actor.dim_mem, 128), nn.SiLU(), nn.Linear(128, dim_phi)).to(dev)

    s_params = [p for m in (vis_actor, aux_lidar, aux_mem_lidar, aux_lat, aux_phi) for p in m.parameters() if p.requires_grad]
    s_opt = AdamW(s_params, lr = 1.5e-4 if resuming else 4e-4, weight_decay = 1e-4)
    s_sched = CosineAnnealingLR(s_opt, T_max = max(1, iters), eta_min = 1.5e-5 if resuming else 3e-5)

    n_env = min(10, num_envs)
    buf_v = make_replay_buffer(horizon, 720, stereo = True)
    vec_v = SubprocAsimovVecEnv(skills_dir, n_env, horizon, seed + 3000, render_stereo = True)
    eval_v = AsimovApartmentEnv(skills_dir, horizon = 260, seed = seed + 9500, include_visual = True, render_stereo = True, layout = lay)
    roll_v = AsimovRolloutState(vec_v, lay, n_env, horizon, rng, dev, collect_steps = 150, store_stereo = True)

    best_sc, best_sd = -1e9, copy.deepcopy(vis_actor.state_dict()) if resuming else None
    ckpt_2b = out_path / 'asimov_stereo_policy.pt'
    if resuming:
        best_sc = _suite_score(eval_policy_suite(eval_v, ema_vis.ema_model, dev))

    try:
        for it in tqdm(range(1, iters + 1), desc = '[Stage 2B 4-Cam VGGT-pi3]', unit = 'it'):
            beta = dagger_beta(it, iters, resuming)
            roll_v.collect(
                vis_actor, buf_v,
                strict = True, is_warmup = False,
                noise_std = 0.03 if beta > 0. else 0.015, eps_rand = 0.,
                teacher = teacher, teacher_beta = beta, train_push_prob = 0.02,
            )
            if buf_v.num_episodes < 6:
                continue

            for m in (vis_actor, aux_lidar, aux_mem_lidar, aux_lat, aux_phi):
                m.train()
            awr_w = 0.20 if (resuming or it > 20) else 0.0

            for _ in range(36):
                batch, obs_b, pos, _, lens, safe_max = fetch_episodes(buf_v, min(10, buf_v.num_episodes), ('action', 'stereo'), dev)
                b_sz, t_max = obs_b.shape[0], obs_b.shape[1] - 1
                win = min(96, t_max)
                t0_off = (torch.rand((b_sz,), device = dev) * (lens - win).clamp(min = 0).float()).floor().long()
                t_orig = (t0_off[:, None] + torch.arange(win, device = dev)[None, :]).clamp(max = t_max - 1)
                valid_step = (t0_off[:, None] + torch.arange(win, device = dev)[None, :]) < lens[:, None]
                b_win = repeat(torch.arange(b_sz, device = dev), 'b -> b w', w = win)

                obs_seq, act_seq, cmd_win = obs_b[b_win, t_orig], batch.action.to(dev)[b_win, t_orig], batch.cmd_goal.to(dev)[b_win, t_orig]
                pos_t = (t0_off[:, None] + torch.arange(win + 1, device = dev)[None, :]).clamp(max = pos.shape[1] - 1)
                pos_win = pos[repeat(torch.arange(b_sz, device = dev), 'b -> b w', w = win + 1), pos_t]
                mask_f = rearrange(valid_step, 'b t -> b t 1').to(act_seq.dtype)
                prev_seq, onb_seq = shift_right(act_seq, 1, dim = 1) * mask_f, obs_seq[..., :DIM_ONBOARD] * mask_f
                st_valid = stereo_to_float(batch.stereo[b_win[valid_step].cpu(), t_orig[valid_step].cpu()].to(dev), augment = True, noise_std = 0.015)

                vis_flat, vis_seq, mem_seq = vis_actor.encode_sequence(onb_seq, prev_seq, st_valid, valid_step)
                obs_v_aug, mem_v_all = augment_obs(obs_seq[valid_step]), mem_seq[valid_step]
                lidar_loss = (F.smooth_l1_loss(aux_lidar(vis_flat), obs_v_aug[..., DIM_ONBOARD:], reduction = 'none') * ray_w).mean()
                mem_lidar_loss = F.smooth_l1_loss(aux_mem_lidar(mem_v_all), obs_v_aug[..., DIM_ONBOARD:])

                with torch.no_grad():
                    h_true = critics.crl.encode_state(obs_v_aug)
                    phi_true = critics.crl.phi_head(h_true)
                lat_loss = feature_align_loss(aux_lat(mem_v_all), h_true)
                phi_loss = feature_align_loss(aux_phi(mem_v_all), phi_true)

                b_idx, t_idx, goal, valid = sample_goal_batch(pos_win, cmd_win, (lens - t0_off).clamp(min = 1, max = win), (safe_max - t0_off).clamp(min = 1, max = win), 24, critics.gamma)
                if int(valid.sum()) < 4:
                    continue
                obs_v = obs_seq[b_idx, t_idx].reshape(-1, DIM_CRITIC_OBS)[valid]
                prev_v = prev_seq[b_idx, t_idx].reshape(-1, DIM_CMD)[valid]
                goal_n = norm_xy(goal, lay).reshape(-1, 2)[valid]
                pred_act = vis_actor.act_from_features(obs_v[:, :DIM_ONBOARD], prev_v, vis_seq[b_idx, t_idx].reshape(-1, vis_actor.dim_vis_out)[valid], mem_seq[b_idx, t_idx].reshape(-1, vis_actor.dim_mem)[valid], goal_n)
                with torch.no_grad():
                    tgt_act = teacher(obs_v, goal_n, prev_act = prev_v)

                min_clr_m = obs_v[:, DIM_ONBOARD:].min(dim = -1).values * (ASIMOV_LIDAR_MAX_RANGE - ASIMOV_ROBOT_RADIUS)
                w_q = 1.0 + (2.5 if resuming else 1.5) * (min_clr_m < 0.24).float()
                act_mse = ((pred_act - tgt_act).pow(2).mean(dim = -1) * (w_q / w_q.mean())).mean()
                act_loss = ((1. - awr_w) * 2.0 * act_mse + awr_w * critics.awr_loss(pred_act, obs_v, goal_n, prev_act = prev_v, col_weight = 3.5, fall_weight = 1.8, temp = 3.8)) if awr_w > 0. else (2.0 * act_mse + critics.survival_penalty(obs_v, pred_act, weights = (0.03, 0.015)))

                step_opt(s_opt, act_loss + 0.5 * lidar_loss + 0.35 * mem_lidar_loss + 0.25 * lat_loss + 0.25 * phi_loss, s_params)
                ema_vis.update()
            s_sched.step()

            if divisible_by(it, 5 if resuming else 6) or it == iters:
                ev_v = eval_policy_suite(eval_v, ema_vis.ema_model, dev)
                if (sc := _suite_score(ev_v)) >= best_sc:
                    best_sc, best_sd = sc, copy.deepcopy(ema_vis.ema_model.state_dict())
                    save_stage2b_ckpt(ckpt_2b, best_sd, meta)
                tqdm.write(format_suite_log(f'  [S2B] it {it:2d}/{iters} (b={beta:.2f})', ev_v))
                if it >= 24 and ev_v['reach'] >= 100.0 and ev_v['spl'] >= 0.90 and ev_v['falls'] == 0.:
                    break
    finally:
        vec_v.close()

    vis_actor.load_state_dict(default(best_sd, ema_vis.ema_model.state_dict))
    save_stage2b_ckpt(ckpt_2b, vis_actor.state_dict(), meta)
    ev_vis = eval_policy_suite(eval_v, vis_actor, dev, blind_stereo = False)
    ev_blind = eval_policy_suite(eval_v, vis_actor, dev, blind_stereo = True)
    eval_v.close()
    return vis_actor, ev_vis, ev_blind

def train(
    skills_dir: str = './skills/asimov',
    out_dir: str = './videos/asimov_apartment',
    distance_type: str = 'hyperbolic',
    hyperbolic_curvature: float = 0.5,
    wm_horizon: int = 6,
    phase2_iters: int = 95,
    warmup: int = 8,
    strict_col_start: int = 24,
    eval_every: int = 10,
    num_envs: int = 16,
    horizon: int = 320,
    collect_steps: int = 220,
    train_push_prob: float = 0.03,
    train_vision: bool = True,
    vision_iters: int = 65,
    teacher_ckpt: str | None = None,
    resume_2a: str | None = None,
    resume_2b: str | None = None,
    skip_2a_video: bool = False,
    inhabitants: bool = False,
    seed: int = 42,
    device: str | None = None,
):
    if inhabitants:
        from train_asimov_inhabitants import train_asimov_inhabitants
        return train_asimov_inhabitants(
            skills_dir = skills_dir,
            out_dir = out_dir if out_dir != './videos/asimov_apartment' else './videos/asimov_apartment_inhabitants',
            stage2a_iters = phase2_iters if phase2_iters != 95 else 65,
            stage2b_iters = vision_iters if vision_iters != 65 else 60,
            num_envs = min(num_envs, 8),
            seed = seed,
            device = device,
        )
    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng, t0 = np.random.default_rng(seed), time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    lay = load_realistic_apartment_layout()

    meta = dict(
        version = 'omni', is_omni = True, dim_cmd = DIM_CMD,
        dual_prox = True, use_lidar_conv = True,
        low_steps_per_high = LOW_STEPS_PER_HIGH,
        wm_horizon = wm_horizon, seg1_steps = 2,
        gamma = 0.992, hazard_gamma = 0.80,
        distance_type = distance_type,
        hyperbolic_curvature = hyperbolic_curvature,
        dim_critic_hidden = 320,
    )
    policy = AsimovHyperbolicNavPolicy(lay).to(dev)
    critics = AsimovSafeCRLCritics(
        lay,
        wm_horizon = wm_horizon,
        distance_type = distance_type,
        hyperbolic_curvature = hyperbolic_curvature,
        t_max = max(1, phase2_iters - warmup),
        device = dev,
    )

    if exists(teacher_ckpt) and Path(teacher_ckpt).exists():
        ck = torch.load(teacher_ckpt, map_location = dev, weights_only = False)
        policy.load_state_dict(ck['policy'])
        critics.crl.load_state_dict(ck['crl'])
        critics.col_critic.load_state_dict(ck['col_critic'])
        critics.fall_critic.load_state_dict(ck['fall_critic'])
        critics.sync_ema()
    else:
        train_stage2a(
            lay, policy, critics,
            skills_dir = skills_dir, out_path = out_path, meta = meta,
            iters = phase2_iters, warmup = warmup, strict_start = strict_col_start,
            eval_every = eval_every, num_envs = num_envs, horizon = horizon,
            collect_steps = collect_steps, push_prob = train_push_prob,
            resume_2a = resume_2a, seed = seed, rng = rng, dev = dev, t0 = t0,
        )

    eval_env = AsimovApartmentEnv(skills_dir, horizon = 260, seed = seed + 9999, layout = lay)
    try:
        ev_2a = eval_policy_suite(eval_env, policy, dev)
    finally:
        eval_env.close()

    print('\n' + format_suite_log('[Stage 2A Final]', ev_2a), flush = True)
    save_route_gallery(
        lay, ev_2a['results'], out_path / 'cross_room_gallery_crl.png',
        f'Asimov-1 Omni Hyperbolic CRL (reach={ev_2a["reach"]:.0f}%, SPL={ev_2a["spl"]:.2f})',
    )
    if not skip_2a_video:
        render_showcase_video(skills_dir, policy, dev, ev_2a['results'], out_path / 'asimov_apartment_crl.mp4')

    summary = dict(
        meta = meta,
        stage2a = {k: v for k, v in ev_2a.items() if k != 'results'},
        stage2a_routes = _route_summary(ev_2a['results']),
    )

    if train_vision and vision_iters > 0:
        vis_actor, ev_vis, ev_blind = train_stage2b(
            lay, policy, critics,
            skills_dir = skills_dir, out_path = out_path, meta = meta,
            iters = vision_iters, num_envs = num_envs, horizon = horizon,
            resume_2b = resume_2b, seed = seed, rng = rng, dev = dev,
        )
        print('\n' + format_suite_log('[Stage 2B 4-Cam VGGT]', ev_vis) + f' | blind={ev_blind["reach"]:.1f}%', flush = True)
        save_route_gallery(
            lay, ev_vis['results'], out_path / 'cross_room_gallery_stereo.png',
            f'Asimov-1 4-Cam VGGT-pi3 (reach={ev_vis["reach"]:.0f}%, SPL={ev_vis["spl"]:.2f}, blind={ev_blind["reach"]:.0f}%)',
        )
        render_showcase_video(skills_dir, vis_actor, dev, ev_vis['results'], out_path / 'asimov_apartment_stereo.mp4')
        summary.update(
            stage2b_stereo = {k: v for k, v in ev_vis.items() if k != 'results'},
            stage2b_blind_ablation = {k: v for k, v in ev_blind.items() if k != 'results'},
            stage2b_routes = _route_summary(ev_vis['results']),
        )

    (out_path / 'metrics.json').write_text(json.dumps(summary, indent = 2))
    return summary

# checkpoint loading & standalone evaluation entrypoints

def load_nav_checkpoint(ckpt_path: str | Path, lay: RealisticApartmentLayout, device: torch.device):
    ck = torch.load(ckpt_path, map_location = device, weights_only = False)
    if 'actor' in ck:
        pol = StereoVisionAsimovActor(lay, vision_size = int(ck.get('vision_size', VISION_SIZE))).to(device)
        pol.load_state_dict(ck['actor'])
        return pol, None, True
    pol = AsimovHyperbolicNavPolicy(lay).to(device)
    pol.load_state_dict(ck['policy'])
    critics = None
    if all(k in ck for k in ('crl', 'col_critic', 'fall_critic')):
        meta = ck.get('meta', {})
        critics = AsimovSafeCRLCritics(lay, wm_horizon = int(meta.get('wm_horizon', 6)), seg1_steps = int(meta.get('seg1_steps', 2)), distance_type = str(ck.get('distance_type', 'hyperbolic')), hyperbolic_curvature = float(ck.get('hyperbolic_curvature', 0.5)), dim_hidden = int(meta.get('dim_critic_hidden', 320)), device = device)
        critics.crl.load_state_dict(ck['crl'])
        critics.col_critic.load_state_dict(ck['col_critic'])
        critics.fall_critic.load_state_dict(ck['fall_critic'])
        critics.sync_ema()
    return pol, critics, False

def eval_showcase(
    ckpt: str = './videos/asimov_apartment/asimov_stereo_policy.pt',
    skills_dir: str = './skills/asimov',
    out_mp4: str | None = './assets/asimov_apartment.mp4',
    num_routes: int = 20,
    num_clips: int = 4,
    use_cem: bool = False,
    device: str | None = None,
):
    dev, lay = select_device(device), load_realistic_apartment_layout()
    pol, critics, is_stereo = load_nav_checkpoint(ckpt, lay, dev)
    env = AsimovApartmentEnv(
        skills_dir, horizon = 260, seed = 9999,
        include_visual = is_stereo, render_stereo = is_stereo, layout = lay,
    )
    try:
        ev = eval_policy_suite(env, pol, dev, num_routes = num_routes, critics = critics, use_cem = use_cem)
    finally:
        env.close()

    print(format_suite_log(f'[Eval {ckpt} | {num_routes}r]', ev), flush = True)
    if exists(out_mp4) and num_clips > 0:
        render_showcase_video(
            skills_dir, pol, dev, ev['results'], Path(out_mp4),
            critics = critics if use_cem else None, use_cem = use_cem, num_clips = num_clips,
        )
    return {k: v for k, v in ev.items() if k != 'results'}

def eval_push_stress(
    ckpt: str = './videos/asimov_apartment/asimov_stereo_policy.pt',
    skills_dir: str = './skills/asimov',
    out_mp4: str | None = None,
    use_cem: bool = False,
    num_routes: int = 20,
    device: str | None = None,
):
    """Live in-apartment adversarial shove & sustained torso wrench stress benchmark."""
    dev, lay = select_device(device), load_realistic_apartment_layout()
    pol, critics, is_stereo = load_nav_checkpoint(ckpt, lay, dev)
    env = AsimovApartmentEnv(
        skills_dir, horizon = 260, seed = 9999,
        include_visual = is_stereo, render_stereo = is_stereo, layout = lay,
    )
    specs = (
        ('clean_nominal',         None),
        ('apt_shove_0.28ms_4.5s', dict(every_s = 4.5, impulse_v = 0.28, impulse_w = 0.35)),
        ('apt_shove_0.38ms_4.5s', dict(every_s = 4.5, impulse_v = 0.38, impulse_w = 0.48)),
        ('apt_wrench_75N_5.0s',   dict(every_s = 5.0, wrench_n = 75.0, wrench_steps = 10)),
    )
    out, hard_res = {}, None
    try:
        for name, ps in specs:
            ev = eval_policy_suite(env, pol, dev, num_routes = num_routes, critics = critics, use_cem = use_cem, push_spec = ps)
            out[name] = {k: v for k, v in ev.items() if k != 'results'}
            print(format_suite_log(f'  [{name:22s}]', ev), flush = True)
            if name == 'apt_shove_0.38ms_4.5s':
                hard_res = ev['results']
    finally:
        env.close()

    if exists(out_mp4) and exists(hard_res):
        render_showcase_video(
            skills_dir, pol, dev, hard_res, Path(out_mp4),
            critics = critics if use_cem else None, use_cem = use_cem,
            push_spec = dict(every_s = 4.5, impulse_v = 0.38, impulse_w = 0.48),
            num_clips = 2,
        )
    return out

if __name__ == '__main__':
    fire.Fire(dict(train = train, eval_showcase = eval_showcase, eval_push_stress = eval_push_stress))
