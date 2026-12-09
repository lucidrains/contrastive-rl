# /// script
# requires-python = ">= 3.10"
# dependencies = [
#   "contrastive-rl-pytorch",
#   "supermimic-pytorch",
#   "einops>=0.8.1",
#   "ema-pytorch>=0.8.3",
#   "env-ssl-wrapper>=0.6.8",
#   "fire",
#   "gym-pusht",
#   "gymnasium",
#   "imageio",
#   "imageio-ffmpeg",
#   "numpy",
#   "pymunk",
#   "torch",
#   "torch-einops-utils>=0.2.8",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# supermimic-pytorch = { path = "../supermimic-pytorch" }
# ///

# pusht-2d with sgs, direct crl goal distance off world-model embeds,
# pure supermimic differentiable rollouts, and low-budget trust-region cem in imagination (no ppo)

from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import gymnasium as gym
from gymnasium import spaces
import gym_pusht  # noqa: F401
from gym_pusht.envs.pusht import PushTEnv
import imageio.v2 as imageio
import numpy as np
import pymunk
from fire import Fire

import torch
from torch import Tensor, arange, cat, nn, stack
from torch.nn import LayerNorm, Linear, Module, Sequential, SiLU
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW

from einops import einsum, rearrange, repeat
from ema_pytorch import EMA
from torch_einops_utils import frozen, temp_eval
from torch_einops_utils.shape import divisible_by, exists

from contrastive_rl_pytorch import ContrastiveLearning, sample_truncated_geometric
from supermimic_pytorch import (
    Critic,
    SuperMimic,
    WorldModel,
    WorldModelCEM,
    WorldModelTrainer,
    separate_weight_decayable_params
)
from env_ssl_wrapper import (
    SGSSampler,
    SuccessGuidedSamplingWrapper,
    ladder_frontier_index,
    ladder_score_fn
)

# constants

GOAL_TH = math.pi / 4.
GOAL_POSE = np.array([256., 256., GOAL_TH], dtype = np.float32)
GOAL_COM = np.array([256. - 45. * math.sin(GOAL_TH), 256. + 45. * math.cos(GOAL_TH)], dtype = np.float32)

T_LOCAL_QUADS = (
    np.array([[-60., 0.], [60., 0.], [60., 30.], [-60., 30.]], dtype = np.float64),
    np.array([[-15., 30.], [15., 30.], [15., 120.], [-15., 120.]], dtype = np.float64)
)
T_GOAL_AREA = 6300.

NUM_EASY = 10
NUM_FRONTIER = 6
LADDER_SIZE = 120
NATIVE_BANK_SIZE = 36
SUPER_NATIVE_SIZE = 64
NUM_HELDOUT_TIERS = 24
NUM_HELDOUT_NATIVE = 16

DIM_STATE = 8   # [(bx-256)/256, (by-256)/256, sin(th), cos(th), (ax-256)/256, (ay-256)/256, vx/512, vy/512]
DIM_GOAL = 4    # [(gx-256)/256, (gy-256)/256, sin(gth), cos(gth)]
DIM_ACTION = 2

# helpers

def l2norm(t: Tensor, eps: float = 1e-8) -> Tensor:
    return F.normalize(t, dim = -1, eps = eps)

def wrap_angle(theta):
    return np.arctan2(np.sin(theta), np.cos(theta))

def polar(r, phi):
    return np.array([r * math.cos(phi), r * math.sin(phi)], dtype = np.float32)

def get_device(device: str) -> torch.device:
    if device != 'auto':
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def sample_randint_upto(upper: Tensor) -> Tensor:
    return (torch.rand(upper.shape, device = upper.device) * upper.float()).floor().long().clamp(max = upper - 1)

def grad_norm(grads) -> float:
    return sum((g.detach().float().square().sum().item() for g in grads if exists(g)), 0.) ** 0.5

def make_adamw(module: Module, lr: float, weight_decay: float = 1e-4) -> AdamW:
    params = [p for p in module.parameters() if p.requires_grad]
    wd_params, no_wd_params = separate_weight_decayable_params(params)
    groups = [dict(params = ps, weight_decay = wd) for ps, wd in ((wd_params, weight_decay), (no_wd_params, 0.)) if ps]
    return AdamW(groups, lr = lr)

def append_jsonl(path: Path, row: dict):
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, 'a') as f:
        f.write(json.dumps(row) + '\n')

# pusht-2d fast sparse physics & 220-rung se(2) sgs curriculum

def _clip_poly_convex(subject, clip_quad):
    out = subject
    for i in range(len(clip_quad)):
        if len(out) == 0:
            return out
        a, b = clip_quad[i], clip_quad[(i + 1) % len(clip_quad)]
        edge = b - a
        inside = (edge[0] * (out[:, 1] - a[1]) - edge[1] * (out[:, 0] - a[0])) >= -1e-9
        pts = []
        for j in range(len(out)):
            cur_pt, prev_pt = out[j], out[j - 1]
            cur_in, prev_in = inside[j], inside[j - 1]
            if cur_in != prev_in:
                d = cur_pt - prev_pt
                denom = edge[0] * d[1] - edge[1] * d[0]
                t = 0. if abs(denom) < 1e-12 else (edge[0] * (a[1] - prev_pt[1]) - edge[1] * (a[0] - prev_pt[0])) / denom
                pts.append(prev_pt + np.clip(t, 0., 1.) * d)
            if cur_in:
                pts.append(cur_pt)
        out = np.asarray(pts, dtype = np.float64) if pts else np.empty((0, 2), dtype = np.float64)
    return out

def _poly_area(p):
    if len(p) < 3:
        return 0.
    return 0.5 * float(abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))

def fast_t_coverage(block_pos, block_angle, goal_pos, goal_angle):
    cb, sb = math.cos(block_angle), math.sin(block_angle)
    cg, sg = math.cos(goal_angle), math.sin(goal_angle)
    rb = np.array([[cb, sb], [-sb, cb]], dtype = np.float64)
    rg = np.array([[cg, sg], [-sg, cg]], dtype = np.float64)
    tb = np.array([float(block_pos[0]), float(block_pos[1])], dtype = np.float64)
    tg = np.array([float(goal_pos[0]), float(goal_pos[1])], dtype = np.float64)
    b_quads = [q @ rb + tb for q in T_LOCAL_QUADS]
    g_quads = [q @ rg + tg for q in T_LOCAL_QUADS]
    inter = sum(_poly_area(poly) for bq in b_quads for gq in g_quads if len(poly := _clip_poly_convex(bq, gq)) >= 3)
    return float(min(max(inter / T_GOAL_AREA, 0.), 1.))

def patch_pusht_env():
    if getattr(PushTEnv, '_fast_sparse_patched', False):
        return

    def fast_reset(self, seed = None, options = None):
        super(PushTEnv, self).reset(seed = seed)
        if exists(seed):
            self._seed = seed
        self.rng = np.random.default_rng(seed = self._seed)
        self._setup()
        reset_state = (options or {}).get('reset_to_state')
        if exists(reset_state):
            state = np.asarray(reset_state, dtype = np.float32)
            self.goal_pose = state[5:8].astype(np.float64).copy() if state.shape[0] >= 8 else GOAL_POSE.astype(np.float64).copy()
            self._set_state(state[:5])
        else:
            self.goal_pose = GOAL_POSE.astype(np.float64).copy()
            self._set_state(np.array([
                self.rng.integers(50, 450), self.rng.integers(50, 450),
                self.rng.integers(100, 400), self.rng.integers(100, 400),
                self.rng.uniform(-np.pi, np.pi)
            ], dtype = np.float32))
        self.latest_action = np.array(self.agent.position, dtype = np.float64)
        return self.get_obs(), self._get_info()

    def fast_get_obs(self):
        return np.array((*self.agent.position, *self.block.position, self.block.angle % (2. * np.pi), *self.goal_pose), dtype = np.float64)

    def fast_step_sparse(self, action):
        self.n_contact_points = 0
        self.latest_action = action
        for _ in range(int(1. / (self.dt * self.control_hz))):
            accel = self.k_p * (action - self.agent.position) + self.k_v * (pymunk.Vec2d(0, 0) - self.agent.velocity)
            self.agent.velocity += accel * self.dt
            self.space.step(self.dt)
        coverage = fast_t_coverage(self.block.position, float(self.block.angle), self.goal_pose[:2], float(self.goal_pose[2]))
        terminated = bool(coverage > self.success_threshold)
        info = dict(
            pos_agent = np.array(self.agent.position),
            vel_agent = np.array(self.agent.velocity),
            block_pose = np.array([*self.block.position, self.block.angle]),
            goal_pose = self.goal_pose,
            coverage = coverage,
            success = terminated
        )
        return self.get_obs(), float(terminated), terminated, False, info

    PushTEnv.reset = fast_reset
    PushTEnv.get_obs = fast_get_obs
    PushTEnv.step = fast_step_sparse
    PushTEnv._fast_sparse_patched = True

patch_pusht_env()

def config_to_goal(cfg):
    th = float(cfg[4])
    bx, by = float(cfg[2]) + 45. * math.sin(th), float(cfg[3]) + 45. * (1. - math.cos(th))
    return np.array([(bx - 256.) / 256., (by - 256.) / 256., math.sin(th), math.cos(th)], dtype = np.float32)

def state_from_com(agent, block_com, th):
    return np.array([
        float(agent[0]), float(agent[1]),
        float(block_com[0]), float(block_com[1] - 45.),
        float(wrap_angle(th)), *GOAL_POSE
    ], dtype = np.float32)

def min_dist_to_t_block(pt, block_com, block_th):
    bx, by = float(block_com[0] + 45. * math.sin(block_th)), float(block_com[1] - 45. * math.cos(block_th))
    c, s = math.cos(block_th), math.sin(block_th)
    dx, dy = float(pt[0] - bx), float(pt[1] - by)
    lx, ly = c * dx + s * dy, -s * dx + c * dy

    def box_dist(x, y, x0, x1, y0, y1):
        ox, oy = max(x0 - x, 0., x - x1), max(y0 - y, 0., y - y1)
        return -min(x - x0, x1 - x, y - y0, y1 - y) if (ox == 0. and oy == 0.) else float(math.hypot(ox, oy))

    return min(box_dist(lx, ly, -60., 60., 0., 30.), box_dist(lx, ly, -15., 15., 30., 120.))

def set_simulator_goal(env, goal_vec):
    gx, gy, s, c = map(float, goal_vec)
    env.unwrapped.goal_pose = np.array([256. + 256. * gx, 256. + 256. * gy, math.atan2(s, c) % (2. * math.pi)], dtype = np.float64)

def extract_goal_pusht(obs):
    raw = np.asarray(obs, dtype = np.float32)
    return np.concatenate([(raw[..., 5:7] - 256.) / 256., np.stack([np.sin(raw[..., 7]), np.cos(raw[..., 7])], axis = -1)], axis = -1).astype(np.float32)

def raw_obs_and_info_to_state(raw_obs: np.ndarray, info: dict) -> np.ndarray:
    raw = np.asarray(raw_obs, dtype = np.float32)
    pa, pb, th = raw[0:2], raw[2:4], float(raw[4])
    va = np.asarray(info.get('vel_agent', (0., 0.)), dtype = np.float32)
    return np.array([
        (pb[0] - 256.) / 256., (pb[1] - 256.) / 256., math.sin(th), math.cos(th),
        (pa[0] - 256.) / 256., (pa[1] - 256.) / 256., va[0] / 512., va[1] / 512.
    ], dtype = np.float32)

class PushTRelativeActionWrapper(gym.Wrapper):
    def __init__(self, env, delta_scale = 55.):
        super().__init__(env)
        self.delta_scale = float(delta_scale)
        self.action_space = spaces.Box(low = -1., high = 1., shape = (2,), dtype = np.float32)
        self._last_raw_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_raw_obs = np.asarray(obs, dtype = np.float32).copy()
        return self._last_raw_obs.copy(), info

    def step(self, action):
        act = np.clip(np.asarray(action, dtype = np.float32), -1., 1.)
        env_act = np.clip(self._last_raw_obs[:2] + act * self.delta_scale, 15., 497.).astype(np.float32)
        obs, reward, terminated, truncated, info = self.env.step(env_act)
        self._last_raw_obs = np.asarray(obs, dtype = np.float32).copy()
        return self._last_raw_obs.copy(), reward, terminated, truncated, info

def make_pusht(max_steps = 160, seed = 0, render_mode = None, delta_scale = 55.):
    env = PushTRelativeActionWrapper(gym.make('gym_pusht/PushT-v0', max_episode_steps = max_steps, render_mode = render_mode), delta_scale = delta_scale)
    env.reset(seed = seed)
    return env

def native_config(rng, idx = 0, step = 0):
    ax, ay = rng.integers(50, 450, size = 2).astype(np.float32)
    bx, by = rng.integers(100, 400, size = 2).astype(np.float32)
    return np.array([ax, ay, bx, by, float(rng.uniform(-np.pi, np.pi)), *GOAL_POSE], dtype = np.float32)

def sample_valid_agent_pos(rng, block_com, block_th, push_dir_angle, angle_half_spread, r_min, r_max, min_clearance = 20.):
    behind = float(push_dir_angle + np.pi)
    for _ in range(80):
        alpha = behind + float(rng.uniform(-angle_half_spread, angle_half_spread))
        cand = np.clip(block_com + polar(float(rng.uniform(r_min, r_max)), alpha), 45., 467.)
        if min_dist_to_t_block(cand, block_com, block_th) >= min_clearance:
            return cand
    return np.clip(block_com + polar(92., behind), 45., 467.)

def sample_random_agent_pos_outside_block(rng, block_com, block_th, min_clearance = 18.5):
    for _ in range(100):
        if rng.random() < 0.5:
            cand = rng.uniform(45., 467., size = 2).astype(np.float32)
        else:
            cand = np.clip(block_com + polar(float(rng.uniform(52., 150.)), float(rng.uniform(-np.pi, np.pi))), 45., 467.)
        if min_dist_to_t_block(cand, block_com, block_th) >= min_clearance:
            return cand
    return sample_valid_agent_pos(rng, block_com, block_th, 0., np.pi, 58., 110., min_clearance = min_clearance)

def sample_4mode_360_config(rng, mode, d, dth, clear, lat_jitter = 0., omni_blend = 0.):
    m = int(mode) % 4
    lat = float(rng.uniform(-lat_jitter, lat_jitter)) if lat_jitter > 0. else 0.
    if omni_blend < 0.20:
        max_phys_dth = np.deg2rad(1.4 + 0.34 * max(0., float(d) - 4.))
        dth = float(np.clip(dth, -max_phys_dth, max_phys_dth))
        if (m == 2 and dth < 0.) or (m == 3 and dth > 0.):
            dth = -dth
    block_th = float(wrap_angle(GOAL_TH + dth))
    c_b, s_b = math.cos(block_th), math.sin(block_th)
    loc_to_world = lambda lx, ly: np.array([c_b * lx - s_b * ly, s_b * lx + c_b * ly], dtype = np.float32)
    if m == 0:
        b_dir_loc, a_rel_loc = (0.25 * lat, -d), (float(np.clip(-420. * dth + lat, -46., 46.)), -(45. + clear))
    elif m == 1:
        b_dir_loc, a_rel_loc = (0.20 * lat, +d), (float(np.clip(+420. * dth + 0.35 * lat, -14., 14.)), +(75. + clear))
    elif m == 2:
        b_dir_loc, a_rel_loc = (-d, 0.20 * lat), (-(15. + clear), float(np.clip(0.8 + 420. * max(0., dth) + 0.25 * abs(lat), 0.8, 32.)))
    else:
        b_dir_loc, a_rel_loc = (+d, 0.20 * lat), (+(15. + clear), float(np.clip(0.8 + 420. * max(0., -dth) + 0.25 * abs(lat), 0.8, 32.)))
    if omni_blend > 0. and rng.random() < omni_blend:
        psi = float(rng.uniform(-np.pi, np.pi))
        block_com = np.clip(GOAL_COM - polar(d, psi), 95., 415.)
        arc = min(np.pi, np.deg2rad(45. + 135. * omni_blend))
        agent_pos = sample_valid_agent_pos(rng, block_com, block_th, psi, arc, max(54., 42. + clear), max(78., 62. + 1.5 * clear), min_clearance = 17.5)
    else:
        block_com = np.clip(GOAL_COM + loc_to_world(*b_dir_loc), 95., 415.)
        agent_pos = np.clip(block_com + loc_to_world(*a_rel_loc), 42., 470.)
        if min_dist_to_t_block(agent_pos, block_com, block_th) < 15.5:
            psi = float(math.atan2(GOAL_COM[1] - block_com[1], GOAL_COM[0] - block_com[0]))
            agent_pos = sample_valid_agent_pos(rng, block_com, block_th, psi, np.deg2rad(45.), 54., 82., min_clearance = 17.5)
    return state_from_com(agent_pos, block_com, block_th)

def build_anchor_configs():
    rng = np.random.default_rng(10_203)
    easy = [
        sample_4mode_360_config(rng, i % 4, d = 4. + 0.6 * i, dth = (1. if divisible_by(i, 2) else -1.) * np.deg2rad(0.2 * i), clear = 15.8 + 0.10 * i)
        for i in range(NUM_EASY)
    ]
    frontier = [
        sample_4mode_360_config(rng, j % 4, d = 24. + 6. * j, dth = (1. if divisible_by(j, 2) else -1.) * np.deg2rad(6. + 3.5 * j), clear = 20. + 3.2 * j, lat_jitter = 4. + 2. * j, omni_blend = 0.20)
        for j in range(NUM_FRONTIER)
    ]
    return [*easy, *frontier]

def four_mode_tier(d_range, max_dth, clear_range, lat_jitter, omni_blend, mode_offset = 0, native_prob = 0.):
    def fn(rng, idx = 0, step = 0):
        if native_prob > 0. and rng.random() < native_prob:
            return native_config(rng, idx, step)
        return sample_4mode_360_config(
            rng, mode_offset + int(idx) + int(step),
            float(rng.uniform(*d_range)), float(rng.uniform(-max_dth, max_dth)),
            float(rng.uniform(*clear_range)), lat_jitter = lat_jitter, omni_blend = omni_blend
        )
    return fn

def split_stage(w):
    w = float(np.clip(w, 0., 1.))
    return min(1., w / 0.55), max(0., (w - 0.55) / 0.45)

def anchor_foothold_config(i):
    a_idx = int(i) % NUM_EASY
    return four_mode_tier((3.5 + 0.35 * a_idx, 5.8 + 0.38 * a_idx), np.deg2rad(0.4 + 0.14 * a_idx), (15.8, 16.4 + 0.05 * a_idx), 1.5, 0., mode_offset = a_idx)

def contact_engage_track(w):
    ws, wb = split_stage(w)
    return four_mode_tier((4.5 + 32. * (ws ** 1.15) + 45. * wb, 8.5 + 52. * (ws ** 1.15) + 75. * wb), np.deg2rad(0.8 + 10. * (ws ** 1.25) + 65. * (wb ** 1.35)), (15.8 + 2.2 * ws + 6. * wb, 16.8 + 4.5 * ws + 12. * wb), 1.5 * ws + 14. * wb, 0.15 * (wb ** 1.2))

def native_blend_track(w):
    ws, wb = split_stage(w)
    return four_mode_tier((4.5 + 38. * (ws ** 1.20) + 65. * (wb ** 1.20), 9. + 62. * (ws ** 1.15) + 115. * (wb ** 1.15)), np.deg2rad(1. + 14. * (ws ** 1.25)) + (np.pi - np.deg2rad(15.)) * (wb ** 1.30), (15.8 + 10. * (ws ** 1.15) + 28. * wb, 17.2 + 24. * (ws ** 1.15) + 75. * wb), 2. * ws + 35. * wb, 0.12 * (ws ** 1.5) + 0.88 * (wb ** 1.1), native_prob = 0.45 * (wb ** 1.4) if wb > 0. else 0.)

def runway_push_track(w):
    ws, wb = split_stage(w)
    return four_mode_tier((4.5 + 42. * (ws ** 1.20) + 60. * wb, 9. + 68. * (ws ** 1.15) + 110. * wb), np.deg2rad(0.8 + 12. * (ws ** 1.25)) + (np.pi - np.deg2rad(12.8)) * (wb ** 1.35), (15.8 + 8. * (ws ** 1.15) + 25. * wb, 17. + 18. * (ws ** 1.15) + 70. * wb), 2. * ws + 38. * wb, 0.10 * (ws ** 1.5) + 0.90 * (wb ** 1.1))

def wide_reach_track(w):
    ws, wb = split_stage(w)
    return four_mode_tier((4.5 + 34. * (ws ** 1.20) + 55. * wb, 9. + 56. * (ws ** 1.15) + 95. * wb), np.deg2rad(0.8 + 12. * (ws ** 1.25)) + (np.pi - np.deg2rad(12.8)) * (wb ** 1.35), (15.8 + 20. * (ws ** 1.20) + 38. * wb, 17.4 + 38. * (ws ** 1.20) + 90. * wb), 2. * ws + 40. * wb, 0.10 * (ws ** 1.5) + 0.85 * (wb ** 1.1))

def occluded_circumnav_track(w):
    ws, wb = split_stage(w)
    max_dth = np.deg2rad(0.8 + 12. * (ws ** 1.25)) + (np.pi - np.deg2rad(12.8)) * (wb ** 1.30)
    def fn(rng, idx = 0, step = 0):
        d = float(rng.uniform(4.5 + 32. * (ws ** 1.20) + 55. * wb, 9. + 54. * (ws ** 1.15) + 95. * wb))
        dth = float(rng.uniform(-max_dth, max_dth))
        if wb <= 0.:
            return sample_4mode_360_config(rng, int(idx) + int(step), d, dth, float(rng.uniform(15.8 + 10. * ws, 17.2 + 22. * ws)), lat_jitter = 2.5 * ws, omni_blend = 0.15 * (ws ** 1.4))
        psi = float(rng.uniform(-np.pi, np.pi))
        block_com = np.clip(GOAL_COM - polar(d, psi), 95., 415.)
        block_th = float(wrap_angle(GOAL_TH + dth))
        center_ang = (psi + np.pi) if not divisible_by(int(idx) + int(step), 2) else (psi + 0.5 * np.pi)
        agent_pos = sample_valid_agent_pos(rng, block_com, block_th, center_ang, np.deg2rad(55. + 60. * wb), 56. + 18. * wb, 84. + 85. * wb, min_clearance = 18.5)
        return state_from_com(agent_pos, block_com, block_th)
    return fn

def large_rotation_track(w):
    ws, wb = split_stage(w)
    def fn(rng, idx = 0, step = 0):
        d = float(rng.uniform(5. + 44. * (ws ** 1.15) + 55. * wb, 10. + 70. * (ws ** 1.15) + 95. * wb))
        side = 1. if divisible_by(int(idx) + int(step), 2) else -1.
        dth = side * float(rng.uniform(np.deg2rad(0.5 + 10. * (ws ** 1.25) + 65. * (wb ** 1.25)), min(np.pi, np.deg2rad(2. + 22. * (ws ** 1.20) + 156. * (wb ** 1.15)))))
        clear = float(rng.uniform(15.8 + 8. * (ws ** 1.15) + 22. * wb, 17.2 + 18. * (ws ** 1.15) + 65. * wb))
        return sample_4mode_360_config(rng, int(idx) + int(step), d, dth, clear, lat_jitter = 2. * ws + 35. * wb, omni_blend = 0.10 * (ws ** 1.5) + 0.85 * (wb ** 1.1))
    return fn

def omni_circumnav_track(w):
    ws, wb = split_stage(w)
    return four_mode_tier((4.5 + 36. * (ws ** 1.20) + 60. * wb, 9. + 60. * (ws ** 1.15) + 105. * wb), np.deg2rad(0.8 + 13. * (ws ** 1.25)) + (np.pi - np.deg2rad(13.8)) * (wb ** 1.30), (15.8 + 12. * (ws ** 1.15) + 28. * wb, 17.2 + 24. * (ws ** 1.15) + 75. * wb), 2.5 * ws + 42. * wb, 0.18 * (ws ** 1.35) + 0.82 * (wb ** 1.05))

def native_difficulty_score(raw_state):
    pa, pb, th = raw_state[0:2], raw_state[2:4], float(raw_state[4])
    cb = np.array([pb[0], pb[1] + 45.], dtype = np.float32)
    d_cg, d_ab = GOAL_COM - cb, cb - pa
    r_cg, r_ab = float(np.linalg.norm(d_cg)), float(np.linalg.norm(d_ab))
    wrong_side = max(0., -float(np.dot(d_cg, d_ab) / (r_cg * r_ab + 1e-5)))
    return (r_cg / 160.) + 1.35 * (abs(float(wrap_angle(th - GOAL_TH))) / np.pi) + 0.65 * wrong_side + 0.45 * (r_ab / 240.)

def adversarial_native_track(w):
    w = float(np.clip(w, 0., 1.))
    num_cands = int(2 + round(7 * w))
    b_lo, b_hi = int(round(100 - 20 * w)), int(round(400 + 20 * w))
    a_lo, a_hi = int(round(50 - 15 * w)), int(round(450 + 20 * w))
    def fn(rng, idx = 0, step = 0):
        cands = [
            np.array([*rng.integers(a_lo, a_hi, size = 2).astype(np.float32), *rng.integers(b_lo, b_hi, size = 2).astype(np.float32), float(rng.uniform(-np.pi, np.pi)), *GOAL_POSE], dtype = np.float32)
            for _ in range(num_cands)
        ]
        return max(cands, key = native_difficulty_score)
    return fn

def super_polar_track(w, d_spec, dth_min, r_spec, spread_deg, occluded = False, clip_bounds = (90., 420.), min_clear = 22.):
    w = float(np.clip(w, 0., 1.))
    def fn(rng, idx = 0, step = 0):
        d = float(rng.uniform(d_spec[0] + d_spec[1] * w, d_spec[2] + d_spec[3] * w))
        psi = float(rng.uniform(-np.pi, np.pi))
        t_com = np.clip(GOAL_COM - polar(d, psi), *clip_bounds)
        lo_rad = np.deg2rad(dth_min[0] + dth_min[1] * w)
        lo_rad = lo_rad if occluded else min(np.pi - 0.08, lo_rad)
        th = float(wrap_angle(GOAL_TH + (1. if rng.random() < 0.5 else -1.) * float(rng.uniform(lo_rad, np.pi))))
        agent = sample_valid_agent_pos(rng, t_com, th, (psi + np.pi) if occluded else psi, np.deg2rad(spread_deg), r_spec[0] + r_spec[1] * w, r_spec[2] + r_spec[3] * w, min_clearance = min_clear)
        return state_from_com(agent, t_com, th)
    return fn

SKILL_TRACKS = (
    contact_engage_track, native_blend_track, runway_push_track, wide_reach_track,
    occluded_circumnav_track, large_rotation_track, omni_circumnav_track
)
SUPER_NATIVE_TRACKS = (
    adversarial_native_track,
    lambda w: super_polar_track(w, (105., 55., 180., 40.), (95., 45.), (70., 30., 145., 85.), 180., False),
    lambda w: super_polar_track(w, (95., 60., 175., 40.), (85., 50.), (66., 15., 120., 75.), 65., True),
    lambda w: super_polar_track(w, (120., 50., 195., 35.), (90., 45.), (120., 50., 195., 65.), 85., True, (85., 425.), 24.)
)

def build_curriculum_configs():
    foothold = [anchor_foothold_config(i) for i in range(NUM_EASY)]
    sub = LADDER_SIZE - len(foothold)
    ladder = [SKILL_TRACKS[i % len(SKILL_TRACKS)](((i + 1) / sub) ** 1.35) for i in range(sub)]
    n_super = SUPER_NATIVE_SIZE // len(SUPER_NATIVE_TRACKS)
    super_cfgs = [fn(((lvl + 1) / n_super) ** 1.20) for lvl in range(n_super) for fn in SUPER_NATIVE_TRACKS]
    return [*foothold, *ladder, *([native_config] * NATIVE_BANK_SIZE), *super_cfgs]

def materialize_config(c, rng, idx = 0, step = 0):
    return c(rng, idx, step) if callable(c) else c

def compute_frontier_k(p: Tensor, counts: Tensor):
    return ladder_frontier_index(p, counts, threshold = 0.25, min_count = 2, kernel = 3, fallback = 4)

def curriculum_score_fn(p, counts, target = 0.40, kappa = 4., eps = 1e-4, unvisited_weight = 0.25):
    w = ladder_score_fn(
        p, counts, target = target, kappa = kappa, eps = eps, unvisited_weight = unvisited_weight,
        kernel = 3, threshold = 0.25, probe_offset = 4., probe_width = 6., envelope_span = 16., envelope_width = 6.
    )
    k_star = compute_frontier_k(p, counts)
    idx = arange(len(w), device = w.device, dtype = w.dtype)
    w = w * torch.exp(-(idx - (float(k_star) + 22.)).clamp(min = 0.) / 16.)
    if k_star >= 80:
        w = w * torch.exp(-((float(k_star) - 40.) - idx).clamp(min = 0.) / 28.).clamp(min = 0.15)
        native_band = (idx >= LADDER_SIZE) & (idx < LADDER_SIZE + NATIVE_BANK_SIZE)
        w = torch.where(native_band, w * 1.65, w)
    return w

# vectorized environment

class VecPushTEnv:
    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]

    def reset(self, seed: int = 0):
        raws, states = [], []
        for i, env in enumerate(self.envs):
            r, info = env.reset(seed = seed + i)
            raws.append(np.asarray(r, dtype = np.float32))
            states.append(raw_obs_and_info_to_state(r, info))
        return np.stack(raws), np.stack(states)

    def step(self, actions: np.ndarray):
        raws, states, final_states, terms, truncs = [], [], [], [], []
        for env, act in zip(self.envs, actions):
            r, _, term, trunc, info = env.step(act)
            s_next = raw_obs_and_info_to_state(r, info)
            final_states.append(s_next)
            if term or trunc:
                r, info = env.reset()
                s_next = raw_obs_and_info_to_state(r, info)
            raws.append(np.asarray(r, dtype = np.float32))
            states.append(s_next)
            terms.append(bool(term))
            truncs.append(bool(trunc))
        return np.stack(raws), np.stack(states), np.stack(final_states), np.asarray(terms, dtype = np.bool_), np.asarray(truncs, dtype = np.bool_)

    def close(self):
        for env in self.envs:
            env.close()

# models

class ResBlock(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = Sequential(LayerNorm(dim), Linear(dim, dim), SiLU(), Linear(dim, dim))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)

class NormedResMLP(Module):
    def __init__(self, dim_in: int, dim_hidden: int, dim_out: int, depth: int = 3, zero_init_out: bool = False):
        super().__init__()
        self.proj_in = Sequential(Linear(dim_in, dim_hidden), LayerNorm(dim_hidden), SiLU())
        self.blocks = Sequential(*[ResBlock(dim_hidden) for _ in range(max(depth - 1, 0))])
        self.norm_out = LayerNorm(dim_hidden)
        self.proj_out = Linear(dim_hidden, dim_out)
        if zero_init_out:
            nn.init.uniform_(self.proj_out.weight, -1e-3, 1e-3)
            nn.init.zeros_(self.proj_out.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj_out(self.norm_out(self.blocks(self.proj_in(x))))

class GoalTanhActor(Module):
    def __init__(self, dim_obs: int, dim_goal: int, dim_action: int, dim_hidden: int = 384, depth: int = 5):
        super().__init__()
        self.net = NormedResMLP(dim_obs + dim_goal, dim_hidden, dim_action, depth = depth, zero_init_out = True)

    def forward(self, x: Tensor | tuple[Tensor, ...], goal: Tensor | None = None) -> Tensor:
        if isinstance(x, (tuple, list)):
            x = cat(x, dim = -1)
        elif exists(goal):
            x = cat((x, goal), dim = -1)
        return self.net(x).tanh()

class WorldModelEmbedCRL(Module):
    # direct crl goal-distance critic & sparse success head projected off world-model embeds

    def __init__(self, dim_wm_embed: int, dim_goal: int, dim_hidden: int = 384, dim_crl_embed: int = 64, depth: int = 5, scale: float = 12.):
        super().__init__()
        self.phi_proj = NormedResMLP(dim_wm_embed, dim_hidden, dim_crl_embed, depth = depth)
        self.goal_encoder = NormedResMLP(dim_goal, dim_hidden, dim_crl_embed, depth = depth)
        self.contrastive_learn = ContrastiveLearning(use_euclidean = True, l2norm_embed = True, learned_temp = False, scale = scale, symmetric = True)
        self.success_head = NormedResMLP(dim_wm_embed + dim_goal, dim_hidden, 1, depth = 3)
        nn.init.constant_(self.success_head.proj_out.bias, -4.)

    def goal_distance(self, wm_embeds: Tensor, goals: Tensor) -> Tensor:
        z_sa = l2norm(self.phi_proj(wm_embeds))
        z_g = l2norm(self.goal_encoder(goals))
        if z_sa.ndim == 3 and z_g.ndim == 2:
            z_g = rearrange(z_g, 'b d -> b 1 d')
        return ((z_sa - z_g).square().sum(dim = -1) + 1e-8).sqrt()

    def predict_success_logits(self, wm_embeds: Tensor, goals: Tensor) -> Tensor:
        if wm_embeds.ndim == 3 and goals.ndim == 2:
            goals = repeat(goals, 'b g -> b t g', t = wm_embeds.shape[1])
        return self.success_head(cat((wm_embeds, goals), dim = -1)).squeeze(-1)

    def predict_success_prob(self, wm_embeds: Tensor, goals: Tensor) -> Tensor:
        return self.predict_success_logits(wm_embeds, goals).sigmoid()

class DirectCRLCEMCritic(Module):
    # terminal bootstrap for low-budget imagination cem using -d_crl off world_model.step_embed

    def __init__(self, world_model: WorldModel, wm_crl: WorldModelEmbedCRL, actor: Module):
        super().__init__()
        self._refs = (world_model, wm_crl, actor)

    def forward(self, state: Tensor, goal: Tensor | None = None) -> Tensor:
        world_model, wm_crl, actor = self._refs
        return -wm_crl.goal_distance(world_model.step_embed(state, actor(state, goal)), goal)

def make_crl_cem_step_fn(world_model: WorldModel, wm_crl: WorldModelEmbedCRL, goal: Tensor, discount: float):
    batch_size = goal.shape[0]

    def step_fn(state: Tensor, action: Tensor):
        pred = world_model(state, action)
        k = state.shape[0] // batch_size
        g_step = repeat(goal, 'b g -> (b k) g', k = k) if k > 1 else goal
        reward = (1. - discount) * (-wm_crl.goal_distance(pred.embed, g_step))
        zeros = torch.zeros_like(reward)
        return pred.state, reward, zeros, zeros

    return step_fn

# episode replay buffer

class EpisodeReplayBuffer:
    def __init__(self, max_episodes: int = 8192, max_len: int = 161, recent_eps: int = 512, device: torch.device = torch.device('cpu')):
        self.max_episodes = max_episodes
        self.max_len = max_len
        self.recent_eps = recent_eps
        self.device = device

        self.states = torch.zeros((max_episodes, max_len, DIM_STATE), device = device)
        self.actions = torch.zeros((max_episodes, max_len - 1, DIM_ACTION), device = device)
        self.terminals = torch.zeros((max_episodes, max_len - 1), device = device)
        self.ep_goals = torch.zeros((max_episodes, DIM_GOAL), device = device)
        self.ep_success = torch.zeros((max_episodes,), dtype = torch.bool, device = device)
        self.lens = torch.zeros((max_episodes,), dtype = torch.long, device = device)
        self.ptr = 0
        self.size = 0

    def add_episode(self, states_np: np.ndarray, actions_np: np.ndarray, goal_np: np.ndarray, succeeded: bool):
        length = min(len(actions_np), self.max_len - 1)
        if length < 2:
            return
        i = self.ptr
        self.states[i].zero_()
        self.actions[i].zero_()
        self.terminals[i].zero_()
        self.states[i, :length + 1] = torch.as_tensor(states_np[:length + 1], dtype = torch.float32, device = self.device)
        self.actions[i, :length] = torch.as_tensor(actions_np[:length], dtype = torch.float32, device = self.device)
        if succeeded:
            self.terminals[i, length - 1] = 1.
        self.ep_goals[i] = torch.as_tensor(goal_np, dtype = torch.float32, device = self.device)
        self.ep_success[i] = bool(succeeded)
        self.lens[i] = length
        self.ptr = (self.ptr + 1) % self.max_episodes
        self.size = min(self.size + 1, self.max_episodes)

    def _choice(self, pool: Tensor, n: int) -> Tensor:
        return pool[torch.randint(0, len(pool), (n,), device = self.device)]

    def _sample_episodes(self, batch_size: int, recent_frac: float = 0.) -> Tensor:
        if recent_frac <= 0. or self.size <= self.recent_eps:
            return torch.randint(0, self.size, (batch_size,), device = self.device)
        n_rec = int(round(batch_size * recent_frac))
        offsets = torch.randint(1, min(self.recent_eps, self.size) + 1, (n_rec,), device = self.device)
        return cat(((self.ptr - offsets) % self.size, torch.randint(0, self.size, (batch_size - n_rec,), device = self.device)))

    def sample_wm_windows(self, batch_size: int, horizon: int = 8, recent_frac: float = 0.40):
        long_ids = torch.nonzero(self.lens[:self.size] >= horizon, as_tuple = True)[0]
        if len(long_ids) >= 8:
            if recent_frac > 0. and self.size > self.recent_eps:
                n_rec = int(round(batch_size * recent_frac))
                recent_pool = (self.ptr - arange(1, min(self.recent_eps, self.size) + 1, device = self.device)) % self.size
                rec_long = recent_pool[self.lens[recent_pool] >= horizon]
                ep_idx = cat((self._choice(rec_long if len(rec_long) > 0 else long_ids, n_rec), self._choice(long_ids, batch_size - n_rec)))
            else:
                ep_idx = self._choice(long_ids, batch_size)
            t_seq = rearrange(sample_randint_upto(self.lens[ep_idx] - horizon + 1), 'b -> b 1') + rearrange(arange(horizon + 1, device = self.device), 'k -> 1 k')
            ep_col = rearrange(ep_idx, 'b -> b 1')
            states = self.states[ep_col, t_seq]
            return states[:, 0], self.actions[ep_col, t_seq[:, :-1]], states[:, 1:]

        ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
        lens = self.lens[ep_idx]
        t0 = sample_randint_upto((lens - horizon).clamp(min = 0) + 1)
        offsets = rearrange(arange(horizon + 1, device = self.device), 'k -> 1 k')
        t0_col, lens_col, ep_col = rearrange(t0, 'b -> b 1'), rearrange(lens, 'b -> b 1'), rearrange(ep_idx, 'b -> b 1')
        states = self.states[ep_col, (t0_col + offsets).minimum(lens_col)]
        actions = self.actions[ep_col, (t0_col + offsets[:, :-1]).minimum((lens_col - 1).clamp(min = 0))]
        actions = torch.where(rearrange((t0_col + offsets[:, :-1]) >= lens_col, 'b t -> b t 1'), torch.zeros_like(actions), actions)
        return states[:, 0], actions, states[:, 1:]

    def sample_real_critic_windows(self, batch_size: int, horizon: int = 8, recent_frac: float = 0.40, succ_frac: float = 0.20):
        succ_ids = torch.nonzero(self.ep_success[:self.size], as_tuple = True)[0]
        if len(succ_ids) > 0 and succ_frac > 0.:
            n_succ = max(1, int(round(batch_size * succ_frac)))
            ep_idx = cat((self._choice(succ_ids, n_succ), self._sample_episodes(batch_size - n_succ, recent_frac = recent_frac)))
            lens = self.lens[ep_idx]
            t0 = cat(((lens[:n_succ] - torch.randint(1, horizon + 1, (n_succ,), device = self.device)).clamp(min = 0), sample_randint_upto(lens[n_succ:])))
        else:
            ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
            lens = self.lens[ep_idx]
            t0 = sample_randint_upto(lens)

        offsets = rearrange(arange(horizon + 1, device = self.device), 'k -> 1 k')
        t0_col, lens_col, ep_col = rearrange(t0, 'b -> b 1'), rearrange(lens, 'b -> b 1'), rearrange(ep_idx, 'b -> b 1')
        valid = (t0_col + offsets[:, :-1]) < lens_col
        states = self.states[ep_col, (t0_col + offsets).minimum(lens_col)]
        terms = torch.where(valid, self.terminals[ep_col, (t0_col + offsets[:, :-1]).minimum((lens_col - 1).clamp(min = 0))], torch.zeros_like(valid, dtype = torch.float32))
        return states, terms, self.ep_goals[ep_idx], valid.float()

    def sample_crl_batch(self, batch_size: int, discount: float = 0.96, recent_frac: float = 0.40):
        ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
        lens = self.lens[ep_idx]
        t = sample_randint_upto(lens)
        fut_t = t + sample_truncated_geometric(lens - t, discount, device = self.device)
        prev_fut_t = (fut_t - 1).clamp(min = 0)
        return self.states[ep_idx, t], self.actions[ep_idx, t], self.states[ep_idx, fut_t, :DIM_GOAL], self.states[ep_idx, prev_fut_t], self.actions[ep_idx, prev_fut_t]

    def sample_extra_neg_goals(self, batch_size: int) -> Tensor:
        ep_idx = self._sample_episodes(batch_size, recent_frac = 0.)
        return self.states[ep_idx, sample_randint_upto(self.lens[ep_idx] + 1), :DIM_GOAL]

    def sample_success_batch(self, batch_size: int, pos_frac: float = 0.20, recent_frac: float = 0.40):
        succ_ids = torch.nonzero(self.ep_success[:self.size], as_tuple = True)[0]
        if len(succ_ids) == 0:
            ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
            t = sample_randint_upto(self.lens[ep_idx])
            return self.states[ep_idx, t], self.actions[ep_idx, t], self.ep_goals[ep_idx], self.terminals[ep_idx, t]

        n_pos = max(1, int(round(batch_size * pos_frac)))
        n_gm = min(n_pos, (batch_size - n_pos) // 4)
        n_traj = batch_size - n_pos - n_gm

        pos_ep = self._choice(succ_ids, n_pos)
        pos_t = self.lens[pos_ep] - 1

        neg_ep = self._sample_episodes(n_traj, recent_frac = recent_frac)
        neg_t = sample_randint_upto(self.lens[neg_ep])
        neg_t = torch.where(self.terminals[neg_ep, neg_t] > 0.5, (neg_t - 1).clamp(min = 0), neg_t)

        gm_ep = self._choice(succ_ids, n_gm)
        gm_t = self.lens[gm_ep] - 1
        oth_ep = self._sample_episodes(n_gm, recent_frac = recent_frac)
        oth_t = sample_randint_upto(self.lens[oth_ep])
        g_oth = self.states[oth_ep, oth_t, :DIM_GOAL]
        too_close = (g_oth - self.ep_goals[gm_ep]).norm(dim = -1) < 0.15
        tc_col = rearrange(too_close, 'b -> b 1')

        return (
            cat((self.states[pos_ep, pos_t], self.states[neg_ep, neg_t], torch.where(tc_col, self.states[oth_ep, oth_t], self.states[gm_ep, gm_t]))),
            cat((self.actions[pos_ep, pos_t], self.actions[neg_ep, neg_t], torch.where(tc_col, self.actions[oth_ep, oth_t], self.actions[gm_ep, gm_t]))),
            cat((self.ep_goals[pos_ep], self.ep_goals[neg_ep], torch.where(tc_col, self.ep_goals[oth_ep], g_oth))),
            cat((torch.ones(n_pos, device = self.device), self.terminals[neg_ep, neg_t], torch.where(too_close, self.terminals[oth_ep, oth_t], torch.zeros(n_gm, device = self.device))))
        )

    def sample_imagination_starts(self, batch_size: int, recent_frac: float = 0.40, hindsight_goal_prob: float = 0.25, discount: float = 0.96):
        ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
        lens = self.lens[ep_idx]
        t = sample_randint_upto(lens)
        g_hin = self.states[ep_idx, t + sample_truncated_geometric(lens - t, discount, device = self.device), :DIM_GOAL]
        g = torch.where(torch.rand((batch_size, 1), device = self.device) < hindsight_goal_prob, g_hin, self.ep_goals[ep_idx])
        return self.states[ep_idx, t], g

# held-out evaluation & video rendering (pure reactive neural actor)

def reset_eval_envs(envs, configs, seed_base: int):
    raws, states = [], []
    for i, (env, cfg) in enumerate(zip(envs, configs)):
        raw, info = env.reset(seed = seed_base + i, options = dict(reset_to_state = cfg))
        raws.append(np.asarray(raw, dtype = np.float32))
        states.append(raw_obs_and_info_to_state(raw, info))
    return np.stack(states), extract_goal_pusht(np.stack(raws))

@torch.no_grad()
def evaluate_heldout(actor: Module, device: torch.device, bank_envs, eval_states, max_steps: int = 160, seed_base: int = 0):
    n = len(eval_states)
    state_np, goal_np = reset_eval_envs(bank_envs, eval_states, seed_base)
    goal_t = torch.from_numpy(goal_np).float().to(device)
    done, succ, max_cov = np.zeros(n, dtype = bool), np.zeros(n, dtype = np.float32), np.zeros(n, dtype = np.float32)

    with temp_eval(actor):
        for _ in range(max_steps):
            if done.all():
                break
            act = actor(torch.from_numpy(state_np).float().to(device), goal_t).cpu().numpy()
            for i in np.where(~done)[0]:
                i = int(i)
                r, _, term, trunc, info = bank_envs[i].step(act[i])
                state_np[i] = raw_obs_and_info_to_state(r, info)
                max_cov[i] = max(max_cov[i], float(info.get('coverage', 0.)))
                if term or trunc:
                    succ[i], done[i] = float(term), True

    return dict(success_rate = float(succ.mean()), max_cov = float(max_cov.mean()))

@torch.no_grad()
def render_heldout_grid(actor: Module, device: torch.device, eval_states, out_path: Path, max_steps: int = 160, grid_cols: int = 4, fps: int = 12):
    n = min(len(eval_states), 16)
    sel = [eval_states[i] for i in np.linspace(0, len(eval_states) - 1, n, dtype = int)]
    render_envs = [make_pusht(max_steps = max_steps, seed = 80_000 + i, render_mode = 'rgb_array') for i in range(n)]
    state_np, goal_np = reset_eval_envs(render_envs, sel, seed_base = 80_000)
    goal_t = torch.from_numpy(goal_np).float().to(device)

    done, succ, frozen_frames, frames = np.zeros(n, dtype = bool), np.zeros(n, dtype = bool), [None] * n, []
    cols = next(c for c in range(min(grid_cols, n), 0, -1) if divisible_by(n, c))

    def snap(idx, green = False):
        raw = rearrange(torch.from_numpy(render_envs[idx].render()).float(), 'h w c -> 1 c h w')
        img = rearrange(F.interpolate(raw, size = (192, 192), mode = 'area'), '1 c h w -> h w c').byte().numpy().copy()
        if green:
            img[:5, :] = img[-5:, :] = img[:, :5] = img[:, -5:] = [40, 220, 80]
        return img

    with temp_eval(actor):
        for step_i in range(max_steps):
            if divisible_by(step_i, 3) or done.all():
                rgb = np.stack([frozen_frames[i] if exists(frozen_frames[i]) else snap(i, bool(succ[i])) for i in range(n)])
                frames.append(rearrange(rgb, '(r c) h w ch -> (r h) (c w) ch', c = cols))
            if done.all():
                break
            act = actor(torch.from_numpy(state_np).float().to(device), goal_t).clamp(-1., 1.).cpu().numpy()
            for i in np.where(~done)[0]:
                i = int(i)
                r, _, term, trunc, info = render_envs[i].step(act[i])
                state_np[i] = raw_obs_and_info_to_state(r, info)
                if term or trunc:
                    succ[i], done[i] = bool(term), True
                    frozen_frames[i] = snap(i, bool(term))

    for e in render_envs:
        e.close()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    with imageio.get_writer(str(out_path), fps = fps, codec = 'libx264', pixelformat = 'yuv420p', macro_block_size = 1) as writer:
        for f in frames:
            writer.append_data(f[..., :3])
    return str(out_path), float(succ.mean())

# main

def main(
    total_env_steps: int = 800_000,
    eval_every_steps: int = 25_000,
    target_native_success: float = 0.96,
    horizon: int = 8,
    num_envs: int = 32,
    batch_size: int = 256,
    use_cem_imag: bool = True,
    cem_num_samples: int = 16,
    cem_num_elites: int = 4,
    cem_num_iters: int = 1,
    cem_init_std: float = 0.08,
    record_video: bool = True,
    checkpoint_folder: str = './checkpoints-pusht2d-sgs-crl-supermimic',
    video_folder: str = './videos-pusht2d-sgs-crl-supermimic',
    log_path: str = './logs-pusht2d-sgs-crl-supermimic.jsonl',
    device: str = 'auto',
    seed: int = 0
):
    dev = get_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    ckpt_dir, vid_dir, log_file = Path(checkpoint_folder), Path(video_folder), Path(log_path)
    for d in (ckpt_dir, vid_dir, log_file.parent):
        d.mkdir(parents = True, exist_ok = True)

    # sgs curriculum & held-out suites

    anchor_configs = build_anchor_configs()
    configs = build_curriculum_configs()
    sampler = SGSSampler(
        configs = configs, target = 0.40, kappa = 4., eps = 1e-4, window = 10,
        unvisited_weight = 0.25, uniform_prob = 0.06, score_fn = curriculum_score_fn,
        log_every = None, seed = seed
    )

    success_fn = lambda _o, _r, term, _trunc, info: bool(term or info.get('success', False))
    envs = VecPushTEnv([
        (lambda i = idx: SuccessGuidedSamplingWrapper(make_pusht(seed = seed + i), sampler, success_fn = success_fn))
        for idx in range(num_envs)
    ])

    eval_rng = np.random.default_rng(77_777)
    heldout_anchor = list(anchor_configs)
    heldout_tiers = [materialize_config(configs[int(i)], eval_rng, k) for k, i in enumerate(np.linspace(0, LADDER_SIZE - 1, NUM_HELDOUT_TIERS, dtype = int))]
    heldout_native = [native_config(np.random.default_rng(90_000 + i), i) for i in range(NUM_HELDOUT_NATIVE)]

    anchor_envs = [make_pusht(seed = 10_000 + i) for i in range(len(heldout_anchor))]
    tier_envs = [make_pusht(seed = 30_000 + i) for i in range(len(heldout_tiers))]
    native_envs = [make_pusht(seed = 50_000 + i) for i in range(len(heldout_native))]

    # models

    world_model = WorldModel(
        dim_state = DIM_STATE, dim_action = DIM_ACTION, dim_sim_context = 0,
        dim_hiddens = (512,) * 4, activation = SiLU(), normed_mlp = True,
        pred_residual_state = True, pred_terminal = False, pred_reward = False,
        state_normalizer = True, rollout_loss_decay = 0.85, state_noise_scale = 0.002
    ).to(dev)
    wm_trainer = WorldModelTrainer(world_model, lr = 3e-4, weight_decay = 1e-4, max_grad_norm = 1.)

    wm_crl = WorldModelEmbedCRL(
        dim_wm_embed = world_model.dim_embed, dim_goal = DIM_GOAL,
        dim_hidden = 384, dim_crl_embed = 64, depth = 5, scale = 12.
    ).to(dev)

    actor = GoalTanhActor(DIM_STATE, DIM_GOAL, DIM_ACTION, dim_hidden = 384, depth = 5).to(dev)
    ema_actor = EMA(actor, beta = 0.99, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)
    ema_actor.ema_model.requires_grad_(False).eval()

    crl_discount = 0.95
    sm_crl = SuperMimic(
        actor = actor, world_model = world_model, critic = None, use_ema_critic = False,
        observation_noise_scale = 0.005, discount_factor = crl_discount, use_median_grad_clip = True
    ).to(dev)

    critic_env = Critic(
        dim_state = DIM_STATE, dim_goal = DIM_GOAL, dim_sim_context = 0,
        dim_hiddens = (384,) * 4, activation = SiLU(), normed_mlp = True,
        state_normalizer = world_model.state_normalizer
    ).to(dev)
    sm_env = SuperMimic(
        actor = actor, world_model = world_model, critic = critic_env, use_ema_critic = True,
        critic_ema_decay = 0.985, observation_noise_scale = 0.005, discount_factor = 0.98, use_median_grad_clip = True
    ).to(dev)

    crl_opt = make_adamw(wm_crl, lr = 3e-4)
    actor_opt = make_adamw(actor, lr = 2e-4)
    critic_env_opt = make_adamw(critic_env, lr = 3e-4)

    cem_imag = WorldModelCEM(
        dim_action = DIM_ACTION, horizon = horizon, num_samples = cem_num_samples,
        num_elites = cem_num_elites, num_iters = cem_num_iters, discount_factor = crl_discount,
        ar_correlation = 0.70, init_std = cem_init_std,
        num_actor_proposals = 8, actor_noise_std = cem_init_std
    ).to(dev) if use_cem_imag else None
    cem_critic = DirectCRLCEMCritic(world_model, wm_crl, actor).to(dev).eval() if use_cem_imag else None

    replay = EpisodeReplayBuffer(device = dev)

    # goal buffer & exploration-goal assignment

    goal_rng = np.random.default_rng(seed + 135_791)
    goal_buffer = deque([
        config_to_goal(materialize_config(configs[i % len(configs)], goal_rng, i))
        for i in range(256)
    ], maxlen = 8192)

    def randomize_agent_outside_block(env_i, raw_obs_i):
        th = float(raw_obs_i[4])
        b_com = np.array([raw_obs_i[2] - 45. * math.sin(th), raw_obs_i[3] + 45. * math.cos(th)], dtype = np.float32)
        pa = sample_random_agent_pos_outside_block(goal_rng, b_com, th)
        u = env_i.unwrapped
        u.agent.position, u.agent.velocity, u.block.velocity, u.block.angular_velocity = [float(pa[0]), float(pa[1])], (0., 0.), (0., 0.), 0.
        u.space.step(u.dt)
        new_raw, new_info = u.get_obs().astype(np.float32), u._get_info()
        env_i.env._last_raw_obs = new_raw.copy()
        return new_raw, raw_obs_and_info_to_state(new_raw, new_info)

    obs_raw, state_np = envs.reset(seed = seed)
    current_goals = np.zeros((num_envs, DIM_GOAL), dtype = np.float32)
    is_explore_goal = np.zeros(num_envs, dtype = bool)

    def assign_goal(i, raw_obs_i, state_i):
        if np.random.rand() < 0.20:
            current_goals[i] = goal_buffer[np.random.randint(len(goal_buffer))].copy()
            is_explore_goal[i] = True
            envs.envs[i].current_config_ids[0] = -1
            if np.random.rand() < 0.50:
                raw_obs_i, state_i = randomize_agent_outside_block(envs.envs[i], raw_obs_i)
            set_simulator_goal(envs.envs[i], current_goals[i])
        else:
            current_goals[i], is_explore_goal[i] = extract_goal_pusht(raw_obs_i), False
        return raw_obs_i, state_i

    for i in range(num_envs):
        obs_raw[i], state_np[i] = assign_goal(i, obs_raw[i], state_np[i])

    ep_states = [[state_np[i].copy()] for i in range(num_envs)]
    ep_actions = [[] for _ in range(num_envs)]
    ar1_noise = np.zeros((num_envs, DIM_ACTION), dtype = np.float32)
    env_noise_stds = np.geomspace(0.05, 0.45, num_envs).astype(np.float32)[:, None]
    recent_succ = deque(maxlen = 200)
    env_steps = total_eps = 0
    ema_gnorm_crl = ema_gnorm_env = None

    step_weights_cem = 0.85 ** arange(horizon, device = dev, dtype = torch.float32)
    step_weights_cem = step_weights_cem / step_weights_cem.sum()
    actor_params = [p for p in actor.parameters() if p.requires_grad]

    # collection & updates

    @torch.no_grad()
    def collect_steps(num_vec_steps: int, *, random_actions: bool = False):
        nonlocal obs_raw, state_np, ar1_noise, env_steps, total_eps
        corr, innov = 0.7, math.sqrt(1. - 0.7 ** 2)

        for _ in range(num_vec_steps):
            ar1_noise = corr * ar1_noise + innov * np.random.randn(num_envs, DIM_ACTION).astype(np.float32)
            if random_actions:
                act_np = np.clip(ar1_noise * 0.8, -1., 1.).astype(np.float32)
            else:
                with temp_eval(actor):
                    act_mean = actor(torch.from_numpy(state_np).float().to(dev), torch.from_numpy(current_goals).float().to(dev)).cpu().numpy()
                act_np = np.clip(act_mean + env_noise_stds * ar1_noise, -1., 1.).astype(np.float32)

            next_raw, next_state, final_state, terminated, truncated = envs.step(act_np)
            env_steps += num_envs

            for i in range(num_envs):
                ep_actions[i].append(act_np[i].copy())
                ep_states[i].append(final_state[i].copy())
                if np.random.rand() < 0.05:
                    goal_buffer.append(final_state[i, :DIM_GOAL].copy())
                if terminated[i] or truncated[i]:
                    total_eps += 1
                    if not is_explore_goal[i]:
                        recent_succ.append(float(terminated[i]))
                    replay.add_episode(np.asarray(ep_states[i]), np.asarray(ep_actions[i]), current_goals[i], bool(terminated[i]))
                    next_raw[i], next_state[i] = assign_goal(i, next_raw[i], next_state[i])
                    ep_states[i], ep_actions[i], ar1_noise[i] = [next_state[i].copy()], [], 0.

            obs_raw, state_np = next_raw, next_state

    def update_world_model(num_updates: int) -> float:
        last = 0.
        for _ in range(num_updates):
            s0, acts, next_s = replay.sample_wm_windows(batch_size, horizon = horizon)
            last = float(wm_trainer(s0, acts, next_s).item())
        return last

    def update_crl_and_success(num_updates: int) -> tuple[float, float, float]:
        wm_crl.train()
        last_crl = last_cos = last_succ = 0.

        for _ in range(num_updates):
            s_t, a_t, g_fut, s_fut, a_fut = replay.sample_crl_batch(batch_size)
            with temp_eval(world_model), torch.no_grad():
                e_t, e_fut = world_model.step_embed(s_t, a_t), world_model.step_embed(s_fut, a_fut)

            z_sa = wm_crl.phi_proj(e_t)
            z_g = wm_crl.goal_encoder(g_fut)
            z_g_all = cat((z_g, wm_crl.goal_encoder(replay.sample_extra_neg_goals(batch_size))), dim = 0)
            crl_loss = wm_crl.contrastive_learn(z_sa, z_g_all)
            cos_err = (1. - einsum(l2norm(wm_crl.phi_proj(e_fut)), l2norm(z_g), 'b d, b d -> b')).mean()

            s_sc, a_sc, g_sc, y_sc = replay.sample_success_batch(batch_size)
            with temp_eval(world_model), torch.no_grad():
                e_sc = world_model.step_embed(s_sc, a_sc)
            succ_loss = F.binary_cross_entropy_with_logits(wm_crl.predict_success_logits(e_sc, g_sc), y_sc)

            loss = crl_loss + 2. * cos_err + succ_loss
            crl_opt.zero_grad(set_to_none = True)
            loss.backward()
            clip_grad_norm_(wm_crl.parameters(), 1.)
            crl_opt.step()
            last_crl, last_cos, last_succ = float(crl_loss.item()), float(cos_err.item()), float(succ_loss.item())

        return last_crl, last_cos, last_succ

    def update_actor_and_critic(num_updates: int) -> dict:
        nonlocal ema_gnorm_crl, ema_gnorm_env
        sm_crl.train()
        sm_env.train()
        cem_adv_acc, cem_bc_acc = [], []
        last = dict(dist_mean = 0., cem_adv = 0., cem_bc_loss = 0.)

        for ac_i in range(num_updates):
            s_0, g = replay.sample_imagination_starts(batch_size)
            rollout = sm_crl(s_0, actor_goals = repeat(g, 'b g -> b t g', t = horizon), num_rollout_timesteps = horizon)
            s_final = rollout.states[:, -1]

            with frozen(wm_crl, eval = True):
                dists = wm_crl.goal_distance(rollout.embeds, g)
                p_succ = wm_crl.predict_success_prob(rollout.embeds, g)

            q_crl = -dists
            r_crl = (1. - crl_discount) * q_crl
            sm_env._action_probe = sm_crl._action_probe

            # 1. gradient-balanced direct crl + sparse env bptt
            actor_opt.zero_grad(set_to_none = True)
            loss_crl = sm_crl.actor_loss(r_crl, bootstrap_value = q_crl[:, -1], actions = rollout.actions)
            loss_env = sm_env.actor_loss(p_succ, pred_terminal = p_succ, final_state = s_final, final_goal = g, actions = rollout.actions)

            grads_crl = torch.autograd.grad(loss_crl, actor_params, retain_graph = True, allow_unused = True)
            grads_env = torch.autograd.grad(loss_env, actor_params, retain_graph = False, allow_unused = True)
            gn_crl, gn_env = max(grad_norm(grads_crl), 1e-6), max(grad_norm(grads_env), 1e-6)
            ema_gnorm_crl = gn_crl if not exists(ema_gnorm_crl) else (0.95 * ema_gnorm_crl + 0.05 * gn_crl)
            ema_gnorm_env = gn_env if not exists(ema_gnorm_env) else (0.95 * ema_gnorm_env + 0.05 * gn_env)

            scale_c, scale_e = 0.5 / max(ema_gnorm_crl, 1e-6), 0.5 / max(ema_gnorm_env, 1e-6)
            for p, gc, ge in zip(actor_params, grads_crl, grads_env):
                p.grad = (gc * scale_c if exists(gc) else 0.) + (ge * scale_e if exists(ge) else 0.) if (exists(gc) or exists(ge)) else None

            # 2. ood-safe low-budget trust-region cem outcome selection in imagination
            if exists(cem_imag) and env_steps >= 8_192 and divisible_by(ac_i, 2):
                b_cem = min(64, s_0.shape[0])
                s0_c, g_c = s_0[:b_cem].detach(), g[:b_cem].detach()
                with torch.no_grad(), temp_eval(world_model), temp_eval(wm_crl):
                    plan = cem_imag.plan(
                        world_model, s0_c, actor = actor, critic = cem_critic, goal = g_c,
                        step_fn = make_crl_cem_step_fn(world_model, wm_crl, g_c, crl_discount),
                        use_warmstart = False, commit_steps = horizon
                    )
                    best_acts, adv_c = plan.full_plan, plan.advantage
                    s_traj, cur_sc = [s0_c], s0_c
                    for t_i in range(horizon - 1):
                        cur_sc = world_model(cur_sc, best_acts[:, t_i]).state
                        s_traj.append(cur_sc)
                    s_sel = stack(s_traj, dim = 1)

                pos_m = adv_c > 1e-4
                bc_val = 0.
                if pos_m.any():
                    w_traj = torch.where(pos_m, (adv_c / adv_c[pos_m].mean().clamp_min(1e-4)).clamp(0., 3.), torch.zeros_like(adv_c))
                    g_sel = repeat(g_c, 'b g -> b t g', t = horizon)
                    pred_a = rearrange(actor(rearrange(s_sel, 'b t d -> (b t) d'), rearrange(g_sel, 'b t g -> (b t) g')), '(b t) d -> b t d', b = b_cem)
                    traj_mse = ((pred_a - best_acts).square().mean(dim = -1) * rearrange(step_weights_cem, 't -> 1 t')).sum(dim = -1)
                    bc_loss = (w_traj * traj_mse).sum() / w_traj.sum().clamp_min(1e-6)
                    for p, gci in zip(actor_params, torch.autograd.grad(0.5 * bc_loss, actor_params, allow_unused = True)):
                        if exists(gci):
                            p.grad = (p.grad + gci) if exists(p.grad) else gci
                    bc_val = float(bc_loss.item())

                cem_adv_acc.append(float(adv_c.mean().item()))
                cem_bc_acc.append(bc_val)

            clip_grad_norm_(actor_params, 1.)
            actor_opt.step()
            ema_actor.update()

            # 3. real-grounded sparse binary env critic td(lambda) update
            r_states, r_terms, r_goals, r_mask = replay.sample_real_critic_windows(batch_size, horizon = horizon)
            c_loss = 0.3 * sm_env.critic_loss(rollout.states, p_succ, pred_terminal = p_succ, goals = g, lam = 0.95) + 0.7 * sm_env.critic_loss(r_states, r_terms, pred_terminal = r_terms, goals = r_goals, lam = 0.95, mask = r_mask)
            critic_env_opt.zero_grad(set_to_none = True)
            c_loss.backward()
            clip_grad_norm_(critic_env.parameters(), 1.)
            critic_env_opt.step()
            sm_env.update_ema()

            last = dict(
                dist_mean = float(dists.detach().mean().item()),
                cem_adv = (sum(cem_adv_acc) / len(cem_adv_acc)) if cem_adv_acc else 0.,
                cem_bc_loss = (sum(cem_bc_acc) / len(cem_bc_acc)) if cem_bc_acc else 0.
            )

        return last

    # warmup & pretraining

    t0 = time.time()
    while replay.size < 32 or env_steps < 4_096:
        collect_steps(max(16, 4_096 // (4 * num_envs)), random_actions = True)

    wm_loss = update_world_model(250)
    crl_loss, cos_err, succ_loss = update_crl_and_success(150)

    print(f'[supermimic-crl] start | dev={dev} H={horizon} cem_imag={use_cem_imag}(N={cem_num_samples},it={cem_num_iters},std={cem_init_std}) seed={seed}', flush = True)

    best_score, next_eval, best_ckpt = float('-inf'), eval_every_steps, ckpt_dir / 'best.pt'

    def run_eval(wm_l, crl_l, cos_e, sc_l, ac_m):
        nonlocal best_score
        policy = ema_actor.ema_model
        anchor_g = evaluate_heldout(policy, dev, anchor_envs, heldout_anchor, seed_base = 10_000)
        tiers_g = evaluate_heldout(policy, dev, tier_envs, heldout_tiers, seed_base = 30_000)
        native_g = evaluate_heldout(policy, dev, native_envs, heldout_native, seed_base = 50_000)

        k_star = int(compute_frontier_k(sampler.success_rates, sampler.counts))
        train_succ = float(np.mean(recent_succ)) if recent_succ else 0.
        elapsed = round(time.time() - t0, 1)

        row = dict(
            env_steps = env_steps, episodes = total_eps, elapsed_sec = elapsed,
            k_star = k_star, train_succ = train_succ,
            wm_loss = wm_l, crl_loss = crl_l, self_cos_err = cos_e, succ_loss = sc_l, **ac_m,
            heldout_anchor_greedy = anchor_g['success_rate'], heldout_anchor_cov = anchor_g['max_cov'],
            heldout_tiers_greedy = tiers_g['success_rate'], heldout_tiers_cov = tiers_g['max_cov'],
            heldout_native_greedy = native_g['success_rate'], heldout_native_cov = native_g['max_cov']
        )
        append_jsonl(log_file, row)

        print(
            f'[supermimic-crl] steps {env_steps:7d} (ep {total_eps:4d}, {elapsed:5.1f}s) | k* {k_star:3d}/{len(configs)-1} | train {train_succ:4.1%} | '
            f'anchor {anchor_g["success_rate"]:4.1%} ({anchor_g["max_cov"]:.2f}) | tiers {tiers_g["success_rate"]:4.1%} ({tiers_g["max_cov"]:.2f}) | '
            f'native {native_g["success_rate"]:4.1%} ({native_g["max_cov"]:.2f}) | wm {wm_l:.4f} crl {crl_l:.3f} | '
            f'adv {ac_m["cem_adv"]:+.3f} bc {ac_m["cem_bc_loss"]:.3f}',
            flush = True
        )

        score = 2. * native_g['success_rate'] + 0.5 * native_g['max_cov'] + tiers_g['success_rate'] + 0.5 * tiers_g['max_cov'] + 0.5 * anchor_g['success_rate'] + 0.2 * (k_star / (len(configs) - 1))
        if score >= best_score:
            best_score = score
            torch.save(dict(actor = policy.state_dict(), world_model = world_model.state_dict(), wm_crl = wm_crl.state_dict(), critic_env = critic_env.state_dict()), best_ckpt)

        return row

    run_eval(wm_loss, crl_loss, cos_err, succ_loss, dict(dist_mean = 0., cem_adv = 0., cem_bc_loss = 0.))

    # training loop

    converged_streak = 0
    while env_steps < total_env_steps:
        prog = min(env_steps / float(max(total_env_steps, 1)), 1.)
        cur_lr = 6e-5 + 0.5 * (2e-4 - 6e-5) * (1. + math.cos(math.pi * prog))
        for pg in actor_opt.param_groups:
            pg['lr'] = cur_lr

        collect_steps(16)
        wm_loss = update_world_model(14)
        crl_loss, cos_err, succ_loss = update_crl_and_success(12)
        ac_metrics = update_actor_and_critic(5)

        if env_steps < next_eval and env_steps < total_env_steps:
            continue

        row = run_eval(wm_loss, crl_loss, cos_err, succ_loss, ac_metrics)
        if target_native_success > 0. and row['heldout_native_greedy'] >= target_native_success and row['heldout_tiers_greedy'] >= 0.90:
            converged_streak += 1
            if converged_streak >= 2:
                print(f'[supermimic-crl] converged: native={row["heldout_native_greedy"]:.1%} tiers={row["heldout_tiers_greedy"]:.1%} at {env_steps:,} steps', flush = True)
                break
        else:
            converged_streak = 0

        while next_eval <= env_steps:
            next_eval += eval_every_steps

    if record_video and best_ckpt.exists():
        ema_actor.ema_model.load_state_dict(torch.load(best_ckpt, map_location = dev, weights_only = True)['actor'])
        vt, st = render_heldout_grid(ema_actor.ema_model, dev, heldout_tiers[:16], vid_dir / f'pusht2d_supermimic_s{seed}_tiers.mp4')
        vn, sn = render_heldout_grid(ema_actor.ema_model, dev, heldout_native[:16], vid_dir / f'pusht2d_supermimic_s{seed}_native.mp4')
        print(f'saved videos: {vt} ({st:.1%}), {vn} ({sn:.1%})', flush = True)

    envs.close()
    for e in [*anchor_envs, *tier_envs, *native_envs]:
        e.close()

if __name__ == '__main__':
    Fire(main)
