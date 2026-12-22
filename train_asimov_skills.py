#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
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
#     "x-mlps-pytorch>=0.7.2",
# ]
# ///

"""
SuperMimic WM-BPTT + AnticipatoryContactHead omnidirectional locomotion for Asimov-1 (25-DOF humanoid).

Trains a single continuous 3D `(vx, vy, wz)` policy (`omni.pt`) spanning fast forward walking,
lateral obstacle strafing, low-drift in-place turning, backwalking, and calm standing stops —
hardened with asymmetric privileged `sim_context` PhysicsDR, critic/lean-targeted impulsive shoves,
sustained pelvis wrenches, imagined world-model trunk impulses, and ephemeral PGD over `sim_context`.

Usage:
  uv run train_asimov_skills.py train
  uv run train_asimov_skills.py eval_robustness
  uv run train_asimov_skills.py eval_transitions
"""

from __future__ import annotations

import os
import sys
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
if sys.platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

import json
import math
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')

import fire
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, cat, stack
from torch.nn import Module, SiLU, init
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW

from einops import einsum, rearrange, reduce, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import frozen, pad_right_at_dim, safe_cat, temp_eval
from torch_einops_utils.shape import default, divisible_by, exists, size
from x_mlps_pytorch import MLP
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from supermimic_pytorch import (
    AnticipatoryContactHead,
    Critic,
    HistoryWindow,
    SuperMimic,
    WorldModel,
    WorldModelTrainer,
)
from supermimic_pytorch.contact_aux import actor_window_features

from realistic_apartment import (
    ASIMOV_CONTROL_HZ as CONTROL_HZ,
    ASIMOV_DIM_PROPRIO as DIM_PROPRIO,
    ASIMOV_DIM_STATE as DIM_STATE,
    ASIMOV_LEG_MASK as LEG_MASK,
    ASIMOV_N_SUBSTEPS as N_SUBSTEPS,
    ASIMOV_NUM_FEET as NUM_FEET,
    ASIMOV_NUM_JOINTS as NUM_JOINTS,
    ASIMOV_PD_GAINS as PD_GAINS,
    ASIMOV_PHYSICS_DT as PHYSICS_DT,
    ASIMOV_STAND_POSE as STAND_POSE,
    ASIMOV_STEP_DT as STEP_DT,
    ensure_asimov_mjcf,
)

# constants

PELVIS_BODY = 1
FEET = ('left', 'right')
WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)

DIM_CMD = 3                       # (vx, vy, wz)
DIM_SIM_CTX = 4                   # log-normalized (friction, mass/inertia, kp, kd)
VX_MIN, VX_MAX = -0.45, 0.80
VY_MAX, W_MAX = 0.45, 1.40
CLEAR_H = 0.080
SIM_CTX_SCALES = np.array([0.85, 0.26, 0.34, 0.25], dtype = np.float64)

OMNI_LEG_SCALE = (0.58, 0.34, 0.32, 0.58, 0.32, 0.11)
OMNI_ARM_SCALE = (0.36, 0.16, 0.16, 0.20, 0.13)
OMNI_ACTION_SCALE = np.array((
    *OMNI_LEG_SCALE,
    *OMNI_LEG_SCALE,
    0.25, 0.14, 0.14,
    *OMNI_ARM_SCALE,
    *OMNI_ARM_SCALE,
), dtype = np.float64)

OMNI_LEG_STD = (0.46, 0.26, 0.24, 0.50, 0.25, 0.10)
OMNI_ARM_STD = (0.28, 0.10, 0.12, 0.18, 0.12)
OMNI_POSE_STDS = np.array((
    *OMNI_LEG_STD,
    *OMNI_LEG_STD,
    0.24, 0.12, 0.12,
    *OMNI_ARM_STD,
    *OMNI_ARM_STD,
), dtype = np.float32)

# helpers

def cos_anneal(frac: float, start: float, end: float) -> float:
    frac = min(1., max(0., frac))
    return end + (start - end) * 0.5 * (1. + math.cos(math.pi * frac))

def select_device(device_str: str | None = None) -> torch.device:
    if exists(device_str):
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def quat_yaw(q: np.ndarray) -> float:
    qw, qx, qy, qz = q
    return math.atan2(2. * (qw * qz + qx * qy), 1. - 2. * (qy * qy + qz * qz))

def scale_cmd(cmd: Tensor) -> Tensor:
    return cmd / cmd.new_tensor((VX_MAX, VY_MAX, W_MAX))

def project_omni_cmd(
    vx: float,
    vy: float,
    w: float,
    vx_max: float = VX_MAX,
    vy_max: float = VY_MAX,
    w_max: float = W_MAX,
) -> tuple[float, float, float]:
    """Smooth radial projection onto a physically feasible 3D omnidirectional ellipsoid."""
    rx = vx / (vx_max if vx >= 0. else abs(VX_MIN))
    ry = vy / max(vy_max, 1e-4)
    rw = 0.52 * w / max(w_max, 1e-4)
    rad = math.sqrt(rx * rx + ry * ry + rw * rw)
    return (vx / rad, vy / rad, w / rad) if rad > 1.0 else (vx, vy, w)

def build_asimov_open_model(mjcf_path: Path | None = None) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(default(mjcf_path, ensure_asimov_mjcf)))
    for joint in spec.joints:
        if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        kp, kd, eff = next(v for k, v in PD_GAINS if k in joint.name)
        act = spec.add_actuator(name = joint.name.replace('_joint', '_act'))
        act.target = joint.name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = kp
        act.biasprm[1], act.biasprm[2] = -kp, -kd
        act.forcelimited = True
        act.forcerange = [-eff, eff]
    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    return model

def sample_omni_commands(n: int, device: torch.device, cmd_mix: float = 1.0) -> Tensor:
    """Curriculum-blended 3D command sampler spanning stand, fast fwd, strafe, pivot turn, backwalk, and full 3D."""
    def uni(k: int, lo: float, hi: float) -> Tensor:
        return torch.empty((k,), device = device).uniform_(lo, hi)

    def sign(k: int) -> Tensor:
        return torch.where(torch.rand((k,), device = device) < 0.5, -1., 1.)

    if cmd_mix < 0.05:
        return stack((uni(n, 0.48, VX_MAX), torch.zeros(n, device = device), uni(n, -0.08, 0.08)), dim = -1)

    m = min(1., max(0., cmd_mix))
    u = torch.rand((n,), device = device)
    vx, vy, w = (torch.zeros((n,), device = device) for _ in range(3))

    p_stop = 0.10 * m
    p_fwd = p_stop + 0.24 + 0.56 * (1. - m)
    p_str = p_fwd + 0.22 * m
    p_trn = p_str + 0.20 * m
    p_bck = p_trn + 0.12 * m

    if (mask := (u >= p_stop) & (u < p_fwd)).any():
        k = int(mask.sum())
        straight = torch.rand((k,), device = device) < 0.35
        vx[mask] = uni(k, 0.35, VX_MAX)
        vy[mask] = torch.where(straight, 0., uni(k, -0.14 * m, 0.14 * m))
        w[mask] = torch.where(straight, uni(k, -0.10, 0.10), uni(k, -1.10 * m, 1.10 * m))

    if (mask := (u >= p_fwd) & (u < p_str)).any():
        k = int(mask.sum())
        pure = torch.rand((k,), device = device) < 0.45
        vy[mask] = sign(k) * uni(k, 0.18, VY_MAX) * m
        vx[mask] = torch.where(pure, uni(k, -0.05, 0.08), uni(k, -0.18, 0.58))
        w[mask] = torch.where(pure, uni(k, -0.12, 0.12), uni(k, -0.65 * m, 0.65 * m))

    if (mask := (u >= p_str) & (u < p_trn)).any():
        k = int(mask.sum())
        in_place = torch.rand((k,), device = device) < 0.65
        w[mask] = sign(k) * uni(k, 0.45, W_MAX) * m
        vx[mask] = torch.where(in_place, 0., uni(k, -0.10, 0.25))
        vy[mask] = torch.where(in_place, 0., uni(k, -0.12, 0.12))

    if (mask := (u >= p_trn) & (u < p_bck)).any():
        k = int(mask.sum())
        vx[mask] = -uni(k, 0.16, abs(VX_MIN)) * m
        vy[mask] = uni(k, -0.18 * m, 0.18 * m)
        w[mask] = uni(k, -0.65 * m, 0.65 * m)

    if (mask := u >= p_bck).any():
        k = int(mask.sum())
        vx[mask] = uni(k, VX_MIN * m, VX_MAX)
        vy[mask] = uni(k, -VY_MAX * m, VY_MAX * m)
        w[mask] = uni(k, -W_MAX * m, W_MAX * m)

    rx = torch.where(vx >= 0., vx / VX_MAX, vx / abs(VX_MIN))
    rad = (rx.square() + (vy / VY_MAX).square() + (0.52 * w / W_MAX).square()).sqrt().clamp(min = 1.)
    return stack((vx / rad, vy / rad, w / rad), dim = -1)

# physics domain randomization & vectorized SE(2)-invariant environment

class PhysicsDR:
    """Per-episode log-uniform MuJoCo friction, mass/inertia, and servo-gain randomization."""
    def __init__(self, model: mujoco.MjModel):
        self.base = (
            model.geom_friction.copy(),
            model.body_mass.copy(),
            model.body_inertia.copy(),
            model.actuator_gainprm[:, 0].copy(),
            model.actuator_biasprm[:, 2].copy(),
        )

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator, scale: float) -> np.ndarray:
        c = rng.uniform(-1., 1., DIM_SIM_CTX).astype(np.float32) * float(scale) if scale > 0. else np.zeros(DIM_SIM_CTX, dtype = np.float32)
        fric, mass, inertia, kp, neg_kd = self.base
        f_sc, m_sc, kp_sc, kd_sc = np.exp(c.astype(np.float64) * SIM_CTX_SCALES)
        model.geom_friction[:] = fric * f_sc
        model.body_mass[1:] = mass[1:] * m_sc
        model.body_inertia[1:] = inertia[1:] * m_sc
        model.actuator_gainprm[:, 0] = kp * kp_sc
        model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
        model.actuator_biasprm[:, 2] = neg_kd * kd_sc
        mujoco.mj_setConst(model, data)
        return c

class AsimovSkillEnvs:
    def __init__(
        self,
        model: mujoco.MjModel,
        num_envs: int = 16,
        horizon: int = 380,
        seed: int = 0,
        reset_noise_scale: float = 1.0,
        vel_perturb_prob: float = 0.25,
        action_scale: np.ndarray = OMNI_ACTION_SCALE,
        phys_dr: float = 0.0,
    ):
        self.model, self.num_envs, self.horizon = model, num_envs, horizon
        self.reset_noise_scale = float(reset_noise_scale)
        self.vel_perturb_prob = float(vel_perturb_prob)
        self.action_scale = np.asarray(action_scale, dtype = np.float64)
        self.phys_dr = PhysicsDR(model) if phys_dr > 0. else None
        self.cur_dr_scale = 0.0
        self.models = [build_asimov_open_model() for _ in range(num_envs)] if exists(self.phys_dr) else [model] * num_envs

        self.floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        self.foot_geoms = np.array([[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot{k}_collision') for k in (1, 2, 3, 4)] for s in FEET], dtype = np.int64)
        self.foot_geom_sets = [frozenset(int(g) for g in row) for row in self.foot_geoms]
        self.all_foot_geoms = self.foot_geom_sets[0] | self.foot_geom_sets[1]
        self.foot_rads = model.geom_size[self.foot_geoms, 0].copy()
        self.foot_bodies = np.array([model.geom_bodyid[row[0]] for row in self.foot_geoms], dtype = np.int64)
        self.joint_names = tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i + 1) for i in range(NUM_JOINTS))
        self.joint_lo, self.joint_hi = model.jnt_range[1:, 0].copy(), model.jnt_range[1:, 1].copy()

        d0 = mujoco.MjData(model)
        mujoco.mj_resetData(model, d0)
        d0.qpos[2] = 0.70
        for i, name in enumerate(self.joint_names):
            d0.qpos[7 + i] = d0.ctrl[i] = STAND_POSE.get(name, 0.0)
        mujoco.mj_forward(model, d0)
        d0.qpos[2] -= float((d0.geom_xpos[self.foot_geoms, 2] - self.foot_rads).min())
        mujoco.mj_forward(model, d0)
        self.home_qpos, self.home_ctrl = d0.qpos.copy(), d0.ctrl.copy()

        self.datas = [mujoco.MjData(self.models[i]) for i in range(num_envs)]
        self.rngs = [np.random.default_rng(seed + i) for i in range(num_envs)]
        self.steps = np.zeros(num_envs, dtype = np.int64)
        self.states = np.zeros((num_envs, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((num_envs, NUM_FEET), dtype = np.float32)
        self.sim_contexts = np.zeros((num_envs, DIM_SIM_CTX), dtype = np.float32)
        self.wrench_f = np.zeros((num_envs, 3), dtype = np.float64)
        self.wrench_steps = np.zeros(num_envs, dtype = np.int64)
        self._vel_buf = np.zeros(6, dtype = np.float64)
        self.reset_all()

    def _scan_contacts(self, d: mujoco.MjData) -> tuple[np.ndarray, bool]:
        c, bad_floor = np.zeros(NUM_FEET, dtype = np.float32), False
        fg, s0, s1, all_f = self.floor_geom, self.foot_geom_sets[0], self.foot_geom_sets[1], self.all_foot_geoms
        for ci in range(d.ncon):
            g1, g2 = int(d.contact[ci].geom1), int(d.contact[ci].geom2)
            if g1 != fg and g2 != fg:
                continue
            other = g2 if g1 == fg else g1
            if other in s0:
                c[0] = 1.0
            elif other in s1:
                c[1] = 1.0
            elif other not in all_f:
                bad_floor = True
        return c, bad_floor

    def _extract_state(self, m: mujoco.MjModel, d: mujoco.MjData) -> tuple[np.ndarray, float, float]:
        rot = rearrange(d.xmat[PELVIS_BODY], '(i j) -> i j', i = 3)
        g = -(rot.T @ WORLD_UP)
        upright, pelvis_h = float(-g[2]), float(d.xpos[PELVIS_BODY, 2])

        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, PELVIS_BODY, self._vel_buf, 1)
        ang_local = self._vel_buf[:3].copy()
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, PELVIS_BODY, self._vel_buf, 0)
        lin_w = self._vel_buf[3:6].copy()

        yaw = quat_yaw(d.qpos[3:7])
        cy, sy = math.cos(yaw), math.sin(yaw)
        lin_h = np.array([cy * lin_w[0] + sy * lin_w[1], -sy * lin_w[0] + cy * lin_w[1], lin_w[2]])

        foot_min_z = (d.geom_xpos[self.foot_geoms, 2] - self.foot_rads).min(axis = 1)
        foot_flat = np.clip(d.xmat[self.foot_bodies, 8], 0., 1.)
        foot_vxy = np.empty(4)
        for fi in range(NUM_FEET):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, int(self.foot_bodies[fi]), self._vel_buf, 0)
            fvx, fvy = self._vel_buf[3], self._vel_buf[4]
            foot_vxy[2 * fi : 2 * fi + 2] = (cy * fvx + sy * fvy, -sy * fvx + cy * fvy)

        state = np.concatenate((g, ang_local, d.qpos[7:] - self.home_qpos[7:], d.qvel[6:], lin_h, [pelvis_h], foot_min_z, foot_flat, foot_vxy)).astype(np.float32)
        return state, upright, pelvis_h

    def set_wrench_push(self, i: int, force_xyz: np.ndarray, duration_steps: int):
        self.wrench_f[i] = force_xyz
        self.wrench_steps[i] = max(0, int(duration_steps))

    def reset_one(self, i: int, *, clean: bool = False):
        m, d, rng = self.models[i], self.datas[i], self.rngs[i]
        self.sim_contexts[i] = self.phys_dr.apply(m, d, rng, 0. if clean else self.cur_dr_scale) if exists(self.phys_dr) else 0.0
        mujoco.mj_resetData(m, d)
        d.xfrc_applied[:] = 0.0
        self.wrench_f[i], self.wrench_steps[i] = 0.0, 0
        d.qpos[:], d.qvel[:], d.ctrl[:] = self.home_qpos, 0., self.home_ctrl

        s = 0. if clean else self.reset_noise_scale
        if s > 0.:
            d.qpos[2] += s * rng.uniform(0., 0.015)
            d.qpos[7:] = np.clip(d.qpos[7:] + s * rng.uniform(-0.06, 0.06, size = NUM_JOINTS), self.joint_lo, self.joint_hi)
            d.qvel[:] = s * rng.uniform(-0.12, 0.12, size = m.nv)
            if rng.random() < self.vel_perturb_prob:
                d.qvel[0] += s * rng.uniform(-0.35, 0.55)
                d.qvel[1] += s * rng.uniform(-0.30, 0.30)
                d.qvel[5] += s * rng.uniform(-0.95, 0.95)

        mujoco.mj_forward(m, d)
        self.steps[i] = 0
        self.states[i], _, _ = self._extract_state(m, d)
        self.contacts[i], _ = self._scan_contacts(d)

    def reset_all(self, *, clean: bool = False):
        for i in range(self.num_envs):
            self.reset_one(i, clean = clean)

    def step(self, actions: np.ndarray, *, auto_reset: bool = True):
        a = np.clip(np.asarray(actions, dtype = np.float64), -1., 1.)
        next_states, next_contacts = np.empty_like(self.states), np.empty_like(self.contacts)
        terms, truncs = np.zeros(self.num_envs, dtype = bool), np.zeros(self.num_envs, dtype = bool)

        for i, d in enumerate(self.datas):
            m = self.models[i]
            if self.wrench_steps[i] > 0:
                d.xfrc_applied[PELVIS_BODY, :3] = self.wrench_f[i]
                self.wrench_steps[i] -= 1
            else:
                d.xfrc_applied[PELVIS_BODY, :3] = 0.0

            d.ctrl[:] = np.clip(self.home_ctrl + self.action_scale * a[i], self.joint_lo, self.joint_hi)
            mujoco.mj_step(m, d, nstep = N_SUBSTEPS)
            self.steps[i] += 1

            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                next_states[i], next_contacts[i], terms[i] = self.states[i], 0., True
            else:
                st, upright, pelvis_h = self._extract_state(m, d)
                ct, bad_floor = self._scan_contacts(d)
                next_states[i], next_contacts[i] = st, ct
                terms[i] = (upright < 0.50) or (pelvis_h < 0.38) or bad_floor
                truncs[i] = (self.steps[i] >= self.horizon) and not terms[i]

            if auto_reset and (terms[i] or truncs[i]):
                self.reset_one(i)
            else:
                self.states[i], self.contacts[i] = next_states[i], next_contacts[i]

        return next_states, next_contacts, terms, truncs

# termination & axis-gated omnidirectional reward

def asimov_termination(next_states: Tensor, references = None) -> Tensor:
    p_tilt = torch.sigmoid((0.62 - (-next_states[..., 2])) * 16.)
    p_low = torch.sigmoid((0.44 - next_states[..., 59]) * 25.)
    return (1. - (1. - p_tilt) * (1. - p_low)).clamp(0., 1.)

class AsimovOmniReward(Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('leg_stds', as_tensor(OMNI_POSE_STDS[LEG_MASK] * 1.25, dtype = torch.float32))
        self.register_buffer('upper_stds', as_tensor(OMNI_POSE_STDS[~LEG_MASK], dtype = torch.float32))
        self.register_buffer('leg_idx', as_tensor(np.flatnonzero(LEG_MASK), dtype = torch.long))
        self.register_buffer('upper_idx', as_tensor(np.flatnonzero(~LEG_MASK), dtype = torch.long))

    def forward(self, next_states: Tensor, references: Tensor, *, actions = None, past_actions = None, **_) -> Tensor:
        ang, q_rel, dq = next_states[..., 3:6], next_states[..., 6:31], next_states[..., 31:56]
        vx, vy, vz, pelvis_h = next_states[..., 56], next_states[..., 57], next_states[..., 58], next_states[..., 59]
        foot_min_z, foot_flat = next_states[..., 60:62], next_states[..., 62:64].clamp(0., 1.)
        foot_vxy = rearrange(next_states[..., 64:68], '... (f xy) -> ... f xy', f = 2)
        upright = (-next_states[..., 2]).clamp(-1., 1.)

        cmd = rearrange(references, 'b d -> b 1 d') if references.ndim == 2 else references
        cmd_x, cmd_y, cmd_w = cmd[..., 0], cmd[..., 1], cmd[..., 2]
        stand = torch.sigmoid((upright - 0.84) * 15.) * torch.sigmoid((pelvis_h - 0.50) * 30.)

        v_mag = ((cmd_x / VX_MAX).square() + (cmd_y / VY_MAX).square() + 1e-8).sqrt()
        moving = (v_mag / 0.14 + cmd_w.abs() / 0.22).clamp(0., 1.)
        still = 1. - moving

        # Axis-gated velocity tracking preserves natural bipedal COM sway on zero axes

        def axis_track(
            val: Tensor,
            tgt: Tensor,
            *,
            gate_thresh: float,
            sign_scale: float,
            sigma_sq: float,
            w_exp: float,
            w_tanh: float,
            tanh_scale: float,
            w_err: float,
            w_zero: float,
            cap_pad: float,
        ) -> Tensor:
            gate = (tgt.abs() / gate_thresh).clamp(0., 1.)
            err = (val - tgt).square()
            sgn = torch.tanh(tgt / sign_scale)
            exp_gain = torch.exp(-err / sigma_sq) - torch.exp(-tgt.square() / sigma_sq)
            dir_gain = torch.tanh(torch.minimum(val * sgn, tgt.abs() + cap_pad) / tanh_scale)
            active = w_exp * exp_gain + w_tanh * dir_gain - w_err * err
            return gate * active + (1. - gate) * (-w_zero * val.square())

        r_vx = axis_track(
            vx, cmd_x,
            gate_thresh = 0.14, sign_scale = 0.08, sigma_sq = 0.18,
            w_exp = 7.5, w_tanh = 3.2, tanh_scale = 0.65,
            w_err = 1.8, w_zero = 3.2, cap_pad = 0.05,
        )
        r_vy = axis_track(
            vy, cmd_y,
            gate_thresh = 0.12, sign_scale = 0.06, sigma_sq = 0.14,
            w_exp = 7.5, w_tanh = 3.0, tanh_scale = 0.42,
            w_err = 2.2, w_zero = 2.4, cap_pad = 0.05,
        )
        r_w = axis_track(
            ang[..., 2], cmd_w,
            gate_thresh = 0.18, sign_scale = 0.12, sigma_sq = 0.32,
            w_exp = 6.5, w_tanh = 2.8, tanh_scale = 1.10,
            w_err = 2.2, w_zero = 4.5, cap_pad = 0.08,
        )

        vxy_sq = vx.square() + vy.square()
        r_still = (
            5.0 * torch.exp(-vxy_sq / 0.025)
            + 3.0 * torch.exp(-ang[..., 2].square() / 0.10)
            - 4.5 * vxy_sq
            - 1.5 * ang[..., 2].square()
        )
        r_vel = stand * (moving * (r_vx + r_vy + r_w) + still * r_still)

        leg_pen = reduce((q_rel.index_select(-1, self.leg_idx) / self.leg_stds).square(), '... d -> ...', 'mean')
        upper_pen = reduce((q_rel.index_select(-1, self.upper_idx) / self.upper_stds).square(), '... d -> ...', 'mean')
        r_stab = (
            -1.2 * vz.square()
            - 0.14 * (ang[..., 0].square() + ang[..., 1].square())
            - (0.32 + 0.38 * still) * leg_pen
            - 0.72 * upper_pen
        )
        r_alive = (
            0.8 * stand
            - 6. * (1. - upright).square()
            - 20. * F.relu(0.57 - pelvis_h).square()
            - 3.5 * asimov_termination(next_states)
        )

        v_req = (cmd_x.square() + cmd_y.square() + 1e-6).sqrt()
        ach_lin = F.relu(vx * cmd_x + vy * cmd_y) / v_req.clamp(min = 0.08)
        ach_yaw = 0.28 * F.relu(ang[..., 2] * cmd_w) / cmd_w.abs().clamp(min = 0.20)
        speed_gate = 0.40 + 0.60 * ((ach_lin + ach_yaw) / (v_req + 0.28 * cmd_w.abs()).clamp(min = 0.12)).clamp(0., 1.)

        clear = (foot_min_z / CLEAR_H).clamp(0., 1.)
        single = clear * (1. - clear.flip(-1))
        sustained = rearrange(
            F.avg_pool1d(rearrange(single, 'b t f -> b f t'), 9, stride = 1, padding = 4),
            'b f t -> b t f',
        )
        lr_mean = reduce(clear, 'b t f -> b 1 f', 'mean')
        r_stride = stand * moving * speed_gate * (
            5.4 * reduce(sustained, '... f -> ...', 'sum')
            + 4.4 * reduce(lr_mean, '... f -> ...', 'min')
            - 2.8 * (lr_mean[..., 0] - lr_mean[..., 1]).square()
        )

        foot_spd_sq = einsum(foot_vxy, foot_vxy, '... f xy, ... f xy -> ... f')
        r_feet = (
            -3. * reduce(1. - foot_flat, '... f -> ...', 'sum')
            - 3. * clear[..., 0] * clear[..., 1]
            - 1.2 * einsum(1. - clear, foot_spd_sq, '... f, ... f -> ...')
            - 2.4 * still * reduce(clear, '... f -> ...', 'sum')
        )

        r_smooth = -(0.015 + 0.025 * still) * reduce(dq.square(), '... d -> ...', 'mean')
        if exists(actions):
            has_past = exists(past_actions) and past_actions.shape[1] >= 2
            pad_prev = past_actions[:, -2:] if has_past else repeat(actions[:, :1], 'b 1 d -> b 2 d')
            a_seq = cat((pad_prev, actions), dim = 1)
            da = a_seq[:, 2:] - a_seq[:, 1:-1]
            d2a = a_seq[:, 2:] - 2. * a_seq[:, 1:-1] + a_seq[:, :-2]
            r_smooth = (
                r_smooth
                - 2.8 * reduce(da.square(), '... d -> ...', 'mean')
                - 1.8 * reduce(d2a.square(), '... d -> ...', 'mean')
                - 0.025 * reduce(actions.square(), '... d -> ...', 'mean')
            )

        return (r_vel + r_alive + r_stab + r_stride + r_feet + r_smooth) * 0.25

# actor, deployer, and inference controller

class AsimovSkillActor(Module):
    def __init__(self, obs_window: int = 6, action_window: int = 3, dim_hidden: int = 384, dim_cmd_emb: int = 64, dim_cmd: int = DIM_CMD):
        super().__init__()
        self.dim_action, self.dim_hidden, self.dim_cmd_emb, self.dim_cmd = NUM_JOINTS, dim_hidden, dim_cmd_emb, dim_cmd
        self.obs_history = HistoryWindow(obs_window, DIM_PROPRIO, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self.dim_proprio_in = obs_window * DIM_PROPRIO + action_window * NUM_JOINTS
        self.dim_in = self.dim_proprio_in + dim_cmd

        self.proprio_enc = NormedMLP(self.dim_proprio_in, dim_hidden, dim_hidden, activation = SiLU())
        self.cmd_enc = MLP(dim_cmd, dim_cmd_emb, dim_cmd_emb, activation = SiLU())
        self.head = NormedMLP(dim_hidden + dim_cmd_emb, dim_hidden, dim_hidden, NUM_JOINTS, activation = SiLU())
        init.orthogonal_(self.head.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.head.layers[-1][0].bias)

    def latent(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        x = cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        if (pad := self.dim_in - size(x, '... [d]')) > 0:
            x = pad_right_at_dim(x, pad, dim = -1)
        h = safe_cat((self.proprio_enc(x[..., :self.dim_proprio_in]), self.cmd_enc(x[..., self.dim_proprio_in:self.dim_in])), dim = -1)
        for layer in self.head.layers[:-1]:
            h = layer(h)
        return h

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        return self.head.layers[-1](self.latent(x)).tanh()

class AsimovSkillDeployer:
    def __init__(self, actor: AsimovSkillActor, obs_normalizer, batch_size: int, device: torch.device, noise: float = 0.):
        self.actor, self.obs_normalizer, self.noise = actor, obs_normalizer, noise
        self.obs_cache = None
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)
        self.ar_noise = torch.zeros((batch_size, actor.dim_action), device = device)

    def __call__(self, state: Tensor, cmd_scaled: Tensor, *, random: bool = False) -> Tensor:
        obs = state[..., :DIM_PROPRIO]
        obs = self.obs_normalizer.normalize(obs) if exists(self.obs_normalizer) else obs
        obs_w, self.obs_cache = self.actor.obs_history.step(obs, self.obs_cache)
        past_act = self.actor.action_history.read(self.action_cache)

        if random or self.noise > 0.:
            rho = 0.90 if random else 0.85
            self.ar_noise = rho * self.ar_noise + math.sqrt(1. - rho * rho) * torch.randn_like(self.ar_noise)

        if random:
            action = (self.ar_noise * 0.45).clamp(-1., 1.)
        else:
            feat = safe_cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)'), cmd_scaled), dim = -1)
            action = (self.actor(feat) + (self.ar_noise * self.noise if self.noise > 0. else 0.)).clamp(-1., 1.)

        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return action

    def reset(self, done: Tensor):
        if exists(self.obs_cache):
            self.obs_cache = self.actor.obs_history.reset(self.obs_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.ar_noise[done] = 0.

class LoadedAsimovSkill(Module):
    def __init__(self, ckpt_path: Path):
        super().__init__()
        ckpt = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
        cfg = ckpt['config']
        self.obs_w, self.act_w = int(cfg.get('obs_window', 6)), int(cfg.get('action_window', 3))
        self.dim_cmd = int(cfg.get('dim_cmd', DIM_CMD))
        self.vx_min, self.vx_max = float(cfg.get('vx_min', VX_MIN)), float(cfg.get('vx_max', VX_MAX))
        self.vy_max, self.w_max = float(cfg.get('vy_max', VY_MAX)), float(cfg.get('w_max', W_MAX))
        self.action_scale = np.asarray(cfg.get('action_scale', OMNI_ACTION_SCALE), dtype = np.float64)
        self.cmd_scale = torch.tensor((self.vx_max, self.vy_max, self.w_max), dtype = torch.float32)

        self.actor = AsimovSkillActor(self.obs_w, self.act_w, dim_hidden = int(cfg.get('dim_hidden', 384)), dim_cmd_emb = int(cfg.get('dim_cmd_emb', 64)), dim_cmd = self.dim_cmd)
        self.actor.load_state_dict(ckpt['actor'])
        self.actor.eval()

        norm = ckpt['obs_normalizer']
        self.obs_mean = norm['mean'].float()
        std = (norm['m2'].float() / norm['count'].float().clamp_min(1.) + 1e-8).sqrt()
        self.obs_std = std.maximum(norm['min_std'].float()) if 'min_std' in norm else std
        self.reset()

    def reset(self):
        self.obs_buf = None
        self.act_buf = torch.zeros((self.act_w, NUM_JOINTS))

    @torch.no_grad()
    def step(self, proprio: np.ndarray, cmd: np.ndarray) -> np.ndarray:
        obs = rearrange((torch.from_numpy(proprio).float() - self.obs_mean) / self.obs_std, 'd -> 1 d')
        self.obs_buf = repeat(obs, '1 d -> w d', w = self.obs_w) if not exists(self.obs_buf) else cat((self.obs_buf[1:], obs))
        hist = rearrange(safe_cat((self.obs_buf.reshape(-1), self.act_buf.reshape(-1))), 'd -> 1 d')
        cmd_norm = rearrange(torch.from_numpy(np.asarray(cmd, np.float32)) / self.cmd_scale, 'd -> 1 d')
        act = self.actor(safe_cat((hist, cmd_norm), dim = -1))[0].numpy()
        self.act_buf = cat((self.act_buf[1:], rearrange(torch.from_numpy(act).float(), 'd -> 1 d')))
        return act

class AsimovSkillController:
    """Unified continuous 3D `(vx, vy, wz)` omnidirectional locomotion controller (`omni.pt`)."""
    def __init__(self, skills_dir: Path | str = './skills/asimov'):
        omni_path = Path(skills_dir) / 'omni.pt'
        assert omni_path.exists(), f'Missing omnidirectional skill checkpoint: {omni_path}'
        self.skill = LoadedAsimovSkill(omni_path)
        self.dim_cmd = self.skill.dim_cmd
        self.action_scale = self.skill.action_scale.copy()
        self.reset()

    def reset(self):
        self.skill.reset()
        self.active_label = 'STAND'
        self._last_cmd = np.zeros(DIM_CMD, dtype = np.float32)

    def map_action(self, action: np.ndarray) -> tuple[str, np.ndarray]:
        av, ay, aw = (float(np.clip(action[i], -1., 1.)) for i in range(3))
        if math.sqrt(av * av + ay * ay + aw * aw) < 0.08:
            return 'STAND', np.zeros(3, dtype = np.float32)

        sk = self.skill
        vx, vy, w = project_omni_cmd(av * (sk.vx_max if av >= 0. else abs(sk.vx_min)), ay * sk.vy_max, aw * sk.w_max, sk.vx_max, sk.vy_max, sk.w_max)
        if math.hypot(vx, vy) < 0.06 and abs(w) < 0.14:
            lbl = 'STAND'
        elif abs(vy) >= 0.14 and abs(vy) >= 0.48 * abs(vx):
            lbl = 'STRAFE_L' if vy > 0 else 'STRAFE_R'
        elif abs(vx) < 0.14 and abs(w) >= 0.16:
            lbl = 'TURN_L' if w > 0 else 'TURN_R'
        else:
            lbl = 'WALK_BACK' if vx < -0.10 else 'WALK_FWD'
        return lbl, np.array((vx, vy, w), dtype = np.float32)

    @torch.no_grad()
    def step(self, proprio: np.ndarray, action: np.ndarray) -> np.ndarray:
        self.active_label, cmd = self.map_action(action)
        self._last_cmd = cmd
        return self.skill.step(proprio, cmd)

# adversarial force perturbations (real MuJoCo shoves/wrenches + imagined WM pushes & sim_context PGD)

@contextmanager
def imagined_trunk_push(world_model: WorldModel, impulses: Tensor | None):
    """Inject per-step trunk velocity impulses (ang_vel [3:6], lin_vel [56:59]) during imagined rollouts."""
    if not exists(impulses):
        yield
        return
    step = 0

    def hook(_mod, _inp, out):
        nonlocal step
        t, step = step, step + 1
        if t >= impulses.shape[1] or not hasattr(out, 'state'):
            return out
        delta = torch.zeros_like(out.state)
        delta[:, 3:6], delta[:, 56:59] = impulses[:, t, :3], impulses[:, t, 3:]
        return out._replace(state = out.state + delta)

    handle = world_model.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()

def apply_critic_adv_push(
    critic: Critic,
    states_t: Tensor,
    cmd_sc: Tensor,
    envs: AsimovSkillEnvs,
    scale: float,
    cooldown: np.ndarray,
    *,
    sim_ctx: Tensor | None = None,
    push_prob: float = 0.030,
):
    """Target vulnerable states via critic gradient (-dV/dv, -dV/dw) & live trunk-lean azimuth with shoves or wrenches."""
    if scale <= 0.:
        return
    cooldown[:] = np.maximum(0, cooldown - 1)
    if (ready := np.flatnonzero(cooldown <= 0)).size == 0:
        return

    with torch.enable_grad():
        s_var = states_t.detach().clone().requires_grad_(True)
        g_s, = torch.autograd.grad(critic(s_var, cmd_sc, sim_context = sim_ctx).sum(), s_var)

    g_w, g_v = g_s[:, 3:5].detach(), g_s[:, 56:58].detach()
    w_norm, v_norm = g_w.norm(dim = -1).cpu().numpy(), g_v.norm(dim = -1).cpu().numpy()
    dv_dir = -F.normalize(g_v, dim = -1, eps = 1e-6).cpu().numpy()
    dw_dir = -F.normalize(g_w, dim = -1, eps = 1e-6).cpu().numpy()
    vuln = v_norm + 0.30 * w_norm
    med_vuln = float(np.median(vuln))

    for i in ready:
        rng = envs.rngs[i]
        if rng.random() >= push_prob * (1.8 if vuln[i] >= med_vuln else 0.45):
            continue

        d = envs.datas[i]
        yaw = quat_yaw(d.qpos[3:7])
        cy, sy = math.cos(yaw), math.sin(yaw)
        lean_w = d.xmat[PELVIS_BODY].reshape(3, 3)[:2, 2]

        if np.linalg.norm(lean_w) > 0.055 and rng.random() < 0.35:
            az = math.atan2(float(lean_w[1]), float(lean_w[0])) + float(rng.uniform(-0.28, 0.28))
            fx_w, fy_w = math.cos(az), math.sin(az)
        elif v_norm[i] > 1e-6:
            vx_h, vy_h = float(dv_dir[i, 0]), float(dv_dir[i, 1])
            fx_w, fy_w = cy * vx_h - sy * vy_h, sy * vx_h + cy * vy_h
        else:
            az = float(rng.uniform(-math.pi, math.pi))
            fx_w, fy_w = math.cos(az), math.sin(az)

        if rng.random() < 0.40:
            f_mag, dur = float(rng.uniform(0.45, 1.0)) * 95.0 * scale, int(rng.integers(6, 15))
            envs.set_wrench_push(i, np.array((f_mag * fx_w, f_mag * fy_w, 0.0), dtype = np.float64), dur)
            cooldown[i] = dur + int(rng.integers(38, 78))
        else:
            vm = float(rng.uniform(0.42, 1.0)) * 0.48 * scale
            d.qvel[0] += vm * fx_w
            d.qvel[1] += vm * fy_w
            if w_norm[i] > 1e-6:
                wm = float(rng.uniform(0.42, 1.0)) * 0.72 * scale
                d.qvel[3] += wm * float(dw_dir[i, 0])
                d.qvel[4] += wm * float(dw_dir[i, 1])
            cooldown[i] = int(rng.integers(38, 82))

def compute_adv_imag_push(
    supermimic: SuperMimic,
    s0: Tensor,
    cmd_sc: Tensor,
    cmd: Tensor,
    past_obs: Tensor,
    past_act: Tensor,
    v0: Tensor,
    imag_h: int,
    scale: float,
    dev: torch.device,
    sim_ctx: Tensor | None = None,
) -> Tensor | None:
    wm = supermimic.world_model
    if scale <= 0. or not exists(norm := getattr(wm, 'state_normalizer', None)):
        return None

    s_std = norm.std.to(dev)
    vel_std = rearrange(cat((s_std[3:6], s_std[56:59])), 'd -> 1 1 d')
    probe = torch.zeros((s0.shape[0], imag_h, 6), device = dev, requires_grad = True)

    with frozen(supermimic.actor, eval = True), imagined_trunk_push(wm, probe):
        ro = supermimic(
            s0,
            actor_cond = cmd_sc,
            references = cmd,
            sim_context = sim_ctx,
            past_obs = past_obs,
            past_actions = past_act,
            num_rollout_timesteps = imag_h,
            update_normalizer = False,
            use_median_grad_clip = False,
        )
        adv_obj = supermimic.actor_loss(
            ro.rewards,
            pred_terminal = ro.terminals,
            final_state = ro.states[:, -1],
            final_goal = cmd_sc,
            sim_context = sim_ctx,
            baseline_value = v0,
            use_median_grad_clip = False,
        )
        g_imp, = torch.autograd.grad(adv_obj, probe)

    return (scale * vel_std * F.normalize(g_imp, dim = -1, eps = 1e-6)).detach()

def compute_adv_sim_ctx(
    supermimic: SuperMimic,
    s0: Tensor,
    cmd_sc: Tensor,
    cmd: Tensor,
    past_obs: Tensor,
    past_act: Tensor,
    v0: Tensor,
    c_init: Tensor,
    imag_h: int,
    bound: float,
    pgd_steps: int = 2,
    step_size: float = 0.45,
) -> Tensor:
    """Ephemeral PGD over physical sim_context (friction, mass, kp, kd) in imagined WM rollouts."""
    c = c_init.detach().clone()

    with frozen(supermimic.actor, eval = True), frozen(supermimic.world_model, eval = True):
        for _ in range(pgd_steps):
            c_var = c.detach().requires_grad_(True)
            ro = supermimic(
                s0,
                actor_cond = cmd_sc,
                references = cmd,
                sim_context = c_var,
                past_obs = past_obs,
                past_actions = past_act,
                num_rollout_timesteps = imag_h,
                update_normalizer = False,
                use_median_grad_clip = False,
            )
            adv_obj = supermimic.actor_loss(
                ro.rewards,
                pred_terminal = ro.terminals,
                final_state = ro.states[:, -1],
                final_goal = cmd_sc,
                sim_context = c_var,
                baseline_value = v0,
                risk_aversion = 0.0,
                use_median_grad_clip = False,
            )
            g_c, = torch.autograd.grad(adv_obj, c_var)
            with torch.no_grad():
                g_scale = g_c.abs().mean(dim = 0, keepdim = True).clamp(min = 1e-6)
                c = (c + step_size * torch.tanh(g_c / g_scale)).clamp(-bound, bound)

    return c.detach()

# evaluation

EVAL_CMDS = np.array([
    [ 0.95 * VX_MAX,  0.00,           0.00],          # 0-1: fast straight fwd
    [ 0.95 * VX_MAX,  0.00,           0.00],
    [ 0.00,           0.92 * VY_MAX,  0.00],          # 2-3: pure strafe L / R
    [ 0.00,          -0.92 * VY_MAX,  0.00],
    [ 0.00,           0.00,           0.92 * W_MAX],  # 4-5: pure pivot turn L / R
    [ 0.00,           0.00,          -0.92 * W_MAX],
    [ 0.65 * VX_MAX,  0.65 * VY_MAX, -0.30 * W_MAX],  # 6-7: diagonal dodge L / R
    [ 0.65 * VX_MAX, -0.65 * VY_MAX,  0.30 * W_MAX],
    [ 0.90 * VX_MIN,  0.00,           0.25 * W_MAX],  # 8-9: backwalk + curve L / R
    [ 0.90 * VX_MIN,  0.00,          -0.25 * W_MAX],
    [ 0.90 * VX_MAX,  0.00,           0.00],          # 10: dynamic multi-switch sequence
    [ 0.85 * VX_MAX,  0.00,           0.00],          # 11: live 0.40 m/s lateral shove -> STOP
], dtype = np.float32)

@torch.no_grad()
def evaluate_omni(model: mujoco.MjModel, actor: AsimovSkillActor, obs_normalizer, device: torch.device, *, horizon: int = 320, render_path: Path | None = None) -> dict:
    num_ep = len(EVAL_CMDS)
    envs = AsimovSkillEnvs(model, num_envs = num_ep, horizon = horizon, seed = 99_000, reset_noise_scale = 0.)
    envs.reset_all(clean = True)
    deployer = AsimovSkillDeployer(actor, obs_normalizer, num_ep, device)

    alive, surv = np.ones(num_ep, dtype = bool), np.zeros(num_ep, dtype = np.int64)
    prev_c = envs.contacts > 0.5
    strikes, air_run = np.zeros((num_ep, NUM_FEET), dtype = np.int64), np.zeros((num_ep, NUM_FEET), dtype = np.int64)
    peak_clr = np.zeros((num_ep, NUM_FEET))
    vx_str, vy_l, vy_r, vx_back, w_l, w_r, stop_spd, drift_xy, clear_mm, flats = ([] for _ in range(10))

    ren = mujoco.Renderer(model, height = 360, width = 480) if exists(render_path) else None
    cam = mujoco.MjvCamera() if exists(render_path) else None
    if exists(cam):
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 2.45, 132, -14
    frames = []
    panels = ((0, 'FAST FWD'), (2, 'STRAFE LEFT'), (4, 'PIVOT TURN L'), (11, 'SHOVE -> STOP'))

    with temp_eval(actor):
        for t in range(horizon):
            if not alive.any():
                break
            cur_cmd = EVAL_CMDS.copy()
            if t >= 250:
                cur_cmd[10] = (0.0, 0.0, 0.0)
            elif t >= 190:
                cur_cmd[10] = (0.25, -0.38, 0.0)
            elif t >= 130:
                cur_cmd[10] = (0.0, 0.0, -1.25)
            elif t >= 70:
                cur_cmd[10] = (0.25, 0.38, 0.0)
            if t == 95 and alive[11]:
                envs.datas[11].qvel[1] += 0.40
                envs.datas[11].qvel[3] += 0.50
            if t >= 175:
                cur_cmd[11] = (0.0, 0.0, 0.0)

            actions = deployer(as_tensor(envs.states, device = device), scale_cmd(as_tensor(cur_cmd, device = device))).cpu().numpy()
            next_st, next_c, term, trunc = envs.step(actions, auto_reset = False)

            if exists(ren) and divisible_by(t, 2):
                tiles = []
                for pi, plbl in panels:
                    d = envs.datas[pi]
                    cam.lookat[:] = (float(d.qpos[0]), float(d.qpos[1]), 0.62)
                    ren.update_scene(d, camera = cam)
                    img = Image.fromarray(ren.render())
                    draw = ImageDraw.Draw(img)
                    draw.rectangle([0, 0, 480, 28], fill = (18, 22, 28))
                    lbl = 'STOP' if (pi == 11 and t >= 175) else plbl
                    draw.text((10, 7), f'OMNI | {lbl} | vx={next_st[pi, 56]:+.2f} vy={next_st[pi, 57]:+.2f} w={next_st[pi, 5]:+.2f}', fill = (120, 240, 165) if alive[pi] else (255, 110, 100))
                    tiles.append(np.asarray(img))
                frames.append(rearrange(np.stack(tiles), '(r c) h w ch -> (r h) (c w) ch', r = 2, c = 2))

            for i in np.flatnonzero(alive):
                c = next_c[i] > 0.5
                flats.append(float(next_st[i, 62:64].mean()))
                for fi in range(NUM_FEET):
                    if not c[fi]:
                        air_run[i, fi] += 1
                        peak_clr[i, fi] = max(peak_clr[i, fi], float(next_st[i, 60 + fi]))
                    elif air_run[i, fi] > 0:
                        clear_mm.append(peak_clr[i, fi] * 1000.)
                        air_run[i, fi], peak_clr[i, fi] = 0, 0.
                strikes[i] += (~prev_c[i]) & c
                prev_c[i] = c
                surv[i] += 1

            if t >= 50:
                vx_str.extend(next_st[:2, 56][alive[:2]].tolist())
                if alive[2]:
                    vy_l.append(float(next_st[2, 57]))
                if alive[3]:
                    vy_r.append(float(next_st[3, 57]))
                for idx, dst in ((4, w_l), (5, w_r)):
                    if alive[idx]:
                        dst.append(float(next_st[idx, 5]))
                        drift_xy.append(float(math.hypot(envs.datas[idx].qpos[0], envs.datas[idx].qpos[1])))
                vx_back.extend(next_st[8:10, 56][alive[8:10]].tolist())
                if t >= 220 and alive[11]:
                    stop_spd.append(float(math.hypot(next_st[11, 56], next_st[11, 57])))
            alive &= ~(term | trunc)

    if exists(ren):
        ren.close()
        if frames:
            render_path.parent.mkdir(parents = True, exist_ok = True)
            imageio.mimsave(str(render_path), frames, fps = CONTROL_HZ // 2, codec = 'libx264', quality = 8, macro_block_size = 1)

    mean_or = lambda xs, d = 0.: float(np.mean(xs)) if xs else d
    return dict(
        surv = float(surv.mean() / horizon),
        surv_str = float(surv[:2].mean() / horizon),
        surv_push = float(surv[11] / horizon),
        vx = mean_or(vx_str), vy_l = mean_or(vy_l), vy_r = mean_or(vy_r),
        vx_back = mean_or(vx_back), w_l = mean_or(w_l), w_r = mean_or(w_r),
        stop_v = mean_or(stop_spd, 1.), drift_m = mean_or(drift_xy),
        clr_mm = mean_or(clear_mm), flat = mean_or(flats),
        steps = float(strikes[:6].sum(axis = 1).mean()),
    )

def score_omni(ev: dict) -> float:
    sat = lambda v, ref: min(1., max(0., v) / ref)
    return (
        7.0 * ev['surv'] + 1.2 * ev['surv_push']
        + 1.6 * sat(ev['vx'], 0.85 * VX_MAX)
        + 0.9 * (sat(ev['vy_l'], 0.75 * VY_MAX) + sat(-ev['vy_r'], 0.75 * VY_MAX))
        + 1.1 * (sat(ev['w_l'], 0.65 * W_MAX) + sat(-ev['w_r'], 0.65 * W_MAX))
        + 0.9 * sat(-ev['vx_back'], 0.75 * abs(VX_MIN))
        + 0.5 * math.exp(-2.0 * ev['drift_m'])
        + 0.8 * max(0., 1. - ev['stop_v'] / 0.18)
        + 0.5 * sat(ev['clr_mm'], 700. * CLEAR_H) + 0.5 * ev['flat']
    )

def is_mastered(ev: dict) -> bool:
    return (
        ev['surv'] >= 0.99 and ev['surv_push'] >= 0.99 and ev['flat'] >= 0.90 and ev['clr_mm'] >= 450. * CLEAR_H
        and ev['vx'] >= 0.88 * VX_MAX and ev['vy_l'] >= 0.78 * VY_MAX and ev['vy_r'] <= -0.78 * VY_MAX
        and ev['w_l'] >= 0.80 * W_MAX and ev['w_r'] <= -0.80 * W_MAX and ev['vx_back'] <= 0.78 * VX_MIN
        and ev['stop_v'] <= 0.12 and ev['drift_m'] <= 0.38
    )

# training entrypoint

def train(
    skill: str = 'omni',
    out_dir: str = './skills/asimov',
    resume_from: str | None = None,
    seed: int = 42,
    num_iterations: int = 400,
    num_envs: int = 32,
    horizon: int = 380,
    wm_horizon: int = 16,
    imag_horizon: int = 32,
    batch_size: int = 384,
    warmup_steps: int = 280,
    warmup_wm_updates: int = 280,
    collect_steps: int = 32,
    wm_updates: int = 16,
    policy_updates: int = 4,
    critic_updates: int = 4,
    obs_window: int = 6,
    action_window: int = 3,
    dim_hidden: int = 384,
    actor_lr: float = 3e-4,
    risk_aversion: float = 0.5,
    adv_push_scale: float = 1.0,
    adv_imag_scale: float = 0.055,
    phys_dr: float = 1.0,
    contact_aux_weight: float = 0.5,
    eval_every: int = 15,
    allow_early_stop: bool = True,
    save_video: bool = True,
    device: str | None = None,
):
    assert skill == 'omni', f'Unified locomotion script trains skill="omni" (got {skill!r})'
    dev = select_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    ckpt_file = out_path / 'omni.pt'

    use_sim_ctx = phys_dr > 0.
    dim_ctx = DIM_SIM_CTX if use_sim_ctx else 0

    mj_model = build_asimov_open_model()
    envs = AsimovSkillEnvs(mj_model, num_envs = num_envs, horizon = horizon, seed = seed, phys_dr = phys_dr)

    actor = AsimovSkillActor(obs_window = obs_window, action_window = action_window, dim_hidden = dim_hidden).to(dev)
    ema_actor = EMA(actor, beta = 0.98, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)
    world_model = WorldModel(
        dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = dim_ctx,
        dim_hiddens = (512, 512, 512), activation = SiLU(), normed_mlp = True,
        pred_residual_state = True, pred_terminal = False, pred_reward = False,
        num_contacts = NUM_FEET, contact_loss_weight = 0.1,
        rollout_loss_decay = 0.95, state_noise_scale = 0.01, state_normalizer = True,
    ).to(dev)
    critic = Critic(
        dim_state = DIM_STATE, dim_goal = DIM_CMD, dim_sim_context = dim_ctx,
        dim_hiddens = (256, 256), activation = SiLU(), normed_mlp = True,
        state_normalizer = world_model.state_normalizer,
    ).to(dev)
    reward_fn = AsimovOmniReward().to(dev)

    supermimic = SuperMimic(
        actor = actor, world_model = world_model, critic = critic,
        use_ema_critic = True, critic_ema_decay = 0.99,
        state_to_obs = lambda s, _: s[..., :DIM_PROPRIO],
        obs_history = actor.obs_history, action_history = actor.action_history,
        obs_normalizer = True, reward_fn = reward_fn, termination_fn = asimov_termination,
        discount_factor = 0.99, observation_noise_scale = 0.015,
        use_median_grad_clip = True, risk_aversion = risk_aversion,
    ).to(dev)

    contact_head = AnticipatoryContactHead.from_supermimic(supermimic, NUM_FEET, num_bins = 4, bin_width = 5, bin_mode = 'any', first_contact = True, num_feet = NUM_FEET).to(dev)
    contact_opt = AdamW(contact_head.parameters(), lr = 3e-4, weight_decay = 0.)

    resuming = exists(resume_from) and Path(resume_from).exists()
    if resuming:
        ck = torch.load(resume_from, map_location = dev, weights_only = False)
        actor.load_state_dict(ck['actor'])
        ema_actor.ema_model.load_state_dict(ck['actor'])
        if hasattr(ema_actor, 'initted'):
            ema_actor.initted.fill_(True)
        supermimic.obs_normalizer.load_state_dict(ck['obs_normalizer'])
        for k, mod in (('world_model', world_model), ('critic', critic), ('contact_head', contact_head)):
            if exists(ck.get(k)):
                mod.load_state_dict(ck[k])
        supermimic.ema_critic.copy_params_from_model_to_ema()
        print(f'[Asimov omni] Resumed from {resume_from}', flush = True)

    policy_config = dict(
        skill = 'omni', dim_cmd = DIM_CMD, obs_window = obs_window, action_window = action_window,
        dim_hidden = dim_hidden, dim_cmd_emb = actor.dim_cmd_emb, dim_proprio = DIM_PROPRIO,
        dim_action = NUM_JOINTS, control_hz = CONTROL_HZ, vx_min = VX_MIN, vx_max = VX_MAX,
        vy_max = VY_MAX, w_max = W_MAX, joint_names = envs.joint_names,
        home_qpos = envs.home_qpos.tolist(), home_ctrl = envs.home_ctrl.tolist(),
        action_scale = OMNI_ACTION_SCALE.tolist(),
    )

    buf_fields = dict(state = ('float', DIM_STATE), action = ('float', NUM_JOINTS), next_state = ('float', DIM_STATE), contacts = ('float', NUM_FEET), cmd = ('float', DIM_CMD), terminal = 'float', is_real = ('bool', (), False))
    if use_sim_ctx:
        buf_fields['sim_context'] = ('float', DIM_SIM_CTX)
    buffer = StreamReplayBuffer(num_streams = num_envs, capacity = 240_000, fields = buf_fields)
    real_only, recent_mix = dict(is_real = True), [(0.5, dict(max_age = 55_000)), (0.5, dict())]
    wm_fields = ('state', 'action', 'next_state', 'contacts', 'sim_context') if use_sim_ctx else ('state', 'action', 'next_state', 'contacts')
    wm_fit_kwargs = dict(batch_size = batch_size, horizon = wm_horizon, fields = wm_fields, sample_kwargs = dict(mixture = recent_mix))

    wm_trainer = WorldModelTrainer(world_model, lr = 5e-4, weight_decay = 1e-2, lr_end = 5e-5, total_steps = warmup_wm_updates + num_iterations * wm_updates)
    actor_opt = AdamW(actor.parameters(), lr = actor_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
    critic_opt = AdamW(critic.parameters(), lr = 3e-4, weight_decay = 1e-5)
    deploy = AsimovSkillDeployer(actor, supermimic.obs_normalizer, num_envs, dev, noise = 0.20)

    seed_horizon = max(obs_window, action_window + 1)
    env_cmds = sample_omni_commands(num_envs, torch.device('cpu'), cmd_mix = 1.0 if resuming else 0.0).numpy()
    cmd_timers = rng.integers(35, 85, size = num_envs)
    push_cooldown = rng.integers(30, 80, size = num_envs)
    history, total_steps, best_score, t0 = [], 0, -float('inf'), time.perf_counter()
    unlocked_it: int | None = 1 if resuming else None
    adv_unlocked_it: int | None = 1 if resuming else None

    def collect(n_steps: int, *, random: bool = False, noise: float = 0.20, cmd_mix: float = 1.0, cur_adv_push: float = 0.0):
        nonlocal total_steps
        deploy.noise = noise
        zero_act = np.zeros(NUM_JOINTS, dtype = np.float32)

        with temp_eval(actor), torch.no_grad():
            for _ in range(n_steps):
                cur_s, cur_ctx = envs.states.copy(), envs.sim_contexts.copy()
                if not random and not resuming:
                    supermimic.obs_normalizer.init_stats(as_tensor(cur_s[:, :DIM_PROPRIO], device = dev))
                cmd_sc = scale_cmd(as_tensor(env_cmds, device = dev))
                if not random and cur_adv_push > 0.:
                    apply_critic_adv_push(supermimic.target_critic, as_tensor(cur_s, device = dev), cmd_sc, envs, cur_adv_push, push_cooldown, sim_ctx = as_tensor(cur_ctx, device = dev) if use_sim_ctx else None)

                act_np = deploy(as_tensor(cur_s, device = dev), cmd_sc, random = random).cpu().numpy()
                next_s, next_c, term, trunc = envs.step(act_np, auto_reset = True)
                done = term | trunc

                for i in range(num_envs):
                    kw = dict(sim_context = cur_ctx[i]) if use_sim_ctx else dict()
                    buffer.store_step(i, state = cur_s[i], action = act_np[i], next_state = next_s[i], contacts = next_c[i], cmd = env_cmds[i], terminal = float(term[i]), is_real = True, **kw)
                    if term[i]:
                        for _ in range(wm_horizon - 1):
                            buffer.store_step(i, state = next_s[i], action = zero_act, next_state = next_s[i], contacts = next_c[i], cmd = env_cmds[i], terminal = 1., is_real = False, **kw)
                    cmd_timers[i] -= 1
                    if done[i] or cmd_timers[i] <= 0:
                        if done[i]:
                            buffer.end_episode(i)
                        env_cmds[i] = sample_omni_commands(1, torch.device('cpu'), cmd_mix = cmd_mix)[0].numpy()
                        cmd_timers[i] = int(rng.integers(35, 85))

                total_steps += num_envs
                if done.any():
                    deploy.reset(as_tensor(done, device = dev))
                    push_cooldown[done] = rng.integers(28, 70, size = int(done.sum()))

    def step_contact_aux():
        t0_idx, seq_len, last_stats = seed_horizon - 1, seed_horizon - 1 + contact_head.horizon, None
        cf = ('state', 'action', 'contacts', 'cmd', 'sim_context') if use_sim_ctx else ('state', 'action', 'contacts', 'cmd')
        for mod in (actor, critic, contact_head):
            mod.train()
        for _ in range(4):
            try:
                sb = buffer.sample(batch_size, horizon = seq_len, filter_fields = real_only, window_filter_mode = 'all', to_named_tuple = cf, mixture = recent_mix, device = dev)
            except ValueError:
                return last_stats
            cmd_sc = scale_cmd(sb.cmd[:, t0_idx])
            feat = safe_cat((actor_window_features(supermimic, sb.state, sb.action, t0_idx), cmd_sc), dim = -1)
            targets, mask = contact_head.targets(sb.contacts[:, t0_idx : t0_idx + contact_head.horizon])
            a_loss, last_stats = contact_head(actor.latent(feat), sb.action[:, t0_idx], targets = targets, mask = mask, return_stats = True)
            c_loss = contact_head(critic.latent(sb.state[:, t0_idx], goal = cmd_sc, sim_context = sb.sim_context[:, t0_idx] if use_sim_ctx else None), targets = targets, mask = mask, critic = True)
            for opt in (actor_opt, critic_opt, contact_opt):
                opt.zero_grad(set_to_none = True)
            (contact_aux_weight * (a_loss + c_loss)).backward()
            for mod in (actor, critic, contact_head):
                clip_grad_norm_(mod.parameters(), 0.5)
            for opt in (actor_opt, critic_opt, contact_opt):
                opt.step()
        return last_stats

    def save_ckpt(eval_actor: Module, **extra):
        torch.save(dict(
            actor = eval_actor.state_dict(),
            obs_normalizer = supermimic.obs_normalizer.state_dict(),
            critic = critic.state_dict(),
            contact_head = contact_head.state_dict(),
            world_model = world_model.state_dict(),
            state_normalizer = world_model.state_normalizer.state_dict(),
            config = policy_config,
            history = history,
            **extra,
        ), ckpt_file)

    print(f'[Asimov-1 Omni] Training {num_iterations} iters on {dev} -> {ckpt_file}', flush = True)
    collect(warmup_steps, random = not resuming, noise = 0.10 if resuming else 0.20, cmd_mix = 1.0 if resuming else 0.0)
    if not resuming:
        supermimic.obs_normalizer.update(buffer.sample(min(2048, total_steps), filter_fields = real_only, fields = ('state',), device = dev)['state'][:, :DIM_PROPRIO])
    wm_loss = wm_trainer.fit(buffer, 40 if resuming else warmup_wm_updates, **wm_fit_kwargs)

    pf_fields = ('state', 'action', 'sim_context') if use_sim_ctx else ('state', 'action')
    rf_fields = ('state', 'action', 'next_state', 'terminal', 'cmd', 'sim_context') if use_sim_ctx else ('state', 'action', 'next_state', 'terminal', 'cmd')

    for it in range(1, num_iterations + 1):
        frac = (it - 1) / max(1, num_iterations - 1)
        if not exists(unlocked_it) and it >= (55 if resuming else 95):
            unlocked_it = it
        cmd_mix = 1.0 if resuming else (0.0 if not exists(unlocked_it) else min(1.0, (it - unlocked_it + 1) / 35.))
        adv_ramp = 1.0 if resuming else (0.0 if not exists(adv_unlocked_it) else min(1.0, (it - adv_unlocked_it) / 45.))
        envs.vel_perturb_prob = 0.30 if (cmd_mix >= 0.20 and (exists(adv_unlocked_it) or resuming)) else 0.0
        envs.cur_dr_scale = phys_dr * adv_ramp

        if exists(unlocked_it):
            lr = cos_anneal((it - unlocked_it) / max(1, num_iterations - unlocked_it), actor_lr, actor_lr * 0.12)
            for pg in actor_opt.param_groups:
                pg['lr'] = lr

        collect(collect_steps, noise = (0.14 if resuming else 0.20) * (1. - frac) + 0.04 * frac, cmd_mix = cmd_mix, cur_adv_push = adv_push_scale * adv_ramp)
        wm_loss = wm_trainer.fit(buffer, wm_updates, **wm_fit_kwargs)

        actor.train()
        critic.train()
        cur_risk = risk_aversion * 0.5 * (1. + math.cos(math.pi * frac))

        for p_i in range(policy_updates):
            sb = buffer.sample(batch_size, horizon = seed_horizon, filter_fields = real_only, window_filter_mode = 'all', mixture = recent_mix, to_named_tuple = pf_fields, device = dev)
            s0, past_obs, past_act = sb.state[:, -1].contiguous(), sb.state[:, :-1, :DIM_PROPRIO].contiguous(), sb.action[:, -(action_window + 1):-1].contiguous()
            cmd = sample_omni_commands(batch_size, dev, cmd_mix = cmd_mix)
            cmd_sc = scale_cmd(cmd)

            c_imag = None
            if use_sim_ctx:
                cur_dr = phys_dr * adv_ramp
                if cur_dr <= 0.:
                    c_imag = torch.zeros((batch_size, DIM_SIM_CTX), device = dev)
                elif adv_ramp >= 0.45 and p_i == 1:
                    half = batch_size // 2
                    c_uni = torch.empty((half, DIM_SIM_CTX), device = dev).uniform_(-cur_dr, cur_dr)
                    c0_adv = torch.empty((batch_size - half, DIM_SIM_CTX), device = dev).uniform_(-cur_dr, cur_dr)
                    with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                        v0_adv = supermimic.target_critic(s0[half:], cmd_sc[half:], sim_context = c0_adv)
                    c_adv = compute_adv_sim_ctx(supermimic, s0[half:], cmd_sc[half:], cmd[half:], past_obs[half:], past_act[half:], v0_adv, c0_adv, imag_horizon, bound = min(1.15, cur_dr * 1.15))
                    c_imag = cat((c_uni, c_adv), dim = 0)
                else:
                    c_imag = sb.sim_context[:, -1].contiguous()

            with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                v0 = supermimic.target_critic(s0, cmd_sc, sim_context = c_imag)

            imag_imp = compute_adv_imag_push(supermimic, s0, cmd_sc, cmd, past_obs, past_act, v0, imag_horizon, adv_imag_scale * adv_ramp, dev, sim_ctx = c_imag) if (adv_imag_scale * adv_ramp > 0. and p_i in (0, 2)) else None
            with imagined_trunk_push(world_model, imag_imp):
                rollout = supermimic(s0, actor_cond = cmd_sc, references = cmd, sim_context = c_imag, past_obs = past_obs, past_actions = past_act, num_rollout_timesteps = imag_horizon)

            actor_loss = supermimic.actor_loss(rollout.rewards, pred_terminal = rollout.terminals, final_state = rollout.states[:, -1], final_goal = cmd_sc, sim_context = c_imag, baseline_value = v0, risk_aversion = cur_risk)
            actor_opt.zero_grad()
            actor_loss.backward()
            clip_grad_norm_(actor.parameters(), 1.)
            clip_grad_value_(actor.parameters(), 0.1)
            actor_opt.step()
            ema_actor.update()

            for c_i in range(critic_updates):
                if divisible_by(c_i, 2):
                    c_loss = supermimic.critic_loss(
                        rollout.states,
                        rollout.rewards,
                        goals = cmd_sc,
                        sim_context = c_imag,
                        pred_terminal = rollout.terminals,
                        lam = 0.95,
                    )
                else:
                    real_h = min(24, max(wm_horizon, imag_horizon))
                    rb = buffer.sample(
                        batch_size,
                        horizon = real_h,
                        max_age = 30_000,
                        fallback_on_empty = True,
                        to_named_tuple = rf_fields,
                        device = dev,
                    )
                    with torch.no_grad():
                        r_rews = reward_fn(rb.next_state, rb.cmd, actions = rb.action)
                    c_loss = supermimic.critic_loss(
                        cat((rb.state, rb.next_state[:, -1:]), dim = 1),
                        r_rews,
                        goals = scale_cmd(cat((rb.cmd, rb.cmd[:, -1:]), dim = 1)),
                        sim_context = rb.sim_context[:, 0] if use_sim_ctx else None,
                        pred_terminal = rb.terminal,
                        lam = 0.95,
                    )
                critic_opt.zero_grad()
                c_loss.backward()
                clip_grad_norm_(critic.parameters(), 1.)
                critic_opt.step()
                supermimic.update_ema()

        contact_stats = step_contact_aux()
        ema_actor.update()
        supermimic.update_ema()

        if divisible_by(it, eval_every) or it == num_iterations:
            ev = evaluate_omni(mj_model, ema_actor.ema_model, supermimic.obs_normalizer, dev)
            elapsed = time.perf_counter() - t0
            history.append(dict(it = it, env_steps = total_steps, elapsed_s = round(elapsed, 1), wm_loss = round(wm_loss, 5), **ev))

            if not exists(unlocked_it) and it >= 35 and ev['surv_str'] >= 0.95 and ev['vx'] >= 0.44 and ev['clr_mm'] >= 40.:
                unlocked_it = it
            if not exists(adv_unlocked_it) and cmd_mix >= 0.85 and ((ev['surv'] >= 0.92 and ev['clr_mm'] >= 45.) or it >= max(90, int(0.50 * num_iterations))):
                adv_unlocked_it = it

            if (sc := score_omni(ev)) > best_score and ((cmd_mix >= 0.85 and adv_ramp >= 0.85) or it == num_iterations):
                best_score = sc
                save_ckpt(ema_actor.ema_model, best_eval = ev)

            c_str = f'c={contact_stats.foot_acc * 100:4.1f}% | ' if exists(contact_stats) else ''
            print(f'  [Asimov omni] it {it:3d}/{num_iterations} (mix={cmd_mix:.2f} adv={adv_ramp:.2f}) | wm={wm_loss:.4f} | {c_str}surv={ev["surv"]*100:4.0f}% (psh={ev["surv_push"]*100:3.0f}%) | vx={ev["vx"]:+.2f} bk={ev["vx_back"]:+.2f} | vy={ev["vy_l"]:+.2f}/{ev["vy_r"]:+.2f} | w={ev["w_l"]:+.2f}/{ev["w_r"]:+.2f} | stop={ev["stop_v"]:.2f} clr={ev["clr_mm"]:4.1f}mm flat={ev["flat"]:.2f} | {elapsed:5.1f}s', flush = True)
            if allow_early_stop and cmd_mix >= 1.0 and adv_ramp >= 1.0 and is_mastered(ev):
                break

    if not ckpt_file.exists():
        save_ckpt(ema_actor.ema_model)
    best_ck = torch.load(ckpt_file, map_location = dev, weights_only = False)
    actor.load_state_dict(best_ck['actor'])
    supermimic.obs_normalizer.load_state_dict(best_ck['obs_normalizer'])

    final_ev = evaluate_omni(mj_model, actor, supermimic.obs_normalizer, dev, render_path = (out_path / 'omni_eval.mp4') if save_video else None)
    save_ckpt(actor, final_eval = final_ev)
    (out_path / 'omni_metrics.json').write_text(json.dumps(dict(skill = 'omni', final = final_ev, history = history, total_s = round(time.perf_counter() - t0, 1)), indent = 2))
    print(f'[DONE Asimov omni] surv={final_ev["surv"]*100:.0f}% psh={final_ev["surv_push"]*100:.0f}% vx={final_ev["vx"]:+.2f} vy={final_ev["vy_l"]:+.2f}/{final_ev["vy_r"]:+.2f} w={final_ev["w_l"]:+.2f}/{final_ev["w_r"]:+.2f} clr={final_ev["clr_mm"]:.1f}mm', flush = True)
    return final_ev

# transition & robustness benchmarks

@torch.no_grad()
def eval_transitions(skills_dir: str = './skills/asimov', out_video: str = './skills/asimov/omni_transitions.mp4', num_episodes: int = 12):
    """Verify seamless zero-fall switching across walk, strafe, turn, dodge, backwalk, and stand."""
    ctrl = AsimovSkillController(skills_dir)
    model = build_asimov_open_model()
    envs = AsimovSkillEnvs(model, num_envs = 1, horizon = 2000, seed = 777, reset_noise_scale = 0., action_scale = ctrl.action_scale)
    schedule = (
        ((0.95, 0., 0.), 'WALK FWD'), ((0., 0.90, 0.), 'STRAFE L'), ((0., 0., 0.92), 'TURN L'),
        ((0., -0.90, 0.), 'STRAFE R'), ((-0.85, 0., 0.), 'WALK BACK'), ((0., 0., -0.92), 'TURN R'),
        ((0.65, 0.65, -0.35), 'DODGE L'), ((0., 0., 0.), 'STAND'),
    )

    envs.reset_all(clean = True)
    ctrl.reset()
    d = envs.datas[0]
    ren = mujoco.Renderer(model, height = 480, width = 640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 2.6, 132, -16

    frames, fell, step_i = [], False, 0
    for act_t, _ in schedule:
        act = np.array(act_t, dtype = np.float32)
        for _ in range(120):
            ja = ctrl.step(envs.states[0, :DIM_PROPRIO], act)
            ns, _, term, _ = envs.step(ja[None], auto_reset = False)
            if divisible_by(step_i, 2):
                cam.lookat[:] = (float(d.qpos[0]), float(d.qpos[1]), 0.62)
                ren.update_scene(d, camera = cam)
                img = Image.fromarray(ren.render())
                draw = ImageDraw.Draw(img)
                draw.rectangle([0, 0, 640, 32], fill = (16, 20, 26))
                draw.text((12, 8), f'ASIMOV-1 OMNI | [{ctrl.active_label:9s}] | vx={ns[0, 56]:+.2f} vy={ns[0, 57]:+.2f} w={ns[0, 5]:+.2f} | t={step_i * STEP_DT:.1f}s', fill = (120, 240, 165))
                frames.append(np.asarray(img))
            step_i += 1
            if term[0]:
                fell = True
                break
        if fell:
            break
    ren.close()
    if frames:
        Path(out_video).parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(out_video, frames, fps = CONTROL_HZ // 2, codec = 'libx264', quality = 8, macro_block_size = 1)

    rng = np.random.default_rng(12345)
    modes = ((0.95, 0., 0.), (0.70, 0.60, -0.35), (0.70, -0.60, 0.35), (0., 0.90, 0.), (0., -0.90, 0.), (0., 0., 0.95), (0., 0., -0.95), (-0.85, 0., 0.), (0., 0., 0.))
    ok = [0, 0]
    for push_i in (0, 1):
        for _ in range(num_episodes):
            envs.reset_all(clean = True)
            ctrl.reset()
            ep_fell = False
            for _ in range(8):
                act = np.array(modes[int(rng.integers(0, len(modes)))], dtype = np.float32)
                for k in range(100):
                    if push_i and k == 50:
                        ang, mag = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(0.18, 0.30))
                        envs.datas[0].qvel[0] += mag * math.cos(ang)
                        envs.datas[0].qvel[1] += mag * math.sin(ang)
                    ja = ctrl.step(envs.states[0, :DIM_PROPRIO], act)
                    if envs.step(ja[None], auto_reset = False)[2][0]:
                        ep_fell = True
                        break
                if ep_fell:
                    break
            ok[push_i] += int(not ep_fell)

    report = dict(showcase_steps = step_i, showcase_fell = fell, clean_ok = ok[0], push_ok = ok[1], total = num_episodes)
    print(f'[Transitions] showcase={step_i}/{len(schedule)*120} fell={fell} | clean={ok[0]}/{num_episodes} | +nudges={ok[1]}/{num_episodes}', flush = True)
    return report

@torch.no_grad()
def eval_robustness(skills_dir: str = './skills/asimov', num_episodes: int = 8):
    """9-scenario OOD physics, escalating impulsive shove, and sustained external wrench benchmark."""
    ctrl = AsimovSkillController(skills_dir)
    model = build_asimov_open_model()
    base = (model.geom_friction.copy(), model.body_mass.copy(), model.body_inertia.copy(), model.actuator_gainprm[:, 0].copy())
    modes = ((0.95, 0., 0.), (0.65, 0.70, -0.35), (0., 0.90, 0.), (0., 0., 0.95), (0., -0.90, 0.), (0., 0., -0.95), (-0.85, 0., 0.), (0., 0., 0.))
    scenarios = (
        ('nominal_switches',   1.00, 1.00, 1.00, 0.00, 0.00,  0.0),
        ('push_0.25ms',        1.00, 1.00, 1.00, 0.25, 0.35,  0.0),
        ('push_0.40ms',        1.00, 1.00, 1.00, 0.40, 0.55,  0.0),
        ('push_0.55ms',        1.00, 1.00, 1.00, 0.55, 0.75,  0.0),
        ('wrench_80N_0.20s',   1.00, 1.00, 1.00, 0.00, 0.00, 80.0),
        ('slippery_0.45x',     0.45, 1.00, 1.00, 0.00, 0.00,  0.0),
        ('heavy_1.25x',        1.00, 1.25, 1.00, 0.00, 0.00,  0.0),
        ('weak_kp_0.75x',      1.00, 1.00, 0.75, 0.00, 0.00,  0.0),
        ('combo_ood+push0.25', 0.60, 1.18, 0.82, 0.25, 0.35,  0.0),
    )

    results = {}
    for name, fm, mm, km, pv, pw, wf in scenarios:
        model.geom_friction[:] = base[0] * fm
        model.body_mass[1:], model.body_inertia[1:] = base[1][1:] * mm, base[2][1:] * mm
        model.actuator_gainprm[:, 0] = base[3] * km
        model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
        envs = AsimovSkillEnvs(model, num_envs = 1, horizon = 600, seed = 42, reset_noise_scale = 0., action_scale = ctrl.action_scale)
        mujoco.mj_setConst(model, envs.datas[0])
        rng, ok, steps_sum = np.random.default_rng(123), 0, 0

        for ep in range(num_episodes):
            envs.reset_all(clean = True)
            ctrl.reset()
            fell = False
            for sw in range(6):
                act = np.array(modes[(ep + sw) % len(modes)], dtype = np.float32)
                for k in range(75):
                    if k == 35:
                        ang = float(rng.uniform(-math.pi, math.pi))
                        ca, sa = math.cos(ang), math.sin(ang)
                        if pv > 0. or pw > 0.:
                            envs.datas[0].qvel[0] += pv * ca
                            envs.datas[0].qvel[1] += pv * sa
                            envs.datas[0].qvel[3] += pw * ca
                            envs.datas[0].qvel[4] += pw * sa
                        if wf > 0.:
                            envs.set_wrench_push(0, np.array((wf * ca, wf * sa, 0.0)), 10)
                    ja = ctrl.step(envs.states[0, :DIM_PROPRIO], act)
                    steps_sum += 1
                    if envs.step(ja[None], auto_reset = False)[2][0]:
                        fell = True
                        break
                if fell:
                    break
            ok += int(not fell)

        ep_pct, st_pct = round(100. * ok / num_episodes, 1), round(100. * steps_sum / (num_episodes * 450), 1)
        results[name] = dict(surv_eps = ep_pct, surv_steps = st_pct)
        print(f'  [{name:22s}] surv_eps={ok}/{num_episodes} ({ep_pct:5.1f}%) | surv_steps={st_pct:5.1f}%', flush = True)
    return results

if __name__ == '__main__':
    fire.Fire(dict(train = train, eval_transitions = eval_transitions, eval_robustness = eval_robustness))
