# /// script
# requires-python = ">= 3.10"
# dependencies = [
#   "contrastive-rl-pytorch",
#   "supermimic-pytorch",
#   "einops>=0.8.1",
#   "ema-pytorch>=0.8.3",
#   "env-ssl-wrapper>=0.6.8",
#   "fire",
#   "gymnasium",
#   "imageio",
#   "imageio-ffmpeg",
#   "mani-skill==3.0.1",
#   "mean-conc-beta>=0.2.1",
#   "numpy",
#   "pin",
#   "sapien==3.0.3",
#   "torch",
#   "torch-einops-utils>=0.2.8",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# supermimic-pytorch = { path = "../supermimic-pytorch" }
# ///

# pusht-3d (maniskill panda stick) with sgs + supermimic:
# stage 1: dense crl goal-distance bootstrap + low-budget imagination cem (training sparse critic alongside)
# stage 2: seamless switch to pure binary sparse reward supermimic with proximal ema trust region

from __future__ import annotations

import atexit
from collections import deque
import json
import logging
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

if sys.platform == 'darwin' and Path('/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json').exists():
    os.environ.setdefault('VK_ICD_FILENAMES', '/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json')
    os.environ.setdefault('DYLD_LIBRARY_PATH', '/opt/homebrew/lib')

import gymnasium as gym
from gymnasium import spaces
import imageio.v2 as imageio
import numpy as np
from fire import Fire

import torch
from torch import Tensor, arange, as_tensor, cat, from_numpy, is_tensor, nn, ones, stack, tensor, zeros, zeros_like
from torch.nn import LayerNorm, Linear, Module, Sequential, SiLU
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW

from einops import einsum, rearrange, repeat
from ema_pytorch import EMA
from mean_conc_beta import leaky_tanh
from torch_einops_utils import frozen, temp_eval
from torch_einops_utils.shape import default, divisible_by, exists

from contrastive_rl_pytorch import fast_pairwise_euclidean, sample_truncated_geometric
from supermimic_pytorch import (
    Critic,
    SuperMimic,
    WorldModel,
    WorldModelCEM,
    WorldModelTrainer,
    separate_weight_decayable_params
)
from env_ssl_wrapper import SGSSampler

# constants

GOAL_POS = np.array([-0.156, -0.100], dtype = np.float32)
GOAL_YAW = 5. * math.pi / 3.
TEE_Z = 0.021
GOAL_Z = 1e-3
POS_SCALE = 0.4

DEFAULT_QPOS = np.array([0.662, 0.212, 0.086, -2.685, -0.115, 2.898, 1.673], dtype = np.float32)
QPOS_NOISE = 0.02
QPOS_LOW = np.array([-2.880, -1.750, -2.880, -3.065, -2.880,  0.000, -2.880], dtype = np.float32)
QPOS_HIGH = np.array([ 2.880,  1.750,  2.880, -0.080,  2.880,  3.740,  2.880], dtype = np.float32)

ACTION_SCALE = (0.25, 0.25, 0.05)

# smooth physical state: [tee_xy(2)/0.4, sin(yaw), cos(yaw), tee_z(1)/0.4, qpos(7)/pi, tcp_pos(3)/0.4]

DIM_STATE = 15
DIM_GOAL = 4    # [gx / 0.4, gy / 0.4, sin(gyaw), cos(gyaw)] — matches state[..., :4]
DIM_ACTION = 3

# helpers

def l2norm(t: Tensor, eps: float = 1e-8) -> Tensor:
    return F.normalize(t, dim = -1, eps = eps)

def wrap_angle(theta):
    return np.arctan2(np.sin(theta), np.cos(theta))

def lerp(a, b, t):
    return (1. - t) * a + t * b

def lerp_angle(a, b, t):
    return float(wrap_angle(a + t * wrap_angle(b - a)))

def polar(r, phi):
    return np.array([r * math.cos(phi), r * math.sin(phi)], dtype = np.float32)

def quat_to_yaw(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2. * (w * z + x * y), 1. - 2. * (y * y + z * z))

def first_bool(v) -> bool:
    return bool(np.asarray(v).reshape(-1)[0])

def to_float_tensor(arr, device: torch.device) -> Tensor:
    return from_numpy(np.asarray(arr, dtype = np.float32)).to(device)

def get_device(device: str) -> torch.device:
    if device != 'auto':
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def sample_randint_upto(upper: Tensor) -> Tensor:
    return (torch.rand(upper.shape, device = upper.device) * upper.float()).floor().long().clamp(max = upper - 1)

def grad_norm(grads) -> float:
    norms = [g.detach().float().square().sum() for g in grads if exists(g)]
    return float(stack(norms).sum().sqrt().item()) if norms else 0.

def make_adamw(module: Module, lr: float, weight_decay: float = 1e-4) -> AdamW:
    params = [p for p in module.parameters() if p.requires_grad]
    wd_params, no_wd_params = separate_weight_decayable_params(params)
    groups = [
        dict(params = ps, weight_decay = wd)
        for ps, wd in ((wd_params, weight_decay), (no_wd_params, 0.))
        if ps
    ]
    return AdamW(groups, lr = lr)

def append_jsonl(path: Path, row: dict):
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, 'a') as f:
        f.write(json.dumps(row) + '\n')

# pusht-3d state & goal representations

def raw_obs_to_state(obs: np.ndarray) -> np.ndarray:
    raw = np.asarray(obs, dtype = np.float32)
    tee_yaw = quat_to_yaw(raw[..., 27:31])
    return np.concatenate([
        raw[..., 24:26] / POS_SCALE,
        np.stack([np.sin(tee_yaw), np.cos(tee_yaw)], axis = -1),
        raw[..., 26:27] / POS_SCALE,
        raw[..., 0:7] / math.pi,
        raw[..., 14:17] / POS_SCALE
    ], axis = -1).astype(np.float32)

def extract_goal_pusht3d(obs: np.ndarray) -> np.ndarray:
    raw = np.asarray(obs, dtype = np.float32)
    gxy = raw[..., 21:23] / POS_SCALE
    gyaw = raw[..., 31] if raw.shape[-1] >= 32 else np.full_like(gxy[..., 0], GOAL_YAW)
    return np.concatenate([gxy, np.stack([np.sin(gyaw), np.cos(gyaw)], axis = -1)], axis = -1).astype(np.float32)

def config_to_goal_3d(cfg: np.ndarray) -> np.ndarray:
    tx, ty, tyaw = map(float, cfg[:3])
    return np.array([tx / POS_SCALE, ty / POS_SCALE, math.sin(tyaw), math.cos(tyaw)], dtype = np.float32)

# sparse binary pusht-v1 environment (reward = 1. iff terminated on >= 90% goal intersection)

def pose_from_xy_yaw(x: float, y: float, z: float, yaw: float, device: torch.device):
    from mani_skill.utils.structs import Pose
    return Pose.create_from_pq(
        p = tensor([[x, y, z]], dtype = torch.float32, device = device),
        q = tensor([[math.cos(yaw / 2.), 0., 0., math.sin(yaw / 2.)]], dtype = torch.float32, device = device)
    )

def set_goal_pose_3d(raw_env, gx: float, gy: float, gyaw: float):
    device = getattr(raw_env, 'device', torch.device('cpu'))
    raw_env.goal_tee.set_pose(pose_from_xy_yaw(gx, gy, GOAL_Z, gyaw, device))
    raw_env.goal_offset = tensor([gx, gy], dtype = torch.float32, device = device)
    raw_env.goal_z_rot = gyaw

    cg, sg = math.cos(gyaw), math.sin(gyaw)
    trans = torch.eye(3, device = device)
    trans[:2, :2] = tensor([[cg, -sg], [sg, cg]], dtype = torch.float32, device = device)
    trans[0, 2], trans[1, 2] = gx, gy
    raw_env.world_to_goal_trans = torch.linalg.inv(trans)

def apply_reset_state_3d(raw_env, state):
    st = np.asarray(state, dtype = np.float32).reshape(-1)
    tx, ty, tyaw, gx, gy, gyaw = map(float, st[:6])
    device = getattr(raw_env, 'device', torch.device('cpu'))

    raw_env.tee.set_pose(pose_from_xy_yaw(tx, ty, TEE_Z, tyaw, device))
    set_goal_pose_3d(raw_env, gx, gy, gyaw)
    raw_env.agent.reset(rearrange(as_tensor(st[6:13], dtype = torch.float32, device = device), 'd -> 1 d'))

def install_reset_state_3d(raw_env):
    raw_env = getattr(raw_env, 'unwrapped', raw_env)
    if getattr(raw_env, '_sgs_reset_state_installed', False):
        return raw_env

    orig_init = raw_env._initialize_episode

    def patched(env_idx, options):
        orig_init(env_idx, options)
        state = (options or {}).get('reset_to_state')
        if exists(state):
            apply_reset_state_3d(raw_env, state[0] if isinstance(state, (list, tuple)) else state)

    raw_env._initialize_episode = patched
    raw_env._sgs_reset_state_installed = True
    return raw_env

class PushT3DEnv(gym.Env):
    def __init__(self, max_steps: int = 240, seed: int = 0, render_mode: str | None = None, action_scale = ACTION_SCALE):
        super().__init__()
        import mani_skill.envs  # noqa: F401
        logging.getLogger('mani_skill').setLevel(logging.ERROR)

        self.raw = gym.make(
            'PushT-v1',
            obs_mode = 'state',
            num_envs = 1,
            control_mode = 'pd_ee_delta_pos',
            sim_backend = 'physx_cpu',
            max_episode_steps = max_steps,
            render_mode = render_mode
        )

        u = install_reset_state_3d(self.raw.unwrapped)
        u.compute_dense_reward = lambda obs, action, info: zeros(1, device = u.device)
        orig_pseudo = u.pseudo_render_intersection

        def fast_pseudo_render_intersection():
            d_xy = torch.norm(u.tee.pose.p[:, :2] - u.goal_tee.pose.p[:, :2], dim = -1)
            return zeros_like(d_xy) if bool((d_xy > 0.06).all()) else orig_pseudo()

        u.pseudo_render_intersection = fast_pseudo_render_intersection

        self.seed_val = int(seed)
        self._step_idx = 0
        self.action_scale = np.asarray(action_scale, dtype = np.float32)
        self.observation_space = spaces.Box(low = -np.inf, high = np.inf, shape = (32,), dtype = np.float32)
        self.action_space = spaces.Box(low = -1., high = 1., shape = (3,), dtype = np.float32)

    def _pack_obs(self, obs) -> np.ndarray:
        if is_tensor(obs):
            obs = obs.detach().cpu().numpy()
        flat = np.asarray(obs, dtype = np.float32).reshape(-1)
        goal_yaw = np.float32(getattr(self.raw.unwrapped, 'goal_z_rot', GOAL_YAW))
        return np.append(flat[:31], goal_yaw).astype(np.float32)

    def _overlap_proxy(self, obs32: np.ndarray) -> float:
        d_pos = float(np.linalg.norm(obs32[24:26] - obs32[21:23]))
        d_yaw = abs(float(wrap_angle(quat_to_yaw(obs32[27:31]) - obs32[31])))
        return float(np.exp(-4.5 * d_pos - 0.6 * d_yaw))

    def reset(self, seed = None, options = None):
        self._step_idx += 1
        obs, _ = self.raw.reset(seed = int(default(seed, self.seed_val + self._step_idx)), options = options)
        obs32 = self._pack_obs(obs)
        return obs32, dict(coverage = self._overlap_proxy(obs32), success = False, is_success = False)

    def step(self, action):
        scaled_act = np.clip(np.asarray(action, dtype = np.float32), -1., 1.) * self.action_scale
        obs, _, term, trunc, info = self.raw.step(scaled_act)
        obs32 = self._pack_obs(obs)

        succ = first_bool(info.get('success', False))
        terminated = first_bool(term) or succ
        truncated = first_bool(trunc)
        cov = 1. if succ else self._overlap_proxy(obs32)

        return obs32, float(terminated), terminated, truncated, dict(coverage = cov, success = terminated, is_success = terminated)

    def render(self):
        frame = self.raw.render()
        if is_tensor(frame):
            frame = frame.detach().cpu().numpy()
        return np.asarray(frame[0] if frame.ndim == 4 else frame, dtype = np.uint8).copy()

    def close(self):
        self.raw.close()

def make_pusht3d(max_steps: int = 240, seed: int = 0, render_mode: str | None = None, action_scale = ACTION_SCALE):
    env = PushT3DEnv(max_steps = max_steps, seed = seed, render_mode = render_mode, action_scale = action_scale)
    env.reset(seed = seed)
    return env

# se(2) 220-rung sgs curriculum
#
# each rung is a 13d reset state or callable fn(rng, idx, step):
#   [tee_x, tee_y, tee_yaw, goal_x, goal_y, goal_yaw, qpos(7)]
#   (step == 0 is deterministic held-out evaluation; step > 0 is training)

EASY_RING_STATES = np.array([
    [-0.1231, -0.1587, -1.0472, -0.1329, -0.1413, -1.0472, -0.4307,  0.6026, -0.0261, -1.9500,  0.0497, 2.5721,  0.2278],
    [-0.0974, -0.1342, -1.0472, -0.1147, -0.1241, -1.0472, -0.3063,  0.6966, -0.0021, -1.7738,  0.0170, 2.4921,  0.4001],
    [-0.2263, -0.0480, -1.0472, -0.2102, -0.0599, -1.0472,  0.1426,  0.0516, -0.0129, -2.9708, -0.0044, 3.0459,  0.8556],
    [-0.2074, -0.0698, -1.0472, -0.1901, -0.0799, -1.0472,  0.1435, -0.0065, -0.1393, -3.0680,  0.0184, 3.0892,  0.7071],
    [-0.1963, -0.0890, -1.0472, -0.1770, -0.0942, -1.0472,  0.1188, -0.0343, -0.3485, -3.0680, -0.1261, 3.1060,  0.6177],
    [-0.1572, -0.0312, -1.0472, -0.1569, -0.0512, -1.0472,  0.1631,  0.3055,  0.0441, -2.5072, -0.0534, 2.8354,  0.9771],
    [-0.1197, -0.0381, -1.0472, -0.1298, -0.0554, -1.0472,  0.0860,  0.4802,  0.0411, -2.1811, -0.0451, 2.6841,  0.8839],
    [-0.1899, -0.0393, -1.0472, -0.1802, -0.0567, -1.0472,  0.1690,  0.1286,  0.0251, -2.8325, -0.0371, 2.9843,  0.9519],
    [-0.2119, -0.1009, -1.0472, -0.1919, -0.1006, -1.0472,  0.1515, -0.0239, -0.5431, -3.0680, -0.0340, 3.0950,  0.3637],
    [-0.2174, -0.1347, -1.0472, -0.2000, -0.1248, -1.0472, -0.1714,  0.1110, -0.3601, -2.8715,  0.3447, 2.9856, -0.1481],
    [-0.1926, -0.1607, -1.0472, -0.1823, -0.1436, -1.0472, -0.4925,  0.2769, -0.1335, -2.5606,  0.1797, 2.8487, -0.0709],
    [-0.1574, -0.1685, -1.0472, -0.1570, -0.1485, -1.0472, -0.5124,  0.4521, -0.0624, -2.2325,  0.0973, 2.7007,  0.0655],
    [-0.1215, -0.0990, -1.0472, -0.1415, -0.0996, -1.0472, -0.1666,  0.7047,  0.0160, -1.7591, -0.0079, 2.4866,  0.5731],
], dtype = np.float32)

EASY_RING_ANGLES = np.array([300., 330., 135., 150., 165., 90., 60., 120., 180., 210., 240., 270., 0.], dtype = np.float32)

FRONTIER_RING_STATES = np.array([
    [-0.0129, -0.0979,  0.5236, -0.1560, -0.1000, -1.0472, -0.1500,  0.9356,  0.0194, -1.3264, -0.0138, 2.2848,  0.5916],  #   0 deg
    [ 0.0143, -0.0024,  0.5236, -0.1560, -0.1000, -1.0472,  0.0383,  0.8524,  0.0384, -1.4829, -0.0403, 2.3581,  0.8128],  #  30 deg
    [-0.0550,  0.0704,  0.5236, -0.1560, -0.1000, -1.0472,  0.2033,  0.6187,  0.0545, -1.9219, -0.0648, 2.5622,  1.0226],  #  60 deg
    [-0.1539,  0.0959, -2.6180, -0.1560, -0.1000, -1.0472,  0.3367,  0.3617,  0.0653, -2.4028, -0.0870, 2.7849,  1.2002],  #  90 deg
    [-0.2522,  0.0693, -2.6180, -0.1560, -0.1000, -1.0472,  0.4066,  0.0981,  0.0515, -2.8863, -0.1007, 3.0054,  1.2788],  # 120 deg
    [-0.2210, -0.0625, -2.6180, -0.1560, -0.1000, -1.0472,  0.0734, -0.0061, -0.0567, -3.0668,  0.0223, 3.0884,  0.7175],  # 150 deg
    [-0.2280, -0.1000,  0.5236, -0.1560, -0.1000, -1.0472,  0.0165,  0.0053, -0.3417, -3.0492,  0.1644, 3.0738,  0.2290],  # 180 deg
    [-0.2210, -0.1375, -2.6180, -0.1560, -0.1000, -1.0472, -0.1733,  0.1103, -0.3609, -2.8725,  0.3449, 2.9859, -0.1510],  # 210 deg
    [-0.2574, -0.2692, -2.6180, -0.1560, -0.1000, -1.0472, -0.4861,  0.3378, -0.3263, -2.4727,  0.3661, 2.7873, -0.4172],  # 240 deg
    [-0.1596, -0.2934, -2.6180, -0.1560, -0.1000, -1.0472, -0.6313,  0.5771, -0.0870, -1.9995,  0.1221, 2.5881, -0.0860],  # 270 deg
    [-0.0626, -0.2662,  0.5236, -0.1560, -0.1000, -1.0472, -0.5101,  0.8156, -0.0316, -1.5504,  0.0532, 2.3842,  0.1514],  # 300 deg
    [ 0.0097, -0.1965, -2.6180, -0.1560, -0.1000, -1.0472, -0.3360,  0.9953, -0.0015, -1.2143,  0.0138, 2.2310,  0.3763],  # 330 deg
], dtype = np.float32)

OUTER_SAFE_RING_INDICES = (0, 1, 2, 3, 4, 8, 9, 10, 11)
ANCHOR_FRONTIER_INDICES = (0, 1, 2, 3, 4, 7)
PHI_DEFAULT_RAY = math.atan2(0.284 - float(GOAL_POS[1]), -0.321 - float(GOAL_POS[0]))

NUM_EASY = len(EASY_RING_STATES)
NUM_FRONTIER = len(ANCHOR_FRONTIER_INDICES)
FOOTHOLD_SIZE = 20
LADDER_SIZE = 180
NATIVE_BANK_SIZE = 40
NUM_HELDOUT_TIERS = 24
NUM_HELDOUT_NATIVE = 16
NUM_HELDOUT_NATIVE_64 = 64

def pick_index(rng, n, idx, is_eval):
    return (int(idx) % n) if is_eval else int(rng.integers(n))

def choose_sign(rng, idx = 0, is_eval = False):
    even = divisible_by(int(idx), 2) if is_eval else (int(rng.integers(2)) == 0)
    return 1. if even else -1.

def split_difficulty(w, split = 0.84):
    w = float(np.clip(w, 0., 1.))
    return min(1., w / split), max(0., (w - split) / max(1. - split, 1e-6))

def qpos_noise(rng, std = QPOS_NOISE):
    return rng.normal(0., float(std), size = 7).astype(np.float32)

def table_safe_qpos_noise(rng, std):
    noise = qpos_noise(rng, std)
    noise[1] = min(0., float(noise[1]))  # prevent downward shoulder pitch into table
    return noise

def make_state(tee, goal, tee_yaw, goal_yaw, qpos):
    q = np.clip(np.asarray(qpos, dtype = np.float32).reshape(7), QPOS_LOW, QPOS_HIGH)
    return np.concatenate([
        np.asarray(tee, dtype = np.float32).reshape(2),
        [float(wrap_angle(tee_yaw))],
        np.asarray(goal, dtype = np.float32).reshape(2),
        [float(wrap_angle(goal_yaw))],
        q
    ]).astype(np.float32)

def nearest_easy_idx(angle_deg):
    return int(np.abs((EASY_RING_ANGLES - angle_deg + 180.) % 360. - 180.).argmin())

def lerp_waypoints(pts, alpha):
    alpha = float(np.clip(alpha, 0., 1.))
    if alpha <= 0. or len(pts) <= 1:
        return np.asarray(pts[0], dtype = np.float32)
    if alpha >= 1.:
        return np.asarray(pts[-1], dtype = np.float32)
    scaled = alpha * (len(pts) - 1)
    seg = min(int(scaled), len(pts) - 2)
    return np.asarray(lerp(pts[seg], pts[seg + 1], scaled - seg), dtype = np.float32)

def retract_ring_qpos(q_ring, k, alpha):
    f = FRONTIER_RING_STATES[:, 6:13]
    if k in (5, 6):
        pts = [q_ring, f[4], DEFAULT_QPOS]
    elif k in (7, 8, 9):
        pts = [q_ring, f[10], f[0], DEFAULT_QPOS]
    elif k in (10, 11):
        pts = [q_ring, f[0], DEFAULT_QPOS]
    else:
        pts = [q_ring, DEFAULT_QPOS]
    return lerp_waypoints(pts, alpha)

def ring_sector_pose(k, angle_deg, goal_blend, rng, pos_noise = 0.002):
    e_base = EASY_RING_STATES[nearest_easy_idx(angle_deg)]
    f_base = FRONTIER_RING_STATES[k]
    b = float(np.clip(goal_blend, 0., 1.))
    goal = np.asarray(lerp(e_base[3:5], GOAL_POS, b), dtype = np.float32) + rng.normal(0., pos_noise, size = 2).astype(np.float32)
    return e_base, f_base, goal, lerp_angle(float(e_base[5]), GOAL_YAW, b)

def ring_sector_qpos(k, e_base, f_base, rad_blend, lat_blend = 0., retract = 0., adj_sign = 1):
    rb = float(np.clip(rad_blend, 0., 1.))
    q = lerp(e_base[6:13], f_base[6:13], rb)
    if lat_blend > 0.:
        k_adj = (k + adj_sign) % 12
        q_adj = lerp(EASY_RING_STATES[nearest_easy_idx(30. * k_adj), 6:13], FRONTIER_RING_STATES[k_adj, 6:13], rb)
        q = lerp(q, q_adj, lat_blend)
    return retract_ring_qpos(q, 4 if k in (5, 6) else k, retract) if retract > 0. else q

def sample_exploration_qpos(rng):
    u_draw = float(rng.uniform(0., 1.))
    if u_draw < 0.35:
        q_base = DEFAULT_QPOS
    elif u_draw < 0.65:
        q_base = FRONTIER_RING_STATES[int(rng.integers(12)), 6:13]
    else:
        q_base = EASY_RING_STATES[int(rng.integers(NUM_EASY)), 6:13]
    return np.clip(q_base + table_safe_qpos_noise(rng, QPOS_NOISE), QPOS_LOW, QPOS_HIGH)

def native_config(rng, idx = 0, step = 0):
    tee = GOAL_POS + np.array([rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.20)], dtype = np.float32)
    tee_yaw = rng.uniform(-math.pi, math.pi)
    return make_state(tee, GOAL_POS, tee_yaw, GOAL_YAW, DEFAULT_QPOS + qpos_noise(rng))

def ring_config(idx):
    base = EASY_RING_STATES[int(idx) % NUM_EASY]
    delta = base[3:5] - base[:2]
    base_push = float(np.linalg.norm(delta))
    direction = delta / (base_push + 1e-8)

    def fn(rng, i = 0, step = 0):
        tee = base[:2] + rng.normal(0., 0.004, size = 2)
        push_dist = max(base_push + float(rng.normal(0., 0.002)), 0.005)
        goal = tee + push_dist * direction + rng.normal(0., 0.001, size = 2)
        qpos = base[6:13] + table_safe_qpos_noise(rng, 0.005)
        return make_state(tee, goal, float(base[2] + rng.normal(0., 0.03)), float(base[5] + rng.normal(0., 0.02)), qpos)

    return fn

def precision_dock_track(w):
    w = float(np.clip(w, 0., 1.))

    def fn(rng, idx = 0, step = 0):
        is_eval = (int(step) == 0)
        ww = float(np.clip(w + rng.normal(0., 0.03), 0., 1.))
        k = OUTER_SAFE_RING_INDICES[pick_index(rng, len(OUTER_SAFE_RING_INDICES), idx, is_eval)]
        angle_deg = 30. * k + float(rng.uniform(-12., 12.))

        e_base, f_base, goal, goal_yaw = ring_sector_pose(k, angle_deg, 0.40 + 0.60 * ww, rng)
        r = float(rng.uniform(0.005, 0.016 + 0.012 * ww))
        dyaw = choose_sign(rng, idx, is_eval) * float(rng.uniform(0.04 + 0.12 * ww, 0.15 + 0.65 * ww))
        q_base = lerp(e_base[6:13], f_base[6:13], float(np.clip(0.15 + 0.63 * (abs(dyaw) / 0.85), 0.15, 0.78)))
        return make_state(
            goal + polar(r, math.radians(angle_deg)),
            goal, goal_yaw + dyaw, goal_yaw,
            q_base + table_safe_qpos_noise(rng, 0.005)
        )

    return fn

def frontier_translation_track(w):
    w = float(np.clip(w, 0., 1.))

    def fn(rng, idx = 0, step = 0):
        is_eval = (int(step) == 0)
        k = pick_index(rng, 12, idx, is_eval)
        u, over = split_difficulty(float(np.clip(w + rng.normal(0., 0.015), 0., 1.)), split = 0.82)

        ang_spread = 10. * (1. - 0.85 * u) + 12. * over
        angle_deg = 30. * k + float(rng.uniform(-ang_spread, ang_spread))
        e_base, f_base, goal, goal_yaw = ring_sector_pose(k, angle_deg, 1.5 * u, rng, pos_noise = 0.002 * (1. - 0.7 * u))

        f_r = float(np.linalg.norm(f_base[:2] - f_base[3:5]))
        f_dyaw = float(wrap_angle(float(f_base[2]) - float(f_base[5])))
        canon_sign = 1. if f_dyaw >= 0. else -1.
        flip_sign = (over > 0.) and (((int(idx) % 5) == 4) if is_eval else (float(rng.uniform(0., 1.)) < 0.45 * over))
        sign = -canon_sign if flip_sign else canon_sign

        if over <= 0.:
            dy_c = abs(f_dyaw) * (u ** 1.25)
            dy_h = abs(f_dyaw) * 0.18 * (1. - 0.78 * u)
            dyaw = sign * float(rng.uniform(max(0., dy_c - dy_h), dy_c + dy_h)) if u > 0.02 else float(rng.normal(0., 0.03))
            lat_blend = 0.12 * math.sin(math.pi * u) * float(rng.uniform(0., 1.)) if (0.15 < u < 0.95 and not is_eval) else 0.
        else:
            dyaw = sign * float(rng.uniform(0.70 * abs(f_dyaw), abs(f_dyaw) + 0.72 * over))
            lat_blend = 0.16 * over * float(rng.uniform(0.3, 1.))

        dev_yaw = abs(float(wrap_angle(dyaw - f_dyaw)))
        margin = 0.030 * min(1., dev_yaw / 0.70) + 0.030 * lat_blend
        r = float(np.clip(0.018 + (f_r - 0.018) * (u ** 1.35) + rng.normal(0., 0.002), 0.015, max(0.020, f_r - margin)))
        rad_blend = max(u ** 1.15, (r + margin - 0.018) / max(f_r - 0.018, 0.04))

        q_base = ring_sector_qpos(k, e_base, f_base, rad_blend, lat_blend, retract = 0.12 * over, adj_sign = int(choose_sign(rng, idx, is_eval)))
        return make_state(
            goal + polar(r, math.radians(angle_deg)),
            goal, goal_yaw + dyaw, goal_yaw,
            q_base + table_safe_qpos_noise(rng, 0.004 + 0.008 * over)
        )

    return fn

def lever_rotation_track(w):
    w = float(np.clip(w, 0., 1.))

    def fn(rng, idx = 0, step = 0):
        is_eval = (int(step) == 0)
        mode = pick_index(rng, 3, idx, is_eval)
        u, over = split_difficulty(float(np.clip(w + rng.normal(0., 0.02), 0., 1.)), split = 0.84)
        max_dyaw = 0.16 + (math.pi - 0.16) * (u ** 1.35)
        dyaw = choose_sign(rng, int(idx) // 3, is_eval) * float(rng.uniform((0.24 + 0.43 * over) * max_dyaw, max_dyaw))

        if mode == 0:
            k = OUTER_SAFE_RING_INDICES[pick_index(rng, len(OUTER_SAFE_RING_INDICES), int(idx) // 3, is_eval)]
            angle_deg = 30. * k + float(rng.uniform(-15., 15.))
            e_base, f_base, goal, goal_yaw = ring_sector_pose(k, angle_deg, 0.55 + 1.2 * u, rng, pos_noise = 0.0015)
            r = float(rng.uniform(0.002, 0.015 + 0.015 * u + 0.006 * over))
            phi = math.radians(angle_deg) if u < 0.20 else float(rng.uniform(-math.pi, math.pi))
            q_base = lerp(e_base[6:13], f_base[6:13], float(np.clip(0.68 + 0.22 * (abs(dyaw) / math.pi) + 0.06 * over, 0.68, 0.94)))
            return make_state(
                goal + polar(r, phi),
                goal, goal_yaw + dyaw, goal_yaw,
                q_base + table_safe_qpos_noise(rng, 0.005 + 0.007 * over)
            )

        if mode == 1:
            r = float(rng.uniform(0.003, 0.018 + 0.024 * u + 0.014 * over))
            phi = float(PHI_DEFAULT_RAY + rng.uniform(-0.8, 0.8)) if u < 0.25 else float(rng.uniform(-math.pi, math.pi))
            alpha_def = float(np.clip(0.45 + 1.30 * u, 0.45, 1.))
            q_base = retract_ring_qpos(FRONTIER_RING_STATES[4, 6:13], 4, alpha_def)
            noise_std = (QPOS_NOISE + 0.018 * over) if alpha_def >= 0.999 else lerp(0.008, QPOS_NOISE, alpha_def)
            return make_state(GOAL_POS + polar(r, phi), GOAL_POS, GOAL_YAW + dyaw, GOAL_YAW, q_base + qpos_noise(rng, noise_std))

        k = pick_index(rng, 12, idx, is_eval)
        angle_deg = 30. * k + float(rng.uniform(-14. - 4. * over, 14. + 4. * over))
        e_base, f_base, goal, goal_yaw = ring_sector_pose(k, angle_deg, 0.35 + 1.4 * u, rng)
        f_r = float(np.linalg.norm(f_base[:2] - f_base[3:5]))
        lat_blend = float(rng.uniform(0.08, 0.32 + 0.08 * over)) * min(1., abs(dyaw) / 0.8)
        margin = 0.032 * min(1., abs(dyaw) / 0.90) + 0.032 * lat_blend
        r_hi = max(0.024, min(f_r - margin, 0.026 + (0.76 + 0.10 * over) * (f_r - 0.022) * (u ** 1.10)))
        r = float(rng.uniform(max(0.016, (0.28 + 0.25 * over) * r_hi), r_hi))
        rad_blend = max(0.38 + 0.58 * u, (r + margin - 0.016) / max(f_r - 0.016, 0.04))
        retract = 0.12 * max(0., (abs(dyaw) - 1.1) / (math.pi - 1.1)) + 0.10 * lat_blend
        q_base = ring_sector_qpos(k, e_base, f_base, rad_blend, lat_blend, retract, adj_sign = int(choose_sign(rng, idx, is_eval)))
        return make_state(
            goal + polar(r, math.radians(angle_deg)),
            goal, goal_yaw + dyaw, goal_yaw,
            q_base + table_safe_qpos_noise(rng, 0.005 + 0.006 * over)
        )

    return fn

def circumnav_reach_track(w):
    w = float(np.clip(w, 0., 1.))

    def fn(rng, idx = 0, step = 0):
        is_eval = (int(step) == 0)
        ww = float(np.clip(w + rng.normal(0., 0.02), 0., 1.))
        alpha_def = float(np.clip(0.35 + 2.70 * ww, 0.35, 1.))
        u = float(np.clip((ww - 0.24) / 0.58, 0., 1.))
        over = float(np.clip((ww - 0.82) / 0.18, 0., 1.))

        az_lo = math.radians(75. * u + 35. * over)
        az_hi = math.radians(min(180., 24. + 60. * min(1., ww / 0.24) + 96. * (u ** 0.85)))
        r_lo = 0.015 + 0.027 * u + 0.020 * over
        r_hi = 0.021 + 0.015 * min(1., ww / 0.24) + 0.098 * (u ** 1.15) + 0.036 * over
        max_dyaw = 0.09 + 0.19 * min(1., ww / 0.24) + 2.24 * (u ** 1.35) + (math.pi - 2.52) * over

        phi = PHI_DEFAULT_RAY + choose_sign(rng, idx, is_eval) * float(rng.uniform(az_lo, az_hi))
        tee = np.clip(
            GOAL_POS + polar(float(rng.uniform(r_lo, r_hi)), phi),
            GOAL_POS + np.array([-0.10 - 0.018 * over, -0.10 - 0.035 * over], dtype = np.float32),
            GOAL_POS + np.array([+0.10 + 0.030 * over, +0.195], dtype = np.float32)
        )
        dyaw = choose_sign(rng, int(idx) // 2, is_eval) * float(rng.uniform(0.85 * over, max_dyaw))

        if alpha_def >= 0.999:
            q_base, noise_std = DEFAULT_QPOS, QPOS_NOISE + 0.018 * over
        else:
            k = round((math.degrees(phi) % 360.) / 30.) % 12
            k_safe = 4 if k in (5, 6) else k
            q_base = retract_ring_qpos(FRONTIER_RING_STATES[k_safe, 6:13], k_safe, alpha_def)
            noise_std = lerp(0.006, QPOS_NOISE, alpha_def)

        return make_state(tee, GOAL_POS, GOAL_YAW + dyaw, GOAL_YAW, q_base + qpos_noise(rng, noise_std))

    return fn

def native_bridge_track(w):
    w = float(np.clip(w, 0., 1.))
    f4 = FRONTIER_RING_STATES[4, 6:13]

    def fn(rng, idx = 0, step = 0):
        ww = float(np.clip(w + rng.normal(0., 0.02), 0., 1.))
        s = ww ** 1.20
        tee = GOAL_POS + np.array([
            rng.uniform(lerp(-0.065, -0.100, s), lerp(0.005, 0.100, s)),
            rng.uniform(lerp(-0.005, -0.100, s), lerp(0.105, 0.200, s))
        ], dtype = np.float32)
        dyaw = choose_sign(rng) * float(rng.uniform(0., 0.16 + (math.pi - 0.16) * (ww ** 1.35)))
        q_base = lerp(f4, DEFAULT_QPOS, 0.45 + 0.55 * (ww / 0.18)) if ww < 0.18 else DEFAULT_QPOS
        noise_std = lerp(0.010, QPOS_NOISE, ww / 0.18) if ww < 0.18 else QPOS_NOISE
        return make_state(tee, GOAL_POS, GOAL_YAW + dyaw, GOAL_YAW, q_base + qpos_noise(rng, noise_std))

    return fn

def beyond_native_track(w):
    w = float(np.clip(w, 0., 1.))

    def fn(rng, idx = 0, step = 0):
        wb = float(np.clip(w + rng.normal(0., 0.02), 0., 1.))
        dx_lo, dx_hi = -0.100 - 0.018 * wb, 0.100 + 0.035 * wb
        dy_lo, dy_hi = -0.100 - 0.035 * wb, 0.195

        cur_dx_lo, cur_dy_hi = dx_lo, dy_hi
        if rng.uniform(0., 1.) < 0.50 * wb:
            if int(rng.integers(2)) == 0:
                cur_dx_lo = -0.015
            else:
                cur_dy_hi = 0.015

        dx, dy = float(rng.uniform(cur_dx_lo, dx_hi)), float(rng.uniform(dy_lo, cur_dy_hi))
        offset = np.array([dx, dy], dtype = np.float32)

        cur_r, min_r = float(np.linalg.norm(offset)), 0.045 * wb
        if cur_r < min_r:
            phi = float(rng.uniform(-math.pi, math.pi)) if cur_r < 1e-5 else math.atan2(dy, dx)
            offset = np.clip(polar(min_r, phi), [dx_lo, dy_lo], [dx_hi, dy_hi])

        dyaw = choose_sign(rng) * float(rng.uniform(1.25 * wb, math.pi))
        return make_state(GOAL_POS + offset, GOAL_POS, GOAL_YAW + dyaw, GOAL_YAW, DEFAULT_QPOS + qpos_noise(rng, QPOS_NOISE + 0.022 * wb))

    return fn

SKILL_TRACKS = (
    frontier_translation_track,
    lever_rotation_track,
    circumnav_reach_track
)

def build_anchor_configs():
    rng = np.random.default_rng(10_203)
    easy = [ring_config(i)(rng, i) for i in range(NUM_EASY)]
    frontier = [FRONTIER_RING_STATES[ANCHOR_FRONTIER_INDICES[j % len(ANCHOR_FRONTIER_INDICES)]].copy() for j in range(NUM_FRONTIER)]
    return [*easy, *frontier]

def build_curriculum_configs():
    foothold_cfgs = [ring_config(i) for i in range(NUM_EASY)]
    num_prec = max(0, min(LADDER_SIZE, FOOTHOLD_SIZE) - len(foothold_cfgs))
    prec_cfgs = [precision_dock_track((i + 1) / max(num_prec, 1)) for i in range(num_prec)]

    n_interleaved = max(0, LADDER_SIZE - len(foothold_cfgs) - len(prec_cfgs))
    n_tracks = len(SKILL_TRACKS)
    n_levels = max(1, math.ceil(n_interleaved / max(n_tracks, 1)))
    ladder_cfgs = [
        SKILL_TRACKS[j % n_tracks](((j // n_tracks + 1) / n_levels) ** 1.05)
        for j in range(n_interleaved)
    ]

    num_bridge = round(NATIVE_BANK_SIZE * 0.45)
    num_pure = round(NATIVE_BANK_SIZE * 0.20)
    num_beyond = max(0, NATIVE_BANK_SIZE - num_bridge - num_pure)
    native_cfgs = [
        *[native_bridge_track((j + 1) / max(num_bridge, 1)) for j in range(num_bridge)],
        *([native_config] * num_pure),
        *[beyond_native_track((j + 1) / max(num_beyond, 1)) for j in range(num_beyond)]
    ]

    return [*foothold_cfgs, *prec_cfgs, *ladder_cfgs, *native_cfgs]

def materialize_config(c, rng, idx = 0, step = 0):
    return c(rng, idx, step) if callable(c) else np.asarray(c, dtype = np.float32).copy()

def contiguous_frontier_index(p_sub: Tensor, c_sub: Tensor, threshold = 0.22, min_count = 2, kernel = 5, max_gap = 3, fallback = 1):
    n = len(p_sub)
    if n == 0:
        return 0

    p = torch.nan_to_num(p_sub.float(), nan = 0.)
    c = torch.nan_to_num(c_sub.float(), nan = 0.)
    half = max(1, kernel // 2)
    win = 2 * half + 1

    w_c = c.clamp(0., 24.)
    tot_c = F.pad(w_c, (half, half)).unfold(0, win, 1).sum(dim = -1)
    sm_p = F.pad(w_c * p, (half, half)).unfold(0, win, 1).sum(dim = -1) / tot_c.clamp(min = 1e-8)
    sm_p = torch.where(tot_c > 0., sm_p, zeros_like(sm_p))

    visited = (c >= min_count) | ((c >= 1.) & (tot_c >= 2. * min_count))
    best_k, gap = -1, 0

    for i, ok in enumerate((visited & (sm_p >= threshold)).tolist()):
        if ok:
            best_k, gap = i, 0
        else:
            gap += 1
            if gap > max_gap:
                break

    return best_k if best_k >= 0 else min(max(fallback, 0), n - 1)

def _track_weights(p_sub: Tensor, c_sub: Tensor, target = 0.40, kappa = 4., eps = 1e-4, unvisited_weight = 0.35, fallback = 1, retain_floor = 0.16):
    p_sub = torch.nan_to_num(p_sub, nan = 0.)
    n = len(p_sub)
    if n == 0:
        return p_sub, 0

    k_sub = contiguous_frontier_index(p_sub, c_sub, fallback = min(fallback, n - 1))
    idx = arange(n, device = p_sub.device, dtype = p_sub.dtype)
    kf = float(k_sub)

    bell = torch.where(
        c_sub >= 1.,
        torch.exp(-kappa * (p_sub - target) ** 2) + eps,
        torch.full_like(p_sub, unvisited_weight)
    )
    probe_decay = torch.rsqrt(1. + c_sub.clamp(min = 0.) / 5.)
    frontier_env = (
        torch.exp(-0.5 * ((idx - kf) / 3.4) ** 2)
        + 0.55 * torch.exp(-0.5 * ((idx - (kf + 2.4)) / 2.1) ** 2) * probe_decay
    )

    retain_decay = torch.exp(-(kf - idx).clamp(min = 0.) / 15.).clamp(min = retain_floor)
    retain = (idx <= kf).to(p_sub.dtype) * (0.14 + 0.45 * (0.88 - p_sub).clamp(min = 0.04)) * retain_decay
    w = (bell * frontier_env + retain) * torch.exp(-(idx - (kf + 5.)).clamp(min = 0.) / 2.)
    return w / w.sum().clamp(min = 1e-8), k_sub

def compute_frontier_k(p: Tensor, counts: Tensor, threshold = 0.22, min_count = 2, kernel = 5, fallback = 4):
    p = torch.nan_to_num(p, nan = 0.)
    n_total, n_main = len(p), min(len(p), LADDER_SIZE)
    n_foot = min(FOOTHOLD_SIZE, n_main)
    k_a = contiguous_frontier_index(p[:n_foot], counts[:n_foot], threshold, min_count, kernel = 3, max_gap = 2, fallback = fallback)

    num_tracks = len(SKILL_TRACKS)
    slices = [arange(n_foot + t, n_main, num_tracks, device = p.device) for t in range(num_tracks)]
    track_ks = [contiguous_frontier_index(p[idx], counts[idx], threshold, min_count, kernel, max_gap = 3, fallback = 0) for idx in slices]

    if not bool((counts[n_foot:n_main] >= min_count).any()) or max(track_ks) == 0:
        return k_a

    progs = [float(k_t) / max(len(idx) - 1, 1) for k_t, idx in zip(track_ks, slices)]
    prog_mean, prog_min = sum(progs) / len(progs), min(progs)

    if n_total > n_main and prog_min >= 0.65 and prog_mean >= 0.72:
        k_d = contiguous_frontier_index(p[n_main:], counts[n_main:], threshold, min_count, kernel, max_gap = 3, fallback = 0)
        if float(counts[n_main + k_d].item()) >= min_count:
            return n_main + k_d

    return max(n_foot, min(n_main - 1, n_foot + round(min(prog_mean, prog_min + 0.24) * (n_main - 1 - n_foot))))

def curriculum_score_fn(p: Tensor, counts: Tensor, target = 0.40, kappa = 4., eps = 1e-4, unvisited_weight = 0.35):
    p = torch.nan_to_num(p, nan = 0.)
    n_total, n_main = len(p), min(len(p), LADDER_SIZE)
    n_foot = min(FOOTHOLD_SIZE, n_main)
    out = zeros_like(p)

    # stage 1: footholds (0..12) -> precision docking (13..19), decaying from 84% at cold start to 8% at mastery

    p_a, c_a = p[:n_foot], counts[:n_foot]
    w_a, _ = _track_weights(p_a, c_a, target, kappa, eps, unvisited_weight, fallback = 2, retain_floor = 0.25)
    easy_rate = float(torch.where(c_a[:NUM_EASY] > 0, p_a[:NUM_EASY], zeros_like(p_a[:NUM_EASY])).mean().item())
    foot_rate = float(torch.where(c_a > 0, p_a, zeros_like(p_a)).mean().item())
    gate = float(np.clip((0.65 * easy_rate + 0.35 * foot_rate) / 0.45, 0., 1.))
    share_a = float(np.clip(0.84 - 0.76 * (gate ** 1.15), 0.08, 0.84))

    # stage 2: interleaved se(2) skill tracks with automatic lag-weighting

    num_tracks = len(SKILL_TRACKS)
    slices = [arange(n_foot + t, n_main, num_tracks, device = p.device) for t in range(num_tracks)]
    track_wk = [_track_weights(p[idx], counts[idx], target, kappa, eps, unvisited_weight, fallback = 0) for idx in slices]
    progs = [float(k_t) / max(len(idx) - 1, 1) for (_, k_t), idx in zip(track_wk, slices)]
    prog_mean = sum(progs) / len(progs)
    gains = [1. + 0.85 * (max(progs) - pr) for pr in progs]

    # stage 3 (2% -> 56%): native bridge -> pure native -> beyond native

    p_d, c_d = p[n_main:], counts[n_main:]
    w_d, k_d = _track_weights(p_d, c_d, target, kappa, eps, unvisited_weight, fallback = 0, retain_floor = 0.30)
    br_end = round(len(p_d) * 0.45)

    if len(p_d) > br_end:
        w_tail = zeros_like(p_d)
        w_tail[br_end:] = torch.where(
            c_d[br_end:] >= 1.,
            (0.88 - p_d[br_end:]).clamp(min = 0.12),
            torch.full_like(p_d[br_end:], unvisited_weight)
        )
        w_d = 0.72 * w_d + 0.28 * (w_tail / w_tail.sum().clamp(min = 1e-8))

    share_d = float(np.clip(0.02 + 0.12 * gate + 0.26 * prog_mean + 0.18 * (k_d / max(len(p_d) - 1, 1)), 0.02, 0.56))
    share_d = min(share_d, max(0., 0.90 - share_a))

    out[:n_foot] = share_a * w_a
    out[n_main:] = share_d * (w_d / w_d.sum().clamp(min = 1e-8))

    rem, gain_sum = max(1. - share_a - share_d, 0.05), sum(gains)
    for idx, (w_t, _), g in zip(slices, track_wk, gains):
        if len(idx) > 0:
            out[idx] = (rem * g / gain_sum) * w_t

    return out / out.sum().clamp(min = 1e-8)

# parallel vectorized environment pool (training + held-out eval slots in same workers)

def _pusht3d_worker(conn, n_train: int, n_eval: int, max_steps: int, seed_base: int):
    train_envs = [make_pusht3d(max_steps = max_steps, seed = seed_base + i) for i in range(n_train)]
    eval_envs = [make_pusht3d(max_steps = max_steps, seed = seed_base + 50_000 + i) for i in range(n_eval)]
    conn.send('ready')

    while True:
        cmd, payload = conn.recv()

        if cmd == 'close':
            for env in (*train_envs, *eval_envs):
                env.close()
            break

        if cmd == 'reset_train_many':
            out = [
                (local_i, train_envs[local_i].reset(seed = sd, options = dict(reset_to_state = reset_state))[0])
                for local_i, reset_state, sd in payload
            ]
            conn.send(out)

        elif cmd == 'step_train':
            results = [env.step(act) for env, act in zip(train_envs, payload)]
            conn.send((
                np.stack([r[0] for r in results]),
                np.asarray([bool(r[2]) for r in results], dtype = np.bool_),
                np.asarray([bool(r[3]) for r in results], dtype = np.bool_),
                np.asarray([float(r[4].get('coverage', 0.)) for r in results], dtype = np.float32)
            ))

        elif cmd == 'reset_eval':
            out = [
                eval_envs[local_i].reset(seed = sd, options = dict(reset_to_state = reset_state))[0]
                for local_i, reset_state, sd in payload
            ]
            conn.send(np.stack(out) if out else np.zeros((0, 32), dtype = np.float32))

        elif cmd == 'step_eval':
            out = []
            for local_i, act in payload:
                obs, _, term, trunc, info = eval_envs[local_i].step(act)
                out.append((local_i, obs, bool(term), bool(trunc), float(info.get('coverage', 0.))))
            conn.send(out)

class ParallelPushT3DPool:
    def __init__(self, num_envs: int = 32, num_workers: int = 8, eval_per_worker: int = 2, max_steps: int = 240, seed: int = 0):
        self.num_envs = int(num_envs)
        self.num_workers = max(1, min(int(num_workers), self.num_envs))
        self.max_steps = int(max_steps)
        self.eval_per_worker = int(eval_per_worker)
        self.num_eval_envs = self.num_workers * self.eval_per_worker
        self._closed = False

        base, rem = divmod(self.num_envs, self.num_workers)
        self.train_counts = [base + (1 if w < rem else 0) for w in range(self.num_workers)]
        self.train_offsets = np.cumsum([0, *self.train_counts[:-1]]).tolist()
        self.env_to_worker = [(w, li) for w, cnt in enumerate(self.train_counts) for li in range(cnt)]

        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []

        for w, n_tr in enumerate(self.train_counts):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(target = _pusht3d_worker, args = (c_conn, n_tr, self.eval_per_worker, max_steps, seed + w * 1_000))
            proc.start()
            c_conn.close()
            assert p_conn.recv() == 'ready'
            self.conns.append(p_conn)
            self.procs.append(proc)

    def _scatter(self, cmd: str, grouped: dict[int, list]):
        for w, items in grouped.items():
            self.conns[w].send((cmd, items))

    def reset_train_slots(self, specs: list[tuple[int, np.ndarray, int | None]]) -> dict[int, np.ndarray]:
        grouped: dict[int, list] = {}
        for g_idx, reset_state, sd in specs:
            w, li = self.env_to_worker[g_idx]
            grouped.setdefault(w, []).append((li, reset_state, sd))

        self._scatter('reset_train_many', grouped)
        return {
            self.train_offsets[w] + li: obs
            for w in grouped
            for li, obs in self.conns[w].recv()
        }

    def step_train(self, actions: np.ndarray):
        for w, (off, cnt) in enumerate(zip(self.train_offsets, self.train_counts)):
            self.conns[w].send(('step_train', actions[off:off + cnt]))

        raws, terms, truncs, covs = zip(*(conn.recv() for conn in self.conns))
        return np.concatenate(raws, axis = 0), np.concatenate(terms), np.concatenate(truncs), np.concatenate(covs)

    def reset_eval_batch(self, configs: list[np.ndarray], seed_base: int) -> np.ndarray:
        b = len(configs)
        assert b <= self.num_eval_envs
        grouped: dict[int, list] = {}
        for j, cfg in enumerate(configs):
            w, li = divmod(j, self.eval_per_worker)
            grouped.setdefault(w, []).append((li, cfg, seed_base + j))

        self._scatter('reset_eval', grouped)
        obs_list = [None] * b
        for w, items in grouped.items():
            for (li, _, _), obs in zip(items, self.conns[w].recv()):
                obs_list[w * self.eval_per_worker + li] = obs
        return np.stack(obs_list)

    def step_eval_active(self, active_indices: np.ndarray, actions: np.ndarray):
        grouped: dict[int, list] = {}
        for idx in active_indices:
            idx = int(idx)
            w, li = divmod(idx, self.eval_per_worker)
            grouped.setdefault(w, []).append((li, actions[idx]))

        self._scatter('step_eval', grouped)
        return [
            (w * self.eval_per_worker + li, obs, term, trunc, cov)
            for w in grouped
            for li, obs, term, trunc, cov in self.conns[w].recv()
        ]

    def close(self):
        if self._closed:
            return
        self._closed = True
        for conn in self.conns:
            try:
                conn.send(('close', None))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout = 10.)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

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
        return leaky_tanh(self.net(x))

class WorldModelEmbedCRL(Module):
    # direct crl goal-distance critic & sparse success head projected off world-model embeds

    def __init__(self, dim_wm_embed: int, dim_goal: int, dim_hidden: int = 384, dim_crl_embed: int = 64, depth: int = 5, scale: float = 12.):
        super().__init__()
        self.phi_proj = NormedResMLP(dim_wm_embed, dim_hidden, dim_crl_embed, depth = depth)
        self.goal_encoder = NormedResMLP(dim_goal, dim_hidden, dim_crl_embed, depth = depth)
        self.scale = float(scale)
        self.success_head = NormedResMLP(dim_wm_embed + dim_goal, dim_hidden, 1, depth = 3)
        nn.init.constant_(self.success_head.proj_out.bias, -4.)

    def contrastive_loss(self, z_sa: Tensor, z_g_all: Tensor) -> Tensor:
        # symmetric euclidean infoNCE on L2-normalized embeds via BLAS (avoids MPS cdist CPU fallback)
        u, v = l2norm(z_sa), l2norm(z_g_all)
        sim = -fast_pairwise_euclidean(u, v) * self.scale
        b = u.shape[0]
        labels = arange(b, device = u.device)
        return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim[:, :b].T, labels))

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
        z = zeros_like(reward)
        return pred.state, reward, z, z

    return step_fn

# episode replay buffer

class EpisodeReplayBuffer:
    def __init__(self, max_episodes: int = 8192, max_len: int = 241, recent_eps: int = 512, device: torch.device = torch.device('cpu')):
        self.max_episodes = max_episodes
        self.max_len = max_len
        self.recent_eps = recent_eps
        self.device = device

        self.states = zeros((max_episodes, max_len, DIM_STATE), device = device)
        self.actions = zeros((max_episodes, max_len - 1, DIM_ACTION), device = device)
        self.terminals = zeros((max_episodes, max_len - 1), device = device)
        self.ep_goals = zeros((max_episodes, DIM_GOAL), device = device)
        self.ep_success = zeros((max_episodes,), dtype = torch.bool, device = device)
        self.lens = zeros((max_episodes,), dtype = torch.long, device = device)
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
        self.states[i, :length + 1] = as_tensor(states_np[:length + 1], dtype = torch.float32, device = self.device)
        self.actions[i, :length] = as_tensor(actions_np[:length], dtype = torch.float32, device = self.device)
        if succeeded:
            self.terminals[i, length - 1] = 1.

        self.ep_goals[i] = as_tensor(goal_np, dtype = torch.float32, device = self.device)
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
        rec = (self.ptr - offsets) % self.size
        uni = torch.randint(0, self.size, (batch_size - n_rec,), device = self.device)
        return cat((rec, uni))

    def sample_wm_windows(self, batch_size: int, horizon: int = 8, recent_frac: float = 0.40):
        offsets = rearrange(arange(horizon + 1, device = self.device), 'k -> 1 k')
        long_ids = torch.nonzero(self.lens[:self.size] >= horizon, as_tuple = True)[0]

        if len(long_ids) >= 8:
            if recent_frac > 0. and self.size > self.recent_eps:
                n_rec = int(round(batch_size * recent_frac))
                recent_pool = (self.ptr - arange(1, min(self.recent_eps, self.size) + 1, device = self.device)) % self.size
                rec_long = recent_pool[self.lens[recent_pool] >= horizon]
                ep_idx = cat((
                    self._choice(rec_long if len(rec_long) > 0 else long_ids, n_rec),
                    self._choice(long_ids, batch_size - n_rec)
                ))
            else:
                ep_idx = self._choice(long_ids, batch_size)

            t_seq = rearrange(sample_randint_upto(self.lens[ep_idx] - horizon + 1), 'b -> b 1') + offsets
            ep_col = rearrange(ep_idx, 'b -> b 1')
            states = self.states[ep_col, t_seq]
            return states[:, 0], self.actions[ep_col, t_seq[:, :-1]], states[:, 1:]

        ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
        lens = self.lens[ep_idx]
        t0 = sample_randint_upto((lens - horizon).clamp(min = 0) + 1)
        t0_col, lens_col, ep_col = map(lambda t: rearrange(t, 'b -> b 1'), (t0, lens, ep_idx))

        states = self.states[ep_col, (t0_col + offsets).minimum(lens_col)]
        act_t = t0_col + offsets[:, :-1]
        actions = self.actions[ep_col, act_t.minimum((lens_col - 1).clamp(min = 0))]
        actions = torch.where(rearrange(act_t >= lens_col, 'b t -> b t 1'), zeros_like(actions), actions)
        return states[:, 0], actions, states[:, 1:]

    def sample_real_critic_windows(self, batch_size: int, horizon: int = 8, recent_frac: float = 0.40, succ_frac: float = 0.20):
        succ_ids = torch.nonzero(self.ep_success[:self.size], as_tuple = True)[0]

        if len(succ_ids) > 0 and succ_frac > 0.:
            n_succ = max(1, int(round(batch_size * succ_frac)))
            ep_idx = cat((self._choice(succ_ids, n_succ), self._sample_episodes(batch_size - n_succ, recent_frac = recent_frac)))
            lens = self.lens[ep_idx]
            t0_succ = (lens[:n_succ] - torch.randint(1, horizon + 1, (n_succ,), device = self.device)).clamp(min = 0)
            t0 = cat((t0_succ, sample_randint_upto(lens[n_succ:])))
        else:
            ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
            lens = self.lens[ep_idx]
            t0 = sample_randint_upto(lens)

        offsets = rearrange(arange(horizon + 1, device = self.device), 'k -> 1 k')
        t0_col, lens_col, ep_col = map(lambda t: rearrange(t, 'b -> b 1'), (t0, lens, ep_idx))
        step_t = t0_col + offsets[:, :-1]
        valid = step_t < lens_col

        states = self.states[ep_col, (t0_col + offsets).minimum(lens_col)]
        raw_terms = self.terminals[ep_col, step_t.minimum((lens_col - 1).clamp(min = 0))]
        terms = torch.where(valid, raw_terms, zeros_like(raw_terms))
        return states, terms, self.ep_goals[ep_idx], valid.float()

    def sample_crl_batch(self, batch_size: int, discount: float = 0.96, recent_frac: float = 0.40):
        ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
        lens = self.lens[ep_idx]
        t = sample_randint_upto(lens)
        fut_t = t + sample_truncated_geometric(lens - t, discount, device = self.device)
        prev_fut_t = (fut_t - 1).clamp(min = 0)
        return (
            self.states[ep_idx, t],
            self.actions[ep_idx, t],
            self.states[ep_idx, fut_t, :DIM_GOAL],
            self.states[ep_idx, prev_fut_t],
            self.actions[ep_idx, prev_fut_t]
        )

    def sample_extra_neg_goals(self, batch_size: int) -> Tensor:
        ep_idx = self._sample_episodes(batch_size, recent_frac = 0.)
        return self.states[ep_idx, sample_randint_upto(self.lens[ep_idx] + 1), :DIM_GOAL]

    def sample_success_batch(self, batch_size: int, pos_frac: float = 0.20, recent_frac: float = 0.40):
        succ_ids = torch.nonzero(self.ep_success[:self.size], as_tuple = True)[0]
        if pos_frac <= 0. or len(succ_ids) == 0:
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

        s_gm = torch.where(tc_col, self.states[oth_ep, oth_t], self.states[gm_ep, gm_t])
        a_gm = torch.where(tc_col, self.actions[oth_ep, oth_t], self.actions[gm_ep, gm_t])
        g_gm = torch.where(tc_col, self.ep_goals[oth_ep], g_oth)
        y_gm = torch.where(too_close, self.terminals[oth_ep, oth_t], zeros(n_gm, device = self.device))

        return (
            cat((self.states[pos_ep, pos_t], self.states[neg_ep, neg_t], s_gm)),
            cat((self.actions[pos_ep, pos_t], self.actions[neg_ep, neg_t], a_gm)),
            cat((self.ep_goals[pos_ep], self.ep_goals[neg_ep], g_gm)),
            cat((ones(n_pos, device = self.device), self.terminals[neg_ep, neg_t], y_gm))
        )

    def sample_imagination_starts(
        self,
        batch_size: int,
        recent_frac: float = 0.40,
        hindsight_goal_prob: float = 0.25,
        discount: float = 0.96,
        fail_frac: float = 0.
    ):
        fail_ids = torch.nonzero(~self.ep_success[:self.size], as_tuple = True)[0]
        if fail_frac > 0. and len(fail_ids) >= 4:
            n_fail = int(round(batch_size * fail_frac))
            ep_idx = cat((self._choice(fail_ids, n_fail), self._sample_episodes(batch_size - n_fail, recent_frac = recent_frac)))
        else:
            ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)

        lens = self.lens[ep_idx]
        t = sample_randint_upto(lens)
        if hindsight_goal_prob > 0.:
            g_hin = self.states[ep_idx, t + sample_truncated_geometric(lens - t, discount, device = self.device), :DIM_GOAL]
            use_hin = torch.rand((batch_size, 1), device = self.device) < hindsight_goal_prob
            goals = torch.where(use_hin, g_hin, self.ep_goals[ep_idx])
        else:
            goals = self.ep_goals[ep_idx]
        return self.states[ep_idx, t], goals

    def sample_success_states(self, batch_size: int, recent_frac: float = 0.50):
        succ_ids = torch.nonzero(self.ep_success[:self.size], as_tuple = True)[0]
        if len(succ_ids) == 0:
            ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
        elif recent_frac > 0. and self.size > self.recent_eps:
            n_rec = int(round(batch_size * recent_frac))
            recent_pool = (self.ptr - arange(1, min(self.recent_eps, self.size) + 1, device = self.device)) % self.size
            rec_succ = recent_pool[self.ep_success[recent_pool]]
            ep_idx = cat((self._choice(rec_succ if len(rec_succ) > 0 else succ_ids, n_rec), self._choice(succ_ids, batch_size - n_rec)))
        else:
            ep_idx = self._choice(succ_ids, batch_size)

        t = sample_randint_upto(self.lens[ep_idx])
        return self.states[ep_idx, t], self.ep_goals[ep_idx]

# held-out evaluation & video rendering (pure reactive neural actor)

@torch.no_grad()
def evaluate_heldout(actor: Module, device: torch.device, pool: ParallelPushT3DPool, eval_states: list[np.ndarray], max_steps: int = 240, seed_base: int = 0):
    n, m = len(eval_states), pool.num_eval_envs
    succ = np.zeros(n, dtype = np.float32)
    max_cov = np.zeros(n, dtype = np.float32)

    with temp_eval(actor):
        for start in range(0, n, m):
            batch = eval_states[start:start + m]
            raw = pool.reset_eval_batch(batch, seed_base + start)
            state_np = raw_obs_to_state(raw)
            goal_t = to_float_tensor(extract_goal_pusht3d(raw), device)
            done = np.zeros(len(batch), dtype = bool)

            for _ in range(max_steps):
                if done.all():
                    break
                act = actor(to_float_tensor(state_np, device), goal_t).clamp(-1., 1.).cpu().numpy()
                for j, obs_j, term_j, trunc_j, cov_j in pool.step_eval_active(np.where(~done)[0], act):
                    state_np[j] = raw_obs_to_state(obs_j)
                    max_cov[start + j] = max(max_cov[start + j], cov_j)
                    if term_j or trunc_j:
                        succ[start + j], done[j] = float(term_j), True

    return dict(success_rate = float(succ.mean()), max_cov = float(max_cov.mean()), per_state = [float(x) for x in succ])

@torch.no_grad()
def render_heldout_grid(actor: Module, device: torch.device, eval_states: list[np.ndarray], out_path: Path, max_steps: int = 240, grid_cols: int = 4, fps: int = 12):
    n = min(len(eval_states), 16)
    sel = [eval_states[i] for i in np.linspace(0, len(eval_states) - 1, n, dtype = int)]
    render_env = make_pusht3d(max_steps = max_steps, seed = 80_000, render_mode = 'rgb_array')
    all_frames, succ = [], []

    def snap(green = False):
        raw = rearrange(from_numpy(render_env.render()).float(), 'h w c -> 1 c h w')
        img = rearrange(F.interpolate(raw, size = (192, 192), mode = 'area'), '1 c h w -> h w c').byte().numpy().copy()
        if green:
            img[:5, :] = img[-5:, :] = img[:, :5] = img[:, -5:] = [40, 220, 80]
        return img

    with temp_eval(actor):
        for i, st in enumerate(sel):
            obs_i, _ = render_env.reset(seed = 80_000 + i, options = dict(reset_to_state = st))
            state_i = raw_obs_to_state(obs_i)
            goal_t = rearrange(to_float_tensor(extract_goal_pusht3d(obs_i), device), 'g -> 1 g')
            ep_frames, solved, frozen_img = [], False, None

            for step_i in range(max_steps):
                if divisible_by(step_i, 4) or step_i == max_steps - 1:
                    ep_frames.append(frozen_img if exists(frozen_img) else snap(green = solved))
                if solved:
                    continue
                act = actor(rearrange(to_float_tensor(state_i, device), 'd -> 1 d'), goal_t)[0].clamp(-1., 1.).cpu().numpy()
                obs_i, _, term, trunc, _ = render_env.step(act)
                state_i = raw_obs_to_state(obs_i)
                if term or trunc:
                    solved = bool(term)
                    frozen_img = snap(green = solved)

            succ.append(float(solved))
            all_frames.append(ep_frames)

    render_env.close()

    cols = next(c for c in range(min(grid_cols, n), 0, -1) if divisible_by(n, c))
    frames = [
        rearrange(
            np.stack([all_frames[i][min(t, len(all_frames[i]) - 1)] for i in range(n)]),
            '(r c) h w ch -> (r h) (c w) ch',
            c = cols
        )
        for t in range(max(len(f) for f in all_frames))
    ]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    with imageio.get_writer(str(out_path), fps = fps, codec = 'libx264', pixelformat = 'yuv420p', macro_block_size = 1) as writer:
        for f in frames:
            writer.append_data(f[..., :3])

    return str(out_path), float(np.mean(succ))

def cosine_lr(lr_hi: float, lr_lo: float, prog: float) -> float:
    return lr_lo + 0.5 * (lr_hi - lr_lo) * (1. + math.cos(math.pi * float(np.clip(prog, 0., 1.))))

def set_lr(opt: AdamW, lr: float):
    for pg in opt.param_groups:
        pg['lr'] = lr

# main

def main(
    crl_env_steps: int = 1_350_000,
    sparse_env_steps: int = 1_500_000,
    switch_to_sparse_native: float = 0.85,
    start_sparse: bool = False,
    eval_every_steps: int = 25_000,
    target_native_success: float = 0.96,
    target_native64_success: float = 0.95,
    target_tiers_success: float = 0.90,
    max_steps: int = 240,
    horizon: int = 8,
    critic_horizon: int = 16,
    num_envs: int = 32,
    num_workers: int = 8,
    batch_size: int = 256,
    use_cem_imag: bool = True,
    cem_num_samples: int = 16,
    cem_num_elites: int = 4,
    cem_num_iters: int = 1,
    cem_init_std: float = 0.08,
    exploration_goal_prob: float = 0.15,
    sparse_native_prob: float = 0.80,
    sparse_actor_lr: float = 2.5e-5,
    sparse_risk_aversion: float = 0.75,
    sparse_fail_frac: float = 0.40,
    succ_anchor_weight: float = 2.0,
    global_anchor_weight: float = 0.20,
    resume_from: str | None = None,
    record_video: bool = True,
    checkpoint_folder: str = './checkpoints-pusht3d-sgs-crl-supermimic',
    video_folder: str = './videos-pusht3d-sgs-crl-supermimic',
    log_path: str = './logs-pusht3d-sgs-crl-supermimic.jsonl',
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
        configs = configs, target = 0.40, kappa = 4., eps = 1e-4, window = 12,
        unvisited_weight = 0.35, uniform_prob = 0.02, score_fn = curriculum_score_fn,
        log_every = None, seed = seed
    )

    pool = ParallelPushT3DPool(num_envs = num_envs, num_workers = num_workers, eval_per_worker = 2, max_steps = max_steps, seed = seed)
    atexit.register(pool.close)

    eval_rng = np.random.default_rng(77_777)
    heldout_anchor = list(anchor_configs)
    heldout_tiers = [materialize_config(configs[int(i)], eval_rng, k) for k, i in enumerate(np.linspace(0, LADDER_SIZE - 1, NUM_HELDOUT_TIERS, dtype = int))]
    heldout_native = [native_config(np.random.default_rng(90_000 + i), i) for i in range(NUM_HELDOUT_NATIVE)]
    heldout_native64 = [native_config(np.random.default_rng(100_000 + i), i) for i in range(NUM_HELDOUT_NATIVE_64)]

    # models (sparse binary critic trained alongside crl from step 0 -> zero warmup on stage switch)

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

    crl_discount, env_discount = 0.95, 0.985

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
        critic_ema_decay = 0.985, observation_noise_scale = 0.005, discount_factor = env_discount, use_median_grad_clip = True
    ).to(dev)

    def load_checkpoint(path: str | Path):
        ckpt = torch.load(path, map_location = dev, weights_only = True)
        actor.load_state_dict(ckpt['actor'])
        ema_actor.ema_model.load_state_dict(ckpt['actor'])
        world_model.load_state_dict(ckpt['world_model'])
        wm_crl.load_state_dict(ckpt['wm_crl'])
        critic_env.load_state_dict(ckpt['critic_env'])
        if exists(sm_env.ema_critic):
            sm_env.ema_critic.ema_model.load_state_dict(ckpt['critic_env'])

    if exists(resume_from):
        load_checkpoint(resume_from)

    crl_opt = make_adamw(wm_crl, lr = 3e-4)
    rew_opt = make_adamw(wm_crl.success_head, lr = 2e-4)
    actor_opt = make_adamw(actor, lr = 2e-4)
    critic_env_opt = make_adamw(critic_env, lr = 3e-4)

    cem_imag = WorldModelCEM(
        dim_action = DIM_ACTION, horizon = horizon, num_samples = cem_num_samples,
        num_elites = cem_num_elites, num_iters = cem_num_iters, discount_factor = crl_discount,
        ar_correlation = 0.70, init_std = cem_init_std,
        num_actor_proposals = 8, actor_noise_std = cem_init_std
    ).to(dev) if use_cem_imag else None
    cem_critic = DirectCRLCEMCritic(world_model, wm_crl, actor).to(dev).eval() if use_cem_imag else None

    replay = EpisodeReplayBuffer(max_len = max_steps + 1, device = dev)

    # reset assignment & exploration state

    goal_rng = np.random.default_rng(seed + 135_791)
    goal_buffer = deque([
        config_to_goal_3d(materialize_config(configs[i % len(configs)], goal_rng, i))
        for i in range(256)
    ], maxlen = 8192)

    current_config_ids = np.full(num_envs, -1, dtype = int)
    current_goals = np.zeros((num_envs, DIM_GOAL), dtype = np.float32)
    is_explore_goal = np.zeros(num_envs, dtype = bool)
    is_native_slot = np.zeros(num_envs, dtype = bool)
    reset_counter = 0

    def plan_slot_reset(i: int, *, sparse: bool = False):
        nonlocal reset_counter
        reset_counter += 1

        if sparse and np.random.rand() < sparse_native_prob:
            cfg_state = native_config(goal_rng)
            current_config_ids[i] = -1
            is_explore_goal[i], is_native_slot[i] = False, True
        else:
            cfg_state, cfg_id = sampler.sample()
            cfg_state = np.asarray(cfg_state, dtype = np.float32).copy()
            is_native_slot[i] = False

            if (not sparse) and len(goal_buffer) > 0 and np.random.rand() < exploration_goal_prob:
                g_vec = goal_buffer[np.random.randint(len(goal_buffer))].copy()
                cfg_state[3], cfg_state[4] = float(g_vec[0] * POS_SCALE), float(g_vec[1] * POS_SCALE)
                cfg_state[5] = math.atan2(float(g_vec[2]), float(g_vec[3]))
                if np.random.rand() < 0.50:
                    cfg_state[6:13] = sample_exploration_qpos(goal_rng)
                current_config_ids[i], is_explore_goal[i] = -1, True
                current_goals[i] = g_vec
                return (i, cfg_state, seed + reset_counter)

            current_config_ids[i], is_explore_goal[i] = int(cfg_id), False

        gyaw = float(cfg_state[5])
        current_goals[i] = np.array([cfg_state[3] / POS_SCALE, cfg_state[4] / POS_SCALE, math.sin(gyaw), math.cos(gyaw)], dtype = np.float32)
        return (i, cfg_state, seed + reset_counter)

    noise_crl = rearrange(np.geomspace(0.05, 0.45, num_envs).astype(np.float32), 'n -> n 1')
    noise_sparse = rearrange(np.geomspace(0.02, 0.18, num_envs).astype(np.float32), 'n -> n 1')

    obs_raw = state_np = ep_states = ep_actions = ar1_noise = None
    recent_succ = deque(maxlen = 200)
    env_steps = total_eps = 0
    ema_gnorm_crl = ema_gnorm_env = None

    def reset_all_slots(*, sparse: bool):
        nonlocal obs_raw, state_np, ep_states, ep_actions, ar1_noise
        init_raws = pool.reset_train_slots([plan_slot_reset(i, sparse = sparse) for i in range(num_envs)])
        obs_raw = np.stack([init_raws[i] for i in range(num_envs)])
        state_np = raw_obs_to_state(obs_raw)
        ep_states = [[state_np[i].copy()] for i in range(num_envs)]
        ep_actions = [[] for _ in range(num_envs)]
        ar1_noise = np.zeros((num_envs, DIM_ACTION), dtype = np.float32)
        recent_succ.clear()

    step_weights_cem = 0.85 ** arange(horizon, device = dev, dtype = torch.float32)
    step_weights_cem = step_weights_cem / step_weights_cem.sum()
    actor_params = [p for p in actor.parameters() if p.requires_grad]

    # collection & updates

    @torch.no_grad()
    def collect_steps(num_vec_steps: int, *, sparse: bool = False, random_actions: bool = False):
        nonlocal obs_raw, state_np, ar1_noise, env_steps, total_eps
        corr, innov = 0.7, math.sqrt(1. - 0.7 ** 2)
        noise_stds = noise_sparse if sparse else noise_crl

        for _ in range(num_vec_steps):
            ar1_noise = corr * ar1_noise + innov * np.random.randn(num_envs, DIM_ACTION).astype(np.float32)
            if random_actions:
                act_np = np.clip(ar1_noise * 0.8, -1., 1.).astype(np.float32)
            else:
                with temp_eval(actor):
                    act_mean = actor(to_float_tensor(state_np, dev), to_float_tensor(current_goals, dev)).cpu().numpy()
                act_np = np.clip(act_mean + noise_stds * ar1_noise, -1., 1.).astype(np.float32)

            next_raw, terminated, truncated, _ = pool.step_train(act_np)
            final_state = raw_obs_to_state(next_raw)
            env_steps += num_envs

            done_ids = []
            for i in range(num_envs):
                ep_actions[i].append(act_np[i].copy())
                ep_states[i].append(final_state[i].copy())
                if (not sparse) and np.random.rand() < 0.05:
                    goal_buffer.append(final_state[i, :DIM_GOAL].copy())

                if terminated[i] or truncated[i]:
                    total_eps += 1
                    if sparse:
                        if is_native_slot[i]:
                            recent_succ.append(float(terminated[i]))
                        if current_config_ids[i] >= 0:
                            sampler.update([current_config_ids[i]], [float(terminated[i])])
                    elif not is_explore_goal[i]:
                        recent_succ.append(float(terminated[i]))
                        sampler.update([current_config_ids[i]], [float(terminated[i])])
                    replay.add_episode(np.asarray(ep_states[i]), np.asarray(ep_actions[i]), current_goals[i], bool(terminated[i]))
                    done_ids.append(i)

            next_state = final_state.copy()
            if done_ids:
                reset_obs_map = pool.reset_train_slots([plan_slot_reset(i, sparse = sparse) for i in done_ids])
                for i in done_ids:
                    next_raw[i] = reset_obs_map[i]
                    next_state[i] = raw_obs_to_state(reset_obs_map[i])
                    ep_states[i], ep_actions[i], ar1_noise[i] = [next_state[i].copy()], [], 0.

            obs_raw, state_np = next_raw, next_state

    def update_world_model(num_updates: int, recent_frac: float = 0.40) -> float:
        last = None
        for _ in range(num_updates):
            s0, acts, next_s = replay.sample_wm_windows(batch_size, horizon = horizon, recent_frac = recent_frac)
            last = wm_trainer(s0, acts, next_s)
        return float(last.item()) if exists(last) else 0.

    def update_crl_and_success(num_updates: int) -> tuple[float, float, float]:
        wm_crl.train()
        last_crl = last_cos = last_succ = None

        for _ in range(num_updates):
            s_t, a_t, g_fut, s_fut, a_fut = replay.sample_crl_batch(batch_size)
            with temp_eval(world_model), torch.no_grad():
                e_t = world_model.step_embed(s_t, a_t)
                e_fut = world_model.step_embed(s_fut, a_fut)

            z_sa, z_g = wm_crl.phi_proj(e_t), wm_crl.goal_encoder(g_fut)
            z_g_all = cat((z_g, wm_crl.goal_encoder(replay.sample_extra_neg_goals(batch_size))), dim = 0)
            crl_loss = wm_crl.contrastive_loss(z_sa, z_g_all)
            cos_err = (1. - einsum(l2norm(wm_crl.phi_proj(e_fut)), l2norm(z_g), 'b d, b d -> b')).mean()

            unbiased = replay.size > 0 and float(replay.ep_success[:replay.size].float().mean().item()) >= 0.25
            s_sc, a_sc, g_sc, y_sc = replay.sample_success_batch(512 if unbiased else batch_size, pos_frac = 0. if unbiased else 0.20)
            with temp_eval(world_model), torch.no_grad():
                e_sc = world_model.step_embed(s_sc, a_sc)
            succ_loss = F.binary_cross_entropy_with_logits(wm_crl.predict_success_logits(e_sc, g_sc), y_sc)

            loss = crl_loss + 2. * cos_err + succ_loss
            crl_opt.zero_grad(set_to_none = True)
            loss.backward()
            clip_grad_norm_(wm_crl.parameters(), 1.)
            crl_opt.step()
            last_crl, last_cos, last_succ = crl_loss.detach(), cos_err.detach(), succ_loss.detach()

        return (float(last_crl.item()), float(last_cos.item()), float(last_succ.item())) if exists(last_crl) else (0., 0., 0.)

    def update_binary_reward_head(num_updates: int) -> tuple[float, float, float]:
        # unbiased real transitions -> exact calibrated binary sparse reward P(terminated=1 | e, g)
        wm_crl.success_head.train()
        last_loss = p_pos = p_neg = 0.

        for _ in range(num_updates):
            s_sc, a_sc, g_sc, y_sc = replay.sample_success_batch(512, pos_frac = 0., recent_frac = 0.50)
            with temp_eval(world_model), torch.no_grad():
                e_sc = world_model.step_embed(s_sc, a_sc)
            logits = wm_crl.predict_success_logits(e_sc, g_sc)
            loss = F.binary_cross_entropy_with_logits(logits, y_sc)

            rew_opt.zero_grad(set_to_none = True)
            loss.backward()
            clip_grad_norm_(wm_crl.success_head.parameters(), 1.)
            rew_opt.step()

            with torch.no_grad():
                probs, pos_m = logits.sigmoid(), y_sc > 0.5
                last_loss = float(loss.item())
                if pos_m.any():
                    p_pos = float(probs[pos_m].mean().item())
                if (~pos_m).any():
                    p_neg = float(probs[~pos_m].mean().item())

        return last_loss, p_pos, p_neg

    def update_actor_and_critic_crl(num_updates: int) -> dict:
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

            # 1. gradient-balanced dense crl + sparse binary env bptt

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
                p.grad = ((gc * scale_c if exists(gc) else 0.) + (ge * scale_e if exists(ge) else 0.)) if (exists(gc) or exists(ge)) else None

            # 2. low-budget trust-region imagination cem during crl bootstrap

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

                pos_m, bc_val = adv_c > 1e-4, 0.
                if pos_m.any():
                    adv_norm = (adv_c / adv_c[pos_m].mean().clamp_min(1e-4)).clamp(0., 3.)
                    w_traj = torch.where(pos_m, adv_norm, zeros_like(adv_c))
                    g_sel = repeat(g_c, 'b g -> b t g', t = horizon)
                    pred_a = rearrange(
                        actor(rearrange(s_sel, 'b t d -> (b t) d'), rearrange(g_sel, 'b t g -> (b t) g')),
                        '(b t) d -> b t d', b = b_cem
                    )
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

            # 3. sparse binary env critic trained alongside crl (16-step real td-lambda -> ready on switch!)

            r_states, r_terms, r_goals, r_mask = replay.sample_real_critic_windows(batch_size, horizon = critic_horizon)
            c_loss = (
                0.3 * sm_env.critic_loss(rollout.states, p_succ, pred_terminal = p_succ, goals = g, lam = 0.95)
                + 0.7 * sm_env.critic_loss(r_states, r_terms, pred_terminal = r_terms, goals = r_goals, lam = 0.95, mask = r_mask)
            )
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

    def update_actor_and_critic_sparse(num_updates: int) -> dict:
        sm_env.train()
        closs_acc, dact_ok_acc, dact_all_acc = [], [], []

        for _ in range(num_updates):
            s_0, g = replay.sample_imagination_starts(batch_size, recent_frac = 0.50, hindsight_goal_prob = 0., fail_frac = sparse_fail_frac)
            rollout = sm_env(s_0, actor_goals = repeat(g, 'b g -> b t g', t = horizon), num_rollout_timesteps = horizon)
            s_final = rollout.states[:, -1]

            with frozen(wm_crl, eval = True):
                p_succ = wm_crl.predict_success_prob(rollout.embeds, g)

            # 1. pure binary sparse reward supermimic bptt + asymmetric ema proximal trust region

            loss_env = sm_env.actor_loss(
                p_succ, pred_terminal = p_succ,
                final_state = s_final, final_goal = g,
                actions = rollout.actions
            )

            s_ok, g_ok = replay.sample_success_states(batch_size, recent_frac = 0.50)
            with torch.no_grad():
                a_ema_ok = ema_actor.ema_model(s_ok, g_ok)
                a_ema_0 = ema_actor.ema_model(s_0, g)

            mse_ok = (actor(s_ok, g_ok) - a_ema_ok).square().mean()
            mse_0 = (rollout.actions[:, 0] - a_ema_0).square().mean()

            actor_opt.zero_grad(set_to_none = True)
            (loss_env + succ_anchor_weight * mse_ok + global_anchor_weight * mse_0).backward()
            clip_grad_norm_(actor_params, 0.5)
            actor_opt.step()
            ema_actor.update()

            dact_ok_acc.append(float(mse_ok.detach().sqrt().item()))
            dact_all_acc.append(float(mse_0.detach().sqrt().item()))

            # 2. 100% real unbiased 16-step td(lambda) sparse binary critic update

            r_states, r_terms, r_goals, r_mask = replay.sample_real_critic_windows(batch_size, horizon = critic_horizon, recent_frac = 0.50, succ_frac = 0.)
            c_loss = sm_env.critic_loss(r_states, r_terms, pred_terminal = r_terms, goals = r_goals, lam = 0.95, mask = r_mask)
            critic_env_opt.zero_grad(set_to_none = True)
            c_loss.backward()
            clip_grad_norm_(critic_env.parameters(), 1.)
            critic_env_opt.step()
            sm_env.update_ema()
            closs_acc.append(float(c_loss.item()))

        return dict(
            closs = sum(closs_acc) / len(closs_acc),
            dact_ok = sum(dact_ok_acc) / len(dact_ok_acc),
            dact_all = sum(dact_all_acc) / len(dact_all_acc)
        )

    # evaluation helper

    t0 = time.time()
    best_score, best_ckpt = float('-inf'), ckpt_dir / 'best.pt'

    def run_eval(stage: str, metrics: dict):
        nonlocal best_score
        policy = ema_actor.ema_model
        anchor_g = evaluate_heldout(policy, dev, pool, heldout_anchor, max_steps = max_steps, seed_base = 10_000)
        tiers_g = evaluate_heldout(policy, dev, pool, heldout_tiers, max_steps = max_steps, seed_base = 30_000)
        native_g = evaluate_heldout(policy, dev, pool, heldout_native, max_steps = max_steps, seed_base = 50_000)
        native64_g = evaluate_heldout(policy, dev, pool, heldout_native64, max_steps = max_steps, seed_base = 60_000) if stage == 'sparse' else None

        k_star = int(compute_frontier_k(sampler.success_rates, sampler.counts))
        train_succ = float(np.mean(recent_succ)) if recent_succ else 0.
        elapsed = round(time.time() - t0, 1)

        row = dict(
            stage = stage, env_steps = env_steps, episodes = total_eps, elapsed_sec = elapsed,
            k_star = k_star, train_succ = train_succ, **metrics,
            heldout_anchor_greedy = anchor_g['success_rate'], heldout_anchor_cov = anchor_g['max_cov'],
            heldout_tiers_greedy = tiers_g['success_rate'], heldout_tiers_cov = tiers_g['max_cov'],
            heldout_native_greedy = native_g['success_rate'], heldout_native_cov = native_g['max_cov'],
            heldout_native64_greedy = native64_g['success_rate'] if exists(native64_g) else 0.,
            heldout_native64_cov = native64_g['max_cov'] if exists(native64_g) else 0.
        )
        append_jsonl(log_file, row)

        n64_str = f' | nat64 {native64_g["success_rate"]:4.1%} ({native64_g["max_cov"]:.2f})' if exists(native64_g) else ''
        extra = (
            f'wm {metrics["wm_loss"]:.4f} crl {metrics["crl_loss"]:.3f} | adv {metrics["cem_adv"]:+.3f} bc {metrics["cem_bc_loss"]:.3f}'
            if stage == 'crl' else
            f'wm {metrics["wm_loss"]:.4f} p+ {metrics["p_pos"]:.2f}/p- {metrics["p_neg"]:.3f} cl {metrics["closs"]:.4f} dA {metrics["dact_ok"]:.3f}/{metrics["dact_all"]:.3f}'
        )
        print(
            f'[pusht3d-{stage}] steps {env_steps:7d} (ep {total_eps:5d}, {elapsed:6.1f}s) | k* {k_star:3d}/{len(configs)-1} | train {train_succ:4.1%} | '
            f'anchor {anchor_g["success_rate"]:4.1%} | tiers {tiers_g["success_rate"]:4.1%} | '
            f'native {native_g["success_rate"]:4.1%} ({native_g["max_cov"]:.2f}){n64_str} | {extra}',
            flush = True
        )

        if exists(native64_g):
            score = (
                3. * native64_g['success_rate'] + 0.5 * native64_g['max_cov']
                + native_g['success_rate'] + tiers_g['success_rate'] + 0.5 * anchor_g['success_rate']
            )
        else:
            score = (
                2. * native_g['success_rate'] + 0.5 * native_g['max_cov']
                + tiers_g['success_rate'] + 0.5 * tiers_g['max_cov']
                + 0.5 * anchor_g['success_rate'] + 0.2 * (k_star / (len(configs) - 1))
            )

        if score >= best_score:
            best_score = score
            torch.save(dict(
                actor = policy.state_dict(),
                world_model = world_model.state_dict(),
                wm_crl = wm_crl.state_dict(),
                critic_env = critic_env.state_dict(),
                env_steps = env_steps,
                k_star = k_star,
                stage = stage
            ), best_ckpt)

        return row

    def is_converged(row: dict) -> bool:
        if target_native_success <= 0.:
            return False
        ok_16 = row['heldout_native_greedy'] >= target_native_success
        ok_64 = (row['stage'] != 'sparse') or (row['heldout_native64_greedy'] >= target_native64_success)
        return ok_16 and ok_64 and row['heldout_tiers_greedy'] >= target_tiers_success

    # stage 1: dense crl supermimic + imagination cem + sgs (critic trained alongside)

    converged = False
    if not start_sparse and crl_env_steps > 0:
        reset_all_slots(sparse = False)
        while replay.size < 32 or env_steps < 8_192:
            collect_steps(max(16, 4_096 // (4 * num_envs)), sparse = False, random_actions = not exists(resume_from))

        wm_loss = update_world_model(50 if exists(resume_from) else 250)
        crl_loss, cos_err, succ_loss = update_crl_and_success(30 if exists(resume_from) else 150)

        print(
            f'[pusht3d-crl] start | dev={dev} D={DIM_STATE} H={horizon} cH={critic_horizon} envs={num_envs}x{num_workers}w '
            f'cem_imag={use_cem_imag}(N={cem_num_samples},it={cem_num_iters},std={cem_init_std}) seed={seed} '
            f'| warmup_eps={replay.size} warmup_succ={int(replay.ep_success[:replay.size].sum().item())}',
            flush = True
        )

        run_eval('crl', dict(wm_loss = wm_loss, crl_loss = crl_loss, self_cos_err = cos_err, succ_loss = succ_loss, dist_mean = 0., cem_adv = 0., cem_bc_loss = 0.))

        next_eval, switch_streak, converged_streak = env_steps + eval_every_steps, 0, 0
        while env_steps < crl_env_steps:
            set_lr(actor_opt, cosine_lr(2e-4, 6e-5, env_steps / float(max(crl_env_steps, 1))))

            collect_steps(16, sparse = False)
            wm_loss = update_world_model(14)
            crl_loss, cos_err, succ_loss = update_crl_and_success(12)
            ac_metrics = update_actor_and_critic_crl(5)

            if env_steps < next_eval and env_steps < crl_env_steps:
                continue

            row = run_eval('crl', dict(wm_loss = wm_loss, crl_loss = crl_loss, self_cos_err = cos_err, succ_loss = succ_loss, **ac_metrics))
            if is_converged(row):
                converged_streak += 1
                if converged_streak >= 2:
                    converged = True
                    print(f'[pusht3d-crl] converged at {env_steps:,} steps', flush = True)
                    break
            else:
                converged_streak = 0

            if sparse_env_steps > 0 and switch_to_sparse_native > 0. and row['heldout_native_greedy'] >= switch_to_sparse_native:
                switch_streak += 1
                if switch_streak >= 2:
                    print(f'[pusht3d-crl] switching to sparse binary supermimic at {env_steps:,} steps (native={row["heldout_native_greedy"]:.1%})', flush = True)
                    break
            else:
                switch_streak = 0

            while next_eval <= env_steps:
                next_eval += eval_every_steps

    # stage 2: seamless switch to pure binary sparse reward supermimic (proximal ema trust region)

    if not converged and sparse_env_steps > 0:
        if (not start_sparse) and best_ckpt.exists():
            load_checkpoint(best_ckpt)

        sm_env.risk_aversion = sparse_risk_aversion
        sm_env.observation_noise_scale = 0.003
        best_score = float('-inf')
        reset_all_slots(sparse = True)

        # zero warmup when continuing in-process (replay + critic + wm + rew_head already warm); brief fill only on cold resume
        cold_start = replay.size < 64
        if cold_start:
            warm_target = env_steps + 16_384
            while replay.size < 64 or env_steps < warm_target:
                collect_steps(16, sparse = True)

        set_lr(wm_trainer.optimizer, 1e-4)
        set_lr(rew_opt, 2e-4)
        set_lr(critic_env_opt, 1e-4)
        wm_loss = update_world_model(100 if cold_start else 0, recent_frac = 0.50)
        rew_loss, p_pos, p_neg = update_binary_reward_head(80 if cold_start else 0)

        print(
            f'[pusht3d-sparse] start | dev={dev} native_prob={sparse_native_prob} lr={sparse_actor_lr:.1e}->{sparse_actor_lr * 0.2:.1e} '
            f'risk={sparse_risk_aversion} fail_frac={sparse_fail_frac} anchor={succ_anchor_weight}/{global_anchor_weight} '
            f'| replay_eps={replay.size}',
            flush = True
        )

        run_eval('sparse', dict(wm_loss = wm_loss, rew_loss = rew_loss, p_pos = p_pos, p_neg = p_neg, closs = 0., dact_ok = 0., dact_all = 0.))

        sparse_start = env_steps
        sparse_end = sparse_start + sparse_env_steps
        next_eval, outer_i, converged_streak = env_steps + eval_every_steps, 0, 0

        while env_steps < sparse_end:
            outer_i += 1
            prog = min((env_steps - sparse_start) / float(max(sparse_env_steps, 1)), 1.)
            lr_warm = min(1., outer_i / 10.)

            set_lr(actor_opt, lr_warm * cosine_lr(sparse_actor_lr, sparse_actor_lr * 0.2, prog))
            set_lr(wm_trainer.optimizer, cosine_lr(1e-4, 2e-5, prog))
            set_lr(rew_opt, cosine_lr(2e-4, 3e-5, prog))
            set_lr(critic_env_opt, cosine_lr(1e-4, 2e-5, prog))

            collect_steps(16, sparse = True)
            wm_loss = update_world_model(12, recent_frac = 0.50)
            rew_loss, p_pos, p_neg = update_binary_reward_head(10)
            ac_metrics = update_actor_and_critic_sparse(4)

            if env_steps < next_eval and env_steps < sparse_end:
                continue

            row = run_eval('sparse', dict(wm_loss = wm_loss, rew_loss = rew_loss, p_pos = p_pos, p_neg = p_neg, **ac_metrics))
            if is_converged(row):
                converged_streak += 1
                if converged_streak >= 2:
                    converged = True
                    print(f'[pusht3d-sparse] converged: native={row["heldout_native_greedy"]:.1%} nat64={row["heldout_native64_greedy"]:.1%} tiers={row["heldout_tiers_greedy"]:.1%} at {env_steps:,} steps', flush = True)
                    break
            else:
                converged_streak = 0

            while next_eval <= env_steps:
                next_eval += eval_every_steps

    if record_video and best_ckpt.exists():
        ema_actor.ema_model.load_state_dict(torch.load(best_ckpt, map_location = dev, weights_only = True)['actor'])
        vt, st = render_heldout_grid(ema_actor.ema_model, dev, heldout_tiers[:16], vid_dir / f'pusht3d_supermimic_s{seed}_tiers.mp4', max_steps = max_steps)
        vn, sn = render_heldout_grid(ema_actor.ema_model, dev, heldout_native[:16], vid_dir / f'pusht3d_supermimic_s{seed}_native.mp4', max_steps = max_steps)
        print(f'saved videos: {vt} ({st:.1%}), {vn} ({sn:.1%})', flush = True)

    pool.close()

if __name__ == '__main__':
    Fire(main)
