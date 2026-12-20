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
#     "supermimic-pytorch>=0.2.0",
#     "torch>=2.5",
#     "torch-einops-utils>=0.2.10",
#     "tqdm",
#     "x-mlps-pytorch>=0.7.2",
# ]
# ///

"""
Robot embodiments, apartment world scaling, and Phase 1 SuperMimic command-walker
training for generalized apartment navigation (Unitree Go2, MicroDuck, or custom MJCF).

Usage:
  uv run apartment_robots.py list_robots
  uv run apartment_robots.py train_walker --robot unitree_go2
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')

import fire
import imageio.v2 as imageio
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import Module, SiLU
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW

from einops import einsum, rearrange, reduce, repeat
from ema_pytorch import EMA
from torch_einops_utils import cast_tensor, frozen, pad_right_at_dim, safe_cat, temp_eval, uniform
from torch_einops_utils.shape import default, divisible_by, exists, size
from tqdm import tqdm
from x_mlps_pytorch import MLP
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from robot_tuning import EMBODIMENT_TUNING, MICRODUCK_TUNING, UNITREE_GO2_TUNING, EmbodimentTuning

# constants

WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)

DIM_CMD = 2
DIM_POSE = 4
DIM_ONBOARD = 9
DIM_IMU = DIM_ONBOARD - DIM_POSE
DIM_EVENT = 7
DIM_GOAL_FOURIER = 14

N_RAYS = 36
DIM_CRITIC_OBS = DIM_ONBOARD + N_RAYS
DIM_CRITIC_AUG = DIM_CRITIC_OBS + N_RAYS

GRID_NX, GRID_NY = 105, 65
LOC_GRID_NX, LOC_GRID_NY = 10, 6
LOC_GRID_CELLS = LOC_GRID_NX * LOC_GRID_NY

GO2_MENAGERIE_RAW = 'https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_go2/'

# helpers

def cos_anneal(frac: float, start: float, end: float) -> float:
    frac = min(1., max(0., frac))
    return end + (start - end) * 0.5 * (1. + math.cos(math.pi * frac))

def select_device(device: str | None = None) -> torch.device:
    if exists(device):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def fetch_file(url: str, dst: Path) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents = True, exist_ok = True)
        urllib.request.urlretrieve(url, dst)
    return dst

def step_opt(opt, loss: Tensor, params, max_norm: float = 1., max_val: float | None = None):
    params = list(params)
    opt.zero_grad()
    loss.backward()
    clip_grad_norm_(params, max_norm)
    if exists(max_val):
        clip_grad_value_(params, max_val)
    opt.step()

def mean_or(values: list[float], fallback: float = 0.) -> float:
    return float(np.mean(values)) if values else fallback

# MJCF asset resolvers

def microduck_dir() -> Path:
    rel = Path('microduck_rl/src/mjlab_microduck/robot/microduck')
    here = Path(__file__).resolve().parent

    for root in (Path.home() / 'dl', here.parent, here):
        if (root / rel).exists():
            return root / rel

    target = here.parent / 'microduck_rl'
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(target)], check = True)
    return target / 'src/mjlab_microduck/robot/microduck'

def unitree_go2_dir() -> Path:
    here = Path(__file__).resolve().parent
    candidates = (
        here / '.cache/unitree_go2',
        here / 'assets/unitree_go2',
        here.parent / 'dog2go2/assets/unitree_go2',
        here.parent / 'supermimic-pytorch/results_unitree_dog/cache/unitree_go2',
        Path.home() / 'dl/dog2go2/assets/unitree_go2',
        Path.home() / 'dl/supermimic-pytorch/results_unitree_dog/cache/unitree_go2',
    )

    for cand in candidates:
        if (cand / 'go2.xml').is_file() and (cand / 'assets').is_dir():
            return cand

    dst = here / '.cache/unitree_go2'
    print(f'[Unitree Go2] Fetching MuJoCo Menagerie MJCF -> {dst}', flush = True)
    fetch_file(GO2_MENAGERIE_RAW + 'scene.xml', dst / 'scene.xml')
    go2_xml = fetch_file(GO2_MENAGERIE_RAW + 'go2.xml', dst / 'go2.xml').read_text()

    for mesh_el in ET.fromstring(go2_xml).findall('.//mesh'):
        fname = mesh_el.attrib['file']
        fetch_file(GO2_MENAGERIE_RAW + 'assets/' + fname, dst / 'assets' / fname)

    return dst

# apartment world scaling

@dataclass(frozen = True)
class WorldConfig:
    """Scale-parameterized apartment/office geometry derived from a robot's physical scale."""
    scale: float = 1.0
    robot_radius: float = 0.088
    grid_nx: int = GRID_NX
    grid_ny: int = GRID_NY
    base_half_w: float = 2.10
    base_half_h: float = 1.30

    def with_extent(self, base_half_w: float, base_half_h: float) -> WorldConfig:
        return WorldConfig(
            scale = self.scale,
            robot_radius = self.robot_radius,
            grid_nx = max(1, int(round(2. * base_half_w / 0.04))),
            grid_ny = max(1, int(round(2. * base_half_h / 0.04))),
            base_half_w = float(base_half_w),
            base_half_h = float(base_half_h),
        )

    @property
    def half_w(self) -> float:
        return self.base_half_w * self.scale

    @property
    def half_h(self) -> float:
        return self.base_half_h * self.scale

    @property
    def pos_scale(self) -> tuple[float, float]:
        return (self.half_w, self.half_h)

    @property
    def wall_thick(self) -> float:
        return 0.06 * self.scale

    @property
    def wall_height(self) -> float:
        return 0.28 * self.scale

    @property
    def goal_radius(self) -> float:
        return 0.20 * self.scale

    @property
    def goal_scale(self) -> float:
        return 1.60 * self.scale

    @property
    def lidar_max_range(self) -> float:
        return 2.00 * self.scale

    @property
    def door_vis_range(self) -> float:
        return 1.15 * self.scale

    @property
    def grid_res(self) -> float:
        return 0.04 * self.scale

    @property
    def park_z(self) -> float:
        return -5.0 * self.scale

    def grid_xy(self, ix, iy):
        x = -self.half_w + (ix + 0.5) * self.grid_res
        y = -self.half_h + (iy + 0.5) * self.grid_res
        return x, y

    def xy_to_grid(self, x: float, y: float) -> tuple[int, int]:
        ix = int(np.clip(math.floor((x + self.half_w) / self.grid_res), 0, self.grid_nx - 1))
        iy = int(np.clip(math.floor((y + self.half_h) / self.grid_res), 0, self.grid_ny - 1))
        return ix, iy

    def norm_xy(self, xy: Tensor) -> Tensor:
        return xy / xy.new_tensor(self.pos_scale)

    def augment_critic_obs(self, obs: Tensor) -> Tensor:
        clearance = obs[..., DIM_ONBOARD:] * (self.lidar_max_range - self.robot_radius)
        return safe_cat((obs, torch.exp(-clearance / (0.25 * self.scale))), dim = -1)

    def world_goal_to_event(self, pose: Tensor, goal_xy: Tensor, scale: float | None = None) -> Tensor:
        sc = default(scale, self.goal_scale)
        xy, cy, sy = pose[..., :2], pose[..., 2:3], pose[..., 3:4]

        rot = rearrange(safe_cat((cy, sy, -sy, cy), dim = -1), '... (i j) -> ... i j', i = 2, j = 2)
        dxy_body = einsum(rot, goal_xy - xy, '... i j, ... j -> ... i')
        dist = (reduce(dxy_body.square(), '... d -> ... 1', 'sum') + 1e-8).sqrt()

        return safe_cat((
            self.norm_xy(goal_xy),
            (dxy_body / sc).tanh(),
            (dist / sc).tanh(),
            dxy_body / (dist + 1e-4),
        ), dim = -1)

    def resolve_event(self, state: Tensor, event: Tensor) -> Tensor:
        if event.shape[-1] != 2:
            return event
        sc = state.new_tensor(self.pos_scale)
        pose = safe_cat((state[..., :2] * sc, state[..., 2:4]), dim = -1)
        return self.world_goal_to_event(pose, event * sc)

    def pose_from_obs(self, obs: Tensor) -> Tensor:
        return safe_cat((obs[..., :2] * obs.new_tensor(self.pos_scale), obs[..., 2:4]), dim = -1)

# robot embodiment specification

@dataclass(frozen = True)
class RobotSpec:
    """Structural robot specification (MJCF, morphology, joints) paired with EmbodimentTuning."""
    name: str
    display_name: str
    emoji: str
    morphology: str                                 # 'biped' | 'quadruped' | 'custom'
    trunk_body_name: str
    num_joints: int
    foot_geom_names: tuple[str, ...]
    foot_shape: str                                 # 'box' | 'sphere'
    gait_pairs: tuple[tuple[int, ...], ...]         # alternating swing groups for Phase 1 gait
    pose_stds: tuple[float, ...]
    leg_mask: tuple[bool, ...]
    mjcf_path: str | Callable[[], Path]
    tuning: EmbodimentTuning = MICRODUCK_TUNING

    # fixed simulation & actuator layout
    physics_dt: float = 1. / 250.
    n_substeps: int = 5
    low_steps_per_high: int = 25
    actuator_mode: str = 'position_mult'            # 'position_mult' | 'affine_pd' | 'raw'
    vel_norm_xy: float = 0.25
    vel_norm_w: float = 1.5

    # standing pose
    keyframe_name: str | None = None
    default_qpos: tuple[float, ...] | None = None
    default_ctrl: tuple[float, ...] | None = None

    # optional walker search paths relative to repo root / ~/dl
    walker_search_paths: tuple[str, ...] = ()

    @property
    def dim_proprio(self) -> int:
        return 6 + 2 * self.num_joints

    @property
    def num_feet(self) -> int:
        return len(self.foot_geom_names)

    @property
    def dim_wm_state(self) -> int:
        return self.dim_proprio + 4 + 4 * self.num_feet

    @property
    def world(self) -> WorldConfig:
        return WorldConfig(scale = self.tuning.world_scale, robot_radius = self.tuning.robot_radius)

    @property
    def action_scale_np(self) -> np.ndarray:
        scale = self.tuning.action_scale
        if isinstance(scale, (tuple, list)):
            return np.asarray(scale, dtype = np.float64)
        return np.full(self.num_joints, float(scale), dtype = np.float64)

    def resolve_assets(self) -> tuple[Path, Path, Path | None]:
        xml_path = Path(self.mjcf_path() if callable(self.mjcf_path) else self.mjcf_path).resolve()
        meshdir = xml_path.parent / 'assets' if (xml_path.parent / 'assets').is_dir() else xml_path.parent
        scene_xml = xml_path.parent / 'scene.xml'
        return xml_path, meshdir, scene_xml if scene_xml.is_file() else None

    def load_home_pose(self, model: mujoco.MjModel, scene_xml: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
        if exists(self.default_qpos) and exists(self.default_ctrl):
            return np.asarray(self.default_qpos, dtype = np.float64), np.asarray(self.default_ctrl, dtype = np.float64)

        if exists(self.keyframe_name):
            kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, self.keyframe_name)
            if kid >= 0:
                return model.key_qpos[kid, :7 + self.num_joints].copy(), model.key_ctrl[kid, :self.num_joints].copy()

            if exists(scene_xml) and scene_xml.is_file():
                key_el = ET.parse(str(scene_xml)).find(f".//key[@name='{self.keyframe_name}']")
                if exists(key_el):
                    qpos = np.fromstring(key_el.attrib['qpos'], sep = ' ', dtype = np.float64)
                    ctrl = np.fromstring(key_el.attrib['ctrl'], sep = ' ', dtype = np.float64)
                    return qpos, ctrl

        if model.nkey > 0:
            return model.key_qpos[0, :7 + self.num_joints].copy(), model.key_ctrl[0, :self.num_joints].copy()

        qpos = np.zeros(7 + self.num_joints, dtype = np.float64)
        qpos[2], qpos[3] = self.tuning.trunk_h_nom, 1.0
        return qpos, np.zeros(self.num_joints, dtype = np.float64)

    def configure_actuators(self, model: mujoco.MjModel) -> mujoco.MjModel:
        t = self.tuning
        model.opt.timestep = self.physics_dt

        if self.actuator_mode == 'position_mult':
            model.actuator_gainprm[:, 0] *= t.kp_mult
            model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
            model.actuator_biasprm[:, 2] = -t.kv
        elif self.actuator_mode == 'affine_pd':
            model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
            model.actuator_gainprm[:, 0] = t.kp
            model.actuator_biasprm[:, :3] = (0., -t.kp, -t.kd)
            model.actuator_forcelimited[:] = 1
            model.actuator_forcerange[:] = model.actuator_ctrlrange
            model.actuator_ctrllimited[:] = 0

        return model

    def trunk_body_id(self, model: mujoco.MjModel) -> int:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.trunk_body_name)
        return bid if bid > 0 else 1

    def find_walker(self, out_dir: Path) -> Path:
        here = Path(__file__).resolve().parent
        candidates = [
            out_dir / f'{self.name}_cmd_walker.pt',
            out_dir / 'supermimic_cmd_walker.pt',
            here / f'videos/{self.name}_apartment/supermimic_cmd_walker.pt',
            here / f'videos/{self.name}_walker/supermimic_cmd_walker.pt',
        ]

        for rel in self.walker_search_paths:
            p = Path(rel)
            if p.is_absolute():
                candidates.append(p)
            else:
                candidates.extend((here / rel, here.parent / rel, Path.home() / 'dl' / rel))

        return next((p for p in candidates if p.exists()), candidates[0])

# built-in robots

MICRODUCK_SPEC = RobotSpec(
    name = 'microduck',
    display_name = 'MicroDuck',
    emoji = '🦆',
    morphology = 'biped',
    trunk_body_name = 'trunk_base',
    num_joints = 14,
    foot_geom_names = ('left_foot_collision', 'right_foot_collision'),
    foot_shape = 'box',
    gait_pairs = ((0,), (1,)),
    pose_stds = (0.30, 0.05, 0.40, 0.40, 0.25, 0.35, 0.35, 0.35, 0.35, 0.30, 0.05, 0.40, 0.40, 0.25),
    leg_mask = (True,) * 5 + (False,) * 4 + (True,) * 5,
    mjcf_path = lambda: microduck_dir() / 'robot_groundcontact.xml',
    tuning = MICRODUCK_TUNING,
    keyframe_name = 'STAND',
    walker_search_paths = (
        'videos/microduck_apartment/supermimic_cmd_walker.pt',
        'survival-rl/videos/microduck_umaze_e2e/supermimic_cmd_walker.pt',
    ),
)

_GO2_Q_HOME = (0., 0.80, -1.60) * 4

UNITREE_GO2_SPEC = RobotSpec(
    name = 'unitree_go2',
    display_name = 'Unitree Go2',
    emoji = '🐕',
    morphology = 'quadruped',
    trunk_body_name = 'base',
    num_joints = 12,
    foot_geom_names = ('FL', 'FR', 'RL', 'RR'),
    foot_shape = 'sphere',
    gait_pairs = ((0, 3), (1, 2)),                  # diagonal trot: (FL, RR) vs (FR, RL)
    pose_stds = (0.18, 0.45, 0.55) * 4,
    leg_mask = (True,) * 12,
    mjcf_path = lambda: unitree_go2_dir() / 'go2.xml',
    tuning = UNITREE_GO2_TUNING,
    actuator_mode = 'affine_pd',
    vel_norm_xy = 1.0,
    vel_norm_w = 2.0,
    keyframe_name = 'home',
    default_qpos = (0., 0., 0.315, 1., 0., 0., 0., *_GO2_Q_HOME),
    default_ctrl = _GO2_Q_HOME,
    walker_search_paths = (
        'videos/unitree_go2_walker/supermimic_cmd_walker.pt',
        'videos/unitree_go2_apartment/supermimic_cmd_walker.pt',
    ),
)

ROBOT_REGISTRY: dict[str, RobotSpec] = {
    'microduck': MICRODUCK_SPEC,
    'unitree_go2': UNITREE_GO2_SPEC,
}
ROBOT_ALIASES: dict[str, str] = {
    'duck': 'microduck',
    'go2': 'unitree_go2',
    'unitree': 'unitree_go2',
    'quadruped': 'unitree_go2',
}
DEFAULT_ROBOT = MICRODUCK_SPEC
DEFAULT_WORLD = MICRODUCK_SPEC.world

def register_robot(spec: RobotSpec, aliases: tuple[str, ...] = ()):
    ROBOT_REGISTRY[spec.name] = spec
    for alias in aliases:
        ROBOT_ALIASES[alias] = spec.name

def list_robots() -> tuple[str, ...]:
    return tuple(ROBOT_REGISTRY)

def get_robot(name: str | RobotSpec = 'microduck') -> RobotSpec:
    if isinstance(name, RobotSpec):
        return name
    raw = name.lower().strip()
    key = ROBOT_ALIASES.get(raw, raw)
    if key not in ROBOT_REGISTRY:
        raise KeyError(f'Unknown robot {name!r}. Available: {list_robots()}')
    return ROBOT_REGISTRY[key]

# kinematics

def trunk_kinematics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    home_qpos: np.ndarray,
    vel_buf: np.ndarray,
    robot: RobotSpec = MICRODUCK_SPEC,
    trunk_body: int | None = None,
) -> dict:
    bid = default(trunk_body, lambda: robot.trunk_body_id(model))
    num_joints = robot.num_joints

    gravity_local = -np.einsum('ji,j->i', data.xmat[bid].reshape(3, 3), WORLD_UP)

    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel_buf, 1)
    ang_local = vel_buf[:3].copy()

    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel_buf, 0)
    lin_world = vel_buf[3:6].copy()

    qw, qx, qy, qz = data.qpos[3:7]
    yaw = math.atan2(2. * (qw * qz + qx * qy), 1. - 2. * (qy * qy + qz * qz))
    cy, sy = math.cos(yaw), math.sin(yaw)

    rot2d = np.array([[cy, sy], [-sy, cy]], dtype = np.float64)
    lin_body = np.array([
        cy * lin_world[0] + sy * lin_world[1],
        -sy * lin_world[0] + cy * lin_world[1],
        lin_world[2],
    ])

    q_rel = data.qpos[7:7 + num_joints] - home_qpos[7:7 + num_joints]
    dq = data.qvel[6:6 + num_joints]
    proprio = np.concatenate((gravity_local, ang_local, q_rel, dq)).astype(np.float32)

    return dict(
        x = float(data.qpos[0]),
        y = float(data.qpos[1]),
        cy = cy,
        sy = sy,
        rot2d = rot2d,
        upright = float(-gravity_local[2]),
        trunk_h = float(data.xpos[bid, 2]),
        ang_local = ang_local,
        lin_b = lin_body,
        proprio = proprio,
    )

# command-conditioned locomotion walker (Phase 1)

def build_walker_mlps(dim_proprio_in: int, dim_hidden: int, dim_cmd_emb: int, num_joints: int):
    proprio_enc = NormedMLP(dim_proprio_in, dim_hidden, dim_hidden, activation = SiLU())
    cmd_enc = MLP(DIM_CMD, dim_cmd_emb, dim_cmd_emb, activation = SiLU())
    head = NormedMLP(dim_hidden + dim_cmd_emb, dim_hidden, dim_hidden, num_joints, activation = SiLU())
    return proprio_enc, cmd_enc, head

class CommandWalkerActor(Module):
    """History-windowed proprioceptive MLP conditioned on continuous (vx, w) velocity commands."""
    def __init__(
        self,
        num_joints: int,
        dim_proprio: int,
        obs_window: int = 6,
        action_window: int = 3,
        dim_hidden: int = 256,
        dim_cmd_emb: int = 64,
        init_gain: float = 0.01,
    ):
        super().__init__()
        from supermimic_pytorch import HistoryWindow

        self.num_joints = num_joints
        self.dim_proprio = dim_proprio
        self.dim_action = num_joints
        self.obs_window = obs_window
        self.action_window = action_window
        self.dim_hidden = dim_hidden
        self.dim_cmd_emb = dim_cmd_emb

        self.obs_history = HistoryWindow(obs_window, dim_proprio, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, num_joints, lag = 1, pad_mode = 'zero')
        self.dim_proprio_in = obs_window * dim_proprio + action_window * num_joints
        self.dim_in = self.dim_proprio_in + DIM_CMD

        self.proprio_enc, self.cmd_enc, self.head = build_walker_mlps(self.dim_proprio_in, dim_hidden, dim_cmd_emb, num_joints)
        nn.init.orthogonal_(self.head.layers[-1][0].weight, gain = init_gain)
        nn.init.zeros_(self.head.layers[-1][0].bias)

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        x = safe_cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        if (pad := self.dim_in - size(x, '... [d]')) > 0:
            x = pad_right_at_dim(x, pad, dim = -1)

        proprio_emb = self.proprio_enc(x[..., :self.dim_proprio_in])
        cmd_emb = self.cmd_enc(x[..., self.dim_proprio_in:self.dim_in])
        return self.head(safe_cat((proprio_emb, cmd_emb), dim = -1)).tanh()

class LearnedCommandWalker(Module):
    """Inference wrapper compatible with both legacy MicroDuck and generalized RobotSpec checkpoints."""
    def __init__(self, ckpt_path: Path, robot: RobotSpec | None = None):
        super().__init__()
        ckpt = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
        spec = get_robot(ckpt['robot']) if (not exists(robot) and 'robot' in ckpt) else default(robot, MICRODUCK_SPEC)

        self.robot = spec
        self.num_joints = int(ckpt.get('num_joints', spec.num_joints))
        self.dim_proprio = int(ckpt.get('dim_proprio', spec.dim_proprio))
        self.obs_w = int(ckpt.get('obs_window', 6))
        self.act_w = int(ckpt.get('action_window', 3))

        dim_hidden = int(ckpt.get('dim_hidden', 256))
        dim_cmd_emb = int(ckpt.get('dim_cmd_emb', 64))
        dim_proprio_in = self.obs_w * self.dim_proprio + self.act_w * self.num_joints

        self.proprio_enc, self.cmd_enc, self.head = build_walker_mlps(dim_proprio_in, dim_hidden, dim_cmd_emb, self.num_joints)
        self.load_state_dict(ckpt['actor'])
        self.eval()

        norm = ckpt['obs_normalizer']
        self.obs_mean = norm['mean'].float()
        std = (norm['m2'].float() / norm['count'].float().clamp_min(1.) + 1e-8).sqrt()
        self.obs_std = std.maximum(norm['min_std'].float()) if 'min_std' in norm else std

        self.vx_max = float(ckpt.get('vx_max', spec.tuning.vx_max))
        self.w_max = float(ckpt.get('w_max', spec.tuning.w_max))
        self.cmd_scale = torch.tensor([self.vx_max, self.w_max], dtype = torch.float32)
        self.reset()

    def reset(self):
        self.obs_buf = None
        self.act_buf = torch.zeros((self.act_w, self.num_joints))

    @torch.no_grad()
    def step(self, proprio: np.ndarray, cmd: np.ndarray) -> np.ndarray:
        obs = rearrange((torch.from_numpy(proprio).float() - self.obs_mean) / self.obs_std, 'd -> 1 d')
        self.obs_buf = repeat(obs, '1 d -> w d', w = self.obs_w) if not exists(self.obs_buf) else torch.cat((self.obs_buf[1:], obs))

        hist = rearrange(safe_cat((self.obs_buf.reshape(-1), self.act_buf.reshape(-1))), 'd -> 1 d')
        cmd_norm = rearrange(torch.from_numpy(cmd).float() / self.cmd_scale, 'd -> 1 d')
        action = self.head(safe_cat((self.proprio_enc(hist), self.cmd_enc(cmd_norm)), dim = -1)).tanh()[0]

        self.act_buf = torch.cat((self.act_buf[1:], rearrange(action, 'd -> 1 d')))
        return action.numpy()

# Phase 1 SuperMimic open-floor environment & gait reward

OPEN_FLOOR_XML = """
<scene>
  <visual>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.32 0.32 0.32" specular="0.1 0.1 0.1"/>
    <global azimuth="135" elevation="-28" fovy="45" offwidth="720" offheight="540"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.72 0.78 0.84" rgb2="0.45 0.52 0.60" width="64" height="64"/>
    <texture type="2d" name="open_fl_tex" builtin="checker" mark="edge" rgb1="0.24 0.28 0.33" rgb2="0.19 0.23 0.28" markrgb="0.42 0.48 0.56" width="256" height="256"/>
    <material name="open_fl_mat" texture="open_fl_tex" texuniform="true" texrepeat="2 2"/>
  </asset>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" directional="true" diffuse="0.65 0.65 0.62"/>
    <geom name="floor" type="plane" pos="0 0 0" size="0 0 0.05" material="open_fl_mat" contype="1" conaffinity="1"/>
  </worldbody>
</scene>
"""

def build_open_floor_model(robot: RobotSpec) -> tuple[mujoco.MjModel, np.ndarray, np.ndarray]:
    xml_path, meshdir, scene_xml = robot.resolve_assets()
    root = ET.parse(str(xml_path)).getroot()

    compiler = root.find('compiler')
    if exists(compiler):
        compiler.set('meshdir', str(meshdir))
    else:
        ET.SubElement(root, 'compiler', meshdir = str(meshdir))

    scene = ET.fromstring(OPEN_FLOOR_XML)
    if not exists(root.find('visual')):
        root.append(scene.find('visual'))

    asset = root.find('asset')
    if not exists(asset):
        asset = ET.SubElement(root, 'asset')
    asset.extend(scene.find('asset'))

    worldbody = root.find('worldbody')
    assert exists(worldbody)
    worldbody.extend(scene.find('worldbody'))

    with tempfile.NamedTemporaryFile(mode = 'w', suffix = '.xml', delete = True) as f:
        f.write(ET.tostring(root, encoding = 'unicode'))
        f.flush()
        model = mujoco.MjModel.from_xml_path(f.name)

    robot.configure_actuators(model)
    home_qpos, home_ctrl = robot.load_home_pose(model, scene_xml)
    return model, home_qpos, home_ctrl

class OpenFloorRobotEnvs:
    """Vectorized open-floor MuJoCo environments for Phase 1 SuperMimic command-walker training."""
    def __init__(
        self,
        robot: RobotSpec,
        model: mujoco.MjModel,
        home_qpos: np.ndarray,
        home_ctrl: np.ndarray,
        num_envs: int = 16,
        horizon: int = 400,
        seed: int = 0,
    ):
        self.robot = robot
        self.model = model
        self.home_qpos = home_qpos.copy()
        self.home_ctrl = home_ctrl.copy()
        self.num_envs = num_envs
        self.horizon = horizon

        self.trunk_bid = robot.trunk_body_id(model)
        self.action_scale = robot.action_scale_np
        self.foot_geoms = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in robot.foot_geom_names], dtype = np.int64)
        assert (self.foot_geoms >= 0).all(), f'Missing foot geoms for {robot.name}: {robot.foot_geom_names}'

        self.foot_sizes = model.geom_size[self.foot_geoms].copy()
        self.foot_bodies = np.array([model.geom_bodyid[g] for g in self.foot_geoms], dtype = np.int64)
        self.non_foot_bodies = np.array([i for i in range(1, model.nbody) if i not in self.foot_bodies], dtype = np.int64)
        self.floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        self.foot_gid_to_idx = {int(g): idx for idx, g in enumerate(self.foot_geoms)}

        self.datas = [mujoco.MjData(model) for _ in range(num_envs)]
        self.rngs = [np.random.default_rng(seed + i) for i in range(num_envs)]
        self.steps = np.zeros(num_envs, dtype = np.int64)
        self.states = np.zeros((num_envs, robot.dim_wm_state), dtype = np.float32)
        self.contacts = np.zeros((num_envs, robot.num_feet), dtype = np.float32)
        self._vel_buf = np.zeros(6, dtype = np.float64)

        self.reset_all()

    def _foot_contacts(self, data: mujoco.MjData) -> tuple[np.ndarray, bool]:
        hits = np.zeros(self.robot.num_feet, dtype = np.float32)
        bad_floor = False

        for ci in range(data.ncon):
            g1 = int(data.contact[ci].geom1)
            g2 = int(data.contact[ci].geom2)
            if g1 != self.floor_gid and g2 != self.floor_gid:
                continue

            other = g2 if g1 == self.floor_gid else g1
            if other in self.foot_gid_to_idx:
                hits[self.foot_gid_to_idx[other]] = 1.0
            else:
                bad_floor = True

        return hits, bad_floor

    def _extract_state(self, data: mujoco.MjData) -> tuple[np.ndarray, float, float, float]:
        robot = self.robot
        kin = trunk_kinematics(self.model, data, self.home_qpos, self._vel_buf, robot = robot, trunk_body = self.trunk_bid)

        if robot.foot_shape == 'sphere':
            foot_min_z = data.geom_xpos[self.foot_geoms, 2] - self.foot_sizes[:, 0]
            foot_flat = np.ones(robot.num_feet, dtype = np.float64)
        else:
            rz = data.geom_xmat[self.foot_geoms, 6:9]
            foot_min_z = data.geom_xpos[self.foot_geoms, 2] - np.einsum('fi,fi->f', np.abs(rz), self.foot_sizes)
            foot_flat = np.abs(rz[:, 0])

        foot_vel_world = np.empty((robot.num_feet, 2))
        for fi, bid in enumerate(self.foot_bodies):
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, int(bid), self._vel_buf, 0)
            foot_vel_world[fi] = self._vel_buf[3:5]

        foot_vxy = np.einsum('ij,fj->fi', kin['rot2d'], foot_vel_world).reshape(-1)
        floor_clip = max(0., -float(data.xpos[self.non_foot_bodies, 2].min()))
        state = np.concatenate((kin['proprio'], kin['lin_b'], [kin['trunk_h']], foot_min_z, foot_flat, foot_vxy)).astype(np.float32)

        return state, kin['upright'], kin['trunk_h'], floor_clip

    def reset_one(self, idx: int, *, clean: bool = False):
        data = self.datas[idx]
        rng = self.rngs[idx]
        num_joints = self.robot.num_joints

        mujoco.mj_resetData(self.model, data)
        data.qpos[:len(self.home_qpos)] = self.home_qpos
        data.qvel[:] = 0.
        data.ctrl[:] = self.home_ctrl

        if not clean:
            data.qpos[2] += rng.uniform(0., 0.015 * self.robot.tuning.world_scale ** 0.3)
            data.qpos[7:7 + num_joints] += rng.uniform(-0.06, 0.06, size = num_joints)
            data.qvel[:] = rng.uniform(-0.12, 0.12, size = self.model.nv)

        mujoco.mj_forward(self.model, data)
        self.steps[idx] = 0
        self.states[idx], _, _, _ = self._extract_state(data)
        self.contacts[idx], _ = self._foot_contacts(data)

    def reset_all(self, *, clean: bool = False):
        for i in range(self.num_envs):
            self.reset_one(i, clean = clean)

    def step(self, actions: np.ndarray, *, auto_reset: bool = True):
        clipped = np.clip(np.asarray(actions, dtype = np.float64), -1., 1.)
        next_states = np.empty_like(self.states)
        next_contacts = np.empty_like(self.contacts)
        terms = np.zeros(self.num_envs, dtype = bool)
        truncs = np.zeros(self.num_envs, dtype = bool)
        robot = self.robot

        for i, data in enumerate(self.datas):
            data.ctrl[:] = self.home_ctrl + self.action_scale * clipped[i]
            mujoco.mj_step(self.model, data, nstep = robot.n_substeps)
            self.steps[i] += 1

            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                next_states[i] = self.states[i]
                next_contacts[i] = 0.
                terms[i] = True
            else:
                state, upright, trunk_h, floor_clip = self._extract_state(data)
                contacts, bad_floor = self._foot_contacts(data)
                next_states[i] = state
                next_contacts[i] = contacts
                t = robot.tuning
                terms[i] = (
                    (upright < t.min_upright - 0.05)
                    or (trunk_h < t.min_trunk_h)
                    or (floor_clip > 0.02)
                    or (bad_floor and t.terminate_on_body_floor)
                )
                truncs[i] = (self.steps[i] >= self.horizon) and not terms[i]

            if auto_reset and (terms[i] or truncs[i]):
                self.reset_one(i)
            else:
                self.states[i] = next_states[i]
                self.contacts[i] = next_contacts[i]

        return next_states, next_contacts, terms, truncs

def make_termination_fn(robot: RobotSpec):
    t = robot.tuning
    h_idx = robot.dim_proprio + 3
    h_thresh = max(t.min_trunk_h + 0.015, 0.62 * t.trunk_h_nom)
    h_slope = 9.6 / t.trunk_h_nom

    def termination_fn(next_states: Tensor, references = None) -> Tensor:
        p_tilt = torch.sigmoid((0.60 - (-next_states[..., 2])) * 18.)
        p_low = torch.sigmoid((h_thresh - next_states[..., h_idx]) * h_slope)
        return (1. - (1. - p_tilt) * (1. - p_low)).clamp(0., 1.)

    return termination_fn

class GeneralizedCommandReward(Module):
    """Morphology-agnostic command-conditioned locomotion reward for SuperMimic."""
    def __init__(self, robot: RobotSpec, leg_std_scale: float = 1.5, reward_scale: float = 0.25):
        super().__init__()
        self.robot = robot
        self.reward_scale = reward_scale
        self.termination_fn = make_termination_fn(robot)

        leg_mask = np.asarray(robot.leg_mask, dtype = bool)
        pose_stds = np.asarray(robot.pose_stds, dtype = np.float32)

        self.register_buffer('leg_stds', cast_tensor(pose_stds[leg_mask] * leg_std_scale, dtype = torch.float32))
        self.register_buffer('leg_idx', cast_tensor(np.flatnonzero(leg_mask), dtype = torch.long))
        self.register_buffer('other_idx', cast_tensor(np.flatnonzero(~leg_mask), dtype = torch.long))

    def forward(
        self,
        next_states: Tensor,
        references: Tensor,
        *,
        actions: Tensor | None = None,
        past_actions: Tensor | None = None,
        **_,
    ) -> Tensor:
        from supermimic_pytorch import action_smoothness_penalty

        robot = self.robot
        t = robot.tuning
        nj = robot.num_joints
        dp = robot.dim_proprio
        nf = robot.num_feet

        ang = next_states[..., 3:6]
        q_rel = next_states[..., 6:6 + nj].contiguous()
        dq = next_states[..., 6 + nj:dp]
        vx, vy, vz, trunk_h = (next_states[..., dp + k] for k in range(4))
        foot_min_z = next_states[..., dp + 4:dp + 4 + nf]
        foot_flat = next_states[..., dp + 4 + nf:dp + 4 + 2 * nf].clamp(0., 1.)
        foot_vxy = next_states[..., dp + 4 + 2 * nf:dp + 4 + 4 * nf]
        upright = (-next_states[..., 2]).clamp(-1., 1.)

        cmd = rearrange(references, 'b d -> b 1 d') if references.ndim == 2 else references
        cmd_vx, cmd_w = cmd[..., 0], cmd[..., 1]
        is_moving = ((cmd_vx.abs() > 0.12 * t.vx_max) | (cmd_w.abs() > 0.14 * t.w_max)).float()
        want_fwd = (cmd_vx > 0.18 * t.vx_max).float()

        stand = (
            torch.sigmoid((upright - 0.82) * 15.)
            * torch.sigmoid((trunk_h - 0.76 * t.trunk_h_nom) * (7.2 / t.trunk_h_nom))
        )

        # velocity & yaw-rate tracking
        vx_sig2 = (0.35 * t.vx_max) ** 2
        vx_stop_sig2 = (0.15 * t.vx_max) ** 2
        w_sig2 = (0.42 * t.w_max) ** 2

        r_vx_move = (
            5.0 * (torch.exp(-(vx - cmd_vx).square() / vx_sig2) - want_fwd * torch.exp(-cmd_vx.square() / vx_sig2))
            + 2.4 * want_fwd * torch.tanh(torch.minimum(vx, cmd_vx) / (0.60 * t.vx_max))
        )
        r_vx_stop = 5.0 * torch.exp(-vx.square() / vx_stop_sig2) - 4.0 * (vx / t.vx_max).square() - 2.0 * (vy / t.vx_max).square()
        r_w = t.yaw_reward_weight * (torch.exp(-(ang[..., 2] - cmd_w).square() / w_sig2) - ((ang[..., 2] - cmd_w) / t.w_max).square())
        r_vel = stand * (is_moving * r_vx_move + (1. - is_moving) * r_vx_stop + r_w)

        # uprightness & nominal trunk height band
        h_pen = (
            (F.relu(0.88 * t.trunk_h_nom - trunk_h) / t.trunk_h_nom).square()
            + 0.35 * (F.relu(trunk_h - 1.22 * t.trunk_h_nom) / t.trunk_h_nom).square()
        )
        r_alive = 0.8 * stand - 5.0 * (1. - upright).square() - 2.0 * h_pen - 3.5 * self.termination_fn(next_states)

        # posture & body stability
        leg_pen = reduce((q_rel.index_select(-1, self.leg_idx) / self.leg_stds).square(), '... j -> ...', 'mean')
        other_pen = reduce((q_rel.index_select(-1, self.other_idx) / 0.30).square(), '... j -> ...', 'mean') if len(self.other_idx) else 0.
        v_norm = max(t.vx_max, 0.2)

        r_stab = (
            -1.5 * (vy / v_norm).square()
            - 0.8 * (vz / v_norm).square()
            - 0.12 * reduce(ang[..., :2].square(), '... a -> ...', 'sum')
            - (0.35 + 0.50 * (1. - is_moving)) * leg_pen
            - 0.60 * other_pen
        )

        # alternating stride (biped) or diagonal trot (quadruped)
        clear = (foot_min_z / t.foot_clearance_target).clamp(0., 1.)
        pair_clrs = torch.stack([clear[..., list(grp)].mean(dim = -1) for grp in robot.gait_pairs], dim = -1)
        alt = pair_clrs * (1. - pair_clrs.flip(-1))
        sustained = rearrange(F.avg_pool1d(rearrange(alt, 'b t g -> b g t').contiguous(), 7, stride = 1, padding = 3), 'b g t -> b t g')
        pair_mean = reduce(pair_clrs, 'b t g -> b 1 g', 'mean')
        pair_sync_pen = sum(((clear[..., g[0]] - clear[..., g[1]]).square() for g in robot.gait_pairs if len(g) == 2), 0.)

        r_stride = stand * is_moving * (
            t.stride_reward_weight * reduce(sustained, '... g -> ...', 'sum')
            + 3.5 * reduce(pair_mean, '... g -> ...', 'min')
            - 2.5 * (pair_mean[..., 0] - pair_mean[..., 1]).square()
            - t.pair_sync_weight * pair_sync_pen
        )

        # foot clearance & stance contact quality
        f_speed_sq = reduce(rearrange(foot_vxy, '... (f xy) -> ... f xy', f = nf).square(), '... f xy -> ... f', 'sum') / max(t.vx_max, 0.25) ** 2
        sole_pen = -4.5 * reduce((1. - foot_flat).square(), '... f -> ...', 'sum') if robot.foot_shape != 'sphere' else 0.
        r_feet = (
            sole_pen
            - 3.0 * reduce(clear, '... f -> ...', 'prod')
            - 0.35 * reduce((1. - clear) * f_speed_sq, '... f -> ...', 'mean')
            - (2.0 / nf) * (1. - is_moving) * reduce(clear, '... f -> ...', 'sum')
        )

        # joint velocity & action smoothness
        r_smooth = -0.02 * reduce(dq.square(), '... j -> ...', 'mean')
        if exists(actions):
            r_smooth = (
                r_smooth
                - (3. / nj) * action_smoothness_penalty(actions, past_actions, order = 1)
                - (2. / nj) * action_smoothness_penalty(actions, past_actions, order = 2)
                - 0.03 * reduce(actions.square(), '... j -> ...', 'mean')
            )

        return (r_vel + r_alive + r_stab + r_stride + r_feet + r_smooth) * self.reward_scale

def scale_cmd(cmd: Tensor, robot: RobotSpec) -> Tensor:
    t = robot.tuning
    return cmd / cmd.new_tensor((t.vx_max, t.w_max))

def sample_commands(
    num_samples: int,
    device: torch.device,
    robot: RobotSpec,
    cmd_mix: float = 1.,
    p_stop: float | None = None,
    p_straight: float = 0.25,
) -> Tensor:
    t = robot.tuning
    vx_hi, w_hi = t.vx_max, t.w_max
    p_stop = default(p_stop, t.p_stop)

    if cmd_mix < 0.05:
        vx = uniform((num_samples,), 0.65 * vx_hi, vx_hi, device = device)
        w = uniform((num_samples,), -0.10 * w_hi, 0.10 * w_hi, device = device)
        return torch.stack((vx, w), dim = -1)

    w_lim = max(0.15 * w_hi, w_hi * cmd_mix)
    stop_p = p_stop * cmd_mix
    u = uniform((num_samples,), 0., 1., device = device)

    vx = torch.where(
        u < stop_p,
        0.,
        torch.where(
            u < stop_p + p_straight,
            uniform((num_samples,), 0.55 * vx_hi, vx_hi, device = device),
            uniform((num_samples,), 0., vx_hi, device = device),
        ),
    )
    w = torch.where(
        u < stop_p,
        0.,
        torch.where(
            u < stop_p + p_straight,
            uniform((num_samples,), -0.10 * w_hi, 0.10 * w_hi, device = device),
            uniform((num_samples,), -w_lim, w_lim, device = device),
        ),
    )
    return torch.stack((vx, w), dim = -1)

class WalkerDeployer:
    def __init__(self, robot: RobotSpec, actor: CommandWalkerActor, obs_normalizer, batch_size: int, device: torch.device, noise: float = 0.):
        self.robot = robot
        self.actor = actor
        self.obs_normalizer = obs_normalizer
        self.noise = noise
        self.device = device

        self.obs_cache = None
        self.action_cache = actor.action_history.init_cache(batch_size, device = device)
        self.ar_noise = torch.zeros((batch_size, robot.num_joints), device = device)

    def __call__(self, state_or_proprio: Tensor, cmd_scaled: Tensor, *, random: bool = False) -> Tensor:
        obs = self.obs_normalizer.normalize(state_or_proprio[..., :self.robot.dim_proprio])
        obs_window, self.obs_cache = self.actor.obs_history.step(obs, self.obs_cache)
        past_actions = self.actor.action_history.read(self.action_cache)

        if random or self.noise > 0.:
            rho = 0.90 if random else 0.85
            self.ar_noise = rho * self.ar_noise + math.sqrt(1. - rho * rho) * torch.randn_like(self.ar_noise)

        if random:
            action = (self.ar_noise * 0.50).clamp(-1., 1.)
        else:
            feat = safe_cat((
                rearrange(obs_window, 'b w d -> b (w d)'),
                rearrange(past_actions, 'b w d -> b (w d)'),
                cmd_scaled,
            ), dim = -1)
            action = self.actor(feat)
            if self.noise > 0.:
                action = (action + self.ar_noise * self.noise).clamp(-1., 1.)

        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return action

    def reset(self, done: Tensor | None = None):
        done = default(done, lambda: torch.ones(self.ar_noise.shape[0], dtype = torch.bool, device = self.device))
        if exists(self.obs_cache):
            self.obs_cache = self.actor.obs_history.reset(self.obs_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.ar_noise[done] = 0.

# evaluation & video rendering

@torch.no_grad()
def eval_command_walker(
    robot: RobotSpec,
    model: mujoco.MjModel,
    home_qpos: np.ndarray,
    home_ctrl: np.ndarray,
    actor: CommandWalkerActor,
    obs_normalizer,
    device: torch.device,
    horizon: int = 300,
    stop_switch_step: int = 100,
    eval_seed: int = 99_000,
) -> dict:
    t = robot.tuning
    vx, w = t.vx_max, t.w_max
    test_cmds = np.array([
        [0.90 * vx, 0.], [0.90 * vx, 0.],
        [0.75 * vx, 0.48 * w], [0.75 * vx, -0.48 * w],
        [0.65 * vx, 0.88 * w], [0.65 * vx, 0.88 * w],
        [0.65 * vx, -0.88 * w], [0.65 * vx, -0.88 * w],
        [0.85 * vx, 0.], [0.85 * vx, 0.],
    ], dtype = np.float32)

    num_eval = len(test_cmds)
    envs = OpenFloorRobotEnvs(robot, model, home_qpos, home_ctrl, num_envs = num_eval, horizon = horizon, seed = eval_seed)
    envs.reset_all(clean = True)
    deployer = WalkerDeployer(robot, actor, obs_normalizer, num_eval, device)

    dp = robot.dim_proprio
    nf = robot.num_feet

    alive = np.ones(num_eval, dtype = bool)
    surv_steps = np.zeros(num_eval, dtype = np.int64)
    air_steps = np.zeros((2, nf), dtype = np.int64)
    peak_clear = np.zeros((2, nf))

    vx_straight, w_left, w_right, stop_speed, peak_clrs_mm = [], [], [], [], []

    with temp_eval(actor):
        for t in range(horizon):
            if not alive.any():
                break

            cur_cmd = test_cmds.copy()
            if t >= stop_switch_step:
                cur_cmd[8:] = 0.

            states_t = cast_tensor(envs.states, device = device)
            cmd_t = scale_cmd(cast_tensor(cur_cmd, device = device), robot)
            actions = deployer(states_t, cmd_t).cpu().numpy()
            next_st, next_c, term, trunc = envs.step(actions, auto_reset = False)
            surv_steps += alive

            for i in np.flatnonzero(alive[:2]):
                for fi in range(nf):
                    if next_c[i, fi] <= 0.5:
                        air_steps[i, fi] += 1
                        peak_clear[i, fi] = max(peak_clear[i, fi], float(next_st[i, dp + 4 + fi]))
                    elif air_steps[i, fi] > 0:
                        peak_clrs_mm.append(peak_clear[i, fi] * 1000.)
                        air_steps[i, fi] = 0
                        peak_clear[i, fi] = 0.

            if t >= 50:
                vx_straight.extend(next_st[:2, dp][alive[:2]].tolist())
                w_left.extend(next_st[4:6, 5][alive[4:6]].tolist())
                w_right.extend(next_st[6:8, 5][alive[6:8]].tolist())
                if t >= stop_switch_step + 40:
                    stop_speed.extend(np.hypot(next_st[8:, dp], next_st[8:, dp + 1])[alive[8:]].tolist())

            alive &= ~(term | trunc)

    return dict(
        surv = float(surv_steps.mean() / horizon),
        surv_str = float(surv_steps[:2].mean() / horizon),
        vx = mean_or(vx_straight),
        w_l = mean_or(w_left),
        w_r = mean_or(w_right),
        stop_v = mean_or(stop_speed, fallback = 1.),
        clr_mm = mean_or(peak_clrs_mm),
    )

def score_walker_eval(ev: dict, robot: RobotSpec) -> float:
    t = robot.tuning
    turn_score = min(1., max(0., ev['w_l']) / (0.72 * t.w_max)) + min(1., max(0., -ev['w_r']) / (0.72 * t.w_max))
    return (
        5.0 * ev['surv']
        + min(1., max(0., ev['vx']) / (0.80 * t.vx_max))
        + turn_score
        + 0.8 * max(0., 1. - ev['stop_v'] / (0.30 * t.vx_max))
        + 0.3 * min(1., ev['clr_mm'] / (500. * t.foot_clearance_target))
    )

def is_gait_mastered(ev: dict, robot: RobotSpec) -> bool:
    t = robot.tuning
    return (
        ev['surv'] >= 0.99
        and ev['vx'] >= 0.68 * t.vx_max
        and ev['w_l'] >= 0.70 * t.w_max
        and ev['w_r'] <= -0.70 * t.w_max
        and ev['stop_v'] <= 0.25 * t.vx_max
        and ev['clr_mm'] >= 350. * t.foot_clearance_target
    )

def save_phase1_filmstrip(
    robot: RobotSpec,
    frames: list[np.ndarray],
    traj_xy: list[tuple[float, float]],
    traj_phase: list[str],
    schedule: tuple,
    seg_steps: int,
    out_path: Path,
):
    xy = np.array(traj_xy)
    fig, axes = plt.subplots(2, 4, figsize = (16., 7.2), dpi = 120)

    for ax, idx in zip(axes.flat[:7], np.linspace(0, len(frames) - 1, min(7, len(frames)), dtype = int)):
        ax.imshow(frames[int(idx)])
        phase = traj_phase[min(int(idx) * 2, len(traj_phase) - 1)]
        ax.set_title(f't={idx * 2 / 50.:.1f}s | {phase}', fontsize = 8.5)
        ax.axis('off')

    ax_top = axes.flat[-1]
    for k, (_, _, name, color) in enumerate(schedule):
        sl = slice(k * seg_steps, min((k + 1) * seg_steps, len(xy)))
        if sl.start < len(xy):
            ax_top.plot(xy[sl, 0], xy[sl, 1], color = color, lw = 2.5, label = name)

    ax_top.scatter([xy[0, 0]], [xy[0, 1]], c = 'black', s = 40, zorder = 5, label = 'Start')
    ax_top.set(aspect = 'equal', title = f'{robot.display_name} Top-down XY')
    ax_top.grid(alpha = 0.3)
    ax_top.legend(fontsize = 7)

    plt.tight_layout()
    plt.savefig(str(out_path), bbox_inches = 'tight')
    plt.close()

@torch.no_grad()
def render_phase1_video(
    robot: RobotSpec,
    ckpt_path: Path,
    video_path: Path,
    seg_steps: int = 200,
    width: int = 640,
    height: int = 480,
) -> tuple[int, bool]:
    walker = LearnedCommandWalker(ckpt_path, robot = robot)
    model, home_qpos, home_ctrl = build_open_floor_model(robot)
    model.vis.global_.offwidth = max(width, 720)
    model.vis.global_.offheight = max(height, 540)

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:len(home_qpos)] = home_qpos
    data.ctrl[:] = home_ctrl
    mujoco.mj_forward(model, data)
    walker.reset()

    view_opt = mujoco.MjvOption()
    view_opt.geomgroup[3:5] = 0
    renderer = mujoco.Renderer(model, height = height, width = width)

    t = robot.tuning
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 1.35 * max(1.0, t.world_scale * 0.65)
    cam.azimuth = 135.
    cam.elevation = -26.

    vx, w = t.vx_max, t.w_max
    schedule = (
        (0.90 * vx, 0., 'Straight', '#1f77b4'),
        (0.70 * vx, 0.90 * w, 'Left Turn', '#2ca02c'),
        (0.70 * vx, -0.90 * w, 'Right Turn', '#d62728'),
        (0., 0., 'Stop', '#9467bd'),
    )

    vel_buf = np.zeros(6)
    frames, traj_xy, traj_phase = [], [], []
    fell = False
    step_total = 0
    trunk_bid = robot.trunk_body_id(model)
    action_scale = robot.action_scale_np

    with tqdm(total = len(schedule) * seg_steps, desc = f'[P1 {robot.name}] Rendering video', unit = 'step') as pbar:
        for vx_c, w_c, name, _ in schedule:
            cmd = np.array([vx_c, w_c], dtype = np.float32)
            label = f'{name} ({vx_c:.2f}, {w_c:+.2f})'
            pbar.set_postfix(cmd = name, refresh = False)

            for _ in range(seg_steps):
                kin = trunk_kinematics(model, data, home_qpos, vel_buf, robot = robot, trunk_body = trunk_bid)
                data.ctrl[:] = home_ctrl + action_scale * walker.step(kin['proprio'], cmd).astype(np.float64)
                mujoco.mj_step(model, data, nstep = robot.n_substeps)

                traj_xy.append((float(data.qpos[0]), float(data.qpos[1])))
                traj_phase.append(label)

                if divisible_by(step_total, 2):
                    cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), t.trunk_h_nom]
                    renderer.update_scene(data, camera = cam, scene_option = view_opt)
                    frames.append(renderer.render().copy())

                step_total += 1
                pbar.update(1)
                if kin['upright'] < t.min_upright or kin['trunk_h'] < t.min_trunk_h:
                    fell = True
                    break

            if fell:
                break

        renderer.close()

    if frames:
        video_path.parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(str(video_path), frames, fps = 25, codec = 'libx264', quality = 8, macro_block_size = 1)
        save_phase1_filmstrip(robot, frames, traj_xy, traj_phase, schedule, seg_steps, video_path.with_name('phase1_filmstrip.png'))

    return step_total, fell

# Phase 1 SuperMimic trainer

def train_phase1_walker(
    robot: str | RobotSpec = 'unitree_go2',
    ckpt_path: str | Path | None = None,
    *,
    device: str | torch.device | None = None,
    iterations: int = 220,
    num_envs: int = 16,
    horizon: int = 400,
    obs_window: int = 6,
    action_window: int = 3,
    wm_horizon: int = 16,
    imag_horizon: int = 32,
    batch_size: int = 256,
    replay_capacity: int = 160_000,
    warmup_steps: int = 260,
    warmup_wm_updates: int = 300,
    collect_steps: int = 32,
    wm_updates: int = 16,
    policy_updates: int = 4,
    critic_updates: int = 4,
    eval_every: int = 15,
    render_video: bool = True,
    seed: int = 42,
) -> Path:
    from memmap_replay_buffer import StreamReplayBuffer
    from supermimic_pytorch import Critic, SuperMimic, WorldModel, WorldModelTrainer

    spec = get_robot(robot)
    dev = device if isinstance(device, torch.device) else select_device(device)
    out_ckpt = Path(ckpt_path) if exists(ckpt_path) else Path(f'videos/{spec.name}_walker/supermimic_cmd_walker.pt')
    out_ckpt.parent.mkdir(parents = True, exist_ok = True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    mj_model, home_qpos, home_ctrl = build_open_floor_model(spec)
    train_envs = OpenFloorRobotEnvs(spec, mj_model, home_qpos, home_ctrl, num_envs = num_envs, horizon = horizon, seed = seed)

    num_joints = spec.num_joints
    dim_proprio = spec.dim_proprio
    dim_state = spec.dim_wm_state
    num_feet = spec.num_feet

    actor = CommandWalkerActor(num_joints, dim_proprio, obs_window = obs_window, action_window = action_window).to(dev)
    ema_actor = EMA(actor, beta = 0.98, include_online_model = False, update_after_step = 0, update_every = 1).to(dev)

    world_model = WorldModel(
        dim_state = dim_state,
        dim_action = num_joints,
        dim_sim_context = 0,
        dim_hiddens = (512, 512, 512),
        activation = SiLU(),
        normed_mlp = True,
        pred_residual_state = True,
        pred_terminal = False,
        pred_reward = False,
        num_contacts = num_feet,
        contact_loss_weight = 0.1,
        rollout_loss_decay = 0.95,
        state_noise_scale = 0.01,
        state_normalizer = True,
    ).to(dev)

    critic = Critic(
        dim_state = dim_state,
        dim_goal = DIM_CMD,
        dim_sim_context = 0,
        dim_hiddens = (256, 256),
        activation = SiLU(),
        normed_mlp = True,
        state_normalizer = world_model.state_normalizer,
    ).to(dev)

    reward_fn = GeneralizedCommandReward(spec).to(dev)
    termination_fn = make_termination_fn(spec)

    supermimic = SuperMimic(
        actor = actor,
        world_model = world_model,
        critic = critic,
        use_ema_critic = True,
        critic_ema_decay = 0.99,
        state_to_obs = lambda s, _: s[..., :dim_proprio],
        obs_history = actor.obs_history,
        action_history = actor.action_history,
        obs_normalizer = True,
        reward_fn = reward_fn,
        termination_fn = termination_fn,
        discount_factor = 0.99,
        observation_noise_scale = 0.01,
        use_median_grad_clip = True,
        risk_aversion = 0.5,
    ).to(dev)

    wm_trainer = WorldModelTrainer(
        world_model,
        lr = 5e-4,
        weight_decay = 1e-2,
        lr_end = 5e-5,
        total_steps = warmup_wm_updates + iterations * wm_updates,
    )
    actor_opt = AdamW(actor.parameters(), lr = 3e-4, betas = (0.9, 0.95), weight_decay = 1e-5)
    critic_opt = AdamW(critic.parameters(), lr = 3e-4, weight_decay = 1e-5)

    buffer = StreamReplayBuffer(
        num_streams = num_envs,
        capacity = replay_capacity,
        fields = dict(
            state = ('float', dim_state),
            action = ('float', num_joints),
            next_state = ('float', dim_state),
            contacts = ('float', num_feet),
            cmd = ('float', DIM_CMD),
            terminal = 'float',
            is_real = ('bool', (), False),
        ),
    )

    real_only = dict(is_real = True)
    recent_mix = [(0.5, dict(max_age = 40_000)), (0.5, dict())]
    deployer = WalkerDeployer(spec, actor, supermimic.obs_normalizer, num_envs, dev, noise = 0.22)
    env_cmds = sample_commands(num_envs, torch.device('cpu'), spec, cmd_mix = 0.).numpy()
    cmd_timers = rng.integers(35, 95, size = num_envs)
    total_steps = 0
    t_start = time.perf_counter()

    def collect(n_steps: int, *, random: bool = False, noise: float = 0.22, cmd_mix: float = 1., desc: str | None = None):
        nonlocal total_steps
        deployer.noise = noise
        zero_act = np.zeros(num_joints, dtype = np.float32)
        loop = tqdm(range(n_steps), desc = desc, unit = 'step') if exists(desc) else range(n_steps)

        with temp_eval(actor), torch.no_grad():
            for _ in loop:
                cur_state = train_envs.states.copy()
                cmd_scaled = scale_cmd(cast_tensor(env_cmds, device = dev), spec)
                act_np = deployer(cast_tensor(cur_state, device = dev), cmd_scaled, random = random).cpu().numpy()
                next_state, next_contacts, term, trunc = train_envs.step(act_np, auto_reset = True)
                done = term | trunc

                for i in range(num_envs):
                    buffer.store_step(
                        i,
                        state = cur_state[i],
                        action = act_np[i],
                        next_state = next_state[i],
                        contacts = next_contacts[i],
                        cmd = env_cmds[i],
                        terminal = float(term[i]),
                        is_real = True,
                    )
                    if term[i]:
                        for _ in range(wm_horizon - 1):
                            buffer.store_step(
                                i,
                                state = next_state[i],
                                action = zero_act,
                                next_state = next_state[i],
                                contacts = next_contacts[i],
                                cmd = env_cmds[i],
                                terminal = 1.,
                                is_real = False,
                            )

                    cmd_timers[i] -= 1
                    if done[i] or cmd_timers[i] <= 0:
                        if done[i]:
                            buffer.end_episode(i)
                        env_cmds[i] = sample_commands(1, torch.device('cpu'), spec, cmd_mix = cmd_mix)[0].numpy()
                        cmd_timers[i] = int(rng.integers(35, 95))

                total_steps += num_envs
                if done.any():
                    deployer.reset(cast_tensor(done, device = dev))

    def save_ckpt(ev: dict):
        torch.save(dict(
            robot = spec.name,
            num_joints = num_joints,
            dim_proprio = dim_proprio,
            vx_max = spec.tuning.vx_max,
            w_max = spec.tuning.w_max,
            obs_window = obs_window,
            action_window = action_window,
            dim_hidden = actor.dim_hidden,
            dim_cmd_emb = actor.dim_cmd_emb,
            actor = ema_actor.ema_model.state_dict(),
            obs_normalizer = supermimic.obs_normalizer.state_dict(),
            eval = ev,
        ), out_ckpt)

    print(f'[Phase 1] Training {num_joints}-DoF {spec.display_name} ({spec.morphology}) walker ({iterations} iters, device={dev})', flush = True)
    wm_fit_kwargs = dict(
        batch_size = batch_size,
        horizon = wm_horizon,
        fields = ('state', 'action', 'next_state', 'contacts'),
        sample_kwargs = dict(mixture = recent_mix),
    )

    collect(warmup_steps, random = True, cmd_mix = 0., desc = f'[P1 {spec.name}] Warmup collect')
    warm_states = buffer.sample(min(2048, total_steps), filter_fields = real_only, fields = ('state',), device = dev)['state'][:, :dim_proprio]
    supermimic.obs_normalizer.update(warm_states)

    wm_loss = 0.
    with tqdm(range(warmup_wm_updates), desc = f'[P1 {spec.name}] Warmup world model', unit = 'upd') as pbar:
        for _ in pbar:
            wm_loss = wm_trainer.fit(buffer, 1, **wm_fit_kwargs)
            pbar.set_postfix(loss = f'{wm_loss:.4f}', refresh = False)

    best_score = -float('inf')
    gait_unlocked_it = None
    last_ev = None
    seed_horizon = max(obs_window, action_window + 1)

    with tqdm(range(1, iterations + 1), desc = f'[P1 {spec.name}] Gait training', unit = 'it') as pbar:
        for it in pbar:
            frac = (it - 1) / max(1, iterations - 1)
            if not exists(gait_unlocked_it) and it >= min(90, int(iterations * 0.45)):
                gait_unlocked_it = it

            cmd_mix = 0. if not exists(gait_unlocked_it) else min(1., (it - gait_unlocked_it + 1) / 20.)
            if exists(gait_unlocked_it):
                lr = cos_anneal((it - gait_unlocked_it) / max(1, iterations - gait_unlocked_it), 3e-4, 4e-5)
                for pg in actor_opt.param_groups:
                    pg['lr'] = lr

            collect(collect_steps, noise = 0.22 + (0.06 - 0.22) * frac, cmd_mix = cmd_mix)
            wm_loss = wm_trainer.fit(buffer, wm_updates, **wm_fit_kwargs)
            actor.train()
            cur_risk = cos_anneal(frac, 0.5, 0.)

            for _ in range(policy_updates):
                seed_batch = buffer.sample(
                    batch_size,
                    horizon = seed_horizon,
                    filter_fields = real_only,
                    window_filter_mode = 'all',
                    mixture = recent_mix,
                    to_named_tuple = ('state', 'action'),
                    device = dev,
                )
                start_state = seed_batch.state[:, -1].contiguous()
                cmd = sample_commands(batch_size, dev, spec, cmd_mix = cmd_mix)
                cmd_scaled = scale_cmd(cmd, spec)

                rollout = supermimic(
                    start_state,
                    actor_cond = cmd_scaled,
                    references = cmd,
                    past_obs = seed_batch.state[:, :-1, :dim_proprio].contiguous(),
                    past_actions = seed_batch.action[:, -(action_window + 1):-1].contiguous(),
                    num_rollout_timesteps = imag_horizon,
                )
                with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                    v0 = supermimic.target_critic(start_state, cmd_scaled)

                actor_loss = supermimic.actor_loss(
                    rollout.rewards,
                    pred_terminal = rollout.terminals,
                    final_state = rollout.states[:, -1],
                    final_goal = cmd_scaled,
                    baseline_value = v0,
                    risk_aversion = cur_risk,
                )
                step_opt(actor_opt, actor_loss, actor.parameters(), max_norm = 1., max_val = 0.1)
                ema_actor.update()

                for c_idx in range(critic_updates):
                    if divisible_by(c_idx, 2):
                        critic_loss = supermimic.critic_loss(rollout.states, rollout.rewards, goals = cmd_scaled, pred_terminal = rollout.terminals, lam = 0.95)
                    else:
                        real_batch = buffer.sample(
                            batch_size,
                            horizon = 24,
                            max_age = 30_000,
                            fallback_on_empty = True,
                            to_named_tuple = ('state', 'action', 'next_state', 'terminal', 'cmd'),
                            device = dev,
                        )
                        with torch.no_grad():
                            real_rewards = reward_fn(real_batch.next_state, real_batch.cmd, actions = real_batch.action)
                        critic_loss = supermimic.critic_loss(
                            safe_cat((real_batch.state, real_batch.next_state[:, -1:]), dim = 1),
                            real_rewards,
                            goals = scale_cmd(safe_cat((real_batch.cmd, real_batch.cmd[:, -1:]), dim = 1), spec),
                            pred_terminal = real_batch.terminal,
                            lam = 0.95,
                        )
                    step_opt(critic_opt, critic_loss, critic.parameters(), max_norm = 1.)
                    supermimic.update_ema()

            postfix = dict(mix = f'{cmd_mix:.2f}', wm = f'{wm_loss:.4f}')
            if exists(last_ev):
                postfix.update(surv = f'{last_ev["surv"] * 100:.0f}%', vx = f'{last_ev["vx"]:+.2f}')

            if divisible_by(it, eval_every) or it == iterations:
                ev = eval_command_walker(spec, mj_model, home_qpos, home_ctrl, ema_actor.ema_model, supermimic.obs_normalizer, dev)
                last_ev = ev

                min_clr_unlock = max(4.0, 250. * spec.tuning.foot_clearance_target)
                if not exists(gait_unlocked_it) and ev['surv_str'] >= 0.95 and ev['vx'] >= 0.40 * spec.tuning.vx_max and ev['clr_mm'] >= min_clr_unlock:
                    gait_unlocked_it = it
                    tqdm.write(f'  [P1 {spec.name}] Straight gait unlocked at it {it} -> ramping full commands')

                score = score_walker_eval(ev, spec)
                if score > best_score and (cmd_mix >= 0.8 or it == iterations):
                    best_score = score
                    save_ckpt(ev)

                postfix.update(surv = f'{ev["surv"] * 100:.0f}%', vx = f'{ev["vx"]:+.2f}')
                tqdm.write(
                    f'  [P1 {spec.name}] it {it:3d}/{iterations} (mix={cmd_mix:.2f}) | wm={wm_loss:.4f} | surv={ev["surv"] * 100:4.0f}% '
                    f'| vx={ev["vx"]:+.2f}m/s | wL={ev["w_l"]:+.2f} wR={ev["w_r"]:+.2f} | stop_v={ev["stop_v"]:.3f} | clr={ev["clr_mm"]:4.1f}mm | {time.perf_counter() - t_start:5.1f}s'
                )
                if cmd_mix >= 1. and is_gait_mastered(ev, spec):
                    tqdm.write(f'  [P1 {spec.name}] Early stop at it {it}: all maneuvers mastered')
                    pbar.set_postfix(**postfix)
                    break

            pbar.set_postfix(**postfix)

    if not out_ckpt.exists() and exists(last_ev):
        save_ckpt(last_ev)

    if render_video and out_ckpt.exists():
        video_path = out_ckpt.with_name('phase1_commands.mp4')
        steps, fell = render_phase1_video(spec, out_ckpt, video_path)
        print(f'[Phase 1 Done] {out_ckpt} | switch test: {steps}/800 fell={fell} | {video_path} ({time.perf_counter() - t_start:.1f}s)', flush = True)
    else:
        print(f'[Phase 1 Done] {out_ckpt} ({time.perf_counter() - t_start:.1f}s)', flush = True)

    return out_ckpt

# CLI

def cli_list_robots():
    for name, spec in ROBOT_REGISTRY.items():
        t = spec.tuning
        print(f'{name:14s} | {spec.display_name:12s} | {spec.morphology:9s} | joints={spec.num_joints:2d} | scale={t.world_scale:.1f}x | r={t.robot_radius:.3f}m')

def cli_smoke_test():
    for name in ROBOT_REGISTRY:
        spec = get_robot(name)
        model, home_qpos, home_ctrl = build_open_floor_model(spec)
        envs = OpenFloorRobotEnvs(spec, model, home_qpos, home_ctrl, num_envs = 4, horizon = 20)
        states, contacts, terms, _ = envs.step(np.zeros((4, spec.num_joints), np.float32))
        reward_fn = GeneralizedCommandReward(spec)
        rews = reward_fn(torch.from_numpy(states[:, None]).repeat(1, 5, 1), torch.tensor([[0.5 * spec.tuning.vx_max, 0.]] * 4, dtype = torch.float32))
        print(f'[OK] {name}: state={states.shape}, contacts={contacts.shape}, term={terms.tolist()}, rew={rews.mean().item():.3f}')

def cli_render_walker(robot: str = 'unitree_go2', ckpt_path: str | None = None, video_path: str | None = None):
    spec = get_robot(robot)
    ckpt = Path(ckpt_path) if exists(ckpt_path) else spec.find_walker(Path(f'videos/{spec.name}_walker'))
    out_video = Path(video_path) if exists(video_path) else ckpt.with_name('phase1_commands.mp4')
    steps, fell = render_phase1_video(spec, ckpt, out_video)
    print(f'Rendered {out_video}: steps={steps}/800 fell={fell}')

if __name__ == '__main__':
    fire.Fire(dict(
        list_robots = cli_list_robots,
        smoke_test = cli_smoke_test,
        train_walker = train_phase1_walker,
        render_walker = cli_render_walker,
    ))
