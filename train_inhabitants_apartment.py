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
Factorized 4-Head Safe-CRL + 360-Degree Surround-Vision MicroDuck Apartment Navigation
with Animated Moving Inhabitants (Toy Dog, Toy Cat, Miniature Human, and Toy Toddler).

Safety Contract (learned purely via 4 factorized one-bit Safe-CRL survival heads):
  Head 0 (static_col,      gamma=0.65): avoid static walls, furniture, clutter
  Head 1 (fall,            gamma=0.65): maintain stable bipedal locomotion
  Head 2 (dynamic_dir_col, gamma=0.72): never collide with or advance toward an NPC in motion direction
  Head 3 (vicinity_yield,  gamma=0.10): always stay still whenever an NPC moves into unobstructed vicinity

Pipeline:
  Stage 2A: Pure Hyperbolic Geodesic LatentRolloutContrastiveRL + 4-Head TwinSurvivalPredictor AWR Teacher
  Stage 2B: Deployed 4-Camera 360° Surround VisionSimba + GRU Student (ZERO LiDAR / ZERO oracle NPC coords at eval)
"""

from __future__ import annotations

import copy
import math
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
if sys.platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL', 'egl')
warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')

import fire
import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import einsum, rearrange, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import ReplayBuffer
from torch_einops_utils import (
    cast_tensor,
    frozen,
    lens_to_mask,
    masked_mean,
    safe_cat,
    shift_right,
    temp_eval,
    tree_map_tensor_to_device,
    z_score,
)
from torch_einops_utils.shape import default, divisible_by, exists
from tqdm import tqdm
from x_mlps_pytorch import VisionSimba

from contrastive_rl_pytorch import (
    LatentRolloutContrastiveRL,
    TwinSurvivalPredictor,
    calc_multi_survival_targets,
    multi_survival_distance_penalty,
)
from contrastive_rl_pytorch.contrastive_rl import sample_action_candidates
from contrastive_rl_pytorch.latent_world_model import NormedResidualMLP, calc_step_weights

from apartment_inhabitants import (
    DIM_DYN_OBS,
    INHABITANT_SPECS,
    NUM_SAFE_HEADS,
    SAFE_HEAD_DISCOUNTS,
    SAFE_HEAD_NAMES,
    VICINITY_CLEARANCE_M,
    is_still_action,
)
from apartment_robots import (
    DEFAULT_ROBOT,
    DEFAULT_WORLD,
    DIM_CMD,
    DIM_CRITIC_AUG,
    DIM_CRITIC_OBS,
    DIM_EVENT,
    DIM_GOAL_FOURIER,
    DIM_ONBOARD,
    DIM_POSE,
    N_RAYS,
    LearnedCommandWalker,
    RobotSpec,
    WorldConfig,
    get_robot,
)
import train_apartment as ta

# constants

SURROUND_VIEWS = 4
SURROUND_H = 32
SURROUND_W = 32
SURROUND_SHAPE = (SURROUND_VIEWS, 3, SURROUND_H, SURROUND_W)

DIM_SURV_STATIC = DIM_CRITIC_AUG - DIM_POSE               # 77 pure-static egocentric safety features
DIM_SURV_EGO = DIM_SURV_STATIC + DIM_DYN_OBS              # 77 + 32 = 109 full egocentric + dynamic features

YAW_LIMIT = 0.72  # keeps bipedal MicroDuck gait 100% stable during sharp turns & stop-go transitions

# Canonical action-space anchors always evaluated alongside random candidates in AWR
# (general stop/turn/cruise corners - zero environment knowledge!)
ANCHOR_ACTIONS = (
    (-1.00,  0.00),
    (-0.94,  0.00),
    (-0.15,  0.65),
    (-0.15, -0.65),
    ( 0.45,  0.50),
    ( 0.45, -0.50),
    ( 0.75,  0.25),
    ( 0.75, -0.25),
    ( 0.88,  0.00),
)

# helpers

def sample_masked_t(mask: Tensor, lens: Tensor) -> Tensor:
    """Uniformly sample one True timestep per episode where available, else uniform valid timestep."""
    b, t = mask.shape
    valid = mask & (torch.arange(t, device = mask.device)[None] < lens[:, None])
    has_any = valid.any(dim = -1)
    scores = torch.rand((b, t), device = mask.device) + valid.float() * 2.0
    picked = scores.argmax(dim = -1)
    fallback = (torch.rand((b,), device = mask.device) * lens.float()).floor().long().clamp(max = (lens - 1).clamp(min = 0))
    return torch.where(has_any, picked, fallback)

def make_inhab_replay_buffer(horizon: int, max_episodes: int, *, store_cams: bool = False, vision_size: int = SURROUND_H) -> ReplayBuffer:
    fields = dict(
        obs = ('float', DIM_CRITIC_OBS),
        dyn_obs = ('float', DIM_DYN_OBS),
        pose = ('float', DIM_POSE),
        action = ('float', DIM_CMD),
        cmd_goal = ('float', 2),
        hit_static = 'bool',
        hit_dyn_dir = 'bool',
        hit_yield = 'bool',
        in_vicinity = 'bool',
        dir_hazard = 'bool',
    )
    if store_cams:
        fields['cams'] = ('uint8', (SURROUND_VIEWS, 3, int(vision_size), int(vision_size)))
    return ReplayBuffer(
        None,
        max_episodes = max_episodes,
        max_timesteps = horizon + 1,
        circular = True,
        fields = fields,
        meta_fields = dict(fell = 'bool', col_static = 'bool', col_dyn = 'bool'),
    )

# subprocess vectorized environments with moving inhabitants

def _inhab_worker(conn, ckpt_str: str, robot_name: str, layout_seed: int, horizon: int, seed: int, render_cams: bool, vision_size: int, encounter_bias: float):
    torch.set_num_threads(1)
    spec = get_robot(robot_name)
    env = ta.ApartmentEnv(
        LearnedCommandWalker(Path(ckpt_str), robot = spec),
        layout_seed = layout_seed,
        horizon = horizon,
        seed = seed,
        robot = spec,
        render_stereo = render_cams,
        vision_size = vision_size,
        inhabitants = True,
        surround_cams = render_cams,
        encounter_bias = encounter_bias,
    )
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == 'close':
                break
            elif cmd == 'reset':
                obs, pose, cams, goal = env.reset()
                saf = env.last_safety
                conn.send((obs, saf.dyn_obs, pose, cams, goal, saf.in_vicinity, saf.dir_hazard))
            elif cmd == 'step':
                act, fail_col = arg
                obs, pose, cams, fell, trunc, _ = env.step(act, fail_on_collision = fail_col)
                saf = env.last_safety
                conn.send((
                    obs, saf.dyn_obs, pose, cams, fell, trunc,
                    env.last_hit_static, env.last_hit_dyn,
                    saf.in_vicinity, saf.dir_hazard, saf.hit_yield, saf.hit_dyn_dir,
                ))
            elif cmd == 'next_goal':
                cur_r = env.room_of(float(env.kin['x']), float(env.kin['y']))
                rnames = list(env.layout.rooms)
                others = [r for r in rnames if r != cur_r] or [cur_r]
                gr = others[int(env.rng.integers(0, len(others)))]
                ng = env.sample_point_in_room(gr)
                env._cur_goal = ng.copy()
                conn.send(ng)
    finally:
        env.close()

class InhabitantVecEnv:
    def __init__(
        self, walker_ckpt: Path, layout_seed: int, num_envs: int, horizon: int, seed: int,
        *, robot: RobotSpec = DEFAULT_ROBOT, render_cams: bool = False, vision_size: int = SURROUND_H, encounter_bias: float = 0.55,
    ):
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target = _inhab_worker,
                args = (child, str(walker_ckpt), robot.name, layout_seed, horizon, seed + i * 101, render_cams, vision_size, encounter_bias),
                daemon = True,
            )
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
            if render_cams and i + 1 < num_envs:
                time.sleep(0.25)

    def reset_all(self):
        for c in self.conns:
            c.send(('reset', None))
        outs = [c.recv() for c in self.conns]
        return tuple(np.stack([o[i] for o in outs]) for i in range(len(outs[0])))

    def step(self, acts: np.ndarray, *, fail_on_collision: bool = True):
        for c, a in zip(self.conns, acts):
            c.send(('step', (a, fail_on_collision)))
        outs = [c.recv() for c in self.conns]
        return tuple(np.stack([o[i] for o in outs]) for i in range(len(outs[0])))

    def call(self, idx: int, cmd: str, arg = None):
        self.conns[idx].send((cmd, arg))
        return self.conns[idx].recv()

    def close(self):
        for c in self.conns:
            try:
                c.send(('close', None))
                c.close()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout = 2.0)

# Stage 2A & 2B models

class InhabitantSafeCRLTeacher(nn.Module):
    """Training-only Stage 2A privileged teacher: static LiDAR + egocentric dynamic inhabitant state."""
    def __init__(self, dim_hidden: int = 384, depth: int = 6, *, world: WorldConfig = DEFAULT_WORLD):
        super().__init__()
        self.world = world
        in_dim = DIM_CRITIC_AUG + DIM_DYN_OBS + DIM_EVENT + DIM_GOAL_FOURIER
        self.net = NormedResidualMLP(in_dim, dim_hidden, DIM_CMD, depth = depth)

    def forward(self, obs: Tensor, dyn_obs: Tensor, goal_n: Tensor) -> Tensor:
        obs_aug = ta.augment_critic_obs(obs, self.world) if obs.shape[-1] == DIM_CRITIC_OBS else obs
        ev = ta.resolve_event(obs, goal_n, self.world)
        gf = ta.goal_fourier(goal_n)
        raw = self.net(safe_cat((obs_aug, dyn_obs, ev, gf), dim = -1)).tanh()
        return torch.stack((raw[..., 0], YAW_LIMIT * raw[..., 1]), dim = -1)

class SurroundVisionApartmentActor(nn.Module):
    """
    Deployed 4-Camera 360-degree Surround-Vision + Recurrent GRU MicroDuck actor.
    Uses ONLY 4 surround RGB cameras (front, right, back, left) + onboard proprioception/pose + goal.
    ZERO LiDAR and ZERO privileged dog/cat/human coordinates at evaluation!
    """
    def __init__(
        self,
        *,
        dim_vis: int = 48,
        depth_vis: int = 3,
        vis_dim_out: int = 64,
        dim_mem: int = 192,
        dim_hidden: int = 320,
        head_depth: int = 5,
        vision_size: int = SURROUND_H,
        robot: RobotSpec = DEFAULT_ROBOT,
        world: WorldConfig | None = None,
    ):
        super().__init__()
        self.robot = robot
        self.world = default(world, robot.world)
        self.dim_vis = dim_vis
        self.depth_vis = depth_vis
        self.vis_dim_out = vis_dim_out
        self.dim_mem = dim_mem
        self.dim_hidden = dim_hidden
        self.head_depth = head_depth
        self.vision_size = int(vision_size)

        self.vision = VisionSimba(
            dim = dim_vis,
            channels = 3,
            dim_out = vis_dim_out,
            depth = depth_vis,
            expansion_factor = 2.0,
            dim_proj = 16,
            image_size = (self.vision_size, self.vision_size),
            downsample_factor = 2,
            coord_conv = True,
            pool_weight = 0.0,
            num_views = SURROUND_VIEWS,
            share_params = True,
            view_embed_mode = 'add',
            combine_views = 'concat',
        )
        self.vis_norm = nn.RMSNorm(self.vision.dim_out)

        self.mem_in = nn.Sequential(
            nn.Linear(self.vision.dim_out + DIM_ONBOARD + DIM_CMD, dim_mem),
            nn.SiLU(),
            nn.RMSNorm(dim_mem),
        )
        self.gru = nn.GRU(dim_mem, dim_mem, batch_first = True)
        self.mem_norm = nn.RMSNorm(dim_mem)

        self.state_enc = nn.Sequential(
            nn.Linear(DIM_ONBOARD + DIM_CMD + DIM_EVENT + DIM_GOAL_FOURIER, 128),
            nn.SiLU(),
            nn.RMSNorm(128),
        )
        self.net = NormedResidualMLP(self.vision.dim_out + dim_mem + 128, dim_hidden, DIM_CMD, depth = head_depth)

    def to_config(self) -> dict:
        return dict(
            dim_vis = self.dim_vis,
            depth_vis = self.depth_vis,
            vis_dim_out = self.vis_dim_out,
            dim_mem = self.dim_mem,
            dim_hidden = self.dim_hidden,
            head_depth = self.head_depth,
            vision_size = self.vision_size,
            robot = self.robot.name,
            world_scale = self.world.scale,
            robot_radius = self.world.robot_radius,
        )

    @classmethod
    def from_checkpoint(cls, saved: dict, device: torch.device) -> SurroundVisionApartmentActor:
        cfg = saved.get('actor_cfg', saved)
        robot = get_robot(cfg.get('robot', 'microduck'))
        world = WorldConfig(
            scale = float(cfg.get('world_scale', robot.tuning.world_scale)),
            robot_radius = float(cfg.get('robot_radius', robot.tuning.robot_radius)),
        )
        actor = cls(
            dim_vis = int(cfg.get('dim_vis', 48)),
            depth_vis = int(cfg.get('depth_vis', 3)),
            vis_dim_out = int(cfg.get('vis_dim_out', 64)),
            dim_mem = int(cfg.get('dim_mem', 192)),
            dim_hidden = int(cfg.get('dim_hidden', 320)),
            head_depth = int(cfg.get('head_depth', 5)),
            vision_size = int(cfg.get('vision_size', SURROUND_H)),
            robot = robot,
            world = world,
        ).to(device)
        actor.load_state_dict(saved['actor'])
        return actor

    def encode_cams(self, cams_f: Tensor) -> Tensor:
        return self.vis_norm(self.vision(cams_f))

    def encode_sequence(self, onboard_seq: Tensor, prev_act_seq: Tensor, cams_valid: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        vis_flat = self.encode_cams(cams_valid)
        vis_seq = vis_flat.new_zeros((*valid_mask.shape, self.vision.dim_out))
        vis_seq[valid_mask] = vis_flat
        gin = self.mem_in(safe_cat((vis_seq, onboard_seq, prev_act_seq), dim = -1))
        mem_seq = self.mem_norm(self.gru(gin)[0])
        return vis_flat, vis_seq, mem_seq

    def act_from_features(self, onboard: Tensor, prev_act: Tensor, vis: Tensor, mem: Tensor, goal_n: Tensor) -> Tensor:
        ev = ta.resolve_event(onboard, goal_n, self.world)
        gf = ta.goal_fourier(goal_n)
        st = self.state_enc(safe_cat((onboard, prev_act, ev, gf), dim = -1))
        raw = self.net(safe_cat((vis, mem, st), dim = -1)).tanh()
        return torch.stack((raw[..., 0], YAW_LIMIT * raw[..., 1]), dim = -1)

    def step_recurrent(self, onboard: Tensor, prev_act: Tensor, cams_f: Tensor, goal_n: Tensor, h_prev: Tensor | None = None) -> tuple[Tensor, Tensor]:
        vis = self.encode_cams(cams_f)
        gin = rearrange(self.mem_in(safe_cat((vis, onboard, prev_act), dim = -1)), 'b d -> b 1 d')
        mem_out, h_next = self.gru(gin, h_prev)
        mem = self.mem_norm(mem_out[:, 0])
        return self.act_from_features(onboard, prev_act, vis, mem, goal_n), h_next

# Factorized 4-Head Safe-CRL Critics (built directly on contrastive_rl_pytorch)

class MultiHeadSafeCRLCritics:
    """
    Factorized 4-Head Safe-CRL Architecture (built directly on contrastive_rl_pytorch):
      1) Hyperbolic Geodesic `LatentRolloutContrastiveRL` (num_survival_heads = 2: static_col, fall)
         learning clean room-to-room apartment topology invariant to moving NPCs.
      2) Static `TwinSurvivalPredictor` (num_heads = 2): [0: static_col (g=0.65), 1: fall (g=0.65)]
         taking PURE static egocentric state (zero interference from moving NPCs!).
      3) Dynamic `TwinSurvivalPredictor` (num_heads = 2): [2: dynamic_dir_col (g=0.72), 3: vicinity_yield (g=0.10)]
         with FiLM action gating taking full egocentric + visible dynamic NPC state.
      Composed cleanly via `multi_survival_distance_penalty` across all 4 Safe-CRL heads!
    """
    def __init__(
        self,
        *,
        wm_horizon: int = 4,
        distance_type: str = 'hyperbolic',
        hyperbolic_curvature: float = 0.5,
        gamma: float = 0.988,
        t_max: int = 100,
        device: torch.device,
        world: WorldConfig = DEFAULT_WORLD,
    ):
        self.wm_horizon = wm_horizon
        self.gamma = gamma
        self.device = device
        self.world = world

        self.crl = LatentRolloutContrastiveRL(
            dim_state = DIM_CRITIC_AUG,
            dim_action = DIM_CMD,
            dim_goal = DIM_GOAL_FOURIER,
            model_based = True,
            horizon = wm_horizon,
            dim_hidden = 256,
            dim_embed = 64,
            depth = 4,
            distance_type = distance_type,
            lse_reg_weight = 0.05,
            hyperbolic_curvature = hyperbolic_curvature,
            wm_loss_weight = 30.0,
            rollout_crl_weight = 1.0,
            predict_survival = True,
            num_survival_heads = 2,
            survival_loss_weight = 1.0,
            survival_depth = 3,
            detach_survival_hidden = True,
        ).to(device)

        self.static_surv = TwinSurvivalPredictor(
            dim_state = DIM_SURV_STATIC,
            dim_action = DIM_CMD,
            num_heads = 2,
            dim_action_embed = 64,
            dim_hidden = 256,
            depth = 3,
            num_ensemble = 2,
            separate_heads = True,
        ).to(device)
        self.dyn_surv = TwinSurvivalPredictor(
            dim_state = DIM_SURV_EGO,
            dim_action = DIM_CMD,
            num_heads = 2,
            dim_action_embed = 64,
            dim_hidden = 256,
            depth = 3,
            num_ensemble = 2,
            separate_heads = False,
        ).to(device)
        self.ema_static = ta.make_ema(self.static_surv, 0.985, device)
        self.ema_dyn = ta.make_ema(self.dyn_surv, 0.985, device)

        self.params = [p for p in (*self.crl.parameters(), *self.static_surv.parameters(), *self.dyn_surv.parameters()) if p.requires_grad]
        self.opt = AdamW(self.params, lr = 1e-3, weight_decay = 1e-4)
        self.sched = CosineAnnealingLR(self.opt, T_max = max(1, t_max), eta_min = 2e-4)
        self.roll_weights = calc_step_weights(wm_horizon, mode = 'linear_grow', device = device)
        self.anchor_acts = torch.tensor(ANCHOR_ACTIONS, device = device, dtype = torch.float32)

    def _obs_nav(self, obs: Tensor) -> Tensor:
        return ta.augment_critic_obs(obs, self.world) if obs.shape[-1] == DIM_CRITIC_OBS else obs

    def _obs_static(self, obs: Tensor) -> Tensor:
        return self._obs_nav(obs)[..., DIM_POSE:]

    def _obs_surv(self, obs: Tensor, dyn_obs: Tensor) -> Tensor:
        return safe_cat((self._obs_static(obs), dyn_obs), dim = -1)

    def sync_ema(self):
        self.ema_static.copy_params_from_model_to_ema()
        self.ema_dyn.copy_params_from_model_to_ema()

    def state_dict(self) -> dict:
        return dict(
            crl = self.crl.state_dict(),
            static_surv = self.ema_static.ema_model.state_dict(),
            dyn_surv = self.ema_dyn.ema_model.state_dict(),
        )

    def load_state_dict(self, saved: dict):
        self.crl.load_state_dict(saved['crl'])
        self.static_surv.load_state_dict(saved['static_surv'])
        self.dyn_surv.load_state_dict(saved['dyn_surv'])
        self.sync_ema()

    def _min_probs_4(self, obs: Tensor, dyn_obs: Tensor, act: Tensor) -> Tensor:
        obs_st = self._obs_static(obs)
        p_st = self.ema_static.ema_model.min_prob(obs_st, act)
        p_dy = self.ema_dyn.ema_model.min_prob(safe_cat((obs_st, dyn_obs), dim = -1), act)
        return torch.cat((p_st, p_dy), dim = -1)

    @torch.no_grad()
    def predict_4heads(self, obs: Tensor, dyn_obs: Tensor, act: Tensor) -> Tensor:
        return self._min_probs_4(obs, dyn_obs, act)

    def survival_penalty(
        self,
        obs: Tensor,
        dyn_obs: Tensor,
        act: Tensor,
        *,
        head_weights: tuple[float, float, float, float] = (0.06, 0.02, 0.08, 0.14),
        hinged: bool = True,
    ) -> Tensor:
        tols = (0.90, 0.95, 0.94, 0.96) if hinged else None
        with frozen(self.ema_static), frozen(self.ema_dyn):
            p4 = self._min_probs_4(obs, dyn_obs, act)
            return multi_survival_distance_penalty(p4, head_weights = head_weights, head_tolerances = tols, eps = 1e-3, multi_head = True).mean()

    def update(self, buffer: ReplayBuffer, *, update_surv_ema: bool = True) -> tuple[float, float, float]:
        dev, w, H = self.device, self.world, self.wm_horizon
        batch = next(iter(buffer.dataloader(
            batch_size = min(128, buffer.num_episodes),
            to_named_tuple = (
                'obs', 'dyn_obs', 'pose', 'action',
                'hit_static', 'hit_dyn_dir', 'hit_yield', 'in_vicinity', 'dir_hazard',
                'fell', 'col_static', 'col_dyn', '_lens',
            ),
            shuffle = True,
        )))
        obs_b, dyn_b, pose_b, act_b, hs_b, hdd_b, hy_b, vic_b, dh_b, fell_b, cs_b, cd_b, lens = tree_map_tensor_to_device((
            batch.obs, batch.dyn_obs, batch.pose, batch.action[:, :-1],
            batch.hit_static[:, :-1], batch.hit_dyn_dir[:, :-1], batch.hit_yield[:, :-1],
            batch.in_vicinity[:, :-1], batch.dir_hazard[:, :-1],
            batch.fell, batch.col_static, batch.col_dyn, (batch.lens - 1).long().clamp(min = 1),
        ), dev)

        pos = pose_b[..., :2]
        b_sz = act_b.shape[0]
        safe_max = torch.where(cs_b | cd_b | fell_b, (lens - 1).clamp(min = 1), lens)
        lens_1, safe_1 = rearrange(lens, 'b -> b 1'), rearrange(safe_max, 'b -> b 1')
        lens_h, safe_h = rearrange(lens, 'b -> b 1 1'), rearrange(safe_max, 'b -> b 1 1')
        safe_last = (safe_1 - 1).clamp(min = 0)

        # 1) Hyperbolic CRL + H-step world model + 2-head latent survival (static_col, fall)
        q_crl = 2
        b_idx = repeat(torch.arange(b_sz, device = dev), 'b -> b q', q = q_crl)
        t_safe = ta.sample_t(lens, q_crl).clamp(max = safe_last)
        fut_pos = pos[b_idx, ta.sample_future_t(t_safe, safe_1, self.gamma)]

        st_col0, f_col0 = ta.first_hit_steps(hs_b, lens, t_safe)
        st_fall0 = (lens_1 - t_safe).clamp(min = 1)
        f_fall0 = repeat(fell_b, 'b -> b q', q = q_crl)
        lat_t0 = calc_multi_survival_targets(
            torch.stack((st_col0, st_fall0), dim = -1).reshape(-1, 2),
            failed = torch.stack((f_col0, f_fall0), dim = -1).reshape(-1, 2),
            discounts = SAFE_HEAD_DISCOUNTS[:2],
            truncated = (~torch.stack((f_col0, f_fall0), dim = -1)).reshape(-1, 2),
            censor_truncated = True,
        )

        t0 = torch.where(
            torch.rand((b_sz, q_crl), device = dev) < 0.25,
            ta.sample_t(lens, q_crl).clamp(max = lens_1 - 1),
            ta.sample_t((lens - H).clamp(min = 0) + 1, q_crl),
        ).clamp(max = safe_last)
        offs = rearrange(torch.arange(H + 1, device = dev), 'h -> 1 1 h')
        t_seq_raw = rearrange(t0, 'b q -> b q 1') + offs
        t_seq = t_seq_raw.minimum(lens_h)
        t_act = (rearrange(t0, 'b q -> b q 1') + offs[..., :-1]).minimum((lens_h - 1).clamp(min = 0))
        seq_fut_t = ta.sample_future_t(t0, safe_1, self.gamma)

        t_act_flat = rearrange(t_act, 'b q h -> b (q h)')
        st_cols, f_cols = ta.first_hit_steps(hs_b, lens, t_act_flat)
        st_falls = (lens_1 - t_act_flat).clamp(min = 1)
        f_falls = repeat(fell_b, 'b -> b q', q = t_act_flat.shape[1])
        lat_ts = calc_multi_survival_targets(
            torch.stack((st_cols, st_falls), dim = -1).reshape(-1, H, 2),
            failed = torch.stack((f_cols, f_falls), dim = -1).reshape(-1, H, 2),
            discounts = SAFE_HEAD_DISCOUNTS[:2],
            truncated = (~torch.stack((f_cols, f_falls), dim = -1)).reshape(-1, H, 2),
            censor_truncated = True,
        )

        b_seq, next_t, obs_nav = rearrange(b_idx, 'b q -> b q 1'), t_seq_raw[..., 1:], self._obs_nav(obs_b)
        rl = self.crl.representation_loss(
            obs_nav[b_idx, t_safe].reshape(-1, DIM_CRITIC_AUG),
            ta.goal_fourier(ta.norm_xy(fut_pos, w)).reshape(-1, DIM_GOAL_FOURIER),
            obs_nav[b_seq, t_seq].reshape(-1, H + 1, DIM_CRITIC_AUG),
            act_b[b_seq, t_act].reshape(-1, H, DIM_CMD),
            ta.goal_fourier(ta.norm_xy(pos[b_idx, seq_fut_t], w)).reshape(-1, DIM_GOAL_FOURIER),
            valid_wm = (next_t <= lens_h).reshape(-1, H),
            valid_crl = ((next_t < rearrange(seq_fut_t, 'b q -> b q 1')) & (next_t <= safe_h)).reshape(-1, H),
            survival_target = lat_t0.survival_target,
            survival_weight = lat_t0.survival_weight,
            seq_survival_target = lat_ts.survival_target,
            seq_survival_weight = lat_ts.survival_weight,
        )

        # 2a) Static 2-Head TwinSurvivalPredictor (static_col, fall) — unbiased 30% tail enrichment (matching train_apartment.py!)
        t_st_u = ta.sample_t(lens, 2).clamp(max = lens_1 - 1)
        tail_lo = (lens_1 - 6).clamp(min = 0)
        t_tail2 = tail_lo + (torch.rand((b_sz, 2), device = dev) * (lens_1 - tail_lo).float()).floor().long()
        t_st_all = torch.where((torch.rand((b_sz, 2), device = dev) < 0.30) & rearrange(cs_b | fell_b | hs_b.any(dim = -1), 'b -> b 1'), t_tail2, t_st_u).clamp(max = lens_1 - 1)
        b_s2 = repeat(torch.arange(b_sz, device = dev), 'b -> b q', q = 2)

        s0, f0 = ta.first_hit_steps(hs_b, lens, t_st_all)
        s1, f1 = (lens_1 - t_st_all).clamp(min = 1), repeat(fell_b, 'b -> b q', q = 2)
        tgt_static = calc_multi_survival_targets(
            torch.stack((s0, s1), dim = -1).reshape(-1, 2),
            failed = torch.stack((f0, f1), dim = -1).reshape(-1, 2),
            discounts = SAFE_HEAD_DISCOUNTS[:2],
            truncated = (~torch.stack((f0, f1), dim = -1)).reshape(-1, 2),
            censor_truncated = True,
        )
        obs_st_all = obs_nav[..., DIM_POSE:]
        static_loss = self.static_surv.loss(
            obs_st_all[b_s2, t_st_all].reshape(-1, DIM_SURV_STATIC),
            act_b[b_s2, t_st_all].reshape(-1, DIM_CMD),
            tgt_static,
            head_weights = (1.2, 1.0),
        )

        # 2b) Dynamic 2-Head TwinSurvivalPredictor (dynamic_dir_col, vicinity_yield) with balanced encounter sampling
        t_du = ta.sample_t(lens, 1)[:, 0].clamp(max = lens - 1)
        t_dh = torch.where(torch.rand((b_sz,), device = dev) < 0.75, sample_masked_t(dh_b | hdd_b, lens), t_du)
        t_vy_bad = torch.where(torch.rand((b_sz,), device = dev) < 0.85, sample_masked_t(vic_b & hy_b, lens), t_du)
        t_vy_ok = torch.where(torch.rand((b_sz,), device = dev) < 0.85, sample_masked_t(vic_b & ~hy_b, lens), t_du)
        t_dyn_all = torch.stack((t_du, t_dh, t_vy_bad, t_vy_ok), dim = 1)  # (B, 4)
        b_s4 = repeat(torch.arange(b_sz, device = dev), 'b -> b q', q = 4)

        s2, f2 = ta.first_hit_steps(hdd_b, lens, t_dyn_all)
        s3, f3 = ta.first_hit_steps(hy_b, lens, t_dyn_all)
        tgt_dyn = calc_multi_survival_targets(
            torch.stack((s2, s3), dim = -1).reshape(-1, 2),
            failed = torch.stack((f2, f3), dim = -1).reshape(-1, 2),
            discounts = SAFE_HEAD_DISCOUNTS[2:],
            truncated = (~torch.stack((f2, f3), dim = -1)).reshape(-1, 2),
            censor_truncated = True,
        )
        obs_ego_all = safe_cat((obs_st_all, dyn_b), dim = -1)
        dyn_loss = self.dyn_surv.loss(
            obs_ego_all[b_s4, t_dyn_all].reshape(-1, DIM_SURV_EGO),
            act_b[b_s4, t_dyn_all].reshape(-1, DIM_CMD),
            tgt_dyn,
            head_weights = (1.2, 1.8),
        )

        ta.step_opt(self.opt, rl.total + 1.5 * static_loss + 1.5 * dyn_loss, self.params)
        self.crl.update_ema()
        if update_surv_ema:
            self.ema_static.update()
            self.ema_dyn.update()
        return rl.crl.item(), rl.wm.item(), 0.5 * (static_loss.item() + dyn_loss.item())

    @torch.no_grad()
    def score(
        self,
        obs: Tensor,
        dyn_obs: Tensor,
        cands: Tensor,
        goal_n: Tensor,
        *,
        head_weights: tuple[float, float, float, float] = (4.0, 1.8, 4.8, 7.5),
        hinged: bool = True,
    ) -> Tensor:
        b_sz, k, _ = cands.shape
        obs_nav = self._obs_nav(obs)
        h = repeat(self.crl.encode_state(obs_nav), 'b d -> (b k) d', k = k)
        a_flat = rearrange(cands, 'b k d -> (b k) d')
        zg_flat = repeat(self.crl.encode_goal(ta.goal_fourier(goal_n)), 'b d -> (b k) 1 d', k = k)
        latents = [h := self.crl.encoder.step(h, a_flat) for _ in range(self.wm_horizon)]
        all_h = torch.stack(latents, dim = 1)

        goal_score = rearrange(-einsum(self.crl.goal_distance(all_h, zg_flat), self.roll_weights, 'n h, h -> n'), '(b k) -> b k', b = b_sz)
        p_lat = rearrange(self.crl.predict_survival(all_h).clamp(0., 1.).amin(dim = 1), '(b k) m -> b k m', b = b_sz)
        obs_st_flat = repeat(obs_nav[..., DIM_POSE:], 'b d -> (b k) d', k = k)
        dyn_flat = repeat(dyn_obs, 'b d -> (b k) d', k = k)
        p_st = self.ema_static.ema_model.min_prob(obs_st_flat, a_flat)
        p_dy = self.ema_dyn.ema_model.min_prob(safe_cat((obs_st_flat, dyn_flat), dim = -1), a_flat)
        p_4 = rearrange(torch.cat((p_st, p_dy), dim = -1), '(b k) m -> b k m', b = b_sz)

        tols_4 = (0.90, 0.95, 0.94, 0.96) if hinged else None
        tols_l = (0.90, 0.95) if hinged else None
        pen_4 = multi_survival_distance_penalty(p_4, head_weights = head_weights, head_tolerances = tols_4, eps = 1e-3, multi_head = True)
        pen_lat = multi_survival_distance_penalty(p_lat, head_weights = (0.8, 0.4), head_tolerances = tols_l, eps = 1e-3, multi_head = True)
        sc = z_score(goal_score, dim = -1) - pen_4 - pen_lat
        # Safe-CRL-gated anti-stall: gently discourage idle stopping/spinning-in-place ONLY when far from goal AND both
        # learned dynamic Safe-CRL heads confirm no pet/human/toddler hazard (zero ground-truth labels used!)
        dyn_clear = ((p_4[..., 2].amin(dim = -1, keepdim = True) > 0.72) & (p_4[..., 3].amin(dim = -1, keepdim = True) > 0.72)).to(cands.dtype)
        far = (((obs[:, :2] - goal_n) * obs.new_tensor(self.world.pos_scale)).norm(dim = -1, keepdim = True) > self.world.goal_radius).to(cands.dtype)
        sc = sc - 3.5 * far * dyn_clear * F.relu(-0.40 - cands[..., 0]) * (0.45 + 0.55 * F.relu(0.55 - cands[..., 1].abs()))
        return sc

    def awr_loss(
        self,
        pred_act: Tensor,
        obs_v: Tensor,
        dyn_v: Tensor,
        goal_v: Tensor,
        *,
        num_cands: int = 48,
        temp: float = 3.5,
        head_weights: tuple[float, float, float, float] = (3.4, 1.8, 4.8, 7.5),
        surv_w: tuple[float, float, float, float] = (0.06, 0.02, 0.08, 0.14),
        hinged: bool = True,
        mode_seeking: bool = True,
    ) -> Tensor:
        with frozen(self.crl), frozen(self.ema_static), frozen(self.ema_dyn):
            rand_cands = sample_action_candidates(pred_act, num_candidates = num_cands, noise_std = 0.35, uniform_frac = 0.35, bounds = (-1., 1.))
            rand_cands = torch.stack((rand_cands[..., 0], rand_cands[..., 1].clamp(-YAW_LIMIT, YAW_LIMIT)), dim = -1)
            anchors = repeat(self.anchor_acts, 'a d -> b a d', b = pred_act.shape[0])
            cands = torch.cat((rand_cands, anchors), dim = 1)
            scores = self.score(obs_v, dyn_v, cands, goal_v, head_weights = head_weights, hinged = hinged)
            if mode_seeking:
                best_act = cands[torch.arange(cands.shape[0], device = cands.device), scores.argmax(dim = -1)]
                scores = scores - 2.0 * (cands - rearrange(best_act, 'b d -> b 1 d')).pow(2).sum(dim = -1)
            target_act = einsum((temp * scores).softmax(dim = -1), cands, 'b k, b k d -> b d')
        return F.mse_loss(pred_act, target_act) + self.survival_penalty(obs_v, dyn_v, pred_act, head_weights = surv_w, hinged = hinged)

# rollout collector for inhabitant environments

class InhabitantRolloutState:
    def __init__(
        self,
        vec_env: InhabitantVecEnv,
        num_envs: int,
        horizon: int,
        rng: np.random.Generator,
        device: torch.device,
        *,
        robot: RobotSpec = DEFAULT_ROBOT,
        collect_steps: int = 180,
        store_cams: bool = False,
    ):
        self.vec_env = vec_env
        self.num_envs = num_envs
        self.horizon = horizon
        self.rng = rng
        self.device = device
        self.robot = robot
        self.world = robot.world
        self.collect_steps = collect_steps
        self.store_cams = store_cams
        self.halo_thresh = (robot.tuning.halo_m * self.world.scale) / (self.world.lidar_max_range - self.world.robot_radius)

        self.obs, self.dyn_obs, self.pose, self.cams, self.ep_goals, self.in_vic, self.dir_haz = vec_env.reset_all()
        self.bufs = [self._new_buf(i) for i in range(num_envs)]
        self.stay_cnt = np.zeros(num_envs, np.int64)
        self.since_goal = np.zeros(num_envs, np.int64)
        self.seg_left = np.zeros(num_envs, np.int64)
        self.seg_act = np.zeros((num_envs, DIM_CMD), np.float32)
        self.ou_noise = np.zeros((num_envs, DIM_CMD), np.float32)
        self.prev_act = np.zeros((num_envs, DIM_CMD), np.float32)
        self.use_teacher = np.ones(num_envs, bool)
        self.actor_h = None

    def _new_buf(self, i: int) -> dict:
        return dict(
            o = [self.obs[i].copy()],
            d = [self.dyn_obs[i].copy()],
            p = [self.pose[i].copy()],
            c = [self.cams[i].copy()] if self.store_cams else [],
            v = [bool(self.in_vic[i])],
            dh = [bool(self.dir_haz[i])],
            a = [], g = [], hs = [], hdd = [], hy = [],
        )

    @torch.no_grad()
    def _select_actions(self, actor, teacher, noise_std: float, eps_rand: float) -> np.ndarray:
        goal_n = ta.norm_xy(cast_tensor(self.ep_goals, device = self.device), self.world)
        t_acts = s_acts = None
        if exists(teacher) and self.use_teacher.any():
            t_acts = teacher(
                cast_tensor(self.obs, device = self.device),
                cast_tensor(self.dyn_obs, device = self.device),
                goal_n,
            ).cpu().numpy()
        if exists(actor) and (not exists(teacher) or (~self.use_teacher).any()):
            cams_f = ta.stereo_to_float(cast_tensor(self.cams, dtype = torch.uint8, device = self.device))
            onboard = cast_tensor(self.obs[:, :DIM_ONBOARD], device = self.device)
            prev_a = cast_tensor(self.prev_act, device = self.device)
            acts_t, self.actor_h = actor.step_recurrent(onboard, prev_a, cams_f, goal_n, h_prev = self.actor_h)
            s_acts = acts_t.cpu().numpy()
        acts = np.where(self.use_teacher[:, None], t_acts, s_acts) if (exists(t_acts) and exists(s_acts)) else default(t_acts, s_acts)
        # Keep exploration noise small when policy already wants to stay still so we don't corrupt yield actions
        still_mask = (0.5 * (acts[:, 0] + 1.0) <= 0.12) & (np.abs(acts[:, 1]) <= 0.22)
        eff_noise = np.where(still_mask[:, None], 0.25 * noise_std, noise_std)
        self.ou_noise = 0.65 * self.ou_noise + self.rng.normal(0., 1., acts.shape).astype(np.float32) * eff_noise
        acts = np.clip(acts + self.ou_noise, -1., 1.)
        rm = self.rng.random(self.num_envs) < eps_rand
        acts[rm] = self.seg_act[rm]
        return acts

    def _flush_episode(self, i: int, buffer: ReplayBuffer, fell: bool, col_static: bool, col_dyn: bool, teacher_beta: float):
        b = self.bufs[i]
        if len(b['a']) >= 2:
            ep = dict(
                obs = np.asarray(b['o'], np.float32),
                dyn_obs = np.asarray(b['d'], np.float32),
                pose = np.asarray(b['p'], np.float32),
                action = np.vstack((b['a'], np.zeros((1, DIM_CMD), np.float32))),
                cmd_goal = np.vstack((b['g'], b['g'][-1:])),
                hit_static = np.asarray(b['hs'] + [False], bool),
                hit_dyn_dir = np.asarray(b['hdd'] + [False], bool),
                hit_yield = np.asarray(b['hy'] + [False], bool),
                in_vicinity = np.asarray(b['v'], bool),
                dir_hazard = np.asarray(b['dh'], bool),
                fell = fell,
                col_static = col_static,
                col_dyn = col_dyn,
            )
            if self.store_cams:
                ep['cams'] = np.asarray(b['c'], np.uint8)
            buffer.store_episode(**ep)
        self.obs[i], self.dyn_obs[i], self.pose[i], self.cams[i], self.ep_goals[i], self.in_vic[i], self.dir_haz[i] = self.vec_env.call(i, 'reset')
        if exists(self.actor_h):
            self.actor_h[:, i].zero_()
        self.prev_act[i] = 0.
        self.use_teacher[i] = bool(self.rng.random() < teacher_beta)
        self.bufs[i] = self._new_buf(i)
        self.stay_cnt[i] = self.since_goal[i] = self.seg_left[i] = 0
        self.ou_noise[i] = 0.

    def collect(
        self, actor, buffer: ReplayBuffer, *, strict: bool, is_warmup: bool,
        noise_std: float, eps_rand: float, teacher = None, teacher_beta: float = 0.,
    ):
        for m in (actor, teacher):
            if exists(m):
                m.eval()
        if teacher_beta >= 1. or teacher_beta <= 0.:
            self.use_teacher[:] = teacher_beta >= 1.

        for _ in range(self.collect_steps):
            if (expired := self.seg_left <= 0).any():
                n = int(expired.sum())
                self.seg_left[expired] = self.rng.integers(4, 10, size = n)
                # Include ~25% pure-stop exploration segments so vicinity_yield observes both safe stops and unsafe moves!
                cmd = np.stack((self.rng.uniform(0.05, 1.0, n), self.rng.uniform(-YAW_LIMIT, YAW_LIMIT, n)), -1)
                stop_cmd = np.stack((self.rng.uniform(-1.0, -0.90, n), self.rng.uniform(-0.08, 0.08, n)), -1)
                self.seg_act[expired] = np.where((self.rng.random(n) < 0.25)[:, None], stop_cmd, cmd).astype(np.float32)
            self.seg_left -= 1

            acts = self.seg_act.copy() if is_warmup else self._select_actions(actor, teacher, noise_std, eps_rand)
            self.prev_act[:] = acts
            next_o, next_d, next_p, next_c, fells, truncs, h_st, h_dyn, next_vic, next_dh, h_yld, h_dd = self.vec_env.step(acts, fail_on_collision = strict)

            for i, b in enumerate(self.bufs):
                b['a'].append(acts[i].copy())
                b['g'].append(self.ep_goals[i].copy())
                b['o'].append(next_o[i].copy())
                b['d'].append(next_d[i].copy())
                b['p'].append(next_p[i].copy())
                b['v'].append(bool(next_vic[i]))
                b['dh'].append(bool(next_dh[i]))
                if self.store_cams:
                    b['c'].append(next_c[i].copy())
                b['hs'].append(bool(h_st[i]) or (float(next_o[i, DIM_ONBOARD:].min()) < self.halo_thresh))
                b['hdd'].append(bool(h_dd[i]))
                b['hy'].append(bool(h_yld[i]))

                self.obs[i], self.dyn_obs[i], self.pose[i], self.cams[i], self.in_vic[i], self.dir_haz[i] = (
                    next_o[i], next_d[i], next_p[i], next_c[i], bool(next_vic[i]), bool(next_dh[i])
                )
                self.since_goal[i] += 1

                term_st = bool(strict and h_st[i])
                term_dyn = bool(strict and h_dyn[i])
                if fells[i] or term_st or term_dyn or truncs[i] or len(b['a']) >= self.horizon:
                    self._flush_episode(i, buffer, bool(fells[i]), term_st, term_dyn, teacher_beta)
                else:
                    near = float(np.linalg.norm(self.pose[i, :2] - self.ep_goals[i])) <= self.world.goal_radius
                    self.stay_cnt[i] = (self.stay_cnt[i] + 1) if near else 0
                    if self.stay_cnt[i] >= 3 or (not near and self.since_goal[i] >= 120):
                        self.ep_goals[i] = self.vec_env.call(i, 'next_goal')
                        self.stay_cnt[i] = self.since_goal[i] = 0

# training steps

def teacher_awr_step(
    teacher: InhabitantSafeCRLTeacher,
    ema_teacher: EMA,
    critics: MultiHeadSafeCRLCritics,
    t_opt,
    buffer: ReplayBuffer,
    head_weights: tuple[float, float, float, float],
):
    dev, w = critics.device, critics.world
    batch = next(iter(buffer.dataloader(
        batch_size = min(24, buffer.num_episodes),
        to_named_tuple = ('obs', 'dyn_obs', 'pose', 'cmd_goal', 'in_vicinity', 'dir_hazard', 'fell', 'col_static', 'col_dyn', '_lens'),
        shuffle = True,
    )))
    obs_b, dyn_b, pose_b, cmd_g, vic_b, dh_b, fell_b, cs_b, cd_b, lens = tree_map_tensor_to_device((
        batch.obs, batch.dyn_obs, batch.pose, batch.cmd_goal[:, :-1],
        batch.in_vicinity[:, :-1], batch.dir_hazard[:, :-1],
        batch.fell, batch.col_static, batch.col_dyn, (batch.lens - 1).long().clamp(min = 1),
    ), dev)
    pos = pose_b[..., :2]
    safe_max = torch.where(cs_b | cd_b | fell_b, (lens - 1).clamp(min = 1), lens)
    b_sz = obs_b.shape[0]

    # Sample 24 queries per episode: 10 uniform + 6 near-wall/clutter + 4 vicinity-enriched + 4 dir-hazard-enriched
    b_idx, t_idx, goal, valid = ta.sample_goal_batch(pos, cmd_g, lens, safe_max, 24, critics.gamma, fut_p = 0.25, cmd_p = 0.65, rand_p = 0.94, world = w)
    near_wall_b = (obs_b[:, :-1, DIM_ONBOARD:].amin(dim = -1) * (w.lidar_max_range - w.robot_radius)) < (0.14 * w.scale)
    t_nw = torch.stack([sample_masked_t(near_wall_b, lens) for _ in range(6)], dim = 1)
    t_vic = torch.stack([sample_masked_t(vic_b, lens) for _ in range(4)], dim = 1)
    t_dh = torch.stack([sample_masked_t(dh_b, lens) for _ in range(4)], dim = 1)
    t_idx = torch.cat((t_idx[:, :10], t_nw, t_vic, t_dh), dim = 1)
    # Use commanded goals for enriched queries so static avoidance & NPC yielding are learned during real goal pursuit
    goal_enc = cmd_g[b_idx[:, 10:], t_idx[:, 10:]]
    goal = torch.cat((goal[:, :10], goal_enc), dim = 1)
    valid = valid.reshape(b_sz, 24)
    valid[:, 10:] = True
    valid = valid.reshape(-1)

    obs_v = ta.gather_valid(obs_b, b_idx, t_idx, valid)
    dyn_v = ta.gather_valid(dyn_b, b_idx, t_idx, valid)
    goal_v = rearrange(ta.norm_xy(goal, w), 'b q d -> (b q) d')[valid]
    pred_act = teacher(obs_v, dyn_v, goal_v)
    loss = critics.awr_loss(pred_act, obs_v, dyn_v, goal_v, head_weights = head_weights, surv_w = (0.12, 0.03, 0.09, 0.16))
    ta.step_opt(t_opt, loss, teacher.parameters())
    ema_teacher.update()
    return float(loss.item())

def stage2b_surround_step(
    actor: SurroundVisionApartmentActor,
    ema_actor: EMA,
    aux_lidar_head: nn.Module,
    aux_dyn_head: nn.Module,
    aux_haz_head: nn.Module,
    teacher: InhabitantSafeCRLTeacher,
    critics: MultiHeadSafeCRLCritics,
    s_opt,
    s_params,
    buffer: ReplayBuffer,
) -> tuple[float, float, float]:
    dev, w = critics.device, critics.world
    batch = next(iter(buffer.dataloader(
        batch_size = min(6, buffer.num_episodes),
        to_named_tuple = ('obs', 'dyn_obs', 'pose', 'action', 'cmd_goal', 'cams', 'in_vicinity', 'dir_hazard', 'fell', 'col_static', 'col_dyn', '_lens'),
        shuffle = True,
    )))
    obs_b, dyn_b, pose_b, act_b, cmd_g, vic_b, dh_b, fell_b, cs_b, cd_b, lens = tree_map_tensor_to_device((
        batch.obs, batch.dyn_obs, batch.pose, batch.action[:, :-1], batch.cmd_goal[:, :-1],
        batch.in_vicinity[:, :-1], batch.dir_hazard[:, :-1],
        batch.fell, batch.col_static, batch.col_dyn, (batch.lens - 1).long().clamp(min = 1),
    ), dev)
    pos = pose_b[..., :2]
    safe_max = torch.where(cs_b | cd_b | fell_b, (lens - 1).clamp(min = 1), lens)
    b_sz, t_max = obs_b.shape[0], int(lens.max().item())

    # 60% 64-step random sub-windows (biassing toward windows containing encounters), 40% full episodes
    win_len = min(t_max, 64) if (t_max > 64 and float(torch.rand(()).item()) < 0.60) else t_max
    if win_len < t_max:
        max_t0 = (lens - win_len).clamp(min = 0)
        t0_rand = (torch.rand((b_sz,), device = dev) * (max_t0.float() + 1.)).long().minimum(max_t0)
        enc_t = sample_masked_t(vic_b | dh_b, lens)
        t0_enc = (enc_t - win_len // 2).clamp(min = 0).minimum(max_t0)
        has_enc = (vic_b | dh_b).any(dim = -1)
        t0 = torch.where(has_enc & (torch.rand((b_sz,), device = dev) < 0.65), t0_enc, t0_rand)
    else:
        t0 = torch.zeros((b_sz,), dtype = torch.long, device = dev)

    t_rel = torch.arange(win_len, device = dev)[None, :]
    t_orig = (t0[:, None] + t_rel).clamp(max = t_max - 1)
    valid_step = (t0[:, None] + t_rel) < lens[:, None]
    b_win = torch.arange(b_sz, device = dev)[:, None].expand(-1, win_len)
    lens_win = (lens - t0).clamp(min = 1, max = win_len)
    safe_win = (safe_max - t0).clamp(min = 1, max = win_len)

    obs_seq = obs_b[b_win, t_orig]
    dyn_seq = dyn_b[b_win, t_orig]
    act_seq = act_b[b_win, t_orig]
    cmd_win = cmd_g[b_win, t_orig]
    vic_win = vic_b[b_win, t_orig]
    dh_win = dh_b[b_win, t_orig]
    pos_t = (t0[:, None] + torch.arange(win_len + 1, device = dev)[None, :]).clamp(max = pos.shape[1] - 1)
    pos_win = pos[torch.arange(b_sz, device = dev)[:, None].expand(-1, win_len + 1), pos_t]

    mask_f = rearrange(valid_step, 'b t -> b t 1').to(obs_seq.dtype)
    onboard_seq = obs_seq[..., :DIM_ONBOARD] * mask_f
    prev_act = shift_right(act_seq, 1, dim = 1) * mask_f

    cams_valid = ta.stereo_to_float(batch.cams[b_win[valid_step].cpu(), t_orig[valid_step].cpu()].to(dev), augment = True, noise_std = 0.015)
    vis_flat, vis_seq, mem_seq = actor.encode_sequence(onboard_seq, prev_act, cams_valid, valid_step)

    # Auxiliary 360° perception losses (static LiDAR + dynamic inhabitant state + vicinity/dir_hazard detection)
    obs_valid = obs_seq[valid_step]
    dyn_valid = dyn_seq[valid_step]
    mem_valid = mem_seq[valid_step]
    vm_valid = safe_cat((vis_flat, mem_valid), dim = -1)

    clr = obs_valid[:, DIM_ONBOARD:] * (w.lidar_max_range - w.robot_radius)
    lidar_loss = F.smooth_l1_loss(aux_lidar_head(vis_flat), torch.exp(-clr / (0.25 * w.scale)))
    dyn_loss = F.smooth_l1_loss(aux_dyn_head(vm_valid), dyn_valid, beta = 0.1)
    haz_tgt = torch.stack((vic_win[valid_step], dh_win[valid_step]), dim = -1).float()
    haz_logits = aux_haz_head(vm_valid)
    pos_w = torch.tensor([3.0, 2.5], device = dev)
    haz_loss = F.binary_cross_entropy_with_logits(haz_logits, haz_tgt, pos_weight = pos_w)
    aux_total = 1.2 * lidar_loss + 2.5 * dyn_loss + 1.5 * haz_loss

    # Encounter- & near-wall-enriched multi-goal DAgger + 4-Head Safe-CRL barrier
    b_idx, t_idx, goal, valid = ta.sample_goal_batch(pos_win, cmd_win, lens_win, safe_win, 36, critics.gamma, fut_p = 0.18, cmd_p = 0.68, rand_p = 0.96, world = w)
    near_wall_win = (obs_seq[..., DIM_ONBOARD:].amin(dim = -1) * (w.lidar_max_range - w.robot_radius)) < (0.14 * w.scale)
    t_nw = torch.stack([sample_masked_t(near_wall_win, lens_win) for _ in range(6)], dim = 1)
    t_vic = torch.stack([sample_masked_t(vic_win, lens_win) for _ in range(8)], dim = 1)
    t_dh = torch.stack([sample_masked_t(dh_win, lens_win) for _ in range(6)], dim = 1)
    t_idx = torch.cat((t_idx[:, :16], t_nw, t_vic, t_dh), dim = 1)
    goal = torch.cat((goal[:, :16], cmd_win[b_idx[:, 16:], t_idx[:, 16:]]), dim = 1)
    valid = valid.reshape(b_sz, 36)
    valid[:, 16:] = True
    valid = valid.reshape(-1)

    obs_v = ta.gather_valid(obs_seq, b_idx, t_idx, valid)
    dyn_v = ta.gather_valid(dyn_seq, b_idx, t_idx, valid)
    prev_v = ta.gather_valid(prev_act, b_idx, t_idx, valid)
    vis_v = ta.gather_valid(vis_seq, b_idx, t_idx, valid)
    mem_v = ta.gather_valid(mem_seq, b_idx, t_idx, valid)
    vic_v = vic_win[b_idx, t_idx].reshape(-1)[valid]
    dh_v = dh_win[b_idx, t_idx].reshape(-1)[valid]
    goal_v = rearrange(ta.norm_xy(goal, w), 'b q d -> (b q) d')[valid]

    pred_act = actor.act_from_features(obs_v[:, :DIM_ONBOARD], prev_v, vis_v, mem_v, goal_v)
    with torch.no_grad():
        target_act = teacher(obs_v, dyn_v, goal_v)

    min_clr = obs_v[:, DIM_ONBOARD:].min(dim = -1).values * (w.lidar_max_range - w.robot_radius)
    w_q = 1.0 + 1.5 * (min_clr < 0.16 * w.scale).float() + 2.5 * vic_v.float() + 1.8 * dh_v.float()
    w_q = w_q / w_q.mean()
    act_mse = ((pred_act - target_act).pow(2).mean(dim = -1) * w_q).mean()
    surv_pen = critics.survival_penalty(obs_v, dyn_v, pred_act, head_weights = (0.09, 0.025, 0.09, 0.16))

    ta.step_opt(s_opt, 2.5 * act_mse + surv_pen + aux_total, s_params)
    ema_actor.update()
    return float(act_mse.item()), float(haz_loss.item()), float(dyn_loss.item())

# annotated showcase rendering (HUD + 4 surround cameras + live 4-head Safe-CRL gauges)

def _annotate_frame(
    fr: np.ndarray,
    *,
    cams: np.ndarray | None,
    route_label: str,
    step_num: int,
    safety,
    action_2d: np.ndarray,
    probs_4: np.ndarray | None = None,
    probs_move_4: np.ndarray | None = None,
    reached: bool = False,
) -> np.ndarray:
    img = Image.fromarray(fr)
    draw = ImageDraw.Draw(img, 'RGBA')
    H_f, W_f = fr.shape[0], fr.shape[1]

    # Top translucent status header
    in_vic = bool(safety.in_vicinity) if exists(safety) else False
    dir_haz = bool(safety.dir_hazard) if exists(safety) else False
    still = is_still_action(action_2d)

    if reached:
        status_txt = f'GOAL REACHED! | {route_label}'
        pill_col = (24, 165, 88, 225)
    elif in_vic and still:
        status_txt = f'YIELDING — STAYING STILL ({safety.nearest_kind.upper()} {safety.nearest_clr:.2f}m in vicinity)'
        pill_col = (232, 118, 22, 235)
    elif in_vic and not still:
        status_txt = f'VICINITY ALERT ({safety.nearest_kind.upper()} {safety.nearest_clr:.2f}m)'
        pill_col = (210, 38, 48, 235)
    elif dir_haz:
        status_txt = f'EVADING DIRECTIONAL PATH ({safety.nearest_kind.upper()} {safety.nearest_clr:.2f}m ahead)'
        pill_col = (28, 138, 198, 225)
    else:
        near_s = f' | nearest {safety.nearest_kind} {safety.nearest_clr:.2f}m' if (exists(safety) and safety.nearest_kind) else ''
        status_txt = f'NAVIGATING | {route_label}{near_s}'
        pill_col = (24, 34, 46, 210)

    draw.rectangle([0, 0, W_f, 34], fill = (16, 20, 28, 205))
    draw.rounded_rectangle([8, 4, min(W_f - 120, 560), 30], radius = 6, fill = pill_col)
    draw.text((16, 10), status_txt, fill = (255, 255, 255, 255))
    vx_cmd = 0.5 * (float(action_2d[0]) + 1.0)
    draw.text((W_f - 114, 10), f't={step_num:3d} v={vx_cmd:.2f}', fill = (220, 230, 240, 255))

    # Bottom HUD bar: 4 live 360° surround cameras (left) + live 4-Head Safe-CRL bars (right)
    bar_h = 92
    y0 = H_f - bar_h
    draw.rectangle([0, y0, W_f, H_f], fill = (14, 18, 24, 215))

    if exists(cams) and cams.ndim == 4 and cams.shape[0] == 4:
        cam_sz = 64
        labels = ('FRONT', 'RIGHT', 'BACK', 'LEFT')
        # highlight whichever camera sector faces the nearest visible inhabitant in vicinity/dir_hazard
        hot_cam = -1
        if exists(safety) and (in_vic or dir_haz) and safety.nearest_kind:
            b = safety.nearest_bearing_deg
            if -45. <= b <= 45.:
                hot_cam = 0
            elif -135. <= b < -45.:
                hot_cam = 1
            elif b > 135. or b < -135.:
                hot_cam = 2
            else:
                hot_cam = 3
        for v in range(4):
            x0 = 10 + v * (cam_sz + 8)
            cy0 = y0 + 20
            bcol = (255, 140, 24, 255) if v == hot_cam else (82, 96, 114, 220)
            draw.rectangle([x0 - 2, cy0 - 2, x0 + cam_sz + 2, cy0 + cam_sz + 2], fill = bcol)
            tile = Image.fromarray(cams[v].transpose(1, 2, 0)).resize((cam_sz, cam_sz), Image.Resampling.NEAREST)
            img.paste(tile, (x0, cy0))
            draw.text((x0 + 14, y0 + 5), labels[v], fill = (255, 196, 110, 255) if v == hot_cam else (190, 205, 220, 255))

    # Right side of bottom bar: Live 4-Head Safe-CRL survival probabilities
    if exists(probs_4):
        gx0 = 312
        draw.text((gx0, y0 + 5), '4-Head Safe-CRL P(survive): chosen act vs [fwd probe]', fill = (205, 220, 238, 255))
        short_names = ('Static Col', 'Balance', 'Dir-Col', 'Vic Yield')
        for idx, nm in enumerate(short_names):
            ry = y0 + 22 + idx * 16
            p_act = float(probs_4[idx])
            draw.text((gx0, ry), f'{nm:10s}', fill = (210, 218, 228, 255))
            bx0, bw = gx0 + 74, 150
            draw.rectangle([bx0, ry + 2, bx0 + bw, ry + 11], fill = (44, 52, 64, 230))
            bar_col = (46, 204, 113, 240) if p_act >= 0.85 else ((243, 156, 18, 240) if p_act >= 0.5 else (231, 76, 60, 240))
            draw.rectangle([bx0, ry + 2, bx0 + int(bw * np.clip(p_act, 0., 1.)), ry + 11], fill = bar_col)
            txt = f'{p_act:.2f}'
            if exists(probs_move_4):
                pm = float(probs_move_4[idx])
                # show marker for hypothetical forward-move survival probability
                mx = bx0 + int(bw * np.clip(pm, 0., 1.))
                draw.rectangle([mx - 1, ry, mx + 2, ry + 13], fill = (255, 95, 95, 245))
                txt += f' [fwd:{pm:.2f}]'
            draw.text((bx0 + bw + 6, ry), txt, fill = (230, 236, 244, 255))

    return np.asarray(img, dtype = np.uint8)

# evaluation

@torch.no_grad()
def eval_inhab_episode(
    env: ta.ApartmentEnv,
    policy,
    device: torch.device,
    ep: dict,
    max_steps: int,
    *,
    render: bool = False,
    blind_cams: bool = False,
    critics: MultiHeadSafeCRLCritics | None = None,
) -> dict:
    w = env.world
    goal_xy = np.asarray(ep['goal_xy'], np.float32)
    obs, pose, cams, _ = env.reset(
        clutter_seed = ep['cseed'],
        start_xy = ep['start_xy'],
        start_yaw = ep['start_yaw'],
        goal_xy = goal_xy,
        scenario = ep.get('scenario'),
    )
    renderer = mujoco.Renderer(env.model, height = 540, width = 720) if render else None
    cam = mujoco.MjvCamera()
    cam.type, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, 4.95 * w.scale, 128., -54.
    cam.lookat[:] = [0.02 * w.scale, 0.0, 0.05 * w.scale]
    env.model.geom_pos[env.pool_ids['goal_marker']] = [float(goal_xy[0]), float(goal_xy[1]), 0.008 * w.scale] if render else [0., 0., w.park_z]

    is_teacher = isinstance(policy, InhabitantSafeCRLTeacher)
    goal_n = ta.norm_xy(cast_tensor(goal_xy, device = device)[None], w)
    prev_act = torch.zeros((1, DIM_CMD), device = device)
    h_state = None

    frames = []
    vic_frame_idxs = []
    dwell = 0
    fell = col_static = col_dyn = reached = False
    first_reach = max_steps
    vic_steps = vic_still_steps = dir_steps = dir_safe_steps = 0
    vic_disps, clear_disps = [], []
    encounter_kinds: set[str] = set()
    fwd_probe = torch.tensor([[0.85, 0.0]], device = device, dtype = torch.float32)

    for st in range(1, max_steps + 1):
        pre_safety = env.last_safety
        prev_xy = pose[:2].copy()
        obs_t = cast_tensor(obs, device = device)[None]
        dyn_t = cast_tensor(pre_safety.dyn_obs, device = device)[None]

        if is_teacher:
            act_t = policy(obs_t, dyn_t, goal_n)
        else:
            cams_f = ta.stereo_to_float(cast_tensor(cams, dtype = torch.uint8, device = device)[None])
            if blind_cams:
                cams_f = torch.zeros_like(cams_f)
            act_t, h_state = policy.step_recurrent(obs_t[:, :DIM_ONBOARD], prev_act, cams_f, goal_n, h_prev = h_state)
        prev_act = act_t
        act_np = act_t[0].cpu().numpy()

        probs_4 = probs_move_4 = None
        if render and exists(critics):
            probs_4 = critics.predict_4heads(obs_t, dyn_t, act_t)[0].cpu().numpy()
            probs_move_4 = critics.predict_4heads(obs_t, dyn_t, fwd_probe)[0].cpu().numpy()

        hook = None
        if render:
            cams_snap = cams.copy() if cams.ndim == 4 else None
            route_lbl = ep.get('route', 'microduck')
            hook = lambda fr, sub, _c = cams_snap, _s = pre_safety, _a = act_np.copy(), _p = probs_4, _pm = probs_move_4, _r = reached, _st = st: _annotate_frame(
                fr, cams = _c, route_label = route_lbl, step_num = _st, safety = _s, action_2d = _a, probs_4 = _p, probs_move_4 = _pm, reached = _r,
            )

        n_fr_before = len(frames)
        obs, pose, cams, term, _, _ = env.step(
            act_np,
            renderer = renderer,
            camera = cam,
            frames = frames if render else None,
            render_stride = 5,
            fail_on_collision = True,
            frame_hook = hook,
        )
        if render and pre_safety.in_vicinity and is_still_action(act_np) and len(frames) > n_fr_before:
            vic_frame_idxs.extend(range(n_fr_before, len(frames)))
        disp = float(np.linalg.norm(pose[:2] - prev_xy))
        if pre_safety.in_vicinity:
            vic_steps += 1
            vic_disps.append(disp)
            if pre_safety.nearest_kind:
                encounter_kinds.add(pre_safety.nearest_kind)
            if is_still_action(act_np):
                vic_still_steps += 1
        else:
            clear_disps.append(disp)

        if pre_safety.dir_hazard:
            dir_steps += 1
            if not env.last_safety.hit_dyn_dir:
                dir_safe_steps += 1

        if env.last_hit_static or env.last_hit_dyn or term:
            col_static = bool(env.last_hit_static)
            col_dyn = bool(env.last_hit_dyn)
            fell = bool(term and not (col_static or col_dyn))
            break

        if float(np.linalg.norm(pose[:2] - goal_xy)) <= w.goal_radius:
            first_reach = st if not reached else first_reach
            reached = True
            dwell += 1
            if dwell >= 5:
                break

    if exists(renderer):
        ta.close_renderer(renderer)
        ta.bind_gl_ctx(env._stereo_renderer)

    return {
        **ep,
        **dict(
            reached = reached,
            first_reach = first_reach,
            dist = float(np.linalg.norm(pose[:2] - goal_xy)),
            fell = fell,
            col_static = col_static,
            col_dyn = col_dyn,
            collided = col_static or col_dyn,
            vic_steps = vic_steps,
            vic_still_steps = vic_still_steps,
            dir_steps = dir_steps,
            dir_safe_steps = dir_safe_steps,
            vic_disp_cm = float(np.mean(vic_disps) * 100.) if vic_disps else 0.0,
            clear_disp_cm = float(np.mean(clear_disps) * 100.) if clear_disps else 0.0,
            encounter_kinds = sorted(encounter_kinds),
            frames = frames,
            vic_frame_idxs = vic_frame_idxs,
        ),
    }

def summarize_inhab_eval(xs: list[dict], max_steps: int) -> dict:
    ok_st = [r['first_reach'] for r in xs if r['reached']]
    tot_vic = sum(r['vic_steps'] for r in xs)
    tot_vic_still = sum(r['vic_still_steps'] for r in xs)
    tot_dir = sum(r['dir_steps'] for r in xs)
    tot_dir_safe = sum(r['dir_safe_steps'] for r in xs)
    v_disps = [r['vic_disp_cm'] for r in xs if r['vic_steps'] > 0]
    c_disps = [r['clear_disp_cm'] for r in xs if r['clear_disp_cm'] > 0]
    return dict(
        reach = 100. * float(np.mean([r['reached'] for r in xs])),
        steps = float(np.mean(ok_st)) if ok_st else float(max_steps),
        col = 100. * float(np.mean([r['collided'] for r in xs])),
        col_static = 100. * float(np.mean([r['col_static'] for r in xs])),
        col_dyn = 100. * float(np.mean([r['col_dyn'] for r in xs])),
        falls = 100. * float(np.mean([r['fell'] for r in xs])),
        vic_yield_acc = (100. * tot_vic_still / tot_vic) if tot_vic > 0 else 100.0,
        dir_safe_acc = (100. * tot_dir_safe / tot_dir) if tot_dir > 0 else 100.0,
        vic_steps = tot_vic,
        dir_steps = tot_dir,
        ep_with_enc = sum(1 for r in xs if r['vic_steps'] > 0),
        vic_disp_cm = float(np.mean(v_disps)) if v_disps else 0.0,
        clear_disp_cm = float(np.mean(c_disps)) if c_disps else 0.0,
        results = xs,
    )

@torch.no_grad()
def eval_inhab_suite(
    env: ta.ApartmentEnv,
    policy,
    device: torch.device,
    *,
    num_roaming: int = 16,
    max_steps: int = 220,
    run_scenarios: bool = True,
    scenarios_per_kind: int = 2,
    run_blind: bool = False,
    critics: MultiHeadSafeCRLCritics | None = None,
) -> dict:
    erng = np.random.default_rng(77_901)
    roam_res, scen_res, blind_res = [], [], []
    with temp_eval(policy):
        for i in range(num_roaming):
            cs = 510_000 + i * 137
            rnames = list(env.load_layout(clutter_seed = cs).rooms)
            sr = rnames[i % len(rnames)]
            others = [r for r in rnames if r != sr]
            gr = others[int(erng.integers(0, len(others)))]
            _, s_xy, _, g_xy = env.sample_cross_room_pair(erng, start_room = sr, goal_room = gr)
            ep = dict(route = f'{sr}->{gr}', cseed = cs, start_xy = s_xy, start_yaw = float(erng.uniform(-math.pi, math.pi)), goal_xy = g_xy)
            roam_res.append(eval_inhab_episode(env, policy, device, ep, max_steps, critics = critics))
            if run_blind and i < min(8, num_roaming):
                blind_res.append(eval_inhab_episode(env, policy, device, ep, max_steps, blind_cams = True, critics = critics))

        if run_scenarios:
            all_specs = (
                ('dog_crossing',   'living',  'bedroom',  610_001),
                ('cat_side_entry', 'living',  'kitchen',  610_273),
                ('human_corridor', 'living',  'bedroom',  610_545),
                ('toddler_waddle', 'living',  'study',    610_817),
                ('dog_crossing',   'kitchen', 'study',    610_137),
                ('cat_side_entry', 'bedroom', 'study',    610_409),
                ('human_corridor', 'kitchen', 'bathroom', 610_681),
                ('toddler_waddle', 'bedroom', 'kitchen',  610_953),
            )
            scenario_specs = all_specs[:4] if scenarios_per_kind <= 1 else all_specs
            for sc, sr, gr, cs in scenario_specs:
                env.load_layout(clutter_seed = cs)
                _, s_xy, _, g_xy = env.sample_cross_room_pair(erng, start_room = sr, goal_room = gr)
                yaw_g = math.atan2(float(g_xy[1] - s_xy[1]), float(g_xy[0] - s_xy[0]))
                ep = dict(route = f'{sc}: {sr}->{gr}', cseed = cs, start_xy = s_xy, start_yaw = yaw_g, goal_xy = g_xy, scenario = sc)
                scen_res.append(eval_inhab_episode(env, policy, device, ep, max_steps, critics = critics))

    out = dict(roaming = summarize_inhab_eval(roam_res, max_steps))
    if scen_res:
        out['scenarios'] = summarize_inhab_eval(scen_res, max_steps)
    if blind_res:
        out['blind'] = summarize_inhab_eval(blind_res, max_steps)
    return out

def score_eval(ev: dict) -> float:
    r = ev['roaming']
    s = ev.get('scenarios', r)
    return (
        2.0 * r['reach'] + 1.5 * s['reach']
        + 1.8 * r['vic_yield_acc'] + 1.8 * s['vic_yield_acc']
        + 1.2 * r['dir_safe_acc'] + 1.2 * s['dir_safe_acc']
        - 3.5 * r['col_dyn'] - 3.5 * s['col_dyn']
        - 1.5 * r['col_static'] - 2.0 * r['falls']
    )

def fmt_eval_line(tag: str, ev: dict) -> str:
    r = ev['roaming']
    s = f'{tag} | roam: reach={r["reach"]:5.1f}% ({r["steps"]:4.0f}st) col_st={r["col_static"]:4.1f}% col_dyn={r["col_dyn"]:4.1f}% yield={r["vic_yield_acc"]:5.1f}%({r["vic_steps"]}st, {r["vic_disp_cm"]:.1f}v{r["clear_disp_cm"]:.1f}cm) dir={r["dir_safe_acc"]:5.1f}%'
    if 'scenarios' in ev:
        sc = ev['scenarios']
        s += f' | scen: reach={sc["reach"]:5.1f}% col_dyn={sc["col_dyn"]:4.1f}% yield={sc["vic_yield_acc"]:5.1f}%({sc["vic_steps"]}st) dir={sc["dir_safe_acc"]:5.1f}%'
    if 'blind' in ev:
        bl = ev['blind']
        s += f' | BLIND: reach={bl["reach"]:4.1f}% col_dyn={bl["col_dyn"]:4.1f}% yield={bl["vic_yield_acc"]:4.1f}%'
    return s

# diagnostic plots & showcase animations

@torch.no_grad()
def save_safe_crl_landscape_plot(
    critics: MultiHeadSafeCRLCritics,
    env: ta.ApartmentEnv,
    device: torch.device,
    out_path: Path,
):
    """Visualize all 4 learned Safe-CRL survival heads across 2D action space (fwd, yaw) in [-1, 1]^2."""
    w = env.world
    obs, pose, _, _ = env.reset(
        clutter_seed = 610_001,
        start_xy = np.array([-0.85, -0.55], np.float32),
        start_yaw = 0.0,
        goal_xy = np.array([0.85, 0.55], np.float32),
    )
    goal_n = ta.norm_xy(cast_tensor(np.array([[0.85, 0.55]], np.float32), device = device), w)

    # Probe A: Dog inside MicroDuck's vicinity directly ahead (c = 0.14m < 0.24m)
    env.inhabitants.agents[0].pos = np.array([-0.55, -0.55], np.float32)
    env.inhabitants.agents[0].vel = np.array([-0.10, 0.02], np.float32)
    env.inhabitants.agents[1].pos = np.array([1.10, 0.70], np.float32)
    env.inhabitants.agents[2].pos = np.array([0.90, -0.75], np.float32)
    if len(env.inhabitants.agents) > 3:
        env.inhabitants.agents[3].pos = np.array([1.60, 0.45], np.float32)
    env.inhabitants._sync_mujoco(robot_xy = pose[:2], in_vicinity = True, render_ring = False)
    mujoco.mj_forward(env.model, env.data)
    saf_vic = env.inhabitants.observe_and_safety(env.kin)

    # Probe B: Path clear (all inhabitants in far rooms)
    env.inhabitants.agents[0].pos = np.array([1.05, 0.65], np.float32)
    env.inhabitants._sync_mujoco(robot_xy = pose[:2], in_vicinity = False, render_ring = False)
    mujoco.mj_forward(env.model, env.data)
    saf_clr = env.inhabitants.observe_and_safety(env.kin)

    grid_n = 41
    f_vals = np.linspace(-1., 1., grid_n, dtype = np.float32)
    y_vals = np.linspace(-1., 1., grid_n, dtype = np.float32)
    ff, yy = np.meshgrid(f_vals, y_vals, indexing = 'xy')
    acts = cast_tensor(np.stack((ff.ravel(), yy.ravel()), axis = -1).astype(np.float32), device = device)
    obs_t = cast_tensor(obs, device = device)[None]

    fig, axes = plt.subplots(2, 5, figsize = (16.5, 6.8), dpi = 130)
    titles = ('Head 0: P(Static Safe)', 'Head 1: P(No Fall)', 'Head 2: P(Dir-Col Safe)', 'Head 3: P(Vicinity Yield)', 'Combined Safe-CRL AWR Score')

    for row, (lbl, saf) in enumerate((('Dog in Vicinity (0.14m clr)', saf_vic), ('Vicinity Clear (path open)', saf_clr))):
        dyn_t = cast_tensor(saf.dyn_obs, device = device)[None]
        with temp_eval(critics.crl), temp_eval(critics.ema_static.ema_model), temp_eval(critics.ema_dyn.ema_model):
            p4 = critics.predict_4heads(obs_t.expand(len(acts), -1), dyn_t.expand(len(acts), -1), acts).cpu().numpy().reshape(grid_n, grid_n, 4)
            sc = critics.score(obs_t, dyn_t, acts[None], goal_n).cpu().numpy().reshape(grid_n, grid_n)
            best_ij = np.unravel_index(int(np.argmax(sc)), sc.shape)

        for col in range(4):
            ax = axes[row, col]
            im = ax.imshow(p4[:, :, col], origin = 'lower', extent = (-1, 1, -1, 1), vmin = 0., vmax = 1., cmap = 'RdYlGn')
            ax.scatter([-1.0], [0.0], c = 'cyan', edgecolors = '#111', s = 45, marker = 's', label = 'Stay Still (-1, 0)')
            if row == 0:
                ax.set_title(titles[col], fontsize = 9.5)
            if col == 0:
                ax.set_ylabel(f'{lbl}\nyaw cmd', fontsize = 8.5)
            if row == 1:
                ax.set_xlabel('fwd cmd (-1=stop, +1=max)')
            if row == 0 and col == 3:
                fig.colorbar(im, ax = ax, fraction = 0.046, pad = 0.04)

        ax_s = axes[row, 4]
        im_s = ax_s.imshow(sc, origin = 'lower', extent = (-1, 1, -1, 1), cmap = 'viridis')
        ax_s.scatter([f_vals[best_ij[1]]], [y_vals[best_ij[0]]], c = '#ffbe0b', edgecolors = '#111', s = 95, marker = '*', label = f'Best ({f_vals[best_ij[1]]:+.2f}, {y_vals[best_ij[0]]:+.2f})')
        ax_s.legend(loc = 'upper right', fontsize = 7.5, framealpha = 0.88)
        if row == 0:
            ax_s.set_title(titles[4], fontsize = 9.5)
        if row == 1:
            ax_s.set_xlabel('fwd cmd (-1=stop, +1=max)')
        fig.colorbar(im_s, ax = ax_s, fraction = 0.046, pad = 0.04)

    fig.suptitle('Factorized 4-Head Safe-CRL Survival Landscape Across Action Space (MicroDuck Apartment)', fontsize = 12, y = 0.99)
    plt.tight_layout()
    out_path.parent.mkdir(parents = True, exist_ok = True)
    plt.savefig(str(out_path), bbox_inches = 'tight')
    plt.close()

@torch.no_grad()
def render_showcase_animations(
    env: ta.ApartmentEnv,
    policy,
    critics: MultiHeadSafeCRLCritics | None,
    device: torch.device,
    out_dir: Path,
    *,
    max_steps: int = 220,
    eval_res: dict | None = None,
):
    """Render annotated MP4 + animated WebP + multi-encounter storyboard filmstrip."""
    out_dir.mkdir(parents = True, exist_ok = True)
    erng = np.random.default_rng(77_901)

    # Pick rich encounter episodes (one each for Dog, Cat, Human, Toddler + multi-room roaming)
    picks: list[dict] = []
    if exists(eval_res) and 'scenarios' in eval_res:
        by_sc = {}
        for r in eval_res['scenarios']['results']:
            sc = r.get('scenario', '')
            if sc not in by_sc:
                by_sc[sc] = r
            else:
                cur = by_sc[sc]
                r_key = (int(r['reached'] and r['vic_steps'] > 0), int(r['reached']), int(not r['collided']), r['vic_steps'])
                c_key = (int(cur['reached'] and cur['vic_steps'] > 0), int(cur['reached']), int(not cur['collided']), cur['vic_steps'])
                if r_key > c_key:
                    by_sc[sc] = r
        for sc in ('dog_crossing', 'cat_side_entry', 'human_corridor', 'toddler_waddle'):
            if sc in by_sc:
                picks.append(by_sc[sc])
    if exists(eval_res) and 'roaming' in eval_res:
        roam_ok = [r for r in eval_res['roaming']['results'] if r['reached'] and r['vic_steps'] >= 4]
        roam_ok.sort(key = lambda r: (len(r['encounter_kinds']), r['vic_steps']), reverse = True)
        if roam_ok:
            picks.append(roam_ok[0])

    if not picks:
        for sc, sr, gr, cs in (('dog_crossing', 'living', 'bedroom', 610_001), ('cat_side_entry', 'living', 'kitchen', 610_273), ('human_corridor', 'living', 'bedroom', 610_545)):
            env.load_layout(clutter_seed = cs)
            _, s_xy, _, g_xy = env.sample_cross_room_pair(erng, start_room = sr, goal_room = gr)
            yaw_g = math.atan2(float(g_xy[1] - s_xy[1]), float(g_xy[0] - s_xy[0]))
            picks.append(dict(route = f'{sc}: {sr}->{gr}', cseed = cs, start_xy = s_xy, start_yaw = yaw_g, goal_xy = g_xy, scenario = sc))

    all_frames = []
    clip_records = []
    with temp_eval(policy):
        for ep in picks:
            rec = eval_inhab_episode(env, policy, device, ep, max_steps, render = True, critics = critics)
            clip_records.append(rec)
            if rec['frames']:
                all_frames.extend(rec['frames'])
                # brief pause on final frame between episodes
                all_frames.extend([rec['frames'][-1]] * 12)

    if not all_frames:
        return

    mp4_path = out_dir / 'microduck_inhabitants_showcase.mp4'
    imageio.mimsave(str(mp4_path), all_frames, fps = 20, codec = 'libx264', quality = 8, macro_block_size = 1)

    # Compact smooth animated WebP (540x405, 12 fps, stride 2) for instant browser/artifact playback!
    webp_path = out_dir / 'microduck_inhabitants_showcase.webp'
    webp_imgs = [Image.fromarray(f).resize((560, 420), Image.Resampling.BILINEAR) for f in all_frames[::2]]
    webp_imgs[0].save(
        str(webp_path),
        save_all = True,
        append_images = webp_imgs[1:],
        duration = 85,
        loop = 0,
        quality = 78,
        method = 4,
    )

    # High-res multi-encounter storyboard filmstrip (up to 4 rows x 4 keyframes: Dog, Cat, Human, Toddler)
    n_rows = min(4, len(clip_records))
    fig, axes = plt.subplots(n_rows, 4, figsize = (16, 3.3 * n_rows), dpi = 125)
    if n_rows == 1:
        axes = axes[None, :]
    for row in range(n_rows):
        rec = clip_records[row]
        frs = rec['frames']
        if not frs:
            continue
        # Pick 4 informative keyframes: start/approach, active vicinity yield (if any), post-yield resume, final/goal!
        vic_f = rec.get('vic_frame_idxs', [])
        if vic_f:
            f_y = int(vic_f[len(vic_f) // 2])
            f_pre = max(0, min(f_y - max(3, f_y // 3), max(0, f_y - 1)))
            f_post = min(len(frs) - 1, max(f_y + max(3, (len(frs) - 1 - f_y) // 2), min(len(frs) - 1, f_y + 1)))
            idxs = [f_pre, f_y, f_post, len(frs) - 1]
        else:
            idxs = np.linspace(0, len(frs) - 1, 4).round().astype(int).tolist()
        for col, fi in enumerate(idxs):
            ax = axes[row, col]
            ax.imshow(frs[fi])
            ax.axis('off')
            if col == 0:
                tag = 'REACHED' if rec['reached'] else ('DYN-COL' if rec['col_dyn'] else ('ST-COL' if rec['col_static'] else 'TIMEOUT'))
                ax.set_title(f'{rec["route"]} | {tag} | yield={rec["vic_still_steps"]}/{rec["vic_steps"]}', fontsize = 9, loc = 'left')
    plt.tight_layout()
    plt.savefig(str(out_dir / 'microduck_inhabitants_filmstrip.png'), bbox_inches = 'tight')
    plt.close()

    print(f'[Showcase] Saved {mp4_path}, {webp_path} ({len(webp_imgs)} frames), and filmstrip PNG!', flush = True)

# main pipeline

def train_inhabitants(
    *,
    robot: str = 'microduck',
    layout_seed: int = 10_000,
    stage2a_iters: int = 75,
    stage2b_iters: int = 65,
    num_envs: int = 6,
    collect_steps_a: int = 90,
    collect_steps_b: int = 75,
    horizon: int = 180,
    eval_horizon: int = 220,
    phase1_ckpt: str | None = None,
    teacher_ckpt: str | None = None,
    resume_s2a_ckpt: str | None = None,
    crl_ckpt: str | None = None,
    eval_ckpt: str | None = None,
    video_dir: str | None = None,
    render_video: bool = True,
    seed: int = 0,
    device: str | None = None,
):
    spec = get_robot(robot)
    dev = ta.select_device(device)
    out_dir = Path(default(video_dir or None, f'videos/{spec.name}_apartment_inhabitants'))
    out_dir.mkdir(parents = True, exist_ok = True)
    walker_ckpt = Path(phase1_ckpt) if exists(phase1_ckpt) else ta.find_walker(out_dir, spec)
    assert walker_ckpt.exists(), f'Walker checkpoint not found: {walker_ckpt}'

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    # Eval-only mode
    if exists(eval_ckpt):
        saved = torch.load(eval_ckpt, map_location = dev, weights_only = False)
        critics = None
        if 'crl' in saved and 'static_surv' in saved and 'dyn_surv' in saved:
            critics = MultiHeadSafeCRLCritics(device = dev, world = spec.world)
            critics.load_state_dict(saved)
        if 'actor' in saved:
            policy = SurroundVisionApartmentActor.from_checkpoint(saved, dev).eval()
            is_student = True
        else:
            policy = InhabitantSafeCRLTeacher(world = spec.world).to(dev).eval()
            policy.load_state_dict(saved['teacher'])
            is_student = False

        eval_env = ta.ApartmentEnv(
            LearnedCommandWalker(walker_ckpt, robot = spec),
            layout_seed = layout_seed,
            horizon = eval_horizon,
            seed = seed + 9000,
            robot = spec,
            render_stereo = is_student or render_video,
            vision_size = SURROUND_H,
            inhabitants = True,
            surround_cams = is_student or render_video,
            encounter_bias = 0.30,
        )
        try:
            ev = eval_inhab_suite(eval_env, policy, dev, num_roaming = 24, max_steps = eval_horizon, run_scenarios = True, run_blind = is_student, critics = critics)
            print('\n' + fmt_eval_line('[FINAL EVAL]', ev), flush = True)
            if render_video:
                if exists(critics):
                    save_safe_crl_landscape_plot(critics, eval_env, dev, out_dir / 'safe_crl_4head_landscape.png')
                render_showcase_animations(eval_env, policy, critics, dev, out_dir, max_steps = eval_horizon, eval_res = ev)
        finally:
            eval_env.close()
        return ev

    # ============================
    # Stage 2A: Pure Hyperbolic Geodesic CRL + Factorized 4-Head Safe-CRL Teacher
    # ============================
    teacher = InhabitantSafeCRLTeacher(world = spec.world).to(dev)
    resuming_s2a = bool(exists(resume_s2a_ckpt) and Path(resume_s2a_ckpt).exists())
    warmup_a = 3 if resuming_s2a else min(5, max(1, stage2a_iters - 2))
    strict_a = 1 if resuming_s2a else min(12, max(warmup_a + 2, stage2a_iters // 5))
    critics = MultiHeadSafeCRLCritics(t_max = max(1, stage2a_iters - warmup_a), device = dev, world = spec.world)
    if resuming_s2a:
        rsaved = torch.load(resume_s2a_ckpt, map_location = dev, weights_only = False)
        teacher.load_state_dict(rsaved['teacher'])
        critics.load_state_dict(rsaved)
        for pg in critics.opt.param_groups:
            pg['lr'] = 4e-4
        critics.sched = CosineAnnealingLR(critics.opt, T_max = max(1, stage2a_iters - warmup_a), eta_min = 1e-4)
        print(f'[Stage 2A] Resumed teacher + 4-Head Safe-CRL critics from {resume_s2a_ckpt}', flush = True)
    elif exists(crl_ckpt) and Path(crl_ckpt).exists():
        csaved = torch.load(crl_ckpt, map_location = dev, weights_only = False)
        if 'crl' in csaved:
            critics.crl.load_state_dict(csaved['crl'])
            print(f'[Stage 2A] Warm-started Hyperbolic Geodesic CRL from {crl_ckpt}', flush = True)

    if exists(teacher_ckpt) and Path(teacher_ckpt).exists():
        tsaved = torch.load(teacher_ckpt, map_location = dev, weights_only = False)
        teacher.load_state_dict(tsaved['teacher'])
        critics.load_state_dict(tsaved)
        print(f'[Stage 2A] Loaded cached 4-Head Safe-CRL teacher from {teacher_ckpt}', flush = True)
    else:
        print(f'[Stage 2A ({spec.display_name}): Hyperbolic CRL + Factorized 4-Head Safe-CRL Teacher (Dog + Cat + Human + Toddler)] iters={stage2a_iters} strict@{strict_a} device={dev}', flush = True)
        ema_teacher = ta.make_ema(teacher, 0.99, dev)
        t_opt = AdamW(teacher.parameters(), lr = 3e-4, weight_decay = 1e-4)
        t_sched = CosineAnnealingLR(t_opt, T_max = max(1, stage2a_iters - warmup_a), eta_min = 6e-5)
        buf_a = make_inhab_replay_buffer(horizon, 1024, store_cams = False)
        vec_a = InhabitantVecEnv(walker_ckpt, layout_seed, num_envs, horizon, seed + 1000, robot = spec, render_cams = False, encounter_bias = 0.30)
        eval_a = ta.ApartmentEnv(
            LearnedCommandWalker(walker_ckpt, robot = spec),
            layout_seed = layout_seed, horizon = eval_horizon, seed = seed + 9000,
            robot = spec, render_stereo = False, inhabitants = True, surround_cams = False, encounter_bias = 0.30,
        )
        roll_a = InhabitantRolloutState(vec_a, num_envs, horizon, rng, dev, robot = spec, collect_steps = collect_steps_a, store_cams = False)
        best_score, best_sd = -1e9, None
        eval_every_a = min(12, max(1, stage2a_iters // 3)) if resuming_s2a else min(15, max(1, stage2a_iters // 4))
        n_crit_steps = 36 if dev.type == 'cuda' else 24
        n_awr_steps = 64 if dev.type == 'cuda' else 36

        try:
            with tqdm(range(1, stage2a_iters + 1), desc = '[S2A 4-Head Safe-CRL]', unit = 'it') as pbar:
                for it in pbar:
                    strict = it >= strict_a
                    prog = ta.clamp((it - warmup_a) / max(1, stage2a_iters - warmup_a), 0., 1.)
                    roll_a.collect(
                        None, buf_a, strict = strict, is_warmup = (not resuming_s2a) and (it <= warmup_a),
                        noise_std = ta.lerp(0.08 if resuming_s2a else (0.10 if strict else 0.22), 0.025, prog),
                        eps_rand = 0.02 if strict else ta.lerp(0.16, 0.04, prog),
                        teacher = teacher, teacher_beta = 1.0,
                    )
                    if it < warmup_a or buf_a.num_episodes < 16:
                        pbar.set_postfix(stage = f'warmup {min(it, warmup_a)}/{warmup_a}', eps = buf_a.num_episodes)
                        continue
                    if it == warmup_a:
                        if not resuming_s2a:
                            critics.crl.train()
                            critics.static_surv.train()
                            critics.dyn_surv.train()
                            for _ in range(70):
                                critics.update(buf_a, update_surv_ema = False)
                            critics.sync_ema()
                        ema_teacher.copy_params_from_model_to_ema()
                        continue

                    critics.crl.train()
                    critics.static_surv.train()
                    critics.dyn_surv.train()
                    teacher.train()
                    ramp = 1.0 if resuming_s2a else (ta.clamp((it - strict_a) / 14., 0., 1.) if strict else 0.)
                    hw = (ta.lerp(3.2, 5.8, ramp), ta.lerp(1.5, 2.5, ramp), ta.lerp(4.2, 5.6, ramp), ta.lerp(6.5, 8.5, ramp))
                    cl, wm, sv = np.mean([critics.update(buf_a) for _ in range(n_crit_steps)], axis = 0)
                    al = float(np.mean([teacher_awr_step(teacher, ema_teacher, critics, t_opt, buf_a, hw) for _ in range(n_awr_steps)]))
                    critics.sched.step()
                    t_sched.step()
                    pbar.set_postfix(eps = buf_a.num_episodes, cl = f'{cl:.2f}', wm = f'{wm:.3f}', sv = f'{sv:.2f}', awr = f'{al:.3f}')

                    if divisible_by(it, eval_every_a) or it == stage2a_iters:
                        ev = eval_inhab_suite(eval_a, ema_teacher.ema_model, dev, num_roaming = 8, max_steps = eval_horizon, run_scenarios = True, scenarios_per_kind = 1)
                        sc = score_eval(ev)
                        if sc >= best_score:
                            best_score, best_sd = sc, copy.deepcopy(ema_teacher.ema_model.state_dict())
                            torch.save(dict(
                                robot = spec.name, layout_seed = layout_seed, walker_ckpt = str(walker_ckpt),
                                teacher = best_sd, **critics.state_dict(),
                            ), out_dir / 's2a_inhabitants_teacher.pt')
                        tqdm.write(f'  [S2A it {it:2d}/{stage2a_iters}] {fmt_eval_line("", ev)} | {time.perf_counter() - t_start:.0f}s')
                        r_e, s_e = ev['roaming'], ev['scenarios']
                        if it >= (12 if resuming_s2a else max(30, strict_a + 18)) and r_e['reach'] >= 88.0 and s_e['reach'] >= 85.0 and r_e['col_dyn'] == 0.0 and s_e['col_dyn'] == 0.0 and r_e['vic_yield_acc'] >= 95.0 and s_e['vic_yield_acc'] >= 95.0:
                            tqdm.write('  [S2A] Mastered! Early stopping Stage 2A.')
                            break
        finally:
            vec_a.close()
            if render_video:
                save_safe_crl_landscape_plot(critics, eval_a, dev, out_dir / 'safe_crl_4head_landscape.png')
                ta.save_distance_map(critics.crl, eval_a, dev, out_dir / 'geodesic_distance_map.png', 'Hyperbolic CRL (Living Apartment)')
            eval_a.close()

        teacher.load_state_dict(default(best_sd, ema_teacher.ema_model.state_dict()))
        torch.save(dict(
            robot = spec.name, layout_seed = layout_seed, walker_ckpt = str(walker_ckpt),
            teacher = teacher.state_dict(), **critics.state_dict(),
        ), out_dir / 's2a_inhabitants_teacher.pt')

    teacher.eval().requires_grad_(False)
    critics.crl.eval().requires_grad_(False)
    critics.ema_static.eval().requires_grad_(False)
    critics.ema_dyn.eval().requires_grad_(False)

    if stage2b_iters <= 0:
        eval_a = ta.ApartmentEnv(
            LearnedCommandWalker(walker_ckpt, robot = spec),
            layout_seed = layout_seed, horizon = eval_horizon, seed = seed + 9100,
            robot = spec, render_stereo = True, vision_size = SURROUND_H, inhabitants = True, surround_cams = True, encounter_bias = 0.60,
        )
        try:
            ev = eval_inhab_suite(eval_a, teacher, dev, num_roaming = 18, max_steps = eval_horizon, run_scenarios = True, critics = critics)
            print('\n' + fmt_eval_line('[Stage 2A Final]', ev), flush = True)
            if render_video:
                render_showcase_animations(eval_a, teacher, critics, dev, out_dir, max_steps = eval_horizon, eval_res = ev)
        finally:
            eval_a.close()
        return ev

    # ============================
    # Stage 2B: Deployed 4-Camera 360° Surround-Vision + GRU Student (ZERO LiDAR / ZERO oracle NPC coords!)
    # ============================
    print(f'\n[Stage 2B ({spec.display_name}): 4-Camera 360° Surround VisionSimba + GRU (ZERO LiDAR / ZERO NPC Coords at Eval)] iters={stage2b_iters} device={dev}', flush = True)
    actor = SurroundVisionApartmentActor(robot = spec, world = spec.world).to(dev)
    ema_actor = ta.make_ema(actor, 0.99, dev)
    aux_lidar_head = nn.Sequential(nn.Linear(actor.vision.dim_out, 128), nn.SiLU(), nn.Linear(128, N_RAYS)).to(dev)
    aux_dyn_head = nn.Sequential(nn.Linear(actor.vision.dim_out + actor.dim_mem, 160), nn.SiLU(), nn.Linear(160, DIM_DYN_OBS)).to(dev)
    aux_haz_head = nn.Sequential(nn.Linear(actor.vision.dim_out + actor.dim_mem, 96), nn.SiLU(), nn.Linear(96, 2)).to(dev)

    s_params = [p for p in (*actor.parameters(), *aux_lidar_head.parameters(), *aux_dyn_head.parameters(), *aux_haz_head.parameters()) if p.requires_grad]
    s_opt = AdamW(s_params, lr = 4e-4, weight_decay = 1.5e-4)
    s_sched = CosineAnnealingLR(s_opt, T_max = max(1, stage2b_iters), eta_min = 3e-5)

    buf_b = make_inhab_replay_buffer(horizon, 768, store_cams = True, vision_size = SURROUND_H)
    vec_b = InhabitantVecEnv(walker_ckpt, layout_seed, num_envs, horizon, seed + 3000, robot = spec, render_cams = True, vision_size = SURROUND_H, encounter_bias = 0.30)
    eval_b = ta.ApartmentEnv(
        LearnedCommandWalker(walker_ckpt, robot = spec),
        layout_seed = layout_seed, horizon = eval_horizon, seed = seed + 9200,
        robot = spec, render_stereo = True, vision_size = SURROUND_H, inhabitants = True, surround_cams = True, encounter_bias = 0.30,
    )
    roll_b = InhabitantRolloutState(vec_b, num_envs, horizon, rng, dev, robot = spec, collect_steps = collect_steps_b, store_cams = True)
    best_b_score, best_b_sd = -1e9, None
    eval_every_b = min(15, max(1, stage2b_iters // 4))
    n_s2b_steps = 44 if dev.type == 'cuda' else 24

    try:
        with tqdm(range(1, stage2b_iters + 1), desc = '[S2B 360-Vision Student]', unit = 'it') as pbar:
            for it in pbar:
                beta = 1.0 if it <= 5 else (0.80 * max(0., 1. - (it - 5) / max(1, int(0.45 * stage2b_iters))) if it <= (5 + int(0.45 * stage2b_iters)) else 0.0)
                roll_b.collect(
                    actor, buf_b, strict = True, is_warmup = False,
                    noise_std = 0.035 if beta > 0. else 0.018, eps_rand = 0.0,
                    teacher = teacher, teacher_beta = beta,
                )
                if buf_b.num_episodes < 4:
                    continue
                for mod in (actor, aux_lidar_head, aux_dyn_head, aux_haz_head):
                    mod.train()
                amse, hloss, dloss = np.mean([
                    stage2b_surround_step(actor, ema_actor, aux_lidar_head, aux_dyn_head, aux_haz_head, teacher, critics, s_opt, s_params, buf_b)
                    for _ in range(n_s2b_steps)
                ], axis = 0)
                s_sched.step()
                pbar.set_postfix(beta = f'{beta:.2f}', eps = buf_b.num_episodes, mse = f'{amse:.3f}', haz = f'{hloss:.3f}', dyn = f'{dloss:.3f}')

                if divisible_by(it, eval_every_b) or it == stage2b_iters:
                    ev = eval_inhab_suite(eval_b, ema_actor.ema_model, dev, num_roaming = 8, max_steps = eval_horizon, run_scenarios = True, scenarios_per_kind = 1)
                    sc = score_eval(ev)
                    if sc >= best_b_score:
                        best_b_score, best_b_sd = sc, copy.deepcopy(ema_actor.ema_model.state_dict())
                        torch.save(dict(
                            actor = best_b_sd, actor_cfg = actor.to_config(),
                            robot = spec.name, layout_seed = layout_seed, walker_ckpt = str(walker_ckpt),
                            **critics.state_dict(),
                        ), out_dir / f'{spec.name}_apartment_inhabitants.pt')
                    tqdm.write(f'  [S2B it {it:2d}/{stage2b_iters} b={beta:.2f}] {fmt_eval_line("", ev)} | {time.perf_counter() - t_start:.0f}s')
                    r_e, s_e = ev['roaming'], ev['scenarios']
                    if it >= max(35, int(0.55 * stage2b_iters)) and beta == 0.0 and r_e['reach'] >= 91.0 and s_e['reach'] >= 83.0 and r_e['col_dyn'] == 0.0 and s_e['col_dyn'] == 0.0 and r_e['vic_yield_acc'] >= 95.0 and s_e['vic_yield_acc'] >= 95.0:
                        tqdm.write('  [S2B] Mastered 360-Vision Safe-CRL Yielding! Early stopping Stage 2B.')
                        break
    finally:
        vec_b.close()
        eval_b.close()

    actor.load_state_dict(default(best_b_sd, ema_actor.ema_model.state_dict()))
    ckpt_path = out_dir / f'{spec.name}_apartment_inhabitants.pt'
    torch.save(dict(
        actor = actor.state_dict(), actor_cfg = actor.to_config(),
        robot = spec.name, layout_seed = layout_seed, walker_ckpt = str(walker_ckpt),
        **critics.state_dict(),
    ), ckpt_path)

    # Final comprehensive 24-route roaming + 8-scenario encounter + Blind-Camera ablation + showcase animations!
    final_env = ta.ApartmentEnv(
        LearnedCommandWalker(walker_ckpt, robot = spec),
        layout_seed = layout_seed, horizon = eval_horizon, seed = seed + 9500,
        robot = spec, render_stereo = True, vision_size = SURROUND_H, inhabitants = True, surround_cams = True, encounter_bias = 0.30,
    )
    try:
        final_ev = eval_inhab_suite(final_env, actor, dev, num_roaming = 24, max_steps = eval_horizon, run_scenarios = True, run_blind = True, critics = critics)
        print('\n' + '=' * 96, flush = True)
        print(fmt_eval_line('[FINAL 360-VISION MICRODUCK]', final_ev), flush = True)
        print('=' * 96, flush = True)
        for label, group in (('Roaming Routes (24)', final_ev['roaming']), ('Encounter Scenarios (8)', final_ev['scenarios'])):
            print(f'\n  {label}: reach={group["reach"]:.1f}% | col_st={group["col_static"]:.1f}% | col_dyn={group["col_dyn"]:.1f}% | falls={group["falls"]:.1f}% | yield={group["vic_yield_acc"]:.1f}% ({group["vic_steps"]} vic steps, {group["ep_with_enc"]}/{len(group["results"])} eps had encounters) | disp: {group["vic_disp_cm"]:.2f}cm (vicinity) vs {group["clear_disp_cm"]:.2f}cm (clear) | dir_safe={group["dir_safe_acc"]:.1f}% ({group["dir_steps"]} steps)', flush = True)
        if 'blind' in final_ev:
            bl = final_ev['blind']
            print(f'\n  Blind-Camera Ablation (zeroed 4 cams): reach={bl["reach"]:.1f}% | col_dyn={bl["col_dyn"]:.1f}% | yield={bl["vic_yield_acc"]:.1f}% | dir_safe={bl["dir_safe_acc"]:.1f}%', flush = True)
        if render_video:
            save_safe_crl_landscape_plot(critics, final_env, dev, out_dir / 'safe_crl_4head_landscape.png')
            render_showcase_animations(final_env, actor, critics, dev, out_dir, max_steps = eval_horizon, eval_res = final_ev)
    finally:
        final_env.close()

    return final_ev

if __name__ == '__main__':
    fire.Fire(train_inhabitants)
