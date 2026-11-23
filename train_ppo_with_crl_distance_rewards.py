# /// script
# dependencies = [
#   "contrastive-rl-pytorch",
#   "einops",
#   "env-ssl-wrapper>=0.6.8",
#   "fire",
#   "gymnasium[box2d]",
#   "gymnasium[mujoco]",
#   "hl-gauss-pytorch>=0.2.2",
#   "imageio",
#   "imageio-ffmpeg",
#   "mean-conc-beta>=0.2.1",
#   "memmap-replay-buffer>=0.0.17",
#   "numpy",
#   "torch",
#   "torch-einops-utils>=0.2.0",
#   "x-jepa>=0.2.7",
#   "x-mlps-pytorch>=0.6.1",
#   "x-ppo>=0.1.0",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# ///

# rewards are the exponential of the negative distance
# from a state-goal CRL critic, optimized with PPO and GAE

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor, arange, cat, is_tensor, nn, stack
from torch.nn import Module
from torch.distributions import Categorical, Distribution
from torch.optim import AdamW
import torch.nn.functional as F

import gymnasium as gym
from gymnasium import spaces

from einops import einsum, rearrange, reduce, repeat
from torch_einops_utils import maybe
from torch_einops_utils.shape import divisible_by, shape

from fire import Fire
from hl_gauss_pytorch import HLGaussLoss

from env_ssl_wrapper import evaluate_actor, record_actor_video
from x_mlps_pytorch import MLP
from x_mlps_pytorch.residual_normed_mlp import ResidualNormedMLP
from x_jepa import LearnableNovelty, LearnableNoveltyReward
from x_ppo import calc_gae, combine_grouped_advantages, hpo_actor_loss, ppo_actor_loss
from mean_conc_beta import Beta

from contrastive_rl_pytorch import (
    ContrastiveLearning,
    ContrastiveWrapper,
    contrastive_distance_rewards,
    sample_discount,
    sample_truncated_geometric
)


# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def l2norm(t):
    return F.normalize(t, dim = -1)

def mlp(dim_in, dim, dim_out, depth = 2):
    return MLP(dim_in, *((dim,) * depth), dim_out, activation = nn.SiLU())

def clamp_unit(val):
    return min(max(float(val), 0.), 1.)

def anneal_weight(step, start, end, total_steps, schedule = 'cosine'):
    assert schedule in ('cosine', 'linear')

    if total_steps <= 0:
        return float(end)

    progress = clamp_unit(step / total_steps)
    alpha = 0.5 * (1. - math.cos(math.pi * progress)) if schedule == 'cosine' else progress
    return float(start + (end - start) * alpha)

def make_novelty_reward(
    dim_data,
    *,
    horizon = 1,
    stride = 4,
    max_window: int | None = None,
    scale = 10.,
    target_scale = 0.1,
    eta = 10.,
    use_loo = True,
    seed = 0,
    **novelty_kwargs
):
    with torch.random.fork_rng():
        torch.manual_seed(seed + 101)
        novelty = LearnableNovelty(
            dim_data = dim_data,
            target_scale = target_scale,
            eta = eta,
            use_loo = use_loo,
            **novelty_kwargs
        )

    return LearnableNoveltyReward(
        novelty,
        horizon = horizon,
        scale = scale,
        stride = stride,
        max_window = max_window
    )

def broadcast_goal(state, goal):
    if state.ndim == 1:
        state = rearrange(state, 'd -> 1 d')

    if goal.ndim == 1:
        goal = rearrange(goal, 'd -> 1 d')

    state_batch = shape(state, 'b ...').dims['b']
    goal_batch = shape(goal, 'b ...').dims['b']

    if goal_batch == 1 and state_batch > 1:
        goal = repeat(goal, '1 d -> b d', b = state_batch)

    return state, goal


def transform_pendulum(obs):
    x, theta, x_dot, theta_dot = obs
    return np.array([x, np.sin(theta), np.cos(theta), x_dot, theta_dot], dtype = np.float32)

def transform_lunar(obs):
    x, y, vx, vy, angle, vangle, leg1, leg2 = obs
    return np.array([x, y, vx, vy, np.sin(angle), np.cos(angle), vangle, leg1, leg2], dtype = np.float32)

def identity_obs(obs):
    return np.asarray(obs, dtype = np.float32)

def transform_batch(fn, obs):
    return np.stack([fn(o) for o in obs])

def normalize_goal(rms, goal, dim_goal):
    out = (goal - rms.mean[:dim_goal]) / np.sqrt(rms.var[:dim_goal] + 1e-8)
    return np.clip(out, -rms.clip, rms.clip).astype(np.float32)

class RunningMeanStd:
    def __init__(self, shape = (), clip = 10., epsilon = 1e-4):
        self.mean = np.zeros(shape, dtype = np.float64)
        self.var = np.ones(shape, dtype = np.float64)
        self.count = epsilon
        self.clip = clip

    def update(self, x):
        x = np.asarray(x, dtype = np.float64)
        batch_mean, batch_var = x.mean(axis = 0), x.var(axis = 0)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        self.mean = self.mean + delta * batch_count / total_count
        m2 = self.var * self.count + batch_var * batch_count + delta ** 2 * self.count * batch_count / total_count
        self.var = m2 / total_count
        self.count = total_count

    def normalize(self, x):
        x = np.asarray(x, dtype = np.float32)
        out = (x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-8)
        return np.clip(out, -self.clip, self.clip).astype(np.float32)

    def state_dict(self):
        return dict(mean = self.mean, var = self.var, count = self.count)

    def load_state_dict(self, state):
        self.mean = np.asarray(state['mean'], dtype = np.float64)
        self.var = np.asarray(state['var'], dtype = np.float64)
        self.count = float(state['count'])

# per-env vector wrapper that keeps final_obs and reset goals

class VecEnv:
    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self._goals = [None] * self.num_envs

    def reset(self, seed = None):
        obs, infos = [], []

        for i, env in enumerate(self.envs):
            env_seed = None if seed is None else seed + i
            o, info = env.reset(seed = env_seed)
            info = dict(info)
            self._goals[i] = info.get('goal')
            info['goal'] = self._goals[i]
            obs.append(o)
            infos.append(info)

        return np.stack(obs), infos

    def step(self, actions):
        obs, rewards, terminated, truncated, infos = [], [], [], [], []

        for i, (env, action) in enumerate(zip(self.envs, actions)):
            o, reward, term, trunc, info = env.step(action)
            info = dict(info)

            done = bool(term or trunc)
            info['final_obs'] = o if done else None

            if done:
                o, reset_info = env.reset()
                reset_info = dict(reset_info)
                self._goals[i] = reset_info.get('goal')

            info['goal'] = self._goals[i]

            obs.append(o)
            rewards.append(reward)
            terminated.append(term)
            truncated.append(trunc)
            infos.append(info)

        return (
            np.stack(obs),
            np.asarray(rewards, dtype = np.float32),
            np.asarray(terminated, dtype = np.bool_),
            np.asarray(truncated, dtype = np.bool_),
            infos
        )

    def close(self):
        for env in self.envs:
            env.close()

# running observation normalization

# eval replay buffer helpers

def make_eval_buffer(folder, max_episodes, max_timesteps, dim_state, dim_action, dim_goal = None):
    from memmap_replay_buffer import ReplayBuffer

    fields = dict(
        state = ('float', dim_state),
        reward = ('float', 1),
        action = ('float', dim_action)
    )

    if dim_goal is not None:
        fields['goal'] = ('float', dim_goal)

    return ReplayBuffer(
        folder,
        max_episodes = max_episodes,
        max_timesteps = max_timesteps + 1,
        fields = fields,
        circular = True,
        overwrite = True
    )

def store_eval_episode(replay_buffer, states, rewards, actions, goals = None):
    if len(states) < 2:
        return

    data = dict(
        state = states,
        reward = rewards,
        action = actions
    )

    if goals is not None:
        data['goal'] = goals

    replay_buffer.store_episode(**data)

def store_eval_trace(replay_buffer, ep):
    if not exists(replay_buffer) or len(ep['states']) < 2:
        return

    store_eval_episode(
        replay_buffer,
        np.asarray(ep['states'], dtype = np.float32),
        np.asarray(ep['rewards'], dtype = np.float32),
        np.asarray(ep['actions'], dtype = np.float32).reshape(len(ep['actions']), -1),
        np.asarray(ep['goals'], dtype = np.float32) if ep['goals'] else None
    )

# eval loops

def evaluate_continuous(
    trainer,
    env_fn,
    goal,
    obs_transform,
    rms = None,
    action_scale = 1.,
    episodes = 5,
    max_steps = 1000,
    seed = 0,
    deterministic = True,
    replay_buffer = None,
    success_threshold = None,
    goal_normalize = None
):
    goal_norm = goal_normalize(rms, goal) if exists(goal_normalize) else np.asarray(goal, dtype = np.float32)

    stats = evaluate_actor(
        trainer,
        env_fn,
        episodes = episodes,
        max_steps = max_steps,
        seed = seed,
        goal = goal_norm,
        obs_transform = lambda obs: rms.normalize(obs_transform(obs)) if exists(rms) else np.asarray(obs_transform(obs), dtype = np.float32),
        action_scale = action_scale,
        deterministic = deterministic,
        on_episode = (lambda ep: store_eval_trace(replay_buffer, ep)) if exists(replay_buffer) else None
    )

    return dict(
        return_mean = stats.mean,
        length_mean = stats.lengths.mean().item(),
        success_rate = stats.success_rate(success_threshold) if exists(success_threshold) else None
    )

# json logging

def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, 'a') as f:
        f.write(json.dumps(row) + '\n')

def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent = 2)

# four rooms

def parse_room_widths(room_widths):
    if isinstance(room_widths, str):
        room_widths = room_widths.replace('x', ',').split(',')

    return tuple(map(int, room_widths)) if exists(room_widths) else None

def make_room_grid(size, room_widths):
    if not exists(room_widths):
        assert size >= 5 and not divisible_by(size, 2)

        mid = size // 2
        walls = np.zeros((size, size), dtype = np.int8)

        walls[mid, :] = 1
        walls[mid, 2] = 0
        walls[mid, size - 3] = 0

        walls[:, mid] = 1
        walls[2, mid] = 0
        walls[size - 3, mid] = 0

        return size, walls, [mid]

    assert len(room_widths) >= 2 and all(w >= 2 for w in room_widths)

    size = sum(room_widths) + len(room_widths) - 1
    walls = np.zeros((size, size), dtype = np.int8)

    wall_positions = np.cumsum(room_widths)[:-1] + np.arange(len(room_widths) - 1)
    starts = np.cumsum((0, *room_widths))[:-1] + np.arange(len(room_widths))
    spans = [(start, start + width - 1) for start, width in zip(starts, room_widths)]

    for position in wall_positions:
        walls[position, :] = 1
        walls[:, position] = 1

    for position in wall_positions:
        for start, end in spans:
            door = (start + end) // 2
            walls[position, door] = 0
            walls[door, position] = 0

    return size, walls, wall_positions.tolist()

class FourRoomsEnv(gym.Env):
    metadata = dict(render_modes = ('rgb_array',), render_fps = 8)

    def __init__(
        self,
        size = 9,
        max_steps = 128,
        seed = 0,
        start_radius = 100,
        exploration_goal_prob = 0.,
        local_radius = 1,
        goal_margin = 2,
        room_widths = None,
        wall_penalty = 0.,
        action_change_penalty = 0.
    ):
        super().__init__()

        room_widths = parse_room_widths(room_widths)
        size, self.walls, self.wall_positions = make_room_grid(size, room_widths)

        self.size = size
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.wall_penalty = wall_penalty
        self.action_change_penalty = action_change_penalty

        self.free = np.argwhere(self.walls == 0)
        self.fixed_goal = np.array([size - goal_margin, size - goal_margin])
        self.start_radius = start_radius
        self.exploration_goal_prob = exploration_goal_prob
        self.local_radius = local_radius

        obs_dim = 2 + (2 * local_radius + 1) ** 2

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(0., 1., shape = (obs_dim,), dtype = np.float32)

        self.agent = None
        self.goal = None
        self.steps = 0
        self.prev_action = None

    def _local_walls(self):
        row, col = self.agent
        bits = []

        for dr in range(-self.local_radius, self.local_radius + 1):
            for dc in range(-self.local_radius, self.local_radius + 1):
                r, c = row + dr, col + dc
                is_wall = r < 0 or r >= self.size or c < 0 or c >= self.size or self.walls[r, c] == 1
                bits.append(float(is_wall))

        return bits

    def _obs(self):
        row, col = self.agent
        pos = [row / (self.size - 1), col / (self.size - 1)]
        return np.array(pos + self._local_walls(), dtype = np.float32)

    def room_of(self, cell):
        row, col = cell
        rooms_per_axis = len(self.wall_positions) + 1
        row_room = sum(row > position for position in self.wall_positions)
        col_room = sum(col > position for position in self.wall_positions)
        return row_room * rooms_per_axis + col_room

    def reset(self, seed = None, options = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if self.rng.random() < self.exploration_goal_prob:
            self.goal = self.free[self.rng.integers(0, len(self.free))].copy()
        else:
            self.goal = self.fixed_goal.copy()

        cells = self.free

        if self.start_radius < self.size * 2:
            dist = np.abs(cells - self.goal).sum(axis = 1)
            cells = cells[dist <= self.start_radius]

        cells = cells[np.any(cells != self.goal, axis = 1)]
        self.agent = cells[self.rng.integers(0, len(cells))].copy()

        self.steps = 0
        self.prev_action = None
        return self._obs(), dict(
            goal = self.goal / (self.size - 1),
            start_room = self.room_of(self.agent),
            goal_room = self.room_of(self.goal)
        )

    def step(self, action):
        action = int(action)
        dr, dc = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}[action]
        row, col = self.agent
        nr, nc = row + dr, col + dc

        wall_bump = not (0 <= nr < self.size and 0 <= nc < self.size and self.walls[nr, nc] == 0)

        if not wall_bump:
            self.agent = np.array([nr, nc])

        action_change = exists(self.prev_action) and action != self.prev_action
        self.prev_action = action
        self.steps += 1

        success = bool(np.array_equal(self.agent, self.goal))
        truncated = self.steps >= self.max_steps

        reward = float(success) - self.wall_penalty * wall_bump - self.action_change_penalty * action_change

        info = dict(
            goal = self.goal / (self.size - 1),
            success = success,
            wall_bump = wall_bump,
            action_change = action_change
        )

        return self._obs(), reward, success, truncated, info

    def render(self, cell = 32):
        img = np.ones((self.size * cell, self.size * cell, 3), dtype = np.uint8) * 255

        for row in range(self.size):
            for col in range(self.size):
                if self.walls[row, col]:
                    img[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell] = (40, 40, 40)

        gr, gc = self.goal
        img[gr * cell:(gr + 1) * cell, gc * cell:(gc + 1) * cell] = (40, 190, 80)

        ar, ac = self.agent
        pad = cell // 5
        img[ar * cell + pad:(ar + 1) * cell - pad, ac * cell + pad:(ac + 1) * cell - pad] = (40, 90, 230)

        return img

def set_curriculum(envs, update, start_radius = 2, step = 4, max_radius = 20):
    radius = min(start_radius + update // step, max_radius)

    for env in envs.envs:
        env.start_radius = radius

# env presets

def default_success_fn(info, terminated, reward):
    return bool(info.get('success', False))

def lunar_success_fn(info, terminated, reward):
    # lunar gives +100 on a safe landing and -100 on a crash
    return bool(info.get('success', False)) or (bool(terminated) and reward > 0.)

def env_config(name):
    if name == 'inverted_pendulum':
        return dict(
            make = lambda render_mode = None: gym.make('InvertedPendulum-v5', render_mode = render_mode),
            transform = transform_pendulum,
            target_goal = np.array([0., 0., 1., 0., 0.], dtype = np.float32),
            dim_state = 5,
            dim_goal = 5,
            dim_action = 1,
            action_type = 'continuous',
            action_scale = 3.,
            max_steps = 1000,
            success = 900.,
            num_envs = 16,
            rollout_len = 128,
            num_updates = 200,
            actor_hidden = 128,
            actor_depth = 2,
            critic_hidden = 256,
            critic_depth = 2,
            critic_distance_scale = 10.,
            reward_distance_scale = 2.,
            reward_scale = 1.,
            critic_discount = 0.9,
            entropy_coef = 0.,
            exploration_goal_prob = 0.25,
            success_bonus = 0.,
            success_fn = default_success_fn,
            use_rms = True,
            goals_from_env = False
        )

    if name == 'lunar_continuous':
        return dict(
            make = lambda render_mode = None: gym.make('LunarLander-v3', continuous = True, render_mode = render_mode),
            transform = transform_lunar,
            # transform_lunar -> [x, y, vx, vy, sin, cos, vangle, leg1, leg2]
            target_goal = np.array([0., 0., 0., 0., 0., 1., 0., 1., 1.], dtype = np.float32),
            dim_state = 9,
            dim_goal = 9,
            dim_action = 2,
            action_type = 'continuous',
            action_scale = 1.,
            max_steps = 1000,
            success = 200.,
            num_envs = 16,
            rollout_len = 128,
            num_updates = 400,
            actor_hidden = 256,
            actor_depth = 3,
            critic_hidden = 256,
            critic_depth = 3,
            critic_distance_scale = 10.,
            reward_distance_scale = 2.,
            reward_scale = None,  # auto 1 / (1 - discount), keeps value targets O(1)
            critic_discount = 0.95,
            entropy_coef = 0.,
            exploration_goal_prob = 0.25,
            success_bonus = 0.,
            success_fn = lunar_success_fn,
            env_reward_has_success = False,
            use_rms = True,
            goals_from_env = False
        )

    assert name == 'fourrooms'

    return dict(
        transform = identity_obs,
        target_goal = np.array([7., 7.], dtype = np.float32) / 8.,
        dim_state = 11,
        dim_goal = 2,
        dim_action = 4,
        action_type = 'discrete',
        action_scale = 1.,
        max_steps = 128,
        success = 0.9,
        num_envs = 32,
        rollout_len = 64,
        num_updates = 300,
        actor_hidden = 128,
        actor_depth = 2,
        critic_hidden = 128,
        critic_depth = 2,
        critic_distance_scale = 10.,
        reward_distance_scale = 2.,
        reward_scale = 0.01,
        critic_discount = 0.95,
        entropy_coef = 0.01,
        exploration_goal_prob = 0.5,
        success_bonus = 1.,
        success_fn = default_success_fn,
        env_reward_has_success = True,
        use_rms = False,
        goals_from_env = True
    )

# four rooms eval / video

def evaluate_fourrooms(trainer, env_fn, episodes = 20, max_steps = 128, seed = 0, replay_buffer = None):
    successes, wall_bump_rates, action_change_rates = [], [], []

    def on_episode(ep):
        steps = max(len(ep['infos']), 1)
        successes.append(bool(ep['info'].get('success', False)))
        wall_bump_rates.append(sum(info.get('wall_bump', False) for info in ep['infos']) / steps)
        action_change_rates.append(sum(info.get('action_change', False) for info in ep['infos']) / steps)
        store_eval_trace(replay_buffer, ep)

    stats = evaluate_actor(
        trainer,
        env_fn,
        episodes = episodes,
        max_steps = max_steps,
        seed = seed,
        goal = 'goal',
        deterministic = True,
        on_episode = on_episode
    )

    return dict(
        success_rate = float(np.mean(successes)),
        return_mean = stats.mean,
        length_mean = stats.lengths.mean().item(),
        wall_bump_rate = float(np.mean(wall_bump_rates)),
        action_change_rate = float(np.mean(action_change_rates))
    )

# actors

class BetaActor(Module):
    """mean-conc-beta actor for bounded continuous actions."""

    def __init__(
        self,
        dim_state,
        dim_goal,
        dim_action,
        hidden_dim = 256,
        depth = 2,
        beta: Beta | None = None,
        **beta_kwargs
    ):
        super().__init__()

        self.net = mlp(dim_state + dim_goal, hidden_dim, dim_action * 2, depth)
        self.beta = default(beta, Beta(**beta_kwargs))

    def log_prob(self, distr: Distribution, action: Tensor):
        return distr.log_prob(action).sum(dim = -1)

    def entropy(self, distr: Distribution):
        return distr.entropy().sum(dim = -1)

    def forward(self, state, goal):
        state, goal = broadcast_goal(state, goal)
        params = self.net(cat((state, goal), dim = -1))
        params = rearrange(params, '... (a d) -> ... a d', d = 2)
        return self.beta(params)

class CategoricalActor(Module):
    def __init__(
        self,
        dim_state,
        dim_goal,
        num_actions,
        hidden_dim = 256,
        depth = 2
    ):
        super().__init__()

        self.net = mlp(dim_state + dim_goal, hidden_dim, num_actions, depth)

    def log_prob(self, distr: Distribution, action: Tensor):
        return distr.log_prob(action.long())

    def entropy(self, distr: Distribution):
        return distr.entropy()

    def forward(self, state, goal):
        state, goal = broadcast_goal(state, goal)
        return Categorical(logits = self.net(cat((state, goal), dim = -1)))

class ResidualBetaActor(Module):
    def __init__(
        self,
        dim_state,
        dim_goal,
        dim_action,
        hidden_dim = 256,
        depth = 12,
        residual_every = 2,
        beta: Beta | None = None,
        **beta_kwargs
    ):
        super().__init__()

        self.net = ResidualNormedMLP(
            dim_in = dim_state + dim_goal,
            dim = hidden_dim,
            depth = depth,
            dim_out = dim_action * 2,
            residual_every = residual_every,
            activation = nn.SiLU(),
            final_norm = True
        )
        self.beta = beta if exists(beta) else Beta(**beta_kwargs)

    def log_prob(self, distr: Distribution, action: Tensor):
        return reduce(distr.log_prob(action), '... a -> ...', 'sum')

    def entropy(self, distr: Distribution):
        return reduce(distr.entropy(), '... a -> ...', 'sum')

    def forward(self, state, goal = None):
        if exists(goal):
            state, goal = broadcast_goal(state, goal)
            state = cat((state, goal), dim = -1)

        params = rearrange(self.net(state), '... (a d) -> ... a d', d = 2)
        return self.beta(params)

class ResidualEncoder(Module):
    def __init__(
        self,
        dim_in,
        dim_hidden = 256,
        depth = 16,
        dim_out = 64,
        residual_every = 4
    ):
        super().__init__()

        self.net = ResidualNormedMLP(
            dim_in = dim_in,
            dim = dim_hidden,
            depth = depth,
            dim_out = dim_out,
            residual_every = residual_every,
            activation = nn.SiLU(),
            final_norm = True
        )

    def forward(self, x):
        return self.net(x)

# ppo with distance rewards

class DistanceRewardPPO(Module):
    # ppo with state-goal crl distance rewards
    # reward = exp(-||l2norm(phi(s')) - l2norm(psi(g*))|| * scale)
    # advantage = standard GAE, or multi-critic weighted combination with base env rewards (Mysore et al.)

    def __init__(
        self,
        actor: Module,
        critic_wrapper: ContrastiveWrapper,
        action_type = 'continuous',
        actor_lr = 3e-4,
        critic_lr = 3e-4,
        weight_decay = 0.,
        max_grad_norm = 0.5,
        discount = 0.99,
        lam = 0.95,
        finite_time_gae = True,
        clip_eps = 0.2,
        entropy_coef = 1e-3,
        ppo_epochs = 4,
        minibatch_size = 256,
        use_hpo = False,
        critic_steps = 8,
        critic_batch_size = 256,
        critic_discount = 0.9,
        critic_negative_buffer_size = 8192,
        self_goal_cos_weight = 0.,
        distance_type = 'chord',
        reward_distance_scale = 2.,
        reward_scale = 1.,
        value: Module | None = None,
        env_value: Module | None = None,
        novelty_value: Module | None = None,
        novelty_reward: LearnableNoveltyReward | None = None,
        novelty_reward_weight = 0.,
        novelty_state_fn: Callable | None = None,
        value_num_bins: int | None = None,
        env_value_max_return = 1.,
        add_env_rewards = False,
        separate_env_rewards = False,
        env_reward_weight = 0.5,
        mask_done_advantages = True,
        value_lr: float | None = None,
        value_epochs = 4,
        value_minibatch_size: int | None = None,
        normalize_advantages = True,
        state_to_goal_fn: Callable | None = None,
        ppo_kwargs: dict | None = None,
        device: str | torch.device | None = None
    ):
        super().__init__()

        assert action_type in ('continuous', 'discrete')

        if add_env_rewards:
            separate_env_rewards = False

        if separate_env_rewards:
            assert exists(value) and exists(env_value), 'separate_env_rewards needs a value net for both the crl and environment reward streams'

        if exists(novelty_reward):
            assert exists(novelty_value), 'novelty_reward needs a dedicated novelty_value net for the novelty reward track'

        self.actor = actor
        self.critic_wrapper = critic_wrapper
        self.value = value
        self.env_value = env_value
        self.novelty_value = novelty_value
        self.novelty_reward = novelty_reward
        self.novelty_reward_weight = float(novelty_reward_weight)
        self.novelty_state_fn = default(novelty_state_fn, lambda states: states)
        self.action_type = action_type
        self.add_env_rewards = add_env_rewards
        self.separate_env_rewards = separate_env_rewards
        self.env_reward_weight = env_reward_weight
        self.mask_done_advantages = mask_done_advantages

        self.discount = discount
        self.lam = lam
        self.finite_time_gae = finite_time_gae
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.use_hpo = use_hpo
        self.critic_steps = critic_steps
        self.critic_batch_size = critic_batch_size
        self.critic_discount = critic_discount
        self.critic_negative_buffer_size = critic_negative_buffer_size
        self.self_goal_cos_weight = float(self_goal_cos_weight)
        self.last_self_cos_err = 0.
        self.last_self_top1_err = 0.
        self.distance_type = distance_type
        self.reward_distance_scale = reward_distance_scale
        self.reward_scale = reward_scale
        self.value_epochs = value_epochs
        self.value_minibatch_size = default(value_minibatch_size, minibatch_size)
        self.normalize_advantages = normalize_advantages
        self.state_to_goal_fn = default(state_to_goal_fn, lambda t: t)
        self.ppo_kwargs = default(ppo_kwargs, dict())
        self.max_grad_norm = max_grad_norm

        self.actor_opt = AdamW(self.actor.parameters(), lr = actor_lr, weight_decay = weight_decay)
        self.critic_opt = AdamW(self.critic_wrapper.parameters(), lr = critic_lr, weight_decay = weight_decay)

        self.value_opt = None
        if exists(self.value):
            self.value_opt = AdamW(self.value.parameters(), lr = default(value_lr, critic_lr), weight_decay = weight_decay)

        self.env_value_opt = None
        if exists(self.env_value):
            self.env_value_opt = AdamW(self.env_value.parameters(), lr = default(value_lr, critic_lr), weight_decay = weight_decay)

        self.novelty_value_opt = None
        if exists(self.novelty_value):
            self.novelty_value_opt = AdamW(self.novelty_value.parameters(), lr = default(value_lr, critic_lr), weight_decay = weight_decay)

        self.negative_buffer = deque(maxlen = critic_negative_buffer_size)

        self.device = torch.device(device) if exists(device) else torch.device('cpu')

        self.crl_value_hl_gauss = None
        self.env_value_hl_gauss = None

        if exists(value_num_bins):
            self.crl_value_hl_gauss = HLGaussLoss(
                min_value = 0.,
                max_value = float(self.reward_scale),
                num_bins = int(value_num_bins),
                clamp_to_range = True
            )
            self.env_value_hl_gauss = HLGaussLoss(
                min_value = 0.,
                max_value = float(env_value_max_return),
                num_bins = int(value_num_bins),
                clamp_to_range = True
            )

        self.to(self.device)

        if exists(self.novelty_reward) and self.device.type == 'mps':
            self.novelty_reward.cpu()

    # tensor helpers

    def _to_tensor(self, t, dtype = None):
        if is_tensor(t):
            return t.to(device = self.device, dtype = dtype) if exists(dtype) else t.to(self.device)

        return torch.as_tensor(t, device = self.device, dtype = dtype)

    def _broadcast_goals(self, goals, num_trajs, num_steps):
        goals = self._to_tensor(goals, torch.float32)

        if goals.ndim == 1:
            return repeat(goals, 'g -> n t g', n = num_trajs, t = num_steps)

        if goals.ndim == 2:
            goal_count = shape(goals, 'b ...').dims['b']

            if goal_count == 1:
                return repeat(goals, '1 g -> n t g', n = num_trajs, t = num_steps)

            if goal_count == num_trajs:
                return repeat(goals, 'n g -> n t g', t = num_steps)

            if goal_count == num_trajs * num_steps:
                return rearrange(goals, '(n t) g -> n t g', n = num_trajs)

            raise ValueError(f'cannot broadcast goals with shape {tuple(goals.shape)}')

        assert goals.ndim == 3
        return goals

    # acting

    @torch.no_grad()
    def act(self, states, goals, deterministic = False):
        states = self._to_tensor(states, torch.float32)
        goals = self._to_tensor(goals, torch.float32)

        single = states.ndim == 1
        states, goals = broadcast_goal(states, goals)

        distr = self.actor(states, goals)

        if deterministic:
            if self.action_type == 'discrete':
                action = distr.logits.argmax(dim = -1)
            else:
                action = distr.mean
        else:
            action = distr.sample()

        log_prob = self.actor.log_prob(distr, action)
        return (action.squeeze(0), log_prob.squeeze(0)) if single else (action, log_prob)

    # critic

    def _episode_ends(self, dones, num_steps):
        if not exists(dones):
            return torch.full((1, num_steps), num_steps - 1, device = self.device, dtype = torch.long)

        dones = dones.bool()
        num_trajs = shape(dones, 'n ...').dims['n']
        step_indices = repeat(arange(num_steps, device = self.device), 't -> n t', n = num_trajs)

        # nearest done at or after each timestep; default to the final rollout step

        next_done = torch.where(dones, step_indices, torch.full_like(step_indices, num_steps - 1))
        return torch.flip(torch.cummin(torch.flip(next_done, dims = (1,)), dim = 1).values, dims = (1,))

    def _sample_critic_pairs(self, states, dones, batch_size, next_states = None):
        dims = shape(states, 'n t ...').dims
        num_trajs, num_steps = dims['n'], dims['t']

        ends = self._episode_ends(dones, num_steps)

        if shape(ends, 'n ...').dims['n'] == 1 and num_trajs > 1:
            ends = repeat(ends, '1 t -> n t', n = num_trajs)

        times = repeat(arange(num_steps, device = self.device), 't -> n t', n = num_trajs)
        max_steps_all = (ends - times) + (1 if exists(next_states) else 0)
        traj_indices, time_indices = torch.nonzero(max_steps_all >= 1, as_tuple = True)

        assert traj_indices.numel() > 0, 'no valid past/future pairs - each episode needs at least two steps'

        rand_indices = torch.randint(0, traj_indices.numel(), (batch_size,), device = self.device)
        traj_indices, time_indices = traj_indices[rand_indices], time_indices[rand_indices]

        max_steps = max_steps_all[traj_indices, time_indices]
        discount = rearrange(sample_discount(self.critic_discount, batch_size, device = self.device), 'b 1 -> b')
        delta_times = sample_truncated_geometric(max_steps, discount)

        past_states = states[traj_indices, time_indices]
        future_states = (
            next_states[traj_indices, time_indices + delta_times - 1]
            if exists(next_states) else
            states[traj_indices, time_indices + delta_times]
        )

        return (
            past_states,
            future_states,
            rearrange(delta_times, 'b -> b 1'),
            rearrange(discount, 'b -> b 1')
        )

    def _sample_negative_goals(self, count):
        if len(self.negative_buffer) == 0:
            return None

        count = min(count, len(self.negative_buffer))
        indices = torch.randint(0, len(self.negative_buffer), (count,), device = 'cpu')
        goals = torch.stack([self.negative_buffer[int(i)] for i in indices])
        return goals.to(self.device)

    def update_critic(self, states, dones = None, next_states = None, steps: int | None = None, batch_size: int | None = None):
        steps = default(steps, self.critic_steps)
        batch_size = default(batch_size, self.critic_batch_size)

        self.critic_wrapper.train()

        losses, cos_errs, top1_errs = [], [], []
        for _ in range(steps):
            past_states, future_states, delta_times, raw_discount = self._sample_critic_pairs(states, dones, batch_size, next_states)
            future_goals = self.state_to_goal_fn(future_states)
            extra_negatives = maybe(self.state_to_goal_fn)(self._sample_negative_goals(batch_size))

            crl_loss = self.critic_wrapper(
                past_states,
                future_goals,
                delta_times = delta_times,
                raw_discount = raw_discount,
                extra_negatives = extra_negatives
            )

            loss = crl_loss

            if self.self_goal_cos_weight > 0.:
                z_s = l2norm(self.critic_wrapper.encode(future_states))
                z_g = l2norm(self.critic_wrapper.encode_future(future_goals))
                cos_err = (1. - einsum(z_s, z_g, 'b d, b d -> b')).mean()

                with torch.no_grad():
                    sim = einsum(z_s, z_g, 'i d, j d -> i j')
                    top1_err = (sim.argmax(dim = -1) != arange(len(z_s), device = self.device)).float().mean().item()

                cos_errs.append(float(cos_err.item()))
                top1_errs.append(float(top1_err))
                loss = crl_loss + self.self_goal_cos_weight * cos_err

            self.critic_opt.zero_grad()
            loss.backward()

            if exists(self.max_grad_norm):
                nn.utils.clip_grad_norm_(self.critic_wrapper.parameters(), self.max_grad_norm)

            self.critic_opt.step()
            losses.append(crl_loss.item())

        if cos_errs:
            self.last_self_cos_err = sum(cos_errs) / len(cos_errs)
            self.last_self_top1_err = sum(top1_errs) / len(top1_errs)

        # keep a short FIFO of states for harder / more diverse negatives

        flat_states = rearrange(states.detach(), 'n t d -> (n t) d').cpu()

        if exists(next_states):
            for state in flat_states[::2]:
                self.negative_buffer.append(state)
            for state in rearrange(next_states.detach(), 'n t d -> (n t) d').cpu()[::4]:
                self.negative_buffer.append(state)
        else:
            for state in flat_states:
                self.negative_buffer.append(state)

        return sum(losses) / len(losses) if losses else 0.

    # ppo

    def _ppo_update(self, states, goals, actions, old_log_probs, advantages, epochs = None):
        epochs = default(epochs, self.ppo_epochs)
        actor_loss_fn = hpo_actor_loss if self.use_hpo else ppo_actor_loss

        flat_states = rearrange(states, 'n t d -> (n t) d')
        flat_goals = rearrange(goals, 'n t g -> (n t) g')
        flat_actions = rearrange(actions, 'n t ... -> (n t) ...')
        flat_old_log_probs = rearrange(old_log_probs, 'n t -> (n t)')
        flat_advantages = rearrange(advantages, 'n t -> (n t)')

        batch_size = shape(flat_states, 'b ...').dims['b']
        minibatch_size = min(self.minibatch_size, batch_size)

        policy_losses, entropies, approx_kls, clip_fracs = [], [], [], []
        self.actor.train()

        for _ in range(epochs):
            permutation = torch.randperm(batch_size, device = self.device)

            for start in range(0, batch_size, minibatch_size):
                indices = permutation[start:(start + minibatch_size)]

                distr = self.actor(flat_states[indices], flat_goals[indices])
                new_log_probs = self.actor.log_prob(distr, flat_actions[indices])

                policy_loss = actor_loss_fn(
                    new_log_probs,
                    flat_old_log_probs[indices],
                    flat_advantages[indices],
                    eps_clip = self.clip_eps,
                    normalize_advantages = self.normalize_advantages,
                    **self.ppo_kwargs
                ).mean()

                entropy = self.actor.entropy(distr)
                if exists(entropy) and self.entropy_coef > 0.:
                    policy_loss = policy_loss - entropy.mean() * self.entropy_coef

                self.actor_opt.zero_grad()
                policy_loss.backward()

                if exists(self.max_grad_norm):
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)

                self.actor_opt.step()

                policy_losses.append(policy_loss.item())

                if exists(entropy):
                    entropies.append(entropy.mean().item())

                log_ratio = new_log_probs - flat_old_log_probs[indices]
                ratio = log_ratio.exp()
                approx_kls.append(((ratio - 1.) - log_ratio).mean().item())
                clip_fracs.append(((ratio - 1.).abs() > self.clip_eps).float().mean().item())

        return dict(
            policy_loss = sum(policy_losses) / len(policy_losses),
            entropy = sum(entropies) / len(entropies) if entropies else 0.,
            approx_kl = sum(approx_kls) / len(approx_kls),
            clip_frac = sum(clip_fracs) / len(clip_fracs)
        )

    def _value_update(self, value, opt, flat_states, flat_goals, flat_returns, epochs, minibatch_size, hl_gauss = None):
        if not exists(value) or epochs <= 0:
            return 0.

        batch_size = shape(flat_states, 'b ...').dims['b']
        minibatch_size = min(minibatch_size, batch_size)

        value.train()
        losses = []

        for _ in range(epochs):
            permutation = torch.randperm(batch_size, device = self.device)

            for start in range(0, batch_size, minibatch_size):
                indices = permutation[start:(start + minibatch_size)]

                inputs = cat((flat_states[indices], flat_goals[indices]), dim = -1)
                logits = value(inputs)
                loss = hl_gauss(logits, flat_returns[indices]) if exists(hl_gauss) else F.mse_loss(logits.squeeze(-1), flat_returns[indices])

                opt.zero_grad()
                loss.backward()

                if exists(self.max_grad_norm):
                    nn.utils.clip_grad_norm_(value.parameters(), self.max_grad_norm)

                opt.step()
                losses.append(loss.item())

        return sum(losses) / len(losses) if losses else 0.

    def _novelty_rewards(self, states, next_states, dones, novelty_rewards = None):
        if exists(novelty_rewards):
            return self._to_tensor(novelty_rewards, torch.float32), 0.

        rewards, epiplexity = self.novelty_reward(
            self.novelty_state_fn(states),
            next_states = self.novelty_state_fn(next_states),
            dones = dones,
            return_epiplexity = True
        )
        return rewards, epiplexity.mean().item()

    # public update

    def update(
        self,
        states,
        goals,
        actions,
        old_log_probs,
        dones = None,
        next_states = None,
        terminated = None,
        aux_rewards = None,
        base_rewards = None,
        env_reward_weight: float | None = None,
        novelty_rewards = None,
        novelty_reward_weight: float | None = None,
        critic_steps: int | None = None,
        ppo_epochs: int | None = None,
        truncated = None,
        success = None
    ):
        has_explicit_next_states = exists(next_states)

        states = self._to_tensor(states, torch.float32)
        actions = self._to_tensor(actions)
        old_log_probs = self._to_tensor(old_log_probs, torch.float32)
        dones = self._to_tensor(dones, torch.bool) if exists(dones) else None
        terminated = self._to_tensor(terminated, torch.bool) if exists(terminated) else None
        truncated = self._to_tensor(truncated, torch.bool) if exists(truncated) else None
        success = self._to_tensor(success, torch.bool) if exists(success) else None

        dims = shape(states, 'n t ...').dims
        num_trajs, num_steps = dims['n'], dims['t']

        goals = self._broadcast_goals(goals, num_trajs, num_steps)

        if not has_explicit_next_states:
            next_states = cat((states[:, 1:], states[:, -1:]), dim = 1)
        else:
            next_states = self._to_tensor(next_states, torch.float32)

        if not exists(terminated):
            terminated = dones & ~truncated if exists(dones) and exists(truncated) else default(dones, torch.zeros((num_trajs, num_steps), device = self.device, dtype = torch.bool))

        if not exists(truncated):
            truncated = dones & ~terminated if exists(dones) else torch.zeros_like(terminated)

        # critic update on the fresh on-policy batch

        critic_steps = default(critic_steps, self.critic_steps)
        critic_next = next_states if has_explicit_next_states else None
        critic_loss = self.update_critic(states, dones, next_states = critic_next, steps = critic_steps) if critic_steps > 0 else 0.

        # flatten for reward / value / ppo

        flat_states = rearrange(states, 'n t d -> (n t) d')
        flat_next_states = rearrange(next_states, 'n t d -> (n t) d')
        flat_goals = rearrange(goals, 'n t g -> (n t) g')
        flat_success = rearrange(success, 'n t -> (n t)') if exists(success) else None

        # novelty track activation

        has_novelty = exists(novelty_rewards) or exists(self.novelty_reward)
        novelty_reward_weight = clamp_unit(default(novelty_reward_weight, self.novelty_reward_weight)) if has_novelty else 0.
        active_novelty = has_novelty and novelty_reward_weight > 0.
        novelty_epiplexity = 0.

        # reward

        with torch.no_grad():
            crl_out = contrastive_distance_rewards(
                self.critic_wrapper,
                flat_next_states,
                flat_goals,
                success = flat_success,
                discount = self.discount,
                distance_scale = self.reward_distance_scale,
                reward_scale = self.reward_scale,
                distance_type = self.distance_type
            )

            crl_rewards = rearrange(crl_out.rewards, '(n t) -> n t', n = num_trajs)
            crl_step_rewards = rearrange(crl_out.step_rewards, '(n t) -> n t', n = num_trajs)
            distances = rearrange(crl_out.distances, '(n t) -> n t', n = num_trajs)

            sg_inputs = cat((flat_states, flat_goals), dim = -1)
            nsg_inputs = cat((flat_next_states, flat_goals), dim = -1)

            def value_predictions(value, hl_gauss = None):
                decode = hl_gauss if exists(hl_gauss) else (lambda t: t.squeeze(-1))
                return (
                    rearrange(decode(value(sg_inputs)), '(n t) -> n t', n = num_trajs),
                    rearrange(decode(value(nsg_inputs)), '(n t) -> n t', n = num_trajs)
                )

            if exists(self.value):
                values, next_values = value_predictions(self.value, self.crl_value_hl_gauss)
            else:
                values = torch.zeros_like(crl_rewards)
                next_values = values

            if self.separate_env_rewards:
                env_values, env_next_values = value_predictions(self.env_value, self.env_value_hl_gauss)

            if active_novelty:
                assert exists(self.novelty_value), 'novelty reward track requires a dedicated novelty_value net'
                novelty_rewards, novelty_epiplexity = self._novelty_rewards(states, next_states, terminated | truncated, novelty_rewards)
                assert novelty_rewards.shape == crl_rewards.shape
                novelty_values, novelty_next_values = value_predictions(self.novelty_value)

        done_mask = (~(terminated | truncated)).float() if self.mask_done_advantages else None
        env_reward_weight = clamp_unit(default(env_reward_weight, self.env_reward_weight))
        crl_reward_weight = 1. - env_reward_weight
        exploit_weight = 1. - novelty_reward_weight

        if exists(aux_rewards):
            crl_rewards = crl_rewards + self._to_tensor(aux_rewards, torch.float32)

        use_env_rewards = self.separate_env_rewards or self.add_env_rewards
        if use_env_rewards:
            assert exists(base_rewards), 'base_rewards must be passed when env rewards are enabled'
            base_rewards = self._to_tensor(base_rewards, torch.float32)
            assert base_rewards.shape == crl_rewards.shape

        # assemble active reward tracks: own value net / GAE per track, advantages combined by weight (Mysore et al.)

        if self.separate_env_rewards:
            tracks = [
                ('env', base_rewards, env_values, env_next_values, exploit_weight * env_reward_weight),
                ('crl', crl_rewards, values, next_values, exploit_weight * crl_reward_weight)
            ]
        else:
            rewards = base_rewards + crl_rewards if self.add_env_rewards else crl_rewards
            tracks = [('crl', rewards, values, next_values, exploit_weight)]

        if active_novelty:
            tracks.append(('novelty', novelty_rewards, novelty_values, novelty_next_values, novelty_reward_weight))

        track_names, track_rewards, track_values, track_next_values, track_weights = zip(*tracks)
        is_multi = len(tracks) > 1

        gae = calc_gae(
            stack(track_rewards, dim = -1) if is_multi else track_rewards[0],
            stack(track_values, dim = -1) if is_multi else track_values[0],
            terminated = terminated,
            truncated = truncated,
            gamma = self.discount,
            lam = self.lam,
            next_values = stack(track_next_values, dim = -1) if is_multi else track_next_values[0],
            group_dim = -1,
            finite_time = self.finite_time_gae,
            return_advantages = True
        )

        if is_multi:
            advantages = combine_grouped_advantages(
                gae.advantages,
                weights = torch.tensor(track_weights, device = self.device, dtype = torch.float32),
                normalize = True,
                group_dim = -1,
                mask = done_mask,
                reduce = 'sum'
            )
            track_returns = dict(zip(track_names, gae.returns.unbind(dim = -1)))
            track_advantages = dict(zip(track_names, gae.advantages.unbind(dim = -1)))
        else:
            advantages = gae.advantages
            track_returns = dict(crl = gae.returns)
            track_advantages = dict(crl = gae.advantages)

        # value regression to the GAE returns

        def update_value(value, opt, returns, hl_gauss = None):
            return self._value_update(
                value,
                opt,
                flat_states,
                flat_goals,
                rearrange(returns, 'n t -> (n t)'),
                self.value_epochs,
                self.value_minibatch_size,
                hl_gauss = hl_gauss
            )

        value_loss = update_value(self.value, self.value_opt, track_returns['crl'], self.crl_value_hl_gauss)
        env_value_loss = update_value(self.env_value, self.env_value_opt, track_returns['env'], self.env_value_hl_gauss) if self.separate_env_rewards else 0.
        novelty_value_loss = update_value(self.novelty_value, self.novelty_value_opt, track_returns['novelty']) if active_novelty else 0.

        ppo_metrics = self._ppo_update(
            states,
            goals,
            actions,
            old_log_probs,
            advantages,
            epochs = ppo_epochs
        )

        def mean_std(t):
            return t.mean().item(), t.std().item()

        reward_mean = crl_step_rewards.mean().item() if self.separate_env_rewards else rewards.mean().item()
        env_reward_mean = base_rewards.mean().item() if use_env_rewards else 0.
        novelty_reward_mean = novelty_rewards.mean().item() if active_novelty else 0.

        value_mean, value_std = mean_std(values)
        env_value_mean, env_value_std = mean_std(env_values) if self.separate_env_rewards else (0., 0.)
        novelty_value_mean, novelty_value_std = mean_std(novelty_values) if active_novelty else (0., 0.)
        advantage_mean, advantage_std = mean_std(advantages)
        env_advantage_mean, env_advantage_std = mean_std(track_advantages['env']) if self.separate_env_rewards else (0., 0.)
        crl_advantage_mean, crl_advantage_std = mean_std(track_advantages['crl'])
        novelty_advantage_mean, novelty_advantage_std = mean_std(track_advantages['novelty']) if active_novelty else (0., 0.)

        return dict(
            critic_loss = critic_loss,
            self_cos_err = float(self.last_self_cos_err),
            self_top1_err = float(self.last_self_top1_err),
            value_loss = value_loss,
            env_value_loss = env_value_loss,
            novelty_value_loss = novelty_value_loss,
            distance_mean = distances.mean().item(),
            value_mean = value_mean,
            value_std = value_std,
            reward_mean = reward_mean,
            crl_reward_mean = crl_step_rewards.mean().item(),
            env_reward_mean = env_reward_mean,
            novelty_reward_mean = novelty_reward_mean,
            novelty_epiplexity = novelty_epiplexity,
            env_value_mean = env_value_mean,
            env_value_std = env_value_std,
            novelty_value_mean = novelty_value_mean,
            novelty_value_std = novelty_value_std,
            env_reward_weight = env_reward_weight,
            novelty_reward_weight = novelty_reward_weight,
            advantage_mean = advantage_mean,
            advantage_std = advantage_std,
            env_advantage_mean = env_advantage_mean,
            env_advantage_std = env_advantage_std,
            crl_advantage_mean = crl_advantage_mean,
            crl_advantage_std = crl_advantage_std,
            novelty_advantage_mean = novelty_advantage_mean,
            novelty_advantage_std = novelty_advantage_std,
            **ppo_metrics
        )

    def forward(self, state, goal):
        state = self._to_tensor(state, torch.float32)
        goal = self._to_tensor(goal, torch.float32)
        return self.actor(state, goal)

# train

def main(
    env = 'lunar_continuous',
    num_envs = None,
    rollout_len = None,
    num_updates = None,
    max_steps = None,
    actor_lr = 3e-4,
    critic_lr = 3e-4,
    value_lr = None,
    weight_decay = 1e-4,
    discount = 0.99,
    lam = 0.97,
    finite_time_gae = True,
    clip_eps = 0.2,
    entropy_coef = None,
    ppo_epochs = 4,
    minibatch_size = 256,
    critic_steps = 16,
    critic_batch_size = 256,
    critic_discount = None,
    critic_negative_buffer_size = 8192,
    value_hidden = 256,
    value_depth = 2,
    value_epochs = 4,
    critic_embed_dim = 64,
    distance_type = 'chord',
    reward_distance_scale = None,
    reward_scale = None,
    success_bonus = None,
    add_env_rewards = False,
    separate_env_rewards = True,
    sparse_env_rewards = False,  # replace engine rewards with binary success
    # weights z-scored advantages when separate_env_rewards=True; ignored when add_env_rewards=True
    env_reward_weight = 0.5,
    env_reward_weight_start = None,
    env_reward_weight_anneal_updates = None,
    use_novelty = True,
    novelty_weight_start = 0.6,
    novelty_weight_end = 0.,
    novelty_anneal_updates = None,
    novelty_schedule = 'cosine',
    novelty_stride = 4,
    novelty_max_window = None,
    exploration_goal_prob = None,
    room_widths = None,
    wall_penalty = 0.,
    action_change_penalty = 0.,
    goal_buffer_size = 8192,
    init_conc = 2.,
    random_warmup_updates = 10,
    eval_every = 10,
    log_every = 5,
    num_eval_episodes = 20,
    eval_buffer_size = 5000,
    eval_seed_offset = 10_000,
    video_seed_offset = 20_000,
    video_fps = None,
    contact_sheet_frames = 6,
    curriculum_start_radius = 2,
    curriculum_step = 4,
    curriculum_max_radius = 20,
    checkpoint_folder = None,
    replay_folder = None,
    video_folder = None,
    log_path = None,
    seed = 0,
    device = None
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = env_config(env)

    num_envs = default(num_envs, cfg['num_envs'])
    rollout_len = default(rollout_len, cfg['rollout_len'])
    num_updates = default(num_updates, cfg['num_updates'])
    max_steps = default(max_steps, cfg['max_steps'])
    entropy_coef = default(entropy_coef, cfg['entropy_coef'])
    critic_discount = default(critic_discount, cfg['critic_discount'])
    reward_distance_scale = default(reward_distance_scale, cfg['reward_distance_scale'])
    reward_scale = default(reward_scale, cfg['reward_scale'])
    reward_scale = default(reward_scale, 1. / (1. - discount))
    success_bonus = default(success_bonus, cfg['success_bonus'])
    success_fn = cfg['success_fn']
    exploration_goal_prob = default(exploration_goal_prob, cfg['exploration_goal_prob'])

    device = device or 'cpu'

    checkpoint_folder = checkpoint_folder or f'./checkpoints-crl-distance-{env}'
    replay_folder = replay_folder or f'./replay-crl-distance-{env}'
    video_folder = video_folder or f'./videos-crl-distance-{env}'
    log_path = log_path or f'./logs-crl-distance-{env}.jsonl'

    Path(checkpoint_folder).mkdir(parents = True, exist_ok = True)

    dim_state = cfg['dim_state']
    dim_goal = cfg['dim_goal']
    dim_action = cfg['dim_action']
    transform = cfg['transform']
    room_widths = parse_room_widths(room_widths)

    if cfg['goals_from_env']:
        env_kwargs = dict(
            max_steps = max_steps,
            seed = seed,
            room_widths = room_widths,
            wall_penalty = wall_penalty,
            action_change_penalty = action_change_penalty
        )

        def train_env_fn():
            return FourRoomsEnv(**env_kwargs, exploration_goal_prob = exploration_goal_prob)

        def eval_env_fn():
            return FourRoomsEnv(**env_kwargs, exploration_goal_prob = 0.)
    else:
        train_env_fn = cfg['make']
        eval_env_fn = cfg['make']

    envs = VecEnv([train_env_fn for _ in range(num_envs)])

    if cfg['goals_from_env']:
        set_curriculum(envs, 1, curriculum_start_radius, curriculum_step, curriculum_max_radius)

    obs, infos = envs.reset(seed = seed)
    obs = transform_batch(transform, obs)

    rms = RunningMeanStd(shape = (dim_state,)) if cfg['use_rms'] else None

    if exists(rms):
        rms.update(obs)

    if cfg['goals_from_env']:
        current_goals = np.stack([info['goal'] for info in infos])
    else:
        goal_buffer = deque(maxlen = goal_buffer_size)

        def sample_goal():
            if len(goal_buffer) > 0 and np.random.rand() < exploration_goal_prob:
                state = goal_buffer[np.random.randint(len(goal_buffer))]
                if exists(rms):
                    state = rms.normalize(state)
                return state[:dim_goal].copy()

            return normalize_goal(rms, cfg['target_goal'], dim_goal)

        current_goals = np.stack([sample_goal() for _ in range(num_envs)])

    actor = BetaActor(
        dim_state = dim_state,
        dim_goal = dim_goal,
        dim_action = dim_action,
        hidden_dim = cfg['actor_hidden'],
        depth = cfg['actor_depth'],
        init_conc = init_conc,
        pos_fn = 'softplus',
        max_unimodal_floor = 50.,
        squash_fn = 'leaky_tanh'
    ) if cfg['action_type'] == 'continuous' else CategoricalActor(
        dim_state = dim_state,
        dim_goal = dim_goal,
        num_actions = dim_action,
        hidden_dim = cfg['actor_hidden'],
        depth = cfg['actor_depth']
    )

    state_encoder = MLP(
        dim_state,
        *((cfg['critic_hidden'],) * cfg['critic_depth']),
        critic_embed_dim,
        activation = nn.SiLU()
    )

    goal_encoder = MLP(
        dim_goal,
        *((cfg['critic_hidden'],) * cfg['critic_depth']),
        critic_embed_dim,
        activation = nn.SiLU()
    )

    contrastive_learn = ContrastiveLearning(
        use_euclidean = True,
        l2norm_embed = True,
        learned_temp = False,
        scale = cfg['critic_distance_scale'],
        symmetric = False
    )

    critic_wrapper = ContrastiveWrapper(
        state_encoder,
        contrastive_learn,
        future_encoder = goal_encoder
    )

    def make_value():
        return MLP(
            dim_state + dim_goal,
            *((value_hidden,) * value_depth),
            1,
            activation = nn.SiLU()
        )

    if add_env_rewards:
        if separate_env_rewards:
            print('note: --add_env_rewards disables --separate_env_rewards; env_reward_weight is ignored', flush = True)

        separate_env_rewards = False

    use_env_rewards = separate_env_rewards or add_env_rewards

    value = make_value()
    env_value = make_value() if separate_env_rewards else None
    novelty_value = make_value() if use_novelty else None
    novelty_reward = make_novelty_reward(
        dim_state,
        stride = novelty_stride,
        max_window = novelty_max_window,
        seed = seed
    ) if use_novelty else None

    state_to_goal_fn = (lambda t: t[..., :dim_goal]) if dim_goal < dim_state else None

    trainer = DistanceRewardPPO(
        actor,
        critic_wrapper,
        value = value,
        env_value = env_value,
        novelty_value = novelty_value,
        novelty_reward = novelty_reward,
        novelty_reward_weight = novelty_weight_start if use_novelty else 0.,
        add_env_rewards = add_env_rewards,
        separate_env_rewards = separate_env_rewards,
        env_reward_weight = env_reward_weight,
        action_type = cfg['action_type'],
        actor_lr = actor_lr,
        critic_lr = critic_lr,
        value_lr = value_lr,
        value_epochs = value_epochs,
        weight_decay = weight_decay,
        discount = discount,
        lam = lam,
        finite_time_gae = finite_time_gae,
        clip_eps = clip_eps,
        entropy_coef = entropy_coef,
        ppo_epochs = ppo_epochs,
        minibatch_size = minibatch_size,
        critic_steps = critic_steps,
        critic_batch_size = critic_batch_size,
        critic_discount = critic_discount,
        critic_negative_buffer_size = critic_negative_buffer_size,
        distance_type = distance_type,
        reward_distance_scale = reward_distance_scale,
        reward_scale = reward_scale,
        state_to_goal_fn = state_to_goal_fn,
        device = device
    )

    eval_buffer = make_eval_buffer(
        replay_folder,
        max_episodes = eval_buffer_size,
        max_timesteps = max_steps,
        dim_state = dim_state,
        dim_action = dim_action if cfg['action_type'] == 'continuous' else 1,
        dim_goal = dim_goal
    )

    best_metric = float('-inf')
    solved_count = 0
    history = []
    anneal_updates = default(env_reward_weight_anneal_updates, num_updates)
    novelty_anneal_steps = default(novelty_anneal_updates, max((num_updates - random_warmup_updates) // 2, 1))

    def current_env_reward_weight(update):
        if not separate_env_rewards:
            return 0.

        if not exists(env_reward_weight_start):
            return env_reward_weight

        return anneal_weight(update, env_reward_weight_start, env_reward_weight, anneal_updates, schedule = 'linear')

    def current_novelty_reward_weight(update):
        if not use_novelty:
            return 0.

        return anneal_weight(
            max(update - random_warmup_updates - 1, 0),
            novelty_weight_start,
            novelty_weight_end,
            novelty_anneal_steps,
            schedule = novelty_schedule
        )

    for update in range(1, num_updates + 1):
        if cfg['goals_from_env']:
            set_curriculum(envs, update, curriculum_start_radius, curriculum_step, curriculum_max_radius)

        env_weight = current_env_reward_weight(update)
        novelty_weight = current_novelty_reward_weight(update)

        raw_states = np.zeros((num_envs, rollout_len, dim_state), dtype = np.float32)
        raw_next_states = np.zeros_like(raw_states)
        goals = np.zeros((num_envs, rollout_len, dim_goal), dtype = np.float32)
        actions = np.zeros((num_envs, rollout_len, dim_action), dtype = np.float32) if cfg['action_type'] == 'continuous' else np.zeros((num_envs, rollout_len), dtype = np.int64)
        log_probs = np.zeros((num_envs, rollout_len), dtype = np.float32)
        env_rewards = np.zeros((num_envs, rollout_len), dtype = np.float32)
        success_rewards = np.zeros((num_envs, rollout_len), dtype = np.float32)
        terminateds = np.zeros((num_envs, rollout_len), dtype = np.bool_)
        truncateds = np.zeros_like(terminateds)

        for step in range(rollout_len):
            normed = rms.normalize(obs) if exists(rms) else obs
            state_t = torch.from_numpy(normed).float().to(device)
            goals_norm = current_goals
            goal_t = torch.from_numpy(goals_norm).float().to(device)

            if update <= random_warmup_updates:
                if cfg['action_type'] == 'continuous':
                    action_np = np.random.uniform(-1., 1., size = (num_envs, dim_action)).astype(np.float32)
                else:
                    action_np = np.random.randint(0, dim_action, size = (num_envs,)).astype(np.int64)

                log_prob = torch.zeros(num_envs, device = device)
            else:
                with torch.no_grad():
                    action, log_prob = trainer.act(state_t, goal_t)

                action_np = action.cpu().numpy()

            exec_action = action_np * cfg['action_scale'] if cfg['action_type'] == 'continuous' else action_np
            next_obs_raw, step_rewards, terminated, truncated, infos = envs.step(exec_action)

            next_obs = transform_batch(transform, next_obs_raw)
            final_obs = np.stack([
                transform(info['final_obs']) if info['final_obs'] is not None else transform(next_obs_raw[i])
                for i, info in enumerate(infos)
            ])

            raw_states[:, step] = obs
            raw_next_states[:, step] = final_obs
            goals[:, step] = goals_norm
            actions[:, step] = action_np
            log_probs[:, step] = log_prob.cpu().numpy()
            env_rewards[:, step] = step_rewards
            success_rewards[:, step] = [float(success_fn(info, term, rew)) for info, term, rew in zip(infos, terminated, step_rewards)]
            terminateds[:, step] = terminated
            truncateds[:, step] = truncated

            if cfg['goals_from_env']:
                current_goals = np.stack([info['goal'] for info in infos])
            else:
                for i in np.where(terminated | truncated)[0]:
                    current_goals[i] = sample_goal()

            obs = next_obs

        if sparse_env_rewards:
            env_rewards = success_rewards.copy()

        if exists(rms):
            states = rms.normalize(raw_states)
            next_states = rms.normalize(raw_next_states)
            rms.update(raw_states.reshape(-1, dim_state))

            # store raw states; normalize with the current rms when sampled
            for state in raw_states.reshape(-1, dim_state):
                goal_buffer.append(state.copy())
        else:
            states = raw_states
            next_states = raw_next_states

        dones = terminateds | truncateds

        if update <= random_warmup_updates:
            critic_loss = trainer.update_critic(
                torch.from_numpy(states).float().to(device),
                torch.from_numpy(dones).to(device)
            )
            metrics = dict(
                critic_loss = critic_loss,
                value_loss = 0.,
                env_value_loss = 0.,
                novelty_value_loss = 0.,
                distance_mean = 0.,
                value_mean = 0.,
                reward_mean = 0.,
                crl_reward_mean = 0.,
                env_reward_mean = 0.,
                novelty_reward_mean = 0.,
                novelty_epiplexity = 0.,
                env_value_mean = 0.,
                env_value_std = 0.,
                novelty_value_mean = 0.,
                novelty_value_std = 0.,
                env_reward_weight = env_weight,
                novelty_reward_weight = novelty_weight,
                advantage_mean = 0.,
                advantage_std = 0.,
                env_advantage_mean = 0.,
                env_advantage_std = 0.,
                crl_advantage_mean = 0.,
                crl_advantage_std = 0.,
                novelty_advantage_mean = 0.,
                novelty_advantage_std = 0.,
                policy_loss = 0.,
                entropy = 0.
            )
        else:
            success_source = success_rewards if use_env_rewards else env_rewards
            env_has_success = cfg.get('env_reward_has_success', False) or sparse_env_rewards
            add_success_bonus = success_bonus > 0. and not (use_env_rewards and env_has_success)
            aux_rewards = success_bonus * success_source if add_success_bonus else None

            metrics = trainer.update(
                states = states,
                goals = goals,
                actions = actions,
                old_log_probs = log_probs,
                dones = dones,
                next_states = next_states,
                terminated = terminateds,
                truncated = truncateds,
                success = success_rewards,
                aux_rewards = aux_rewards,
                base_rewards = env_rewards if use_env_rewards else None,
                env_reward_weight = env_weight,
                novelty_reward_weight = novelty_weight
            )

        row = dict(
            update = update,
            env_steps = update * num_envs * rollout_len,
            **metrics
        )

        if separate_env_rewards:
            reward_log = f"crl {metrics['crl_reward_mean']:+.4f} | env {metrics['env_reward_mean']:+.4f} | w_env {metrics['env_reward_weight']:.2f}"
        elif add_env_rewards:
            reward_log = f"reward {metrics['reward_mean']:+.4f} (crl {metrics['crl_reward_mean']:+.4f} + env {metrics['env_reward_mean']:+.4f})"
        else:
            reward_log = f"reward {metrics['reward_mean']:+.4f}"

        if use_novelty:
            reward_log = f"{reward_log} | nov {metrics['novelty_reward_mean']:+.4f} (epx {metrics['novelty_epiplexity']:.2f}, w {metrics['novelty_reward_weight']:.2f})"

        if divisible_by(update, eval_every) or update == 1:
            if cfg['goals_from_env']:
                result = evaluate_fourrooms(
                    trainer,
                    eval_env_fn,
                    episodes = num_eval_episodes,
                    max_steps = max_steps,
                    seed = eval_seed_offset + seed,
                    replay_buffer = eval_buffer
                )

                metric = result['success_rate']
                solved = metric >= cfg['success']

                row.update(
                    eval_success = metric,
                    eval_return = result['return_mean'],
                    eval_length = result['length_mean'],
                    eval_wall_bump_rate = result['wall_bump_rate'],
                    eval_action_change_rate = result['action_change_rate']
                )

                print(
                    f"update {update:4d} | steps {row['env_steps']:8d} | "
                    f"critic {metrics['critic_loss']:7.3f} | "
                    f"vloss {metrics['value_loss']:7.3f} | "
                    f"dist {metrics['distance_mean']:6.2f} | "
                    f"{reward_log} | "
                    f"success {metric:6.0%} | len {result['length_mean']:6.1f} | "
                    f"bump {result['wall_bump_rate']:.2f} | switch {result['action_change_rate']:.2f}",
                    flush = True
                )
            else:
                result = evaluate_continuous(
                    trainer,
                    eval_env_fn,
                    cfg['target_goal'],
                    transform,
                    rms = rms,
                    action_scale = cfg['action_scale'],
                    episodes = num_eval_episodes,
                    max_steps = max_steps,
                    seed = eval_seed_offset + seed,
                    deterministic = True,
                    replay_buffer = eval_buffer,
                    success_threshold = cfg['success'],
                    goal_normalize = lambda r, g: normalize_goal(r, g, dim_goal)
                )

                metric = result['return_mean']
                solved = metric >= cfg['success']

                row.update(
                    eval_return = metric,
                    eval_length = result['length_mean'],
                    eval_success = result['success_rate']
                )

                print(
                    f"update {update:4d} | steps {row['env_steps']:8d} | "
                    f"critic {metrics['critic_loss']:7.3f} | "
                    f"vloss {metrics['value_loss']:7.3f} | "
                    f"dist {metrics['distance_mean']:6.2f} | "
                    f"value {metrics['value_mean']:7.3f} | "
                    f"{reward_log} | "
                    f"eval {metric:7.1f} | len {result['length_mean']:6.1f} | "
                    f"success {result['success_rate']:.0%}",
                    flush = True
                )

            if metric > best_metric:
                best_metric = metric
                torch.save(actor.state_dict(), f'{checkpoint_folder}/actor-best.pt')
                torch.save(critic_wrapper.state_dict(), f'{checkpoint_folder}/critic-best.pt')
                torch.save(value.state_dict(), f'{checkpoint_folder}/value-best.pt')

                if exists(env_value):
                    torch.save(env_value.state_dict(), f'{checkpoint_folder}/env-value-best.pt')

                if exists(novelty_value):
                    torch.save(novelty_value.state_dict(), f'{checkpoint_folder}/novelty-value-best.pt')

                if exists(novelty_reward):
                    torch.save(novelty_reward.state_dict(), f'{checkpoint_folder}/novelty-reward-best.pt')

                if exists(rms):
                    torch.save(rms.state_dict(), f'{checkpoint_folder}/rms-best.pt')

            solved_count = solved_count + 1 if solved else 0

            if solved_count >= 2:
                print(f'solved at update {update}', flush = True)

                if cfg['goals_from_env']:
                    video_path = record_actor_video(
                        trainer,
                        eval_env_fn,
                        Path(video_folder) / 'winning.mp4',
                        episodes = 200,
                        max_steps = max_steps,
                        seed = video_seed_offset + seed,
                        goal = 'goal',
                        fps = video_fps,
                        contact_sheet_frames = contact_sheet_frames,
                        stop_on_success = False,
                        video_select = lambda ep: (
                            ep['reset_info']['start_room'] != ep['reset_info']['goal_room'],
                            ep['reset_info']['start_room'] == 0,
                            ep['length']
                        ) if ep['terminated'] else None
                    )
                else:
                    video_path = record_actor_video(
                        trainer,
                        eval_env_fn,
                        Path(video_folder) / 'winning.mp4',
                        episodes = num_eval_episodes,
                        max_steps = max_steps,
                        seed = video_seed_offset + seed,
                        goal = normalize_goal(rms, cfg['target_goal'], dim_goal) if exists(rms) else cfg['target_goal'],
                        obs_transform = lambda o: rms.normalize(transform(o)) if exists(rms) else transform(o),
                        action_scale = cfg['action_scale'],
                        fps = video_fps,
                        contact_sheet_frames = contact_sheet_frames,
                        success_threshold = cfg['success']
                    )

                print(f'video saved to {video_path}', flush = True)

                history.append(row)
                append_jsonl(log_path, row)
                break
        elif divisible_by(update, log_every):
            print(
                f"update {update:4d} | steps {row['env_steps']:8d} | "
                f"critic {metrics['critic_loss']:7.3f} | "
                f"vloss {metrics['value_loss']:7.3f} | "
                f"dist {metrics['distance_mean']:6.2f} | "
                f"{reward_log}",
                flush = True
            )

        history.append(row)
        append_jsonl(log_path, row)

    torch.save(actor.state_dict(), f'{checkpoint_folder}/actor-final.pt')
    torch.save(critic_wrapper.state_dict(), f'{checkpoint_folder}/critic-final.pt')
    torch.save(value.state_dict(), f'{checkpoint_folder}/value-final.pt')

    if exists(env_value):
        torch.save(env_value.state_dict(), f'{checkpoint_folder}/env-value-final.pt')

    if exists(novelty_value):
        torch.save(novelty_value.state_dict(), f'{checkpoint_folder}/novelty-value-final.pt')

    if exists(novelty_reward):
        torch.save(novelty_reward.state_dict(), f'{checkpoint_folder}/novelty-reward-final.pt')

    if exists(rms):
        torch.save(rms.state_dict(), f'{checkpoint_folder}/rms-final.pt')
    save_json(f'{checkpoint_folder}/history.json', dict(history = history, best_metric = best_metric))

    envs.close()

if __name__ == '__main__':
    Fire(main)
