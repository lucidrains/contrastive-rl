# /// script
# requires-python = ">= 3.10"
# dependencies = [
#   "contrastive-rl-pytorch",
#   "ema-pytorch>=0.3.0",
#   "einops>=0.8.1",
#   "fire",
#   "gymnasium[box2d]",
#   "imageio[ffmpeg]",
# ]
# ///

from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import gymnasium as gym
import numpy as np
from fire import Fire

import torch
from torch import Tensor, arange, cat, stack, tensor
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW

from einops import rearrange, repeat
from torch_einops_utils import temp_eval

from contrastive_rl_pytorch import (
    LatentRolloutContrastiveRL,
    MeanConcBetaActor,
    calc_survival_targets,
    extract_success_from_info,
    make_ema,
    sample_truncated_geometric,
    separate_weight_decayable_params,
    survived_from_gym
)

# constants

ENV_NAME = 'LunarLander-v3'
DIM_STATE = 8
DIM_ACTION = 2
LANDING_GOAL = (0., 0., 0., 0., 0., 0., 1., 1.)  # x, y, vx, vy, angle, ang_vel, left_leg, right_leg

# gymnasium wrapper exposing info['success'] on safe landing (vs crash / out-of-bounds)

class LunarLanderSuccessWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        unwrapped = self.env.unwrapped
        crashed = bool(unwrapped.game_over) or abs(float(obs[0])) >= 1.0
        info['success'] = bool(terminated and not crashed and not unwrapped.lander.awake)
        return obs, reward, terminated, truncated, info

# helpers

def exists(v):
    return v is not None

def get_device(cpu: bool) -> torch.device:
    if not cpu and torch.cuda.is_available():
        return torch.device('cuda')
    if not cpu and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def sample_randint_upto(upper: Tensor) -> Tensor:
    # uniform integer in [0, upper - 1] per element (upper >= 1)
    return (torch.rand(upper.shape, device = upper.device) * upper.float()).floor().long().clamp(max = upper - 1)

def make_adamw(modules, lr: float, weight_decay: float) -> AdamW | None:
    wd_params, no_wd_params = separate_weight_decayable_params(modules)
    groups = [
        dict(params = params, weight_decay = wd)
        for params, wd in ((wd_params, weight_decay), (no_wd_params, 0.))
        if params
    ]
    return AdamW(groups, lr = lr) if groups else None

def clip_and_step(optimizer: AdamW | None, max_grad_norm: float):
    if not exists(optimizer):
        return
    params = [p for group in optimizer.param_groups for p in group['params']]
    clip_grad_norm_(params, max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none = True)

def survival_kwargs(surv, *, prefix: str = '', use_mass: bool = False) -> dict:
    if not exists(surv):
        return dict()

    kw = {
        f'{prefix}survival_target': surv.survival_target,
        f'{prefix}survival_weight': surv.survival_weight
    }
    if use_mass:
        kw[f'{prefix}survival_mass'] = surv.survival_mass
    return kw

# episode replay buffer (stores T + 1 states including terminal landing states)

class EpisodeReplayBuffer:
    def __init__(
        self,
        max_episodes: int = 1024,
        max_len: int = 501,
        dim_state: int = DIM_STATE,
        dim_action: int = DIM_ACTION,
        recent_eps: int = 64,
        device: str | torch.device = 'cpu'
    ):
        self.max_episodes = max_episodes
        self.max_len = max_len
        self.recent_eps = recent_eps
        self.device = torch.device(device)
        self.states = torch.zeros((max_episodes, max_len, dim_state), dtype = torch.float32, device = self.device)
        self.actions = torch.zeros((max_episodes, max_len - 1, dim_action), dtype = torch.float32, device = self.device)
        self.lens = torch.zeros((max_episodes,), dtype = torch.long, device = self.device)
        self.survived = torch.ones((max_episodes,), dtype = torch.bool, device = self.device)
        self.truncated = torch.zeros((max_episodes,), dtype = torch.bool, device = self.device)
        self.ptr = 0
        self.size = 0

    def add_episode(
        self,
        states_np: np.ndarray,
        actions_np: np.ndarray,
        *,
        survived: bool = True,
        truncated: bool = False
    ):
        length = min(len(actions_np), self.max_len - 1)
        if length < 2:
            return

        idx = self.ptr
        self.states[idx].zero_()
        self.actions[idx].zero_()
        self.states[idx, :length + 1] = torch.as_tensor(states_np[:length + 1], dtype = torch.float32, device = self.device)
        self.actions[idx, :length] = torch.as_tensor(actions_np[:length], dtype = torch.float32, device = self.device)
        self.lens[idx] = length
        self.survived[idx] = bool(survived)
        self.truncated[idx] = bool(truncated)
        self.ptr = (self.ptr + 1) % self.max_episodes
        self.size = min(self.size + 1, self.max_episodes)

    def _sample_episodes(self, batch_size: int, recent_frac: float = 0.) -> Tensor:
        if recent_frac <= 0. or self.size <= self.recent_eps:
            return torch.randint(0, self.size, (batch_size,), device = self.device)

        n_recent = int(round(batch_size * recent_frac))
        offsets = torch.randint(1, min(self.recent_eps, self.size) + 1, (n_recent,), device = self.device)
        ep_recent = (self.ptr - offsets) % self.size
        ep_uniform = torch.randint(0, self.size, (batch_size - n_recent,), device = self.device)
        return cat((ep_recent, ep_uniform), dim = 0)

    def sample_crl_batch(
        self,
        batch_size: int,
        discount: float = 0.99,
        recent_frac: float = 0.,
        *,
        with_survival: bool = False,
        state_level: bool = False,
        censor_truncated: bool = True,
        monte_carlo_survival: bool = False
    ):
        ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
        lens = self.lens[ep_idx]
        t = sample_randint_upto(lens)
        rem = lens - t

        if not with_survival:
            delta = sample_truncated_geometric(rem, discount, device = self.device)
            return self.states[ep_idx, t], self.actions[ep_idx, t], self.states[ep_idx, t + delta], None

        ep_survived = self.survived[ep_idx]
        ep_truncated = self.truncated[ep_idx]

        # exclude post-failure terminal state from positive future goals
        goal_rem = torch.where(~ep_survived, (rem - 1).clamp(min = 1), rem)
        delta = sample_truncated_geometric(goal_rem, discount, device = self.device)

        surv = calc_survival_targets(
            rem,
            survived = ep_survived,
            discount = discount,
            truncated = ep_truncated,
            state_level = state_level,
            monte_carlo = monte_carlo_survival,
            censor_truncated = censor_truncated
        )
        return self.states[ep_idx, t], self.actions[ep_idx, t], self.states[ep_idx, t + delta], surv

    def sample_wm_sequence(
        self,
        batch_size: int,
        horizon: int = 8,
        discount: float = 0.99,
        recent_frac: float = 0.35,
        *,
        with_survival: bool = False,
        censor_truncated: bool = True,
        monte_carlo_survival: bool = False
    ):
        ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
        lens = self.lens[ep_idx]

        t0_full = sample_randint_upto((lens - horizon).clamp(min = 0) + 1)
        t0_any = sample_randint_upto(lens)
        t0 = torch.where(torch.rand(batch_size, device = self.device) < 0.25, t0_any, t0_full)

        offsets = rearrange(arange(horizon + 1, device = self.device), 'k -> 1 k')
        t0_col = rearrange(t0, 'b -> b 1')
        lens_col = rearrange(lens, 'b -> b 1')

        t_seq_raw = t0_col + offsets
        t_seq = t_seq_raw.minimum(lens_col)
        t_act = (t0_col + offsets[:, :-1]).minimum((lens_col - 1).clamp(min = 0))

        valid_wm = t_seq_raw[:, 1:] <= lens_col

        ep_col = rearrange(ep_idx, 'b -> b 1')

        if not with_survival:
            # single geometric future goal per trajectory (exact memoryless property across all k < delta)
            delta = sample_truncated_geometric(lens - t0, discount, device = self.device)
            fut_t = t0 + delta
            valid_crl = t_seq_raw[:, 1:] < rearrange(fut_t, 'b -> b 1')
            return self.states[ep_col, t_seq], self.actions[ep_col, t_act], self.states[ep_idx, fut_t], valid_wm, valid_crl, None

        ep_survived = self.survived[ep_idx]
        ep_truncated = self.truncated[ep_idx]

        goal_rem = torch.where(~ep_survived, (lens - t0 - 1).clamp(min = 1), lens - t0)
        delta = sample_truncated_geometric(goal_rem, discount, device = self.device)
        fut_t = t0 + delta
        max_valid_t = torch.where(~ep_survived, lens - 1, lens)
        valid_crl = (t_seq_raw[:, 1:] < rearrange(fut_t, 'b -> b 1')) & (t_seq_raw[:, 1:] <= rearrange(max_valid_t, 'b -> b 1'))

        # pred_hiddens[:, k] predicts s_{t0 + k + 1}, which has transition survival target Z(s_{t0 + k}, a_{t0 + k})
        step_rem = (lens_col - t_seq_raw[:, :-1]).clamp(min = 1)
        seq_surv = calc_survival_targets(
            step_rem,
            survived = repeat(ep_survived, 'b -> b k', k = horizon),
            discount = discount,
            truncated = repeat(ep_truncated, 'b -> b k', k = horizon),
            state_level = False,
            monte_carlo = monte_carlo_survival,
            censor_truncated = censor_truncated
        )
        return self.states[ep_col, t_seq], self.actions[ep_col, t_act], self.states[ep_idx, fut_t], valid_wm, valid_crl, seq_surv

    def sample_states(self, batch_size: int, recent_frac: float = 0.) -> Tensor:
        ep_idx = self._sample_episodes(batch_size, recent_frac = recent_frac)
        t = sample_randint_upto(self.lens[ep_idx] + 1)
        return self.states[ep_idx, t]

# vectorized rollout collector

class VectorizedCollector:
    def __init__(
        self,
        num_envs: int,
        max_timesteps: int,
        target_goal: Tensor,
        replay_buffer: EpisodeReplayBuffer,
        explore_random_goal_prob: float,
        seed: int
    ):
        self.num_envs = num_envs
        self.target_goal = target_goal
        self.device = target_goal.device
        self.replay_buffer = replay_buffer
        self.explore_random_goal_prob = explore_random_goal_prob

        self.envs = gym.make_vec(
            ENV_NAME,
            num_envs = num_envs,
            vectorization_mode = 'sync',
            continuous = True,
            max_episode_steps = max_timesteps,
            wrappers = [LunarLanderSuccessWrapper]
        )
        self.obs, _ = self.envs.reset(seed = seed * 1000 + 7)

        self.ep_states = [[self.obs[i].copy()] for i in range(num_envs)]
        self.ep_actions = [[] for _ in range(num_envs)]
        self.ep_returns = np.zeros(num_envs, dtype = np.float64)
        self.ep_goals = [target_goal.clone() for _ in range(num_envs)]
        self.prev_done = np.zeros(num_envs, dtype = bool)

        self.env_steps = 0
        self.total_eps = 0
        self.recent_returns = deque(maxlen = 50)

    def _sample_goal(self) -> Tensor:
        if self.replay_buffer.size > 8 and np.random.rand() < self.explore_random_goal_prob:
            return self.replay_buffer.sample_states(1)[0]
        return self.target_goal.clone()

    @torch.no_grad()
    def collect(self, act_fn, num_vec_steps: int, *, random_actions: bool = False):
        for _ in range(num_vec_steps):
            if random_actions:
                actions_np = np.random.uniform(-1., 1., size = (self.num_envs, DIM_ACTION)).astype(np.float32)
            else:
                s_t = torch.as_tensor(self.obs, dtype = torch.float32, device = self.device)
                g_t = stack(self.ep_goals, dim = 0)
                actions_np = act_fn(s_t, g_t, deterministic = False).cpu().numpy()

            next_obs, rew, term, trunc, infos = self.envs.step(actions_np)
            done = term | trunc
            survived_step = survived_from_gym(term, trunc, infos)

            for i in range(self.num_envs):
                if self.prev_done[i]:
                    self.ep_states[i] = [next_obs[i].copy()]
                    self.ep_actions[i] = []
                    self.ep_returns[i] = 0.
                    self.ep_goals[i] = self._sample_goal()
                    continue

                self.ep_actions[i].append(actions_np[i].copy())
                self.ep_states[i].append(next_obs[i].copy())
                self.ep_returns[i] += float(rew[i])
                self.env_steps += 1

                if done[i]:
                    self.replay_buffer.add_episode(
                        np.asarray(self.ep_states[i]),
                        np.asarray(self.ep_actions[i]),
                        survived = bool(survived_step[i]),
                        truncated = bool(trunc[i] and not term[i])
                    )
                    self.recent_returns.append(self.ep_returns[i])
                    self.total_eps += 1

            self.prev_done = done.copy()
            self.obs = next_obs

    def close(self):
        self.envs.close()

# evaluation and video recording

@torch.no_grad()
def evaluate(
    act_fn,
    target_goal: Tensor,
    *,
    num_episodes: int = 24,
    max_timesteps: int = 500,
    seed: int = 10_000
) -> dict:
    envs = gym.make_vec(
        ENV_NAME,
        num_envs = num_episodes,
        vectorization_mode = 'sync',
        continuous = True,
        max_episode_steps = max_timesteps,
        wrappers = [LunarLanderSuccessWrapper]
    )
    obs, _ = envs.reset(seed = seed)
    g_batch = repeat(target_goal, 'd -> b d', b = num_episodes)

    finished = np.zeros(num_episodes, dtype = bool)
    returns = np.zeros(num_episodes, dtype = np.float64)
    lengths = np.zeros(num_episodes, dtype = np.int64)
    survived = np.zeros(num_episodes, dtype = bool)
    succeeded = np.zeros(num_episodes, dtype = bool)

    for _ in range(max_timesteps):
        if finished.all():
            break

        s_t = torch.as_tensor(obs, dtype = torch.float32, device = target_goal.device)
        actions = act_fn(s_t, g_batch, deterministic = True).cpu().numpy()
        obs, rew, term, trunc, infos = envs.step(actions)

        active = ~finished
        returns[active] += rew[active]
        lengths[active] += 1

        just_done = active & (term | trunc)
        if just_done.any():
            surv_step = survived_from_gym(term, trunc, infos)
            succ_step = np.asarray(extract_success_from_info(infos, num_envs = num_episodes), dtype = bool)
            survived[just_done] = surv_step[just_done]
            succeeded[just_done] = succ_step[just_done]

        finished |= (term | trunc)

    envs.close()
    return dict(
        mean_return = float(np.mean(returns)),
        std_return = float(np.std(returns)),
        land_200 = float(np.mean(returns >= 200.)),
        land_100 = float(np.mean(returns >= 100.)),
        survive_rate = float(np.mean(survived)),
        success_rate = float(np.mean(succeeded)),
        mean_len = float(np.mean(lengths))
    )

@torch.no_grad()
def record_episodes(
    act_fn,
    target_goal: Tensor,
    video_folder: Path,
    *,
    num_episodes: int = 4,
    max_timesteps: int = 500,
    seed_base: int = 20_000
):
    import imageio.v2 as imageio

    video_folder.mkdir(parents = True, exist_ok = True)
    saved = []

    for i in range(num_episodes):
        env = gym.make(ENV_NAME, continuous = True, render_mode = 'rgb_array', max_episode_steps = max_timesteps)
        obs, _ = env.reset(seed = seed_base + i)
        frames = [env.render()]
        ep_ret = 0.

        for _ in range(max_timesteps):
            s_t = torch.as_tensor(obs, dtype = torch.float32, device = target_goal.device)
            action = act_fn(s_t, target_goal, deterministic = True).cpu().numpy()
            obs, r, term, trunc, _ = env.step(action)
            ep_ret += float(r)
            frames.append(env.render())
            if term or trunc:
                break

        env.close()
        out_path = video_folder / f'lunar_ep{i + 1:02d}_ret_{ep_ret:+.0f}.mp4'
        imageio.mimsave(out_path, frames, fps = 30, macro_block_size = None)
        saved.append((out_path, ep_ret))

    return saved

# main

def main(
    model_based: bool = True,
    horizon: int = 8,
    wm_horizon: int = 8,
    residual: bool = True,
    recirc_op: str = 'film',
    weight_mode: str = 'uniform',
    step_decay: float = 0.85,
    td_lambda: float = 0.85,
    dim_hidden: int = 256,
    dim_embed: int = 64,
    depth: int = 3,
    distance_type = 'euclidean',
    hyperbolic_curvature = 0.5,
    hyperbolic_depth = 0,
    total_env_steps: int = 90_000,
    max_timesteps: int = 500,
    warmup_steps: int = 4_096,
    pretrain_steps: int = 200,
    num_envs: int = 16,
    vec_steps_per_iter: int = 16,
    repr_updates_per_iter: int = 12,
    actor_updates_per_iter: int = 4,
    batch_size: int = 256,
    buffer_episodes: int = 1024,
    recent_frac: float = 0.35,
    recent_eps: int = 64,
    discount: float = 0.99,
    target_goal_prob: float = 0.5,
    explore_random_goal_prob: float = 0.10,
    lr: float = 3e-4,
    wm_weight_decay: float = 1e-2,
    weight_decay: float = 1e-4,
    wm_loss_weight: float = 30.,
    wm_loss_decay: float = 0.8,
    wm_state_noise: float = 0.005,
    rollout_crl_weight: float = 1.,
    detach_wm_start: bool = True,
    ema_decay: float = 0.99,
    actor_ema_decay: float = 0.98,
    actor_entropy_weight: float = 0.05,
    bptt_grad_decay: float = 1.,
    imag_latent_noise: float = 0.,
    median_grad_clip: bool = False,
    max_grad_norm: float = 1.,
    predict_survival: bool = False,
    mass_weighted_infonce: bool = False,
    survival_loss_weight: float = 1.,
    survival_penalty_weight: float = 1.,
    survival_eps: float = 1e-6,
    survival_depth: int = 3,
    censor_truncated: bool = True,
    monte_carlo_survival: bool = False,
    detach_survival_hidden: bool = True,
    eval_every_steps: int = 10_000,
    eval_episodes: int = 24,
    target_return: float | None = None,
    record_video: bool = True,
    num_record_episodes: int = 4,
    video_folder: str = './recordings_continuous',
    checkpoint_folder: str = './checkpoints-lunar-continuous',
    results_json_path: str = './lunar_continuous_results.json',
    cpu: bool = True,
    num_threads: int = 2,
    seed: int = 0
):
    if cpu and num_threads > 0:
        torch.set_num_threads(num_threads)

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = get_device(cpu)
    target_goal = tensor(LANDING_GOAL, dtype = torch.float32, device = device)
    replay_buffer = EpisodeReplayBuffer(max_episodes = buffer_episodes, max_len = max_timesteps + 1, recent_eps = recent_eps, device = device)

    ckpt_dir = Path(checkpoint_folder)
    ckpt_dir.mkdir(parents = True, exist_ok = True)

    # models and optimizers

    crl = LatentRolloutContrastiveRL(
        dim_state = DIM_STATE,
        dim_action = DIM_ACTION,
        model_based = model_based,
        horizon = horizon,
        dim_hidden = dim_hidden,
        dim_embed = dim_embed,
        depth = depth,
        residual = residual,
        recirc_op = recirc_op,
        distance_type = distance_type,
        hyperbolic_curvature = hyperbolic_curvature,
        hyperbolic_depth = hyperbolic_depth,
        ema_decay = ema_decay,
        wm_loss_weight = wm_loss_weight,
        wm_loss_decay = wm_loss_decay,
        wm_state_noise = wm_state_noise,
        rollout_crl_weight = rollout_crl_weight,
        detach_wm_start = detach_wm_start,
        actor_entropy_weight = actor_entropy_weight,
        bptt_grad_decay = bptt_grad_decay,
        imag_latent_noise = imag_latent_noise,
        median_grad_clip = median_grad_clip,
        predict_survival = predict_survival,
        survival_loss_weight = survival_loss_weight,
        survival_penalty_weight = survival_penalty_weight,
        survival_eps = survival_eps,
        survival_depth = survival_depth,
        detach_survival_hidden = detach_survival_hidden
    ).to(device)

    actor = MeanConcBetaActor(crl.actor_input_dim, DIM_ACTION, dim_hidden = dim_hidden, depth = depth).to(device)
    ema_actor = make_ema(actor, actor_ema_decay).to(device)

    repr_opt = make_adamw(crl.encoder_and_critic_modules(), lr = lr, weight_decay = weight_decay)
    dyn_opt = make_adamw(crl.dynamics_modules(), lr = lr, weight_decay = wm_weight_decay)
    actor_opt = make_adamw(actor, lr = lr, weight_decay = weight_decay)

    def act_with(policy):
        def _act(state: Tensor, goal: Tensor, *, deterministic: bool = True) -> Tensor:
            with temp_eval(crl), temp_eval(policy):
                return crl.act(policy, state, goal, deterministic = deterministic)
        return _act

    online_act = act_with(actor)
    eval_act = act_with(ema_actor.ema_model)

    def update_representation(num_updates: int):
        if num_updates <= 0:
            return 0., 0., 0., 0.

        crl.train()
        last = None

        for _ in range(num_updates):
            s_b, a_b, g_b, surv_0 = replay_buffer.sample_crl_batch(
                batch_size,
                discount = discount,
                recent_frac = recent_frac * 0.5,
                with_survival = predict_survival,
                state_level = model_based,
                censor_truncated = censor_truncated,
                monte_carlo_survival = monte_carlo_survival
            )
            surv_kw = survival_kwargs(surv_0, use_mass = mass_weighted_infonce)

            if model_based:
                seq_s, seq_a, g_fut, v_wm, v_crl, surv_seq = replay_buffer.sample_wm_sequence(
                    batch_size,
                    horizon = wm_horizon,
                    discount = discount,
                    recent_frac = recent_frac,
                    with_survival = predict_survival,
                    censor_truncated = censor_truncated,
                    monte_carlo_survival = monte_carlo_survival
                )
                surv_kw.update(survival_kwargs(surv_seq, prefix = 'seq_', use_mass = mass_weighted_infonce))
                losses = crl.representation_loss(s_b, g_b, seq_s, seq_a, g_fut, valid_wm = v_wm, valid_crl = v_crl, **surv_kw)
            else:
                losses = crl.representation_loss(s_b, g_b, past_action = a_b, **surv_kw)

            losses.total.backward()
            clip_and_step(repr_opt, max_grad_norm)
            clip_and_step(dyn_opt, max_grad_norm)
            crl.update_ema()
            last = losses

        surv_val = float(last.survival) if exists(last.survival) else 0.
        return float(last.crl), float(last.wm), float(last.rollout_crl), surv_val

    def update_actor(num_updates: int):
        if num_updates <= 0:
            return 0., 0., 0., 0., 0.

        actor.train()
        target_batch = repeat(target_goal, 'd -> b d', b = batch_size)
        last = None

        for _ in range(num_updates):
            s_0 = replay_buffer.sample_states(batch_size, recent_frac = recent_frac)
            g_rand = replay_buffer.sample_states(batch_size, recent_frac = 0.)
            use_target = torch.rand((batch_size, 1), device = device) < target_goal_prob
            g_b = torch.where(use_target, target_batch, g_rand)

            out = crl.actor_loss(
                actor,
                s_0,
                g_b,
                horizon = horizon,
                weight_mode = weight_mode,
                step_decay = step_decay,
                td_lambda = td_lambda
            )

            out.loss.backward()
            clip_and_step(actor_opt, max_grad_norm)
            ema_actor.update()
            last = out

        surv_p = float(last.survival_prob) if exists(last.survival_prob) else 0.
        surv_pen = float(last.survival_penalty) if exists(last.survival_penalty) else 0.
        return float(last.dist_first), float(last.dist_last), float(last.entropy), surv_p, surv_pen

    # warmup and pretraining

    collector = VectorizedCollector(num_envs, max_timesteps, target_goal, replay_buffer, explore_random_goal_prob, seed)
    t0 = time.time()

    while replay_buffer.size < 16 or collector.env_steps < warmup_steps:
        collector.collect(online_act, max(16, warmup_steps // (4 * num_envs)), random_actions = True)

    update_representation(pretrain_steps)

    # training loop

    history = []
    best_eval = float('-inf')
    next_eval = eval_every_steps
    best_ckpt_path = ckpt_dir / 'best.pt'
    mode_tag = f'recirc-H{horizon}' if model_based else 'model-free'
    if predict_survival:
        mode_tag = f'{mode_tag}+surv'

    while collector.env_steps < total_env_steps:
        collector.collect(online_act, vec_steps_per_iter)
        crl_loss, wm_loss, rcrl_loss, surv_loss = update_representation(repr_updates_per_iter)
        d1, dH, ent, surv_p, surv_pen = update_actor(actor_updates_per_iter)

        if collector.env_steps < next_eval and collector.env_steps < total_env_steps:
            continue

        ev = evaluate(eval_act, target_goal, num_episodes = eval_episodes, max_timesteps = max_timesteps)
        row = dict(
            env_steps = collector.env_steps,
            episodes = collector.total_eps,
            elapsed_sec = round(time.time() - t0, 1),
            train50 = float(np.mean(collector.recent_returns)) if collector.recent_returns else 0.,
            crl_loss = crl_loss,
            wm_loss = wm_loss,
            rollout_crl = rcrl_loss,
            surv_loss = surv_loss,
            surv_prob = surv_p,
            surv_penalty = surv_pen,
            dist_first = d1,
            dist_last = dH,
            entropy = ent,
            **ev
        )
        history.append(row)

        surv_str = f' | surv_bce {surv_loss:.3f} pZ {surv_p:.2f} pen {surv_pen:.2f}' if predict_survival else ''
        print(
            f'[{mode_tag}] steps {collector.env_steps:6d} (ep {collector.total_eps:3d}, {row["elapsed_sec"]:5.1f}s) | '
            f'eval {ev["mean_return"]:+6.1f} ± {ev["std_return"]:5.1f} '
            f'(200+: {ev["land_200"] * 100:3.0f}%, 100+: {ev["land_100"] * 100:3.0f}%, '
            f'surv: {ev["survive_rate"] * 100:3.0f}%, land: {ev["success_rate"] * 100:3.0f}%, len: {ev["mean_len"]:3.0f}) | '
            f'crl {crl_loss:.2f} wm {wm_loss:.4f} d {d1:.2f}->{dH:.2f}{surv_str}',
            flush = True
        )

        if ev['mean_return'] >= best_eval:
            best_eval = ev['mean_return']
            torch.save(dict(actor = ema_actor.ema_model.state_dict(), crl = crl.state_dict()), best_ckpt_path)

        if exists(target_return) and ev['mean_return'] >= target_return:
            print(f'reached target eval return {ev["mean_return"]:.1f} >= {target_return:.1f}, stopping early', flush = True)
            break

        while next_eval <= collector.env_steps:
            next_eval += eval_every_steps

    collector.close()

    # save summary and record converged videos

    summary = dict(
        model_based = model_based,
        predict_survival = predict_survival,
        mass_weighted_infonce = mass_weighted_infonce if predict_survival else False,
        survival_penalty_weight = survival_penalty_weight if predict_survival else 0.,
        horizon = horizon,
        wm_horizon = wm_horizon,
        residual = residual,
        recirc_op = recirc_op,
        weight_mode = weight_mode,
        seed = seed,
        peak_eval = max(r['mean_return'] for r in history),
        final_eval = history[-1]['mean_return'],
        auc_eval = float(np.mean([r['mean_return'] for r in history])),
        peak_land_200 = max(r['land_200'] for r in history),
        peak_survive_rate = max(r['survive_rate'] for r in history),
        peak_success_rate = max(r['success_rate'] for r in history),
        history = history
    )

    with open(results_json_path, 'w') as f:
        json.dump(summary, f, indent = 2)

    if record_video and num_record_episodes > 0 and best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location = device, weights_only = True)
        ema_actor.ema_model.load_state_dict(ckpt['actor'])
        crl.load_state_dict(ckpt['crl'])

        saved = record_episodes(eval_act, target_goal, Path(video_folder), num_episodes = num_record_episodes, max_timesteps = max_timesteps)
        print('recorded videos: ' + ', '.join(f'{p.name} ({r:+.1f})' for p, r in saved), flush = True)

    return summary

if __name__ == '__main__':
    Fire(main)
