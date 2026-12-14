# /// script
# dependencies = [
#   "contrastive-rl-pytorch",
#   "einops",
#   "fire",
#   "x-mlps-pytorch>=0.6.1",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# ///

from __future__ import annotations

import math
from time import perf_counter

from einops import rearrange, repeat
from fire import Fire

import torch
from torch import Tensor, cat, nn, tensor

from x_mlps_pytorch import MLP

from contrastive_rl_pytorch import (
    ContrastiveLearning,
    ContrastiveRLTrainer,
    ActorTrainer
)

# helpers

def divisible_by(num, den):
    return (num % den) == 0

def lerp(a, b, t):
    return a + (b - a) * t

def jitter(t: Tensor, radius: float, generator = None) -> Tensor:
    return t + torch.empty_like(t).uniform_(-radius, radius, generator = generator)

def extract_xy(state: Tensor) -> Tensor:
    return state[..., :2]

# obstacle layouts: wall rectangles (x0, y0, x1, y1) inside [-1, 1]^2

LAYOUTS = dict(
    umaze = dict(
        walls = (
            (-1.0, -0.14, 0.48, 0.14),
        ),
        eval_pairs = (
            ((-0.68, -0.65), (-0.68,  0.65)),
            ((-0.20, -0.65), (-0.20,  0.65)),
            ((-0.68,  0.65), (-0.68, -0.65)),
            ((-0.20,  0.65), (-0.20, -0.65)),
        ),
        horizon = 100
    ),
    medium = dict(
        walls = (
            (-0.18,  0.62,  0.18,  0.98),
            (-0.58,  0.22, -0.22,  0.58),
            (-0.18,  0.22,  0.18,  0.58),
            ( 0.62,  0.22,  0.98,  0.58),
            (-0.98, -0.58, -0.62, -0.22),
            (-0.18, -0.58,  0.18, -0.22),
            ( 0.22, -0.58,  0.58, -0.22),
        ),
        eval_pairs = (
            ((-0.80, -0.80), ( 0.80,  0.80)),
            (( 0.80,  0.80), (-0.80, -0.80)),
            ((-0.80,  0.80), ( 0.80,  0.80)),
            ((-0.80, -0.80), (-0.80,  0.80)),
            ((-0.40,  0.80), ( 0.80, -0.80)),
            (( 0.80, -0.80), (-0.40,  0.80)),
        ),
        horizon = 160
    )
)

DISTANCE_TYPES = ('hyperbolic', 'euclidean', 'hyperspherical', 'dot')

# 2d continuous obstacle maze

class ObstacleMaze:
    def __init__(
        self,
        layout = 'umaze',
        device = None,
        radius = 0.04,
        damping = 0.80,
        accel = 0.06,
        max_speed = 0.12,
        goal_eps = 0.12
    ):
        assert layout in LAYOUTS, f'unknown layout {layout}, expected one of {tuple(LAYOUTS)}'
        spec = LAYOUTS[layout]

        walls = tensor(spec['walls'], dtype = torch.float32, device = device)

        self.device = device
        self.walls = tuple(spec['walls'])
        self.walls_min, self.walls_max = walls.chunk(2, dim = -1)
        self.eval_starts = tensor([s for s, _ in spec['eval_pairs']], dtype = torch.float32, device = device)
        self.eval_goals = tensor([g for _, g in spec['eval_pairs']], dtype = torch.float32, device = device)
        self.default_horizon = spec['horizon']
        self.radius = radius
        self.damping = damping
        self.accel = accel
        self.max_speed = max_speed
        self.goal_eps = goal_eps

    def init_state(self, pos: Tensor) -> Tensor:
        return cat((pos, torch.zeros_like(pos)), dim = -1)

    def inside_any_wall(self, pos: Tensor, margin = 0.) -> Tensor:
        r = self.radius + margin
        p = rearrange(pos, 'b d -> b 1 d')
        return ((p > self.walls_min - r) & (p < self.walls_max + r)).all(dim = -1).any(dim = -1)

    def is_obstructed(self, starts: Tensor, goals: Tensor, samples = 25) -> Tensor:
        ts = rearrange(torch.linspace(0., 1., samples, device = self.device), 's -> 1 s 1')
        points = lerp(rearrange(starts, 'b d -> b 1 d'), rearrange(goals, 'b d -> b 1 d'), ts)
        blocked = self.inside_any_wall(rearrange(points, 'b s d -> (b s) d'))
        return rearrange(blocked, '(b s) -> b s', s = samples).any(dim = -1)

    def sample_free_positions(self, num_samples: int, *, margin = 0.04, generator = None) -> Tensor:
        bound = 1. - self.radius - margin

        pos = torch.empty(num_samples, 2, device = self.device)
        remaining = torch.ones(num_samples, dtype = torch.bool, device = self.device)

        while remaining.any():
            indices, = remaining.nonzero(as_tuple = True)
            proposals = torch.empty(len(indices), 2, device = self.device).uniform_(-bound, bound, generator = generator)
            free = ~self.inside_any_wall(proposals, margin = margin)
            pos[indices[free]] = proposals[free]
            remaining[indices[free]] = False

        return pos

    def step(self, state: Tensor, action: Tensor) -> Tensor:
        pos, vel = state.clone().chunk(2, dim = -1)
        vel = self.damping * vel + self.accel * action.clamp(-1., 1.)

        speed = vel.norm(dim = -1, keepdim = True)
        vel = vel * (self.max_speed / speed.clamp(min = self.max_speed))

        r, bound = self.radius, 1. - self.radius

        for axis in (0, 1):
            other = 1 - axis
            proposed = pos[:, axis] + vel[:, axis]
            coord = proposed.clamp(-bound, bound)
            hit_wall = proposed.abs() > bound

            for wall in self.walls:
                min_a, max_a = wall[axis], wall[axis + 2]
                min_o, max_o = wall[other], wall[other + 2]

                hit = (
                    (pos[:, other] > min_o - r) & (pos[:, other] < max_o + r) &
                    (coord > min_a - r) & (coord < max_a + r)
                )

                if hit.any():
                    snapped = torch.where(vel[:, axis] > 0., min_a - r, max_a + r)
                    coord = torch.where(hit, snapped, coord)
                    hit_wall = hit_wall | hit

            vel[:, axis] = torch.where(hit_wall, 0., vel[:, axis])
            pos[:, axis] = coord

        return cat((pos, vel), dim = -1)

# rollouts & evaluation

@torch.no_grad()
def collect_rollouts(actor, env, num_envs, horizon, *, is_warmup, noise_std, eps_random):
    device = env.device
    starts = env.sample_free_positions(num_envs)
    goals = env.sample_free_positions(num_envs)

    n_guided = num_envs // 4
    pair_ids = torch.randint(0, len(env.eval_starts), (n_guided,), device = device)
    starts[:n_guided] = jitter(env.eval_starts[pair_ids], 0.08)
    goals[:n_guided] = jitter(env.eval_goals[pair_ids], 0.08)

    state = env.init_state(starts)
    states = torch.empty(num_envs, horizon, 4, device = device)
    actions = torch.empty(num_envs, horizon, 2, device = device)

    rand_action = torch.empty(num_envs, 2, device = device).uniform_(-1., 1.)
    noise = torch.zeros(num_envs, 2, device = device)

    actor.eval()

    for step in range(horizon):
        if divisible_by(step, 8):
            rand_action.uniform_(-1., 1.)

        action = rand_action

        if not is_warmup:
            noise = 0.7 * noise + torch.randn_like(noise) * noise_std
            action = actor(cat((state, goals), dim = -1)) + noise

            rand_mask = rearrange(torch.rand(num_envs, device = device) < eps_random, 'b -> b 1')
            action = torch.where(rand_mask, rand_action, action).clamp(-1., 1.)

        states[:, step] = state
        actions[:, step] = action
        state = env.step(state, action)

    actor.train()
    return states.cpu(), actions.cpu()

@torch.no_grad()
def evaluate_actor(actor, env, horizon):
    device = env.device
    gen = torch.Generator(device = device).manual_seed(12345)

    hard_starts = jitter(repeat(env.eval_starts, 'p d -> (p r) d', r = 8), 0.05, gen)
    hard_goals = jitter(repeat(env.eval_goals, 'p d -> (p r) d', r = 8), 0.05, gen)

    rand_starts = env.sample_free_positions(128, generator = gen)
    rand_goals = env.sample_free_positions(128, generator = gen)
    obstr_mask = env.is_obstructed(rand_starts, rand_goals)

    actor.eval()

    def rollout(starts, goals):
        state = env.init_state(starts)
        reached = torch.zeros(starts.shape[0], dtype = torch.bool, device = device)
        steps = torch.full((starts.shape[0],), float(horizon), device = device)

        for step in range(1, horizon + 1):
            state = env.step(state, actor(cat((state, goals), dim = -1)))
            newly_reached = (~reached) & ((extract_xy(state) - goals).norm(dim = -1) <= env.goal_eps)
            steps = torch.where(newly_reached, float(step), steps)
            reached = reached | newly_reached

        return reached, steps

    hard_reached, hard_steps = rollout(hard_starts, hard_goals)
    rand_reached, _ = rollout(rand_starts, rand_goals)

    actor.train()

    return dict(
        hard_success = hard_reached.float().mean().item(),
        hard_steps = hard_steps[hard_reached].mean().item() if hard_reached.any() else float(horizon),
        obstr_success = rand_reached[obstr_mask].float().mean().item(),
        clear_success = rand_reached[~obstr_mask].float().mean().item(),
        random_success = rand_reached.float().mean().item()
    )

# models & critic geometry

def make_models(dim_embed = 64):
    encoder = MLP(4 + 2, 128, 128, dim_embed, activation = nn.SiLU())
    goal_encoder = MLP(2, 128, 128, dim_embed, activation = nn.SiLU())
    actor = nn.Sequential(MLP(4 + 2, 128, 128, 2, activation = nn.SiLU()), nn.Tanh())
    return encoder, goal_encoder, actor

def make_contrastive_learn(
    distance_type = 'hyperbolic',
    dim_embed = 64,
    hyperbolic_curvature = 0.5,
    hyperbolic_depth = 0,
    hyperbolic_energy = 'geodesic',
    lse_reg_weight = 0.05
):
    assert distance_type in DISTANCE_TYPES, f'unknown distance_type {distance_type}, expected one of {DISTANCE_TYPES}'

    if distance_type == 'hyperbolic':
        return ContrastiveLearning(
            use_hyperbolic = True,
            hyperbolic_curvature = hyperbolic_curvature,
            hyperbolic_dim = dim_embed if hyperbolic_depth > 0 else None,
            hyperbolic_depth = hyperbolic_depth,
            hyperbolic_energy = hyperbolic_energy
        )

    if distance_type == 'hyperspherical':
        return ContrastiveLearning(l2norm_embed = True, scale = 10.)

    if distance_type == 'euclidean':
        return ContrastiveLearning(
            l2norm_embed = False,
            use_euclidean = True,
            symmetric = False,
            lse_reg_weight = lse_reg_weight,
            scale = 1.
        )

    return ContrastiveLearning(
        l2norm_embed = False,
        symmetric = False,
        lse_reg_weight = lse_reg_weight,
        scale = 1. / math.sqrt(dim_embed)
    )

# training

def train_one(
    distance_type = 'hyperbolic',
    layout = 'umaze',
    seed = 0,
    rounds = 30,
    num_envs = 24,
    warmup_rounds = 4,
    max_episodes = 768,
    critic_steps_per_round = 80,
    actor_steps_per_round = 80,
    discount = 0.98,
    dim_embed = 64,
    hyperbolic_curvature = 0.5,
    hyperbolic_depth = 0,
    hyperbolic_energy = 'geodesic',
    lse_reg_weight = 0.05,
    eval_every = 10,
    verbose = True
):
    torch.manual_seed(seed)

    use_cpu = not torch.cuda.is_available()
    device = torch.device('cpu' if use_cpu else 'cuda')

    env = ObstacleMaze(layout = layout, device = device)
    horizon = env.default_horizon

    encoder, goal_encoder, actor = make_models(dim_embed = dim_embed)
    contrastive_learn = make_contrastive_learn(
        distance_type = distance_type,
        dim_embed = dim_embed,
        hyperbolic_curvature = hyperbolic_curvature,
        hyperbolic_depth = hyperbolic_depth,
        hyperbolic_energy = hyperbolic_energy,
        lse_reg_weight = lse_reg_weight
    )

    critic_trainer = ContrastiveRLTrainer(
        encoder = encoder,
        future_encoder = goal_encoder,
        contrastive_learn = contrastive_learn,
        batch_size = 128,
        repetition_factor = 2,
        learning_rate = 1e-3,
        discount = discount,
        state_to_goal_fn = extract_xy,
        cpu = use_cpu
    )

    actor_trainer = ActorTrainer(
        actor = actor,
        encoder = encoder,
        goal_encoder = goal_encoder,
        contrastive_learn = contrastive_learn,
        batch_size = 256,
        learning_rate = 5e-4,
        state_to_goal_fn = extract_xy,
        target_goal_prob = 0.,
        cpu = use_cpu
    )

    states_buf = torch.zeros(max_episodes, horizon, 4)
    actions_buf = torch.zeros(max_episodes, horizon, 2)
    ptr = buf_size = 0

    label = distance_type
    if distance_type == 'hyperbolic':
        tags = [f'c={hyperbolic_curvature}']
        if hyperbolic_depth > 0:
            tags.append(f'd={hyperbolic_depth}')
        if hyperbolic_energy != 'geodesic':
            tags.append(hyperbolic_energy)
        label = f'hyperbolic({",".join(tags)})'

    start_time = perf_counter()
    metrics = None

    for round_idx in range(1, rounds + 1):
        progress = max(0., (round_idx - warmup_rounds) / max(1, rounds - warmup_rounds))

        states_traj, actions_traj = collect_rollouts(
            actor,
            env,
            num_envs,
            horizon,
            is_warmup = round_idx <= warmup_rounds,
            noise_std = lerp(0.35, 0.10, progress),
            eps_random = lerp(0.20, 0.05, progress)
        )

        idx = (ptr + torch.arange(num_envs)) % max_episodes
        states_buf[idx] = states_traj
        actions_buf[idx] = actions_traj
        ptr = (ptr + num_envs) % max_episodes
        buf_size = min(buf_size + num_envs, max_episodes)

        if round_idx < warmup_rounds:
            continue

        critic_loss = critic_trainer(states_buf[:buf_size], critic_steps_per_round, actions = actions_buf[:buf_size], pbar = False)
        actor_trainer(states_buf[:buf_size], actor_steps_per_round, pbar = False)

        if not divisible_by(round_idx, eval_every) and round_idx != rounds:
            continue

        metrics = evaluate_actor(actor, env, horizon)

        if not verbose:
            continue

        print(
            f'[CRL {label:18s} | {layout} | seed {seed}] '
            f'round {round_idx:2d}/{rounds} | cl {critic_loss:.3f} | '
            f'hard {metrics["hard_success"] * 100:5.1f}% ({metrics["hard_steps"]:5.1f} st) | '
            f'obstr {metrics["obstr_success"] * 100:5.1f}% | '
            f'clear {metrics["clear_success"] * 100:5.1f}% | '
            f'all {metrics["random_success"] * 100:5.1f}% | '
            f'{perf_counter() - start_time:5.1f}s',
            flush = True
        )

    return metrics

def main(
    distance_type = 'hyperbolic',
    layout = 'umaze',
    seed = 0,
    compare = False,
    seeds = (0, 1, 2),
    rounds = 30,
    **kwargs
):
    if not compare:
        return train_one(
            distance_type = distance_type,
            layout = layout,
            seed = seed,
            rounds = rounds,
            **kwargs
        )

    results = {name: [] for name in DISTANCE_TYPES}

    for run_seed in seeds:
        for name in DISTANCE_TYPES:
            results[name].append(
                train_one(
                    distance_type = name,
                    layout = layout,
                    seed = run_seed,
                    rounds = rounds,
                    **kwargs
                )
            )

    print(f'\n=== ObstacleMaze ({layout}) Geometry Summary (seeds={tuple(seeds)}, rounds={rounds}) ===')

    for name in DISTANCE_TYPES:
        hard, obstr, clear, overall = (
            tensor([res[key] * 100. for res in results[name]])
            for key in ('hard_success', 'obstr_success', 'clear_success', 'random_success')
        )

        print(
            f'{name:15s} | '
            f'hard: {hard.mean():5.1f}% +/- {hard.std(correction = 0):4.1f}% | '
            f'obstr: {obstr.mean():5.1f}% +/- {obstr.std(correction = 0):4.1f}% | '
            f'clear: {clear.mean():5.1f}% | '
            f'all: {overall.mean():5.1f}% +/- {overall.std(correction = 0):4.1f}%'
        )

if __name__ == '__main__':
    Fire(main)
