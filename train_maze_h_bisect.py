# /// script
# dependencies = [
#   "contrastive-rl-pytorch",
#   "einops",
#   "fire",
#   "torch",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# ///

"""
H-Bisect: Bank-Free Recursive Hyperbolic Bisection (Gemini Neon et al.)

Benchmarks Hyperbolic CRL + H-Bisect (`HyperbolicMidpointNet` + `h_bisect_plan`)
against Spherical CRL + C-Slerp (`c_slerp_plan`) on continuous ObstacleMaze.

Usage:
  uv run train_maze_h_bisect.py --layout medium --compare
  uv run train_maze_h_bisect.py --layout umaze --compare
"""

from __future__ import annotations

from time import perf_counter

import torch
from torch import Tensor, arange, cat, stack, tensor
from torch.nn import LayerNorm, Linear, Module, Sequential, SiLU, Tanh
import torch.nn.functional as F
from torch.optim import AdamW
from einops import rearrange, repeat
from fire import Fire

from contrastive_rl_pytorch import (
    HyperbolicMidpointNet,
    c_slerp_plan,
    h_bisect_plan,
    hyperboloid_expmap_0,
    hyperboloid_geodesic_dist,
    hyperboloid_to_poincare,
    sample_truncated_geometric
)
from train_maze import ObstacleMaze, divisible_by, extract_xy, jitter

# helpers

def make_mlp(dim_in: int, dim_hidden: int, dim_out: int, depth: int = 3) -> Sequential:
    layers = [Linear(dim_in, dim_hidden), LayerNorm(dim_hidden), SiLU()]
    for _ in range(depth - 2):
        layers += [Linear(dim_hidden, dim_hidden), LayerNorm(dim_hidden), SiLU()]
    layers.append(Linear(dim_hidden, dim_out))
    return Sequential(*layers)

class LatentGoalAgent(Module):
    def __init__(
        self,
        geometry = 'hyperbolic',
        dim_embed = 16,
        dim_hidden = 128,
        curvature = 0.5,
        sphere_scale = 10.
    ):
        super().__init__()
        assert geometry in ('hyperbolic', 'sphere')

        self.geometry = geometry
        self.curvature = curvature
        self.sphere_scale = sphere_scale

        self.phi = make_mlp(4 + 2, dim_hidden, dim_embed)
        self.psi = make_mlp(2, dim_hidden, dim_embed)
        self.actor = Sequential(make_mlp(4 + dim_embed, dim_hidden, 2), Tanh())

    def project(self, raw: Tensor) -> Tensor:
        if self.geometry == 'sphere':
            return F.normalize(raw, dim = -1)
        return hyperboloid_expmap_0(raw, curvature = self.curvature)

    def encode_sa(self, state: Tensor, action: Tensor) -> Tensor:
        return self.project(self.phi(cat((state, action), dim = -1)))

    def encode_g(self, xy: Tensor) -> Tensor:
        return self.project(self.psi(xy))

    def act(self, state: Tensor, z_g: Tensor) -> Tensor:
        feat = z_g if self.geometry == 'sphere' else hyperboloid_to_poincare(z_g, curvature = self.curvature)
        return self.actor(cat((state, feat), dim = -1))

    def score(self, z1: Tensor, z2: Tensor, all_pairs = False) -> Tensor:
        if self.geometry == 'sphere':
            sim = (z1 @ z2.T) if all_pairs else (z1 * z2).sum(dim = -1)
            return sim * self.sphere_scale
        return -hyperboloid_geodesic_dist(z1, z2, curvature = self.curvature, all_pairs = all_pairs)

@torch.no_grad()
def collect_local_walks(env: ObstacleMaze, num_episodes: int, horizon: int, seed: int = 0):
    gen = torch.Generator(device = env.device).manual_seed(seed)
    state = env.init_state(env.sample_free_positions(num_episodes, generator = gen))
    states = torch.empty(num_episodes, horizon, 4, device = env.device)
    actions = torch.empty(num_episodes, horizon, 2, device = env.device)

    action = torch.empty(num_episodes, 2, device = env.device).uniform_(-1., 1., generator = gen)
    for t in range(horizon):
        if divisible_by(t, 10):
            change = torch.rand(num_episodes, 1, device = env.device, generator = gen) < 0.70
            action = torch.where(change, torch.empty_like(action).uniform_(-1., 1., generator = gen), action)

        stuck = (state[:, 2:].norm(dim = -1, keepdim = True) < 0.015) & (t > 2)
        if stuck.any():
            action = torch.where(stuck, torch.empty_like(action).uniform_(-1., 1., generator = gen), action)

        noisy = (action + 0.18 * torch.randn(num_episodes, 2, device = env.device, generator = gen)).clamp(-1., 1.)
        states[:, t] = state
        actions[:, t] = noisy
        state = env.step(state, noisy)

    return states, actions

def train_and_eval(
    layout = 'medium',
    geometry = 'hyperbolic',
    seed = 0,
    dim_embed = 16,
    curvature = 0.5,
    discount = 0.94,
    num_episodes = 1800,
    critic_steps = 2200,
    midpoint_steps = 1500,
    actor_steps = 1800,
    batch_size = 256,
    num_waypoints = 5
):
    torch.manual_seed(seed)
    device = torch.device('cpu')
    env = ObstacleMaze(layout = layout, device = device)
    train_horizon = 40 if layout == 'umaze' else 50
    eval_horizon = env.default_horizon

    t0 = perf_counter()
    states_buf, actions_buf = collect_local_walks(env, num_episodes, train_horizon, seed = seed + 100)
    num_traj, traj_len, _ = states_buf.shape

    agent = LatentGoalAgent(geometry = geometry, dim_embed = dim_embed, curvature = curvature).to(device)
    critic_params = [*agent.phi.parameters(), *agent.psi.parameters()]
    opt_critic = AdamW(critic_params, lr = 2e-3)
    opt_actor = AdamW(agent.actor.parameters(), lr = 1e-3)
    labels = arange(batch_size, device = device)

    # 1. contrastive critic + psi-space metric alignment

    for _ in range(critic_steps):
        ep = torch.randint(0, num_traj, (batch_size,), device = device)
        past_t = torch.randint(0, traj_len - 1, (batch_size,), device = device)
        fut_t = past_t + sample_truncated_geometric(traj_len - 1 - past_t, discount)

        s, a, g = states_buf[ep, past_t], actions_buf[ep, past_t], extract_xy(states_buf[ep, fut_t])
        z_sa, z_g, z_s = agent.encode_sa(s, a), agent.encode_g(g), agent.encode_g(extract_xy(s))

        sim_sa = agent.score(z_sa, z_g, all_pairs = True)
        sim_ss = agent.score(z_s, z_g, all_pairs = True)
        loss = 0.5 * (F.cross_entropy(sim_sa, labels) + F.cross_entropy(sim_sa.T, labels))
        loss = loss + 0.25 * (F.cross_entropy(sim_ss, labels) + F.cross_entropy(sim_ss.T, labels))

        opt_critic.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic_params, 1.)
        opt_critic.step()

    for p in critic_params:
        p.requires_grad_(False)
    agent.phi.eval()
    agent.psi.eval()

    # 2. bank-free HyperbolicMidpointNet (trained self-supervised on local trajectory triplets)

    midpoint_net = None
    if geometry == 'hyperbolic':
        midpoint_net = HyperbolicMidpointNet(dim_embed, dim_hidden = 128, curvature = curvature).to(device)
        opt_mid = AdamW(midpoint_net.parameters(), lr = 3e-3)

        for _ in range(midpoint_steps):
            ep = torch.randint(0, num_traj, (batch_size,), device = device)
            ta = torch.randint(0, traj_len - 2, (batch_size,), device = device)
            tb = (ta + torch.randint(2, traj_len, (batch_size,), device = device)).clamp(max = traj_len - 1)
            tm = (ta + tb) // 2

            with torch.no_grad():
                za = agent.encode_g(extract_xy(states_buf[ep, ta]))
                zb = agent.encode_g(extract_xy(states_buf[ep, tb]))
                zm = agent.encode_g(extract_xy(states_buf[ep, tm]))

            loss_m = midpoint_net.loss(za, zb, zm)
            opt_mid.zero_grad()
            loss_m.backward()
            opt_mid.step()

        midpoint_net.eval()

    # 3. latent-goal actor pi(s, feat(psi(g)))

    for _ in range(actor_steps):
        ep = torch.randint(0, num_traj, (batch_size,), device = device)
        past_t = torch.randint(0, traj_len - 1, (batch_size,), device = device)
        fut_t = past_t + sample_truncated_geometric(traj_len - 1 - past_t, discount)

        ep_r = torch.randint(0, num_traj, (batch_size,), device = device)
        t_r = torch.randint(0, traj_len, (batch_size,), device = device)
        use_fut = torch.rand(batch_size, 1, device = device) < 0.80
        g = torch.where(use_fut, extract_xy(states_buf[ep, fut_t]), extract_xy(states_buf[ep_r, t_r]))
        s = states_buf[ep, past_t]

        with torch.no_grad():
            z_g = agent.encode_g(g)

        a = agent.act(s, z_g)
        loss = -agent.score(agent.encode_sa(s, a), z_g).mean()

        opt_actor.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.)
        opt_actor.step()

    agent.eval()

    # auto-calibrate reachability threshold from positive pairs

    with torch.no_grad():
        ep = torch.randint(0, num_traj, (2048,), device = device)
        past_t = torch.randint(0, traj_len - 1, (2048,), device = device)
        fut_t = past_t + sample_truncated_geometric(traj_len - 1 - past_t, discount)
        pos_scores = agent.score(
            agent.encode_sa(states_buf[ep, past_t], actions_buf[ep, past_t]),
            agent.encode_g(extract_xy(states_buf[ep, fut_t]))
        )
        threshold = float(torch.quantile(pos_scores, 0.50).item())

    # 4. zero-shot evaluation: Direct vs C-Slerp / H-Bisect (identical interface, zero bank)

    @torch.no_grad()
    def evaluate(use_waypoints: bool):
        gen = torch.Generator(device = device).manual_seed(777)
        hard_s = jitter(repeat(env.eval_starts, 'p d -> (p r) d', r = 8), 0.04, gen)
        hard_g = jitter(repeat(env.eval_goals, 'p d -> (p r) d', r = 8), 0.04, gen)
        rand_s = env.sample_free_positions(64, generator = gen)
        rand_g = env.sample_free_positions(64, generator = gen)

        def rollout(starts, goals):
            batch = starts.shape[0]
            state = env.init_state(starts)
            z_g = agent.encode_g(goals)
            reached = torch.zeros(batch, dtype = torch.bool, device = device)
            steps = torch.full((batch,), float(eval_horizon), device = device)

            for step in range(1, eval_horizon + 1):
                if not use_waypoints:
                    action = agent.act(state, z_g)
                elif geometry == 'hyperbolic':
                    z0 = agent.encode_g(extract_xy(state))

                    def score_fn(_, wps):
                        st_r = repeat(state, 'b d -> (b m) d', m = wps.shape[1])
                        wp_f = rearrange(wps, 'b m d -> (b m) d')
                        ca = agent.act(st_r, wp_f)
                        return rearrange(agent.score(agent.encode_sa(st_r, ca), wp_f), '(b m) -> b m', b = batch)

                    plan = h_bisect_plan(
                        z0,
                        z_g,
                        midpoint_net,
                        curvature = curvature,
                        num_waypoints = num_waypoints,
                        threshold = threshold,
                        score_fn = score_fn
                    )
                    action = agent.act(state, plan.subgoal)
                else:
                    z0 = agent.encode_g(extract_xy(state))
                    subgoals = []
                    for i in range(batch):
                        def score_1d(_, wps, st_i = state[i]):
                            st_r = repeat(st_i, 'd -> m d', m = wps.shape[0])
                            ca = agent.act(st_r, wps)
                            return agent.score(agent.encode_sa(st_r, ca), wps)

                        plan = c_slerp_plan(
                            z0[i],
                            z_g[i],
                            num_waypoints = num_waypoints,
                            alpha = 0.,
                            threshold = threshold,
                            score_fn = score_1d
                        )
                        subgoals.append(plan.subgoal)
                    action = agent.act(state, stack(subgoals))

                state = env.step(state, action)
                newly = (~reached) & ((extract_xy(state) - goals).norm(dim = -1) <= env.goal_eps)
                steps = torch.where(newly, float(step), steps)
                reached = reached | newly
                if reached.all():
                    break

            return reached.float().mean().item(), steps[reached].mean().item() if reached.any() else float(eval_horizon)

        hsr, hst = rollout(hard_s, hard_g)
        rsr, _ = rollout(rand_s, rand_g)
        return dict(hard_sr = hsr, hard_st = hst, rand_sr = rsr)

    r_dir = evaluate(False)
    r_wp = evaluate(True)
    wp_name = 'H-Bisect' if geometry == 'hyperbolic' else 'C-Slerp'

    print(
        f'[{layout} | {geometry:10s} | seed {seed} | {perf_counter() - t0:4.1f}s] '
        f'Direct: {r_dir["hard_sr"]*100:5.1f}% hard / {r_dir["rand_sr"]*100:5.1f}% rand  ->  '
        f'{wp_name}: {r_wp["hard_sr"]*100:5.1f}% hard ({r_wp["hard_st"]:4.1f} st) / {r_wp["rand_sr"]*100:5.1f}% rand',
        flush = True
    )
    return dict(direct = r_dir, waypoint = r_wp)

def main(
    layout = 'medium',
    compare = False,
    seeds = (0, 1, 2),
    seed = 0,
    **kwargs
):
    if not compare:
        return train_and_eval(layout = layout, geometry = 'hyperbolic', seed = seed, **kwargs)

    seeds = (seeds,) if isinstance(seeds, int) else tuple(seeds)
    results = dict(sphere = [], hyperbolic = [])

    for s in seeds:
        for geom in ('sphere', 'hyperbolic'):
            results[geom].append(train_and_eval(layout = layout, geometry = geom, seed = s, **kwargs))

    print(f'\n=== ObstacleMaze({layout}) Summary (seeds={seeds}) ===')
    for geom, wp_name in (('sphere', 'C-Slerp'), ('hyperbolic', 'H-Bisect')):
        dh = tensor([r['direct']['hard_sr'] * 100. for r in results[geom]]).mean()
        dr = tensor([r['direct']['rand_sr'] * 100. for r in results[geom]]).mean()
        wh = tensor([r['waypoint']['hard_sr'] * 100. for r in results[geom]]).mean()
        wr = tensor([r['waypoint']['rand_sr'] * 100. for r in results[geom]]).mean()
        print(f'{geom:11s} | Direct: {dh:5.1f}% hard / {dr:5.1f}% rand | {wp_name:8s}: {wh:5.1f}% hard / {wr:5.1f}% rand')

if __name__ == '__main__':
    Fire(main)
