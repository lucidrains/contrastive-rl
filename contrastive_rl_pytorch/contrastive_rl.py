from __future__ import annotations

import math
from copy import deepcopy
from functools import partial
from typing import Callable, NamedTuple

import torch
from torch import cat, arange, tensor, from_numpy, is_tensor, Tensor, stack
from torch import nn
from torch.nn import Module, Parameter
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import TensorDataset, DataLoader

from einops import einsum, rearrange, reduce, repeat
from torch_einops_utils import lens_to_mask, masked_mean, safe_cat, z_score
from torch_einops_utils.device import fallback_from

from accelerate import Accelerator
from tqdm import tqdm

from contrastive_rl_pytorch.distributed import is_distributed, AllGather
from contrastive_rl_pytorch.c_slerp import c_slerp_plan
from contrastive_rl_pytorch.h_bisect import (
    LorentzIsometry,
    h_bisect_plan,
    hyperboloid_expmap_0,
    hyperboloid_geodesic_dist,
    hyperboloid_logmap_0,
    hyperboloid_minkowski_inner,
    lift_to_hyperboloid
)
from contrastive_rl_pytorch.survival import (
    calc_survival_targets,
    multi_survival_distance_penalty,
    squeeze_last_if_singleton,
    survival_bce_loss,
    survival_distance_penalty
)

# ein

# b - batch
# d - feature dimension (observation of embed)
# t - time
# n - num trajectories
# na - num actions

# helper functions

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def compact_with_inverse(arr):
    indices = [i for i, v in enumerate(arr) if exists(v)]
    compacted = [arr[i] for i in indices]

    def inverse(values):
        out = [None] * len(arr)
        for i, val in zip(indices, values):
            out[i] = val
        return out

    return compacted, inverse

def divisible_by(num, den):
    return (num % den) == 0

def identity(t):
    return t

def log(t, eps = 1e-20):
    return t.clamp(min = eps).log()

def default_discount_transform(discount):
    if not is_tensor(discount):
        discount = tensor(discount)

    if discount.ndim == 0:
        discount = rearrange(discount, '-> 1 1')
    elif discount.ndim == 1:
        discount = rearrange(discount, 'b -> b 1')

    return cat((
        discount,
        1. - discount,
        -log(1. - discount)
    ), dim = -1)

def l2norm(t):
    return F.normalize(t, dim = -1)

def cycle(dl):
    while True:
        for batch in dl:
            yield batch

def arange_from_tensor_dim(t, dim = 0):
    length = t.shape[dim]
    return arange(length, device = t.device)

def make_pbar(num_steps: int, pbar, is_main_process: bool):
    if pbar is False:
        return tqdm(range(num_steps), disable = True)

    pbar_fn = default(pbar, tqdm)
    return pbar_fn(range(num_steps), disable = not is_main_process)

def resolve_episode_failed(survived = None, failed = None, terminated = None, success = None):
    if exists(survived):
        assert not exists(failed), 'pass either survived or failed, not both'
        return ~torch.as_tensor(survived, dtype = torch.bool)

    if exists(failed):
        return torch.as_tensor(failed, dtype = torch.bool)

    if not exists(terminated):
        return None

    term = torch.as_tensor(terminated, dtype = torch.bool)
    return term & ~torch.as_tensor(success, dtype = torch.bool) if exists(success) else term

def freeze_copy(module: Module, device):
    copied = deepcopy(module).to(device)
    copied.requires_grad_(False)
    return copied.eval()

# distance helpers

# temporal distances: euclidean for unnormalized critics, chord or squared chord on the sphere,
# or geodesic distance on the hyperboloid (Klein et al. 2026, arXiv:2610.20009)

TEMPORAL_DISTANCE_TYPES = ('euclidean', 'chord', 'squared_chord', 'hyperbolic')
HYPERBOLIC_ENERGY_TYPES = ('geodesic', 'minkowski')

@fallback_from('mps')
def pairwise_euclidean_distance(embeds1, embeds2, exact = False):
    compute_mode = 'donot_use_mm_for_euclid_dist' if exact else 'use_mm_for_euclid_dist_if_necessary'
    return torch.cdist(embeds1, embeds2, p = 2., compute_mode = compute_mode)

# hyperboloid (Lorentz) critic layers - Klein et al. (2026) arXiv:2610.20009, Yang et al. (2024) HTC

class HTCLinear(Module):
    # Hyperbolic Transformation Component (Yang et al. 2024)

    def __init__(self, dim_in: int, dim_out: int | None = None, *, curvature = 0.5, bias = True):
        super().__init__()
        assert curvature > 0.
        dim_out = default(dim_out, dim_in)

        self.curvature = curvature
        self.linear = nn.Linear(dim_in + 1, dim_out, bias = bias)

        bound = math.sqrt(3. / (dim_in + 1))
        nn.init.uniform_(self.linear.weight, -bound, bound)
        if bias:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: Tensor) -> Tensor:
        return lift_to_hyperboloid(self.linear(x), self.curvature)

class HyperboloidHead(Module):
    # Klein et al. (2026) critic head: expmap at origin followed by HTC layers

    def __init__(self, dim: int, *, curvature = 0.5, depth = 1, dim_out: int | None = None):
        super().__init__()
        assert curvature > 0. and depth >= 0
        dim_out = default(dim_out, dim)

        self.curvature = curvature
        self.layers = nn.ModuleList([
            HTCLinear(dim if i == 0 else dim_out, dim_out, curvature = curvature)
            for i in range(depth)
        ])

    def forward(self, u: Tensor) -> Tensor:
        h = hyperboloid_expmap_0(u, curvature = self.curvature)

        for i, layer in enumerate(self.layers):
            if i > 0:
                h = lift_to_hyperboloid(F.relu(h[..., 1:]), self.curvature)
            h = layer(h)

        return h

# unified distance and similarity helpers

def resolve_distance_type(
    distance_type: str | None = None,
    *,
    use_euclidean = False,
    use_hyperbolic = False,
    l2norm_embed = False
) -> str:
    if exists(distance_type):
        assert distance_type in TEMPORAL_DISTANCE_TYPES, f'unknown distance type {distance_type}'
        return distance_type

    if use_hyperbolic:
        return 'hyperbolic'

    if use_euclidean:
        return 'chord' if l2norm_embed else 'euclidean'

    return 'squared_chord'

def calc_distance(
    embeds1,
    embeds2,
    *,
    use_euclidean = False,
    use_hyperbolic = False,
    hyperbolic_curvature = 0.5,
    distance_type: str | None = None,
    all_pairs = False
):
    distance_type = resolve_distance_type(
        distance_type,
        use_euclidean = use_euclidean,
        use_hyperbolic = use_hyperbolic
    )

    if distance_type == 'hyperbolic':
        return hyperboloid_geodesic_dist(
            embeds1,
            embeds2,
            curvature = hyperbolic_curvature,
            all_pairs = all_pairs
        )

    if distance_type in ('chord', 'squared_chord'):
        embeds1, embeds2 = map(l2norm, (embeds1, embeds2))

    if distance_type in ('euclidean', 'chord'):
        if all_pairs:
            return pairwise_euclidean_distance(embeds1, embeds2)

        return (embeds1 - embeds2).norm(dim = -1)

    eq = '... i d, ... j d -> ... i j' if all_pairs else '... d, ... d -> ...'
    cos = einsum(embeds1, embeds2, eq)

    return (2. - 2. * cos).clamp(min = 0.)

def calc_similarity(
    embeds1,
    embeds2,
    *,
    use_euclidean = False,
    use_hyperbolic = False,
    hyperbolic_curvature = 0.5,
    hyperbolic_energy = 'geodesic',
    all_pairs = False
):
    if use_hyperbolic:
        assert hyperbolic_energy in HYPERBOLIC_ENERGY_TYPES, f'unknown hyperbolic energy {hyperbolic_energy}'
        if hyperbolic_energy == 'minkowski':
            return hyperboloid_minkowski_inner(embeds1, embeds2, all_pairs = all_pairs)

    if use_hyperbolic or use_euclidean:
        return -calc_distance(
            embeds1,
            embeds2,
            use_euclidean = use_euclidean,
            use_hyperbolic = use_hyperbolic,
            hyperbolic_curvature = hyperbolic_curvature,
            all_pairs = all_pairs
        )

    eq = '... i d, ... j d -> ... i j' if all_pairs else '... d, ... d -> ...'
    return einsum(embeds1, embeds2, eq)

# temporal distance regularization

def calc_temporal_distance_loss(
    dist,
    delta_times,
    raw_discount,
    *,
    goal_states = None,
    time_weight = 1.,
    sep_weight = 1.,
    goal_eps = 0.25,
    max_distance = None,
    eps = 1e-6
):
    has_time_loss = time_weight > 0.
    has_sep_loss = sep_weight > 0.
    has_goal_eps = goal_eps > 0.

    if not (has_time_loss or has_sep_loss):
        return dist.new_zeros(())

    loss = dist.new_zeros(())

    delta = rearrange(delta_times, 'b 1 -> b').float()
    discount = rearrange(raw_discount, 'b 1 -> b').float().clamp(min = eps, max = 1. - eps)
    kappa = -discount.log()

    if has_time_loss:
        target = kappa * delta
        if exists(max_distance):
            target = target.clamp(max = max_distance)
        loss = loss + time_weight * F.smooth_l1_loss(dist.diagonal(), target)

    if has_sep_loss:
        margin = kappa / (1. - discount)
        if exists(max_distance):
            margin = margin.clamp(max = max_distance)

        n_rows, n_cols = dist.shape
        mask = ~torch.eye(n_rows, n_cols, dtype = torch.bool, device = dist.device)

        if exists(goal_states) and has_goal_eps:
            goal_states = rearrange(goal_states, 'b ... -> b (...)')
            is_distinct_goal = pairwise_euclidean_distance(goal_states[:n_rows], goal_states[:n_cols]) > goal_eps
            mask = mask & is_distinct_goal

        hinge = F.relu(rearrange(margin, 'b -> b 1') - dist)
        loss = loss + sep_weight * masked_mean(hinge, mask)

    return loss

def _resolve_temps_and_weights(temps, weights):
    assert len(temps) >= 1 and all(t > 0. for t in temps)
    weights = default(weights, tuple(1. / len(temps) for _ in temps))
    assert len(weights) == len(temps)
    return weights

# 1-step metric & directed Bellman ceiling auxiliary losses (Wang et al., ICML 2023, arXiv:2304.01203)

STEP_CEILING_MODES = ('edge', 'bellman')

def step_ceiling_loss(
    dist: Tensor,
    step_cost: float | Tensor = 1.,
    *,
    quad_weight = 500.,
    lin_weight = 10.
) -> Tensor:
    assert quad_weight >= 0. and lin_weight >= 0.
    viol = F.relu(dist - step_cost)
    return quad_weight * viol.square().mean() + lin_weight * viol.mean()

def bellman_step_ceiling_loss(
    dist_cur: Tensor,
    dist_next: Tensor,
    step_cost: float | Tensor = 1.,
    *,
    quad_weight = 500.,
    lin_weight = 10.
) -> Tensor:
    diff = dist_cur - dist_next
    if is_tensor(step_cost) and step_cost.ndim == 1 and diff.ndim >= 2:
        step_cost = step_cost.reshape(*([1] * (diff.ndim - 2)), -1, 1)
    return step_ceiling_loss(diff, step_cost = step_cost, quad_weight = quad_weight, lin_weight = lin_weight)

def multi_temp_infonce_loss(
    dist: Tensor,
    temps: tuple[float, ...] = (1.5, 8.0),
    weights: tuple[float, ...] | None = None,
    *,
    pos_weight: float = 1.,
    symmetric = True,
    exclude_diag = False
) -> Tensor:
    assert dist.ndim == 2 and dist.shape[0] == dist.shape[1]
    assert pos_weight >= 0., 'pos_weight must be non-negative'
    assert not (exclude_diag and pos_weight > 0.), 'exclude_diag requires pos_weight == 0'
    weights = _resolve_temps_and_weights(temps, weights)

    mask = torch.eye(dist.shape[0], dtype = torch.bool, device = dist.device) if exclude_diag else None
    total = dist.new_zeros(())

    for temp, weight in zip(temps, weights):
        logits = -dist / temp

        if exists(mask):
            logits = logits.masked_fill(mask, float('-inf'))

        lse = logits.logsumexp(dim = -1).mean()

        if symmetric:
            lse = 0.5 * (lse + rearrange(logits, 'i j -> j i').logsumexp(dim = -1).mean())

        loss = lse - pos_weight * logits.diagonal().mean() if pos_weight > 0. else lse
        total = total + weight * loss

    return total

# sample random state

def sample_random_state(
    replay_buffer,
    env,
    exploration_sample_from_buffer_prob = 0.5,
):
    has_episodes = replay_buffer.num_episodes > 0

    if has_episodes and torch.rand(()) < exploration_sample_from_buffer_prob:
        # sample from buffer, masking out the padding past each episode length

        data = replay_buffer.get_all_data(fields = ['state'], meta_fields = ['episode_lens'])
        states, lens = data['state'], data['episode_lens']

        mask = lens_to_mask(lens, max_len = states.shape[-2])
        states = states[mask]

        rand_id = torch.randint(states.shape[0], (1,), device = states.device)
        random_state = states[rand_id]

        return rearrange(random_state, '1 d -> d')

    # sample from env

    state = env.observation_space.sample()
    return from_numpy(state).float()

# truncated geometric time sampling

def sample_truncated_geometric(
    max_steps: Tensor | int,
    discount: float | Tensor,
    *,
    rand_uniform: Tensor | None = None,
    eps = 1e-20,
    device: torch.device | None = None
) -> Tensor:
    # truncated geometric in [1, max_steps]

    if not is_tensor(max_steps):
        max_steps = tensor(max_steps, device = device)

    if not is_tensor(discount):
        discount = tensor(discount, device = max_steps.device, dtype = torch.float32)
    else:
        discount = discount.to(device = max_steps.device, dtype = torch.float32)

    if not exists(rand_uniform):
        rand_uniform = torch.rand_like(max_steps, dtype = torch.float32)

    is_undiscounted = discount >= (1. - eps)

    safe_discount = torch.where(is_undiscounted, tensor(0.5, device = discount.device), discount)
    prob_reach = 1. - safe_discount ** max_steps

    delta_undiscounted = rand_uniform * max_steps
    delta_discounted = log(1. - rand_uniform * prob_reach, eps = eps) / log(safe_discount, eps = eps)

    delta = torch.where(is_undiscounted, delta_undiscounted, delta_discounted)
    delta = delta.floor().long() + 1

    return delta.clamp(min = 1).minimum(max_steps)

sample_truncated_geometric_time = sample_truncated_geometric

# sample candidate actions around the actor output: current, local gaussian, and uniform

def sample_action_candidates(
    actions: Tensor,
    num_candidates: int,
    noise_std = 0.35,
    uniform_frac = 0.25,
    bounds: tuple[float, float] | None = (-1., 1.)
) -> Tensor:
    assert num_candidates >= 2
    assert noise_std >= 0.
    assert 0. <= uniform_frac <= 1.

    actions = actions.detach()

    if exists(bounds):
        low, high = bounds
        assert low < high
        actions = actions.clamp(low, high)

    num_samples = num_candidates - 1
    num_uniform = round(num_samples * uniform_frac) if exists(bounds) else 0
    num_noisy = num_samples - num_uniform

    current = rearrange(actions, 'b ... -> b 1 ...')

    noisy = None
    if num_noisy > 0:
        noisy = repeat(actions, 'b ... -> b k ...', k = num_noisy)
        noisy = noisy + torch.randn_like(noisy) * noise_std

        if exists(bounds):
            noisy = noisy.clamp(low, high)

    uniform = None
    if num_uniform > 0:
        batch, *dims = actions.shape
        uniform = actions.new_empty(batch, num_uniform, *dims).uniform_(low, high)

    return safe_cat((current, noisy, uniform), dim = 1)

# sample discount

def sample_discount(
    discount: float | tuple[float, ...] | list[float] | Tensor = 0.99,
    batch_size: int = 1,
    *,
    device: torch.device | None = None
) -> Tensor:
    if is_tensor(discount):
        d = discount.to(device = device)
        return rearrange(d, 'b -> b 1') if d.ndim == 1 else d

    if isinstance(discount, (int, float)):
        return torch.full((batch_size, 1), float(discount), device = device)

    if len(discount) == 2 and isinstance(discount, tuple):
        min_discount, max_discount = discount
        return torch.empty((batch_size, 1), device = device).uniform_(min_discount, max_discount)

    discount_tensor = tensor(discount, device = device, dtype = torch.float32)
    indices = torch.randint(0, len(discount), (batch_size,), device = device)
    return rearrange(discount_tensor[indices], 'b -> b 1')

# cayley transform -> orthogonal rotation matrix

@fallback_from('mps')
def cayley_rotation(a, eye):
    omega = a - a.T
    return torch.linalg.solve(eye + omega, eye - omega)

# contrastive learning

class BaseContrastiveLearning(Module):
    def __init__(
        self,
        *,
        l2norm_embed = False,
        use_euclidean = False,
        use_hyperbolic = False,
        hyperbolic_curvature = 0.5,
        hyperbolic_dim: int | None = None,
        hyperbolic_depth = 0,
        hyperbolic_energy = 'geodesic',
        rotation_dim: int | None = None,
        lorentz_dim: int | None = None,
        lorentz_mode = 'full',
        lorentz_max_boost = 1.5,
        time_weight = 0.,
        sep_weight = 0.,
        goal_eps = 0.25,
        temporal_distance_type: str | None = None,
        step_ceiling_aux_loss = False,
        step_ceiling_mode = 'edge',
        step_ceiling_aux_loss_weight = 1.,
        step_ceiling_quad_weight = 500.,
        step_ceiling_lin_weight = 10.,
        goal_anchored = False
    ):
        super().__init__()

        has_temporal = time_weight > 0. or sep_weight > 0.
        has_rotation = exists(rotation_dim)
        has_lorentz = exists(lorentz_dim)
        temporal_distance_type = resolve_distance_type(
            temporal_distance_type,
            use_euclidean = use_euclidean,
            use_hyperbolic = use_hyperbolic
        )

        is_edge_ceiling = step_ceiling_aux_loss and step_ceiling_mode == 'edge'

        assert time_weight >= 0. and sep_weight >= 0., 'temporal weights must be non-negative'
        assert step_ceiling_mode in STEP_CEILING_MODES, f'unknown step_ceiling_mode {step_ceiling_mode!r}, expected one of {STEP_CEILING_MODES}'
        assert step_ceiling_aux_loss_weight >= 0., 'step_ceiling_aux_loss_weight must be non-negative'
        assert step_ceiling_quad_weight >= 0. and step_ceiling_lin_weight >= 0., 'step ceiling weights must be non-negative'
        assert not (is_edge_ceiling and not (use_hyperbolic or use_euclidean)), 'step_ceiling_aux_loss with step_ceiling_mode = "edge" requires a metric distance satisfying the triangle inequality (set use_hyperbolic = True or use_euclidean = True), or set step_ceiling_mode = "bellman" for asymmetric / dot-product critics'
        assert not (is_edge_ceiling and use_hyperbolic and hyperbolic_energy != 'geodesic'), f'step_ceiling_aux_loss with step_ceiling_mode = "edge" requires hyperbolic_energy = "geodesic" to satisfy the triangle inequality, got {hyperbolic_energy!r}; use step_ceiling_mode = "bellman" otherwise'
        assert goal_eps >= 0., 'goal_eps must be non-negative'
        assert not (use_hyperbolic and use_euclidean), 'choose either use_hyperbolic or use_euclidean, not both'
        assert not (use_hyperbolic and l2norm_embed), 'hyperbolic geometry cannot be combined with l2norm_embed'
        assert hyperbolic_curvature > 0., f'hyperbolic_curvature must be positive, got {hyperbolic_curvature}'
        assert hyperbolic_energy in HYPERBOLIC_ENERGY_TYPES, f'unknown hyperbolic_energy {hyperbolic_energy}'
        assert hyperbolic_depth >= 0, f'hyperbolic_depth must be non-negative, got {hyperbolic_depth}'
        assert not (has_temporal and temporal_distance_type in ('chord', 'squared_chord') and not l2norm_embed), 'hyperspherical temporal distance requires l2norm_embed'
        assert not (has_temporal and temporal_distance_type == 'hyperbolic' and not use_hyperbolic), 'hyperbolic temporal distance requires use_hyperbolic'
        assert not has_rotation or rotation_dim >= 1
        assert not (has_rotation and (use_euclidean or use_hyperbolic or not l2norm_embed)), 'rotation requires l2norm and cosine similarity'
        assert not has_lorentz or lorentz_dim >= 1
        assert not (has_lorentz and not use_hyperbolic), 'lorentz isometry requires use_hyperbolic'

        self.l2norm_embed = l2norm_embed
        self.use_euclidean = use_euclidean
        self.use_hyperbolic = use_hyperbolic
        self.hyperbolic_curvature = hyperbolic_curvature
        self.hyperbolic_energy = hyperbolic_energy
        self.time_weight = time_weight
        self.sep_weight = sep_weight
        self.goal_eps = goal_eps
        self.temporal_distance_type = temporal_distance_type
        self.accepts_temporal_targets = has_temporal
        self.step_ceiling_aux_loss = step_ceiling_aux_loss
        self.step_ceiling_mode = step_ceiling_mode
        self.step_ceiling_aux_loss_weight = step_ceiling_aux_loss_weight
        self.step_ceiling_quad_weight = step_ceiling_quad_weight
        self.step_ceiling_lin_weight = step_ceiling_lin_weight
        self.goal_anchored = goal_anchored

        self.phi_hyp = self.psi_hyp = None

        if use_hyperbolic and hyperbolic_depth > 0:
            assert exists(hyperbolic_dim), 'hyperbolic_dim is required when hyperbolic_depth > 0'
            self.phi_hyp = HyperboloidHead(hyperbolic_dim, curvature = self.hyperbolic_curvature, depth = hyperbolic_depth)
            self.psi_hyp = HyperboloidHead(hyperbolic_dim, curvature = self.hyperbolic_curvature, depth = hyperbolic_depth)

        self.has_rotation = has_rotation
        self.rotation_param = Parameter(torch.zeros(rotation_dim, rotation_dim)) if has_rotation else None
        self.register_buffer('eye', torch.eye(rotation_dim) if has_rotation else None, persistent = False)

        self.has_lorentz = has_lorentz
        self.lorentz_isometry = (
            LorentzIsometry(lorentz_dim, mode = lorentz_mode, max_boost = lorentz_max_boost)
            if has_lorentz else None
        )

    @property
    def rotation(self):
        return cayley_rotation(self.rotation_param, self.eye)

    @property
    def lorentz(self):
        return self.lorentz_isometry

    def prepare_state(self, embeds):
        if self.use_hyperbolic:
            return self.phi_hyp(embeds) if exists(self.phi_hyp) else hyperboloid_expmap_0(embeds, curvature = self.hyperbolic_curvature)

        return l2norm(embeds) if self.l2norm_embed else embeds

    def prepare_goal(self, embeds):
        if self.use_hyperbolic:
            h = self.psi_hyp(embeds) if exists(self.psi_hyp) else hyperboloid_expmap_0(embeds, curvature = self.hyperbolic_curvature)

            if self.has_lorentz:
                assert h.shape[-1] == self.lorentz_isometry.dim + 1, f'lorentz dim {self.lorentz_isometry.dim} must match spatial embed dim {h.shape[-1] - 1}'
                h = self.lorentz_isometry(h, curvature = self.hyperbolic_curvature)

            return h

        if self.l2norm_embed:
            embeds = l2norm(embeds)

        if self.has_rotation and not self.use_euclidean:
            assert embeds.shape[-1] == self.rotation_param.shape[0], f'rotation dim {self.rotation_param.shape[0]} must match embed dim {embeds.shape[-1]}'
            embeds = einsum(self.rotation, embeds, 'i j, ... j -> ... i')  # rotate goal

        return embeds

    def prepare_embeddings(self, embeds1, embeds2):
        return self.prepare_state(embeds1), self.prepare_goal(embeds2)

    def calc_distance(self, embeds1, embeds2, *, distance_type: str | None = None, all_pairs = False):
        distance_type = resolve_distance_type(
            distance_type,
            use_euclidean = self.use_euclidean,
            use_hyperbolic = self.use_hyperbolic,
            l2norm_embed = self.l2norm_embed
        )

        return calc_distance(
            embeds1,
            embeds2,
            distance_type = distance_type,
            hyperbolic_curvature = self.hyperbolic_curvature,
            all_pairs = all_pairs
        )

    def calc_similarity(self, embeds1, embeds2, *, all_pairs = True, goal_anchor_embeds = None):
        sim = calc_similarity(
            embeds1,
            embeds2,
            use_euclidean = self.use_euclidean,
            use_hyperbolic = self.use_hyperbolic,
            hyperbolic_curvature = self.hyperbolic_curvature,
            hyperbolic_energy = self.hyperbolic_energy,
            all_pairs = all_pairs
        )

        if self.goal_anchored:
            anchor_ref = default(goal_anchor_embeds, embeds2)
            self_sim = calc_similarity(
                anchor_ref,
                embeds2,
                use_euclidean = self.use_euclidean,
                use_hyperbolic = self.use_hyperbolic,
                hyperbolic_curvature = self.hyperbolic_curvature,
                hyperbolic_energy = self.hyperbolic_energy,
                all_pairs = False
            )
            sim = sim - (rearrange(self_sim, '... j -> ... 1 j') if all_pairs else self_sim)

        return sim

    def calc_temporal_loss(self, embeds1, embeds2, delta_times, raw_discount, goal_states):
        if not self.accepts_temporal_targets:
            return embeds1.new_zeros(())

        assert exists(delta_times) and exists(raw_discount)

        dist = self.calc_distance(embeds1, embeds2, distance_type = self.temporal_distance_type, all_pairs = True)
        max_distance = dict(
            euclidean = 2. if self.l2norm_embed else None,
            chord = 2.,
            squared_chord = 4.,
            hyperbolic = None
        )[self.temporal_distance_type]

        return calc_temporal_distance_loss(
            dist,
            delta_times,
            raw_discount,
            goal_states = goal_states,
            time_weight = self.time_weight,
            sep_weight = self.sep_weight,
            goal_eps = self.goal_eps,
            max_distance = max_distance
        )

    def calc_step_ceiling_loss(
        self,
        embeds1,
        embeds2,
        step_embeds1 = None,
        step_embeds2 = None,
        step_cost: float | Tensor = 1.,
        bellman_goals = None
    ):
        if not self.step_ceiling_aux_loss or self.step_ceiling_aux_loss_weight <= 0.:
            return embeds1.new_zeros(())

        assert exists(step_embeds1) == exists(step_embeds2), 'step_embeds1 and step_embeds2 must both be provided or both be None'

        if self.step_ceiling_mode == 'bellman':
            h_u = self.prepare_state(step_embeds1) if exists(step_embeds1) else embeds1
            h_v = self.prepare_state(step_embeds2) if exists(step_embeds2) else embeds2
            h_g = self.prepare_goal(bellman_goals) if exists(bellman_goals) else embeds2
            sim_kwargs = dict(
                use_euclidean = self.use_euclidean,
                use_hyperbolic = self.use_hyperbolic,
                hyperbolic_curvature = self.hyperbolic_curvature,
                hyperbolic_energy = self.hyperbolic_energy,
                all_pairs = True
            )
            d_cur = -calc_similarity(h_u, h_g, **sim_kwargs)
            d_nxt = -calc_similarity(h_v, h_g, **sim_kwargs)

            return self.step_ceiling_aux_loss_weight * bellman_step_ceiling_loss(
                d_cur,
                d_nxt,
                step_cost = step_cost,
                quad_weight = self.step_ceiling_quad_weight,
                lin_weight = self.step_ceiling_lin_weight
            )

        if exists(step_embeds1):
            h1, h2 = self.prepare_embeddings(step_embeds1, step_embeds2)
        else:
            h1, h2 = embeds1, embeds2

        dist = self.calc_distance(h1, h2, all_pairs = False)

        return self.step_ceiling_aux_loss_weight * step_ceiling_loss(
            dist,
            step_cost = step_cost,
            quad_weight = self.step_ceiling_quad_weight,
            lin_weight = self.step_ceiling_lin_weight
        )

class ContrastiveLearning(BaseContrastiveLearning):
    def __init__(
        self,
        l2norm_embed: bool | None = None,
        learned_temp = False,
        symmetric = True,
        lse_reg_weight = 0.,
        scale: float | None = None,
        infonce_pos_weight: float = 1.,
        multi_temps: tuple[float, ...] | None = None,
        multi_temp_weights: tuple[float, ...] | None = None,
        **kwargs
    ):
        use_hyperbolic = kwargs.get('use_hyperbolic', False)
        l2norm_embed = default(l2norm_embed, not use_hyperbolic)
        scale = default(scale, 1. if use_hyperbolic else 10.)

        super().__init__(l2norm_embed = l2norm_embed, **kwargs)

        has_lse_reg = lse_reg_weight > 0.

        is_zero_diag_metric = (self.use_hyperbolic and self.hyperbolic_energy == 'geodesic') or self.use_euclidean

        assert learned_temp or scale > 0.
        assert lse_reg_weight >= 0.
        assert not (symmetric and has_lse_reg and not self.use_hyperbolic), 'lse_reg_weight requires symmetric = False'
        assert not (l2norm_embed and has_lse_reg), 'lse_reg_weight cannot be enabled with l2norm_embed'
        assert infonce_pos_weight >= 0., 'infonce_pos_weight must be non-negative'
        assert not (infonce_pos_weight == 0. and not self.step_ceiling_aux_loss), 'infonce_pos_weight == 0 requires step_ceiling_aux_loss = True'
        assert not (infonce_pos_weight == 0. and not is_zero_diag_metric and not self.goal_anchored), 'infonce_pos_weight == 0 with non-metric / dot-product energy requires goal_anchored = True to prevent gauge drift'

        if exists(multi_temps):
            _resolve_temps_and_weights(multi_temps, multi_temp_weights)

        self.symmetric = symmetric
        self.has_lse_reg = has_lse_reg
        self.lse_reg_weight = lse_reg_weight
        self.scale_value = scale
        self.learned_log_temp = Parameter(tensor(1.)) if learned_temp else None
        self.infonce_pos_weight = infonce_pos_weight
        self.multi_temps = multi_temps
        self.multi_temp_weights = multi_temp_weights

    @property
    def scale(self):
        return self.learned_log_temp.exp() if exists(self.learned_log_temp) else self.scale_value

    def forward(
        self,
        embeds1,
        embeds2,
        return_contrastive_score = False,
        delta_times = None,
        raw_discount = None,
        goal_states = None,
        survival_mass = None,
        step_embeds1 = None,
        step_embeds2 = None,
        step_cost: float | Tensor = 1.,
        goal_anchor_embeds = None,
        bellman_goals = None
    ):
        embeds1, embeds2 = self.prepare_embeddings(embeds1, embeds2)
        anchor_h = self.prepare_state(goal_anchor_embeds) if exists(goal_anchor_embeds) else None

        if return_contrastive_score:
            return self.calc_similarity(embeds1, embeds2, all_pairs = False, goal_anchor_embeds = anchor_h) * self.scale

        if exists(self.multi_temps):
            dist_mat = (
                -self.calc_similarity(embeds1, embeds2, all_pairs = True, goal_anchor_embeds = anchor_h)
                if (self.goal_anchored or self.use_hyperbolic or self.use_euclidean)
                else self.calc_distance(embeds1, embeds2, all_pairs = True)
            )
            loss = multi_temp_infonce_loss(
                dist_mat,
                temps = self.multi_temps,
                weights = self.multi_temp_weights,
                pos_weight = self.infonce_pos_weight,
                symmetric = self.symmetric
            )
        else:
            sim = self.calc_similarity(embeds1, embeds2, all_pairs = True, goal_anchor_embeds = anchor_h) * self.scale
            mass = squeeze_last_if_singleton(survival_mass).to(sim.dtype) if exists(survival_mass) else None

            def nce(logits):
                lse = logits.logsumexp(dim = -1)
                row = lse - self.infonce_pos_weight * logits.diagonal() if self.infonce_pos_weight > 0. else lse
                return (row * mass).mean() if exists(mass) else row.mean()

            loss = nce(sim)

            if self.symmetric:
                loss = (loss + nce(rearrange(sim[:, :sim.shape[0]], 'i j -> j i'))) * 0.5

            if self.has_lse_reg:
                loss = loss + self.lse_reg_weight * sim.logsumexp(dim = -1).square().mean()

        loss = loss + self.calc_step_ceiling_loss(
            embeds1,
            embeds2,
            step_embeds1,
            step_embeds2,
            step_cost = step_cost,
            bellman_goals = bellman_goals
        )

        return loss + self.calc_temporal_loss(embeds1, embeds2, delta_times, raw_discount, goal_states)

class SigmoidContrastiveLearning(BaseContrastiveLearning):
    def __init__(
        self,
        bias = 0.,
        l2norm_embed = False,
        learned_scale = False,
        **kwargs
    ):
        super().__init__(l2norm_embed = l2norm_embed, **kwargs)

        self.bias = bias
        self.learned_log_scale = Parameter(tensor(1.)) if learned_scale else None  # starts at ~2.7

    @property
    def scale(self):
        return self.learned_log_scale.exp() if exists(self.learned_log_scale) else 1.

    def forward(
        self,
        embeds1,
        embeds2,
        return_contrastive_score = False,
        delta_times = None,
        raw_discount = None,
        goal_states = None,
        survival_mass = None,
        step_embeds1 = None,
        step_embeds2 = None,
        step_cost: float | Tensor = 1.,
        goal_anchor_embeds = None,
        bellman_goals = None
    ):
        embeds1, embeds2 = self.prepare_embeddings(embeds1, embeds2)
        anchor_h = self.prepare_state(goal_anchor_embeds) if exists(goal_anchor_embeds) else None

        sim = self.calc_similarity(embeds1, embeds2, all_pairs = not return_contrastive_score, goal_anchor_embeds = anchor_h) * self.scale + self.bias

        if return_contrastive_score:
            return sim

        batch = sim.shape[0]
        labels = torch.eye(batch, device = sim.device, dtype = sim.dtype)
        per_row = F.binary_cross_entropy_with_logits(sim, labels, reduction = 'none').mean(dim = -1)

        if exists(survival_mass):
            per_row = per_row * squeeze_last_if_singleton(survival_mass).to(sim.dtype)

        loss = per_row.mean() + self.calc_step_ceiling_loss(
            embeds1,
            embeds2,
            step_embeds1,
            step_embeds2,
            step_cost = step_cost,
            bellman_goals = bellman_goals
        )

        return loss + self.calc_temporal_loss(embeds1, embeds2, delta_times, raw_discount, goal_states)

# compatibility alias - temporal regularization lives on the sigmoid critic

class TemporalDistanceLearning(SigmoidContrastiveLearning):
    def __init__(
        self,
        time_weight = 1.,
        sep_weight = 1.,
        goal_eps = 0.25,
        **kwargs
    ):
        kwargs.setdefault('use_euclidean', True)
        kwargs.setdefault('l2norm_embed', False)

        super().__init__(
            time_weight = time_weight,
            sep_weight = sep_weight,
            goal_eps = goal_eps,
            **kwargs
        )

# contrastive wrapper module

class ContrastiveWrapper(Module):
    def __init__(
        self,
        encoder: Module,
        contrastive_learn: Module,
        future_encoder: Module | None = None,
        state_decoder: Module | None = None,
        state_decoder_weight = 1.,
        survival_encoder: Module | None = None,
        survival_loss_weight = 1.
    ):
        super().__init__()

        self.encode = encoder
        self.encode_future = default(future_encoder, encoder)

        self.state_decoder = state_decoder
        self.state_decoder_weight = state_decoder_weight

        self.survival_encoder = survival_encoder
        self.survival_loss_weight = survival_loss_weight

        self.contrastive_learn = contrastive_learn
        self.all_gather = AllGather()

    @property
    def scale(self):
        return self.contrastive_learn.scale

    def distance_pairs(self, past, future, distance_type: str | None = None):
        cl = self.contrastive_learn
        past_embeds, future_embeds = cl.prepare_embeddings(self.encode(past), self.encode_future(future))
        return cl.calc_distance(past_embeds, future_embeds, distance_type = distance_type)

    def forward(
        self,
        past,                  # (b d)
        future,                # (b d)
        past_action = None,    # (b na)
        discount = None,       # (b 1)
        delta_times = None,    # (b 1)
        raw_discount = None,   # (b 1)
        extra_negatives = None,# (b d)
        survival_mass = None,  # (b)
        survival_target = None,# (b)
        survival_weight = None,# (b)
        step_past = None,      # (e d)
        step_next = None,      # (e d)
        step_cost: float | Tensor = 1.
    ):
        if exists(extra_negatives):
            future = safe_cat((future, extra_negatives), dim = 0)

        has_past_cond = exists(past_action) or exists(discount)

        if exists(past_action):
            if past_action.ndim > 2:
                past_action = rearrange(past_action, 'b c ... -> b (c ...)')

            past = cat((past, past_action), dim = -1)

        if exists(discount):
            past = cat((past, discount), dim = -1)

        encoded_past = self.encode(past)
        encoded_future = self.encode_future(future)

        # auxiliary reconstruction, so waypoint embeddings can be decoded for visualization

        decoder_loss = encoded_future.new_zeros(())

        if exists(self.state_decoder):
            future_embed = l2norm(encoded_future) if self.contrastive_learn.l2norm_embed else encoded_future
            decoded_future = self.state_decoder(future_embed)
            decoder_loss = F.mse_loss(decoded_future, future) * self.state_decoder_weight

        # optional Safe-CRL survival predictor Z_psi(s, a) - Li et al. 2026

        survival_loss = (
            survival_bce_loss(self.survival_encoder(past), survival_target, weight = survival_weight) * self.survival_loss_weight
            if exists(self.survival_encoder) and exists(survival_target) else 0.
        )

        is_base_cl = isinstance(self.contrastive_learn, BaseContrastiveLearning)

        goal_anchor_embeds = None
        if is_base_cl and self.contrastive_learn.goal_anchored and not has_past_cond:
            goal_anchor_embeds = encoded_future if self.encode is self.encode_future else self.encode(future)

        step_embeds1 = step_embeds2 = None
        if exists(step_past):
            assert exists(step_next), 'step_past and step_next must both be provided'
            step_embeds1 = self.encode(step_past)
            use_state_next = is_base_cl and self.contrastive_learn.step_ceiling_mode == 'bellman'
            step_embeds2 = self.encode(step_next) if use_state_next else self.encode_future(step_next)

        if is_distributed():
            encoded_past, _ = self.all_gather(encoded_past)
            encoded_future, _ = self.all_gather(encoded_future)
            if exists(goal_anchor_embeds):
                goal_anchor_embeds, _ = self.all_gather(goal_anchor_embeds)
            if exists(survival_mass):
                survival_mass, _ = self.all_gather(survival_mass)

        has_temporal_targets = is_base_cl and self.contrastive_learn.accepts_temporal_targets
        cl_kwargs = dict(survival_mass = survival_mass) if exists(survival_mass) else dict()

        if exists(goal_anchor_embeds):
            cl_kwargs['goal_anchor_embeds'] = goal_anchor_embeds

        if exists(step_embeds1):
            cl_kwargs.update(step_embeds1 = step_embeds1, step_embeds2 = step_embeds2, step_cost = step_cost)

        if has_temporal_targets:
            cl_kwargs.update(
                delta_times = delta_times,
                raw_discount = raw_discount,
                goal_states = future
            )

        loss = self.contrastive_learn(encoded_past, encoded_future, **cl_kwargs)

        return loss + decoder_loss + survival_loss

# contrastive distance reward -> [0, reward_scale]: non-terminal (1 - discount) * r, success full reward

class ContrastiveRewardOutput(NamedTuple):
    rewards: Tensor
    step_rewards: Tensor
    distances: Tensor

def contrastive_distance_rewards(
    contrastive: Module,
    next_states: Tensor,
    goals: Tensor,
    *,
    success: Tensor | None = None,
    discount = 0.99,
    distance_scale = 2.,
    reward_scale = 1.,
    distance_type: str | None = None,
    **distance_kwargs
) -> ContrastiveRewardOutput:
    distances = contrastive.distance_pairs(next_states, goals, distance_type = distance_type, **distance_kwargs)
    step_rewards = torch.exp(-distances * distance_scale) * reward_scale
    rewards = step_rewards * (1. - discount)

    if exists(success):
        rewards = torch.where(success.bool(), torch.full_like(rewards, reward_scale), rewards)

    return ContrastiveRewardOutput(rewards, step_rewards, distances)

def split_state_action(x, dim_state: int, dim_action: int):
    state = x[..., :dim_state]
    action = x[..., dim_state:(dim_state + dim_action)]
    extra = x[..., (dim_state + dim_action):]

    if extra.shape[-1] > 0:
        state = cat((state, extra), dim = -1)

    return state, action

class FactorizedActionEncoder(Module):
    # FaStR CP feature only: psi(s, a) = phi_s(s) * phi_a(a) - Wu & Li 2026, arXiv:2607.13498
    # paper also uses beta-conditioned m(s'), RP-NCE, and an RFF/TD3 critic
    def __init__(
        self,
        state_encoder: Module,
        action_encoder: Module,
        dim_state: int,
        dim_action: int,
        dim_embed: int | None = None,
        norm: str = 'none'
    ):
        super().__init__()

        assert norm in ('none', 'layernorm', 'l2')

        self.state_encoder = state_encoder
        self.action_encoder = action_encoder
        self.dim_state = dim_state
        self.dim_action = dim_action
        self.norm = norm

        if norm == 'layernorm':
            assert exists(dim_embed)
            self.state_norm = nn.LayerNorm(dim_embed)
            self.action_norm = nn.LayerNorm(dim_embed)
        else:
            self.state_norm = self.action_norm = None

    def forward(self, x):
        state, action = split_state_action(x, self.dim_state, self.dim_action)

        phi_s = self.state_encoder(state)
        phi_a = self.action_encoder(action)

        if self.norm == 'layernorm':
            phi_s, phi_a = self.state_norm(phi_s), self.action_norm(phi_a)
        elif self.norm == 'l2':
            phi_s, phi_a = map(l2norm, (phi_s, phi_a))

        return phi_s * phi_a

class TuckerActionEncoder(Module):
    # full Tucker score: vec(phi_s(s) phi_a(a)^T) . vec(M(s'))
    def __init__(
        self,
        state_encoder: Module,
        action_encoder: Module,
        dim_state: int,
        dim_action: int
    ):
        super().__init__()

        self.state_encoder = state_encoder
        self.action_encoder = action_encoder
        self.dim_state = dim_state
        self.dim_action = dim_action

    def forward(self, x):
        state, action = split_state_action(x, self.dim_state, self.dim_action)

        phi_s = self.state_encoder(state)
        phi_a = self.action_encoder(action)

        outer = einsum(phi_s, phi_a, '... i, ... j -> ... i j')
        return rearrange(outer, '... i j -> ... (i j)')

class BlockDiagonalTuckerActionEncoder(Module):
    # block-diagonal Tucker: CP within groups, cross-terms across groups
    # block_size 1 -> CP, block_size dim_embed -> full Tucker
    def __init__(
        self,
        state_encoder: Module,
        action_encoder: Module,
        dim_state: int,
        dim_action: int,
        block_size: int,
        dim_embed: int | None = None
    ):
        super().__init__()

        assert block_size >= 1
        assert not exists(dim_embed) or divisible_by(dim_embed, block_size)

        self.state_encoder = state_encoder
        self.action_encoder = action_encoder
        self.dim_state = dim_state
        self.dim_action = dim_action
        self.block_size = block_size
        self.dim_embed = dim_embed

    @property
    def output_dim(self):
        if not exists(self.dim_embed):
            return None

        return self.dim_embed * self.block_size

    def forward(self, x):
        state, action = split_state_action(x, self.dim_state, self.dim_action)

        block_size = self.block_size
        phi_s = rearrange(self.state_encoder(state), '... (g i) -> ... g i', i = block_size)
        phi_a = rearrange(self.action_encoder(action), '... (g i) -> ... g i', i = block_size)

        outer = einsum(phi_s, phi_a, '... g i, ... g j -> ... g i j')
        return rearrange(outer, '... g i j -> ... (g i j)')

class FiLMStateActionEncoder(Module):
    # action FiLM-modulates hidden state features, optionally gates the final feature
    def __init__(
        self,
        state_encoder: Module,
        action_encoder: Module,
        dim_state: int,
        dim_action: int,
        gate_encoder: Module | None = None
    ):
        super().__init__()

        self.state_encoder = state_encoder
        self.action_encoder = action_encoder
        self.gate_encoder = gate_encoder
        self.dim_state = dim_state
        self.dim_action = dim_action

    def forward(self, x):
        state, action = split_state_action(x, self.dim_state, self.dim_action)

        cond = self.action_encoder(action)
        hidden = self.state_encoder(state, cond = cond)

        if not exists(self.gate_encoder):
            return hidden

        return hidden * self.gate_encoder(action)

class ActionContrastiveWrapper(ContrastiveWrapper):
    def __init__(
        self,
        encoder: Module,
        contrastive_learn: Module,
        action_dim: int,
        future_encoder: Module | None = None,
        discrete_action = False,
        action_dropout_prob = 0.,
        **kwargs
    ):
        super().__init__(encoder, contrastive_learn, future_encoder = future_encoder, **kwargs)

        self.action_dim = action_dim
        self.discrete_action = discrete_action
        self.action_dropout_prob = action_dropout_prob
        self.register_buffer('null_action', torch.zeros(action_dim))

    def action_feat(self, action):
        if self.discrete_action:
            return F.one_hot(action.long(), self.action_dim).float()

        return action.float()

    def null_feat(self, batch, feat_dim = None, device = None):
        null = self.null_action.to(device or self.null_action.device)

        if exists(feat_dim) and null.numel() != feat_dim:
            assert divisible_by(feat_dim, null.numel()), 'action feature size must be a multiple of the null action size'
            null = null.repeat(feat_dim // null.numel())

        return null.expand(batch, -1)

    def dropout_action(self, action_feat):
        if not self.training or self.action_dropout_prob <= 0.:
            return action_feat

        mask = torch.rand(action_feat.shape[0], device = action_feat.device) < self.action_dropout_prob
        null = self.null_feat(action_feat.shape[0], action_feat.shape[-1], action_feat.device)
        return torch.where(rearrange(mask, 'b -> b 1'), null, action_feat)

    def flat_action_feat(self, action):
        feat = self.action_feat(action)
        return rearrange(feat, 'b ... -> b (...)') if feat.ndim > 2 else feat

    def null_action_feat(self, actions):
        action_feat = self.flat_action_feat(actions)
        return self.null_feat(action_feat.shape[0], action_feat.shape[-1], action_feat.device)

    def forward(self, past, future, past_action = None, **kwargs):
        if exists(past_action):
            action_feat = self.dropout_action(self.flat_action_feat(past_action))
        else:
            action_feat = self.null_feat(past.shape[0], device = past.device)

        return super().forward(past, future, past_action = action_feat, **kwargs)

    def distance_pairs(self, past, future, distance_type = None, past_action = None, past_action_feat = None):
        if exists(past_action_feat):
            action_feat = past_action_feat
        elif exists(past_action):
            action_feat = self.flat_action_feat(past_action)
        else:
            action_feat = self.null_feat(past.shape[0], device = past.device)

        past = cat((past, action_feat), dim = -1)
        return super().distance_pairs(past, future, distance_type = distance_type)

# contrastive RL trainer

class ContrastiveRLTrainer(Module):
    def __init__(
        self,
        encoder: Module,
        future_encoder: Module | None = None,
        batch_size = 256,
        repetition_factor = 2,
        learning_rate = 3e-4,
        weight_decay = 0.,
        max_grad_norm = 0.5,
        discount: float | tuple[float, ...] | list[float] = 0.99,
        goal_discount: float | tuple[float, ...] | list[float] | None = None,
        discount_condition = False,
        discount_transform: Callable = identity,
        condition_on_discount = None,
        action_chunk_size = 1,   # action sequences as representations - https://arxiv.org/abs/2608.30640
        action_dim: int | None = None,
        discrete_action = False,
        action_dropout_prob = 0.,
        contrastive_learn: Module | None = None,
        adam_kwargs: dict = dict(),
        accelerate_kwargs: dict = dict(),
        cpu = False,
        state_to_goal_fn: Callable = identity,
        state_to_critic_state_fn: Callable = identity,
        state_decoder: Module | None = None,
        state_decoder_weight = 1.,
        survival_encoder: Module | None = None,
        survival_loss_weight = 1.,
        mass_weighted_infonce = False,   # optional MW-InfoNCE row weighting (Li et al. 2026, eq. 15)
        censor_truncated = True,
        monte_carlo_survival = False
    ):
        super().__init__()

        assert batch_size >= 1
        assert repetition_factor >= 1
        assert action_chunk_size >= 1
        assert survival_loss_weight >= 0.

        self.state_to_goal_fn = state_to_goal_fn
        self.state_to_critic_state_fn = state_to_critic_state_fn
        self.mass_weighted_infonce = mass_weighted_infonce
        self.censor_truncated = censor_truncated
        self.monte_carlo_survival = monte_carlo_survival

        self.accelerator = Accelerator(cpu = cpu, **accelerate_kwargs)

        if not exists(contrastive_learn):
            contrastive_learn = ContrastiveLearning()

        wrapper_klass = ActionContrastiveWrapper if exists(action_dim) else ContrastiveWrapper

        wrapper_kwargs = dict(
            encoder = encoder,
            future_encoder = future_encoder,
            contrastive_learn = contrastive_learn,
            state_decoder = state_decoder,
            state_decoder_weight = state_decoder_weight,
            survival_encoder = survival_encoder,
            survival_loss_weight = survival_loss_weight
        )

        if exists(action_dim):
            wrapper_kwargs.update(
                action_dim = action_dim,
                discrete_action = discrete_action,
                action_dropout_prob = action_dropout_prob
            )

        contrast_wrapper = wrapper_klass(**wrapper_kwargs)

        assert divisible_by(batch_size, repetition_factor)
        self.batch_size = batch_size // repetition_factor   # effective batch size is smaller and then repeated
        self.repetition_factor = repetition_factor          # the in-trajectory repetition factor - basically having the network learn to distinguish negative features from within the same trajectory
        self.max_grad_norm = max_grad_norm
        self.discount = discount
        self.goal_discount = default(goal_discount, discount)
        self.discount_condition = default(condition_on_discount, discount_condition)
        self.discount_transform = discount_transform
        self.action_chunk_size = action_chunk_size

        optimizer = AdamW(contrast_wrapper.parameters(), lr = learning_rate, weight_decay = weight_decay, **adam_kwargs)

        (
            self.contrast_wrapper,
            self.optimizer,
        ) = self.accelerator.prepare(
            contrast_wrapper,
            optimizer,
        )

    @property
    def unwrapped_contrast_wrapper(self):
        return self.accelerator.unwrap_model(self.contrast_wrapper)

    @property
    def scale(self):
        return self.unwrapped_contrast_wrapper.scale

    @property
    def use_sigmoid(self):
        return isinstance(self.unwrapped_contrast_wrapper.contrastive_learn, SigmoidContrastiveLearning)

    @property
    def sigmoid_bias(self):
        if not self.use_sigmoid:
            return 0.

        return self.unwrapped_contrast_wrapper.contrastive_learn.bias

    @property
    def device(self):
        return self.accelerator.device

    def print(self, *args, **kwargs):
        self.accelerator.print(*args, **kwargs)

    def forward(
        self,
        trajectories,       # (n t d)
        num_train_steps,
        *,
        lens = None,        # (n)
        actions = None,     # (n t na)
        goal_state = None,  # (n t dg)
        survived = None,    # (n) bool: episode survived (info['success'] or truncated)
        failed = None,      # (n) bool: episode ended in catastrophic failure (terminated and not info['success'])
        terminated = None,  # (n) bool: gymnasium terminated flag (paired with optional `success`)
        truncated = None,   # (n) bool: gymnasium truncated flag (right-censored time limit)
        success = None,     # (n) bool: gymnasium info['success'] flag
        pbar = None
    ):
        traj_var_lens = exists(lens)

        max_traj_len = trajectories.shape[1]

        assert max_traj_len >= 2
        assert not exists(lens) or (lens >= 2).all()

        # resolve episode catastrophic failure signal from gymnasium flags if provided

        ep_failed = resolve_episode_failed(survived = survived, failed = failed, terminated = terminated, success = success)
        ep_truncated = torch.as_tensor(truncated, dtype = torch.bool) if exists(truncated) else None

        # dataset and dataloader

        all_data = dict(
            states = trajectories,
            lens = lens,
            actions = actions,
            goal_states = goal_state,
            failed = ep_failed,
            truncated = ep_truncated
        )

        keys = list(all_data.keys())
        values = list(all_data.values())

        values_exist, inverse_compact = compact_with_inverse(values)

        dataset = TensorDataset(*values_exist)
        dataloader = DataLoader(dataset, batch_size = self.batch_size, shuffle = True, drop_last = False)

        # prepare

        dataloader = self.accelerator.prepare(dataloader)

        iter_dataloader = cycle(dataloader)

        # training steps

        loss_item = 0.
        pbar_instance = make_pbar(num_train_steps, pbar, self.accelerator.is_main_process)

        for _ in pbar_instance:

            data = next(iter_dataloader)

            data_dict = dict(zip(keys, inverse_compact(data)))

            trajs = data_dict['states']

            trajs = repeat(trajs, 'b ... -> (b r) ...', r = self.repetition_factor)

            # handle goal

            goal = trajs

            if exists(data_dict['goal_states']):
                goal = data_dict['goal_states']
                goal = repeat(goal, 'b ... -> (b r) ...', r = self.repetition_factor)

            # handle trajectory lens

            if exists(data_dict['lens']):
                traj_lens = data_dict['lens']
                traj_lens = repeat(traj_lens, 'b ... -> (b r) ...', r = self.repetition_factor)

            # batch arange for indexing out past future observations

            batch_size = trajs.shape[0]
            batch_arange = arange_from_tensor_dim(trajs, dim = 0)

            # get past times

            if traj_var_lens:
                past_times = torch.rand((batch_size, 1), device = self.device).mul(rearrange(traj_lens - 1, 'b -> b 1')).floor().long()
            else:
                past_times = torch.randint(0, max_traj_len - 1, (batch_size, 1), device = self.device)

            clamp_traj_len = (max_traj_len - 1) if not traj_var_lens else rearrange(traj_lens - 1, 'b -> b 1')

            # future times drawn from geometric distribution truncated to remaining length

            remainder_steps = clamp_traj_len - past_times

            discount = sample_discount(
                self.discount,
                batch_size,
                device = self.device
            )

            goal_discount = sample_discount(
                self.goal_discount,
                batch_size,
                device = self.device
            )

            # optional Safe-CRL survival mass and targets

            survival_mass = survival_target = survival_weight = None
            sample_rem = remainder_steps

            if exists(data_dict['failed']):
                batch_failed = repeat(data_dict['failed'], 'b -> (b r)', r = self.repetition_factor)
                batch_truncated = (
                    repeat(data_dict['truncated'], 'b -> (b r)', r = self.repetition_factor)
                    if exists(data_dict['truncated']) else None
                )

                surv = calc_survival_targets(
                    rearrange(remainder_steps, 'b 1 -> b'),
                    failed = batch_failed,
                    discount = rearrange(discount, 'b 1 -> b'),
                    truncated = batch_truncated,
                    monte_carlo = self.monte_carlo_survival,
                    censor_truncated = self.censor_truncated
                )
                survival_mass = surv.survival_mass if self.mass_weighted_infonce else None
                survival_target = surv.survival_target
                survival_weight = surv.survival_weight

                # exclude post-failure terminal state from positive future goals
                sample_rem = torch.where(
                    rearrange(batch_failed, 'b -> b 1'),
                    (remainder_steps - 1).clamp(min = 1),
                    remainder_steps
                )

            delta_times = sample_truncated_geometric(sample_rem, goal_discount)
            future_times = past_times + delta_times

            # pick out the past and future observations as positive pairs

            batch_arange = rearrange(batch_arange, '... -> ... 1')

            past_obs = trajs[batch_arange, past_times]
            future_obs = goal[batch_arange, future_times]

            past_obs, future_obs = tuple(rearrange(t, 'b 1 ... -> b ...') for t in (past_obs, future_obs))

            past_obs = self.state_to_critic_state_fn(past_obs)
            future_obs = self.state_to_goal_fn(future_obs)

            # handle maybe action

            past_action = None

            if exists(data_dict['actions']):
                batch_actions = data_dict['actions']
                batch_actions = repeat(batch_actions, 'b ... -> (b r) ...', r = self.repetition_factor)

                if self.action_chunk_size > 1:
                    # gather the action chunk starting at each past time, clamped to the trajectory end

                    max_action_idx = (batch_actions.shape[1] - 1) if not traj_var_lens else rearrange(traj_lens - 1, 'b -> b 1')
                    action_offsets = arange(self.action_chunk_size, device = self.device)
                    action_times = (past_times + action_offsets).clamp(max = max_action_idx)
                    past_action = batch_actions[batch_arange, action_times]
                else:
                    past_action = batch_actions[batch_arange, past_times]
                    past_action = rearrange(past_action, 'b 1 ... -> b ...')

            # contrastive learning

            discount_cond = self.discount_transform(discount) if self.discount_condition else None

            cl = self.unwrapped_contrast_wrapper.contrastive_learn
            use_step_ceiling = (
                isinstance(cl, BaseContrastiveLearning)
                and cl.step_ceiling_aux_loss
                and not exists(past_action)
                and not exists(discount_cond)
            )
            step_past = step_next = None
            if use_step_ceiling:
                next_obs = rearrange(trajs[batch_arange, past_times + 1], 'b 1 ... -> b ...')
                step_past = past_obs
                step_next = self.state_to_critic_state_fn(next_obs) if cl.step_ceiling_mode == 'bellman' else self.state_to_goal_fn(next_obs)

            loss = self.contrast_wrapper(
                past_obs,
                future_obs,
                past_action,
                discount = discount_cond,
                delta_times = delta_times,
                raw_discount = discount,
                survival_mass = survival_mass,
                survival_target = survival_target,
                survival_weight = survival_weight,
                step_past = step_past,
                step_next = step_next
            )

            loss_item = loss.item()

            pbar_instance.set_description(f'loss: {loss_item:.3f}')

            # backwards and optimizer step

            self.accelerator.backward(loss)

            if exists(self.max_grad_norm):
                self.accelerator.clip_grad_norm_(self.contrast_wrapper.parameters(), self.max_grad_norm)

            self.optimizer.step()
            self.optimizer.zero_grad()

        return loss_item

# training the actor

class ActorTrainer(Module):
    def __init__(
        self,
        actor: Module,
        encoder: Module,
        goal_encoder: Module,
        batch_size = 32,
        learning_rate = 3e-4,
        weight_decay = 0.,
        max_grad_norm = 0.5,
        discount: float | tuple[float, ...] | list[float] = 0.99,
        discount_condition = False,
        discount_transform: Callable = identity,
        condition_on_discount = None,
        adam_kwargs: dict = dict(),
        accelerate_kwargs: dict = dict(),
        softmax_actor_output = False,
        contrastive_learn: Module | None = None,
        cpu = False,
        action_entropy_loss_weight = 0.,
        state_to_goal_fn: Callable = identity,
        state_to_actor_state_fn: Callable = identity,
        state_to_critic_state_fn: Callable = identity,
        num_discrete_actions: int | None = None,
        normalize_q_values = True,
        target_goal_prob = 0.5,
        action_adapter = None,
        survival_encoder: Module | None = None,
        survival_penalty_weight = 1.,
        survival_head_weights = None,
        survival_head_tolerances = None,
        survival_eps = 1e-6,
        num_action_candidates = 0,
        candidate_noise_std = 0.35,
        candidate_uniform_frac = 0.25,
        candidate_temp = 2.,
        action_bounds = (-1., 1.)
    ):
        super().__init__()

        assert batch_size >= 1
        assert not exists(num_discrete_actions) or num_discrete_actions >= 1
        assert num_action_candidates >= 0
        assert not (num_action_candidates > 1 and exists(num_discrete_actions)), 'num_action_candidates is only used for continuous actions'
        assert candidate_noise_std >= 0.
        assert 0. <= candidate_uniform_frac <= 1.
        assert candidate_temp > 0.
        assert 0. <= target_goal_prob <= 1.
        assert action_entropy_loss_weight >= 0.
        assert survival_penalty_weight >= 0. and survival_eps > 0.

        has_action_entropy_loss = action_entropy_loss_weight > 0.

        self.num_discrete_actions = num_discrete_actions
        self.normalize_q_values = normalize_q_values
        self.target_goal_prob = target_goal_prob
        self.discount = discount
        self.discount_condition = default(condition_on_discount, discount_condition)
        self.discount_transform = discount_transform
        self.survival_encoder = survival_encoder
        self.survival_penalty_weight = survival_penalty_weight
        self.survival_head_weights = survival_head_weights
        self.survival_head_tolerances = survival_head_tolerances
        self.survival_eps = survival_eps
        self.num_action_candidates = num_action_candidates
        self.candidate_noise_std = candidate_noise_std
        self.candidate_uniform_frac = candidate_uniform_frac
        self.candidate_temp = candidate_temp
        self.action_bounds = action_bounds

        self.state_to_goal_fn = state_to_goal_fn
        self.state_to_actor_state_fn = state_to_actor_state_fn
        self.state_to_critic_state_fn = state_to_critic_state_fn

        self.accelerator = Accelerator(cpu = cpu, **accelerate_kwargs)

        self.max_grad_norm = max_grad_norm
        self.has_action_entropy_loss = has_action_entropy_loss
        self.action_entropy_loss_weight = action_entropy_loss_weight

        optimizer = AdamW(actor.parameters(), lr = learning_rate, weight_decay = weight_decay, **adam_kwargs)
        self.actor = actor

        self.softmax_actor_output = softmax_actor_output

        assert not (exists(action_adapter) and exists(num_discrete_actions)), 'action adapter is used in place of the discrete action branch'
        assert not (exists(action_adapter) and softmax_actor_output), 'action adapter is used in place of softmax_actor_output'

        self.action_adapter = action_adapter

        if not exists(contrastive_learn):
            contrastive_learn = ContrastiveLearning()

        self.contrastive_learn = contrastive_learn

        (
            self.actor,
            self.optimizer,
        ) = self.accelerator.prepare(
            actor,
            optimizer
        )

        self.batch_size = batch_size

        self.goal_encoder = goal_encoder
        self.encoder = encoder

    @property
    def device(self):
        return self.accelerator.device

    def print(self, *args, **kwargs):
        self.accelerator.print(*args, **kwargs)

    def forward(
        self,
        trajectories,
        num_train_steps,
        *,
        lens = None,
        sample_fn = None,
        entropy_fn = None,
        pbar = None,
        target_goals = None,
        discount = None
    ):
        device = self.device

        has_train_steps = num_train_steps > 0

        if not has_train_steps:
            return 0.

        # action adapter handles the mapping from raw actor outputs to what the critic consumes

        if exists(self.action_adapter):
            sample_fn = default(sample_fn, self.action_adapter.to_critic)
            entropy_fn = default(entropy_fn, self.action_adapter.entropy)

        # setup frozen copies of critic models

        goal_encoder = freeze_copy(self.goal_encoder, device)
        encoder = freeze_copy(self.encoder, device)
        contrastive_learn = freeze_copy(self.contrastive_learn, device) if isinstance(self.contrastive_learn, Module) else self.contrastive_learn
        survival_encoder = freeze_copy(self.survival_encoder, device) if exists(self.survival_encoder) and self.survival_penalty_weight > 0. else None

        if exists(target_goals):
            if not is_tensor(target_goals):
                target_goals = tensor(target_goals, device = device, dtype = torch.float32)
            else:
                target_goals = target_goals.to(device)

            if target_goals.ndim == 1:
                target_goals = rearrange(target_goals, 'd -> 1 d')

            num_target_goals = target_goals.shape[0]

        if not is_tensor(trajectories):
            trajectories = from_numpy(trajectories)

        if exists(lens):
            lens = tensor(lens) if not is_tensor(lens) else lens
            traj_len = trajectories.shape[-2]
            mask = lens_to_mask(lens, max_len = traj_len)
            states = trajectories[mask]
        else:
            states = rearrange(trajectories, '... d -> (...) d')

        dataset = TensorDataset(states)
        dataloader = DataLoader(dataset, batch_size = self.batch_size, shuffle = True)
        goal_dataloader = DataLoader(dataset, batch_size = self.batch_size, shuffle = True)

        dataloader, goal_dataloader = self.accelerator.prepare(dataloader, goal_dataloader)

        iter_dataloader = cycle(dataloader)
        iter_goal_dataloader = cycle(goal_dataloader)

        # score (b, d) state-action pairs and (b, k, d) action candidate sets

        def score_actions(state_in, action_in, goal_embed, discount_in = None):
            critic_in = safe_cat((state_in, action_in, discount_in), dim = -1)
            scores = contrastive_learn(encoder(critic_in), goal_embed, return_contrastive_score = True)

            if exists(survival_encoder):
                surv_logits = squeeze_last_if_singleton(survival_encoder(critic_in))
                surv_prob = surv_logits.sigmoid()
                is_multi = surv_prob.ndim > scores.ndim
                pen = multi_survival_distance_penalty(
                    surv_prob,
                    head_weights = self.survival_head_weights,
                    head_tolerances = self.survival_head_tolerances,
                    eps = self.survival_eps,
                    multi_head = is_multi
                )
                scores = scores - self.survival_penalty_weight * pen

            return scores

        def score_candidates(state_in, candidates, goal_embed, discount_in = None):
            num_candidates = candidates.shape[1]

            flat_state = repeat(state_in, 'b ... -> (b k) ...', k = num_candidates)
            flat_actions = rearrange(candidates, 'b k ... -> (b k) ...')
            flat_goal = repeat(goal_embed, 'b ... -> (b k) ...', k = num_candidates)
            flat_discount = repeat(discount_in, 'b ... -> (b k) ...', k = num_candidates) if exists(discount_in) else None

            scores = score_actions(flat_state, flat_actions, flat_goal, flat_discount)
            scores = rearrange(scores, '(b k) -> b k', k = num_candidates)

            if self.normalize_q_values:
                scores = z_score(scores, dim = -1)

            return scores

        # training loop

        self.actor.train()
        pbar_instance = make_pbar(num_train_steps, pbar, self.accelerator.is_main_process)

        for _ in pbar_instance:

            (state,) = next(iter_dataloader)
            (goal,) = next(iter_goal_dataloader)

            batch = state.shape[0]

            if exists(target_goals):
                rand_indices = torch.randint(0, num_target_goals, (batch,), device = device)
                batch_target_goals = target_goals[rand_indices]
                mix_mask = rearrange(torch.rand(batch, device = device) < self.target_goal_prob, 'b -> b 1')
                goal = torch.where(mix_mask, batch_target_goals, goal)

            # maybe discount conditioning

            batch_discount = None
            if self.discount_condition:
                raw_discount = sample_discount(default(discount, self.discount), batch, device = device)
                if raw_discount.shape[0] != batch:
                    raw_discount = repeat(raw_discount, '1 ... -> b ...', b = batch)

                batch_discount = self.discount_transform(raw_discount)

            # forward state and goal

            actor_state = self.state_to_actor_state_fn(state)
            actor_goal = self.state_to_goal_fn(goal)
            critic_state = self.state_to_critic_state_fn(state)

            action_logits = self.actor(safe_cat((actor_state, actor_goal, batch_discount), dim = -1))

            with torch.no_grad():
                encoded_goal = goal_encoder(actor_goal)

            if exists(self.num_discrete_actions):
                action_probs = action_logits.softmax(dim = -1)

                # evaluate all discrete action candidates at once

                with torch.no_grad():
                    all_actions = repeat(
                        torch.eye(self.num_discrete_actions, device = device, dtype = critic_state.dtype),
                        'a na -> b a na',
                        b = batch
                    )
                    q_values = score_candidates(critic_state, all_actions, encoded_goal, batch_discount)

                # closed-form policy expectation

                expected_q = einsum(action_probs, q_values, 'b a, b a -> b')
                loss = -expected_q.mean()

                if self.has_action_entropy_loss:
                    entropy = -einsum(action_probs, log(action_probs), 'b a, b a -> b')
                    loss = loss - entropy.mean() * self.action_entropy_loss_weight

            else:
                if self.softmax_actor_output:
                    action = action_logits.softmax(dim = -1)
                elif exists(sample_fn):
                    action = sample_fn(action_logits)
                else:
                    action = action_logits

                if action.ndim > 2:
                    action = rearrange(action, 'b c ... -> b (c ...)')

                if self.num_action_candidates > 1:
                    with torch.no_grad():
                        candidates = sample_action_candidates(
                            action,
                            self.num_action_candidates,
                            noise_std = self.candidate_noise_std,
                            uniform_frac = self.candidate_uniform_frac,
                            bounds = self.action_bounds
                        )

                        q_values = score_candidates(critic_state, candidates, encoded_goal, batch_discount)
                        weights = (self.candidate_temp * q_values).softmax(dim = -1)
                        target_action = einsum(weights, candidates, 'b k, b k d -> b d')

                    loss = F.mse_loss(action, target_action)
                else:
                    loss = -score_actions(critic_state, action, encoded_goal, batch_discount).mean()

                if self.has_action_entropy_loss and exists(entropy_fn):
                    entropy = entropy_fn(action_logits)

                    if exists(entropy):
                        loss = loss - entropy.mean() * self.action_entropy_loss_weight

            self.accelerator.backward(loss)

            pbar_instance.set_description(f'actor loss: {loss.item():.3f}')

            if exists(self.max_grad_norm):
                self.accelerator.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)

            self.optimizer.step()
            self.optimizer.zero_grad()

        return loss.item()

# contrastive world model
#
# V(s, g) is a contrastive value, and a residual latent dynamics model turns
# it into Q(s, a, g) = V(s', g)

# residual 3 layer mlp delta update - Teoh et al.
# https://arxiv.org/abs/2511.05963
class ResidualMLP(Module):
    def __init__(self, dim, dim_in = None, dim_hidden = None, depth = 2):
        super().__init__()
        dim_in = default(dim_in, dim)
        dim_hidden = default(dim_hidden, dim)

        self.proj_in = nn.Linear(dim_in, dim) if dim_in != dim else nn.Identity()
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim_hidden),
                nn.SiLU(),
                nn.Linear(dim_hidden, dim)
            )
            for _ in range(depth)
        ])

    def forward(self, x):
        h = self.proj_in(x)
        for block in self.blocks:
            h = h + block(self.norm(h))
        return h

# next latent prediction - SPR / LeWM
# https://arxiv.org/abs/2007.05929
# https://arxiv.org/abs/2603.19312
class LatentWorldModel(Module):
    def __init__(self, dim, action_dim, dim_hidden = None, depth = 2, l2norm_embed = True):
        super().__init__()
        self.l2norm_embed = l2norm_embed
        self.dynamics = ResidualMLP(dim, dim_in = dim + action_dim, dim_hidden = dim_hidden, depth = depth)

    def forward(self, latent, action):
        next_latent = latent + self.dynamics(cat((latent, action), dim = -1))
        return l2norm(next_latent) if self.l2norm_embed else next_latent

    def rollout(self, latent, actions):
        # (..., d), (..., h, a) -> (..., h + 1, d)
        latents = [latent]
        for action in actions.unbind(dim = -2):
            latents.append(self.forward(latents[-1], action))
        return stack(latents, dim = -2)

# Q(s, a, g) = V(s', g) - Wang et al.
# https://arxiv.org/abs/2304.01203
class ContrastiveWorldModel(Module):
    def __init__(
        self,
        state_encoder: Module,
        action_dim: int,
        dim_embed: int,
        goal_encoder: Module | None = None,
        world_model: Module | None = None,
        contrastive_learn: Module | None = None,
        q_contrastive_learn: Module | None = None,
        discrete_action = False,
        l2norm_embed = True,
        dim_hidden = None,
        depth = 2,
        wm_loss_weight = 1.,
        crl_loss_weight = 1.,
        q_loss_weight = 1.,
        stop_grad_target = True
    ):
        super().__init__()

        self.state_encoder = state_encoder
        self.goal_encoder = default(goal_encoder, state_encoder)
        self.action_dim = action_dim
        self.discrete_action = discrete_action

        self.contrastive_learn = default(contrastive_learn, ContrastiveLearning(l2norm_embed = l2norm_embed))
        self.q_contrastive_learn = default(q_contrastive_learn, self.contrastive_learn)
        self.l2norm_embed = self.contrastive_learn.l2norm_embed

        self.world_model = default(
            world_model,
            LatentWorldModel(dim_embed, action_dim, dim_hidden = dim_hidden, depth = depth, l2norm_embed = self.l2norm_embed)
        )

        self.wm_loss_weight = wm_loss_weight
        self.crl_loss_weight = crl_loss_weight
        self.q_loss_weight = q_loss_weight
        self.stop_grad_target = stop_grad_target

    @property
    def rotation(self):
        return self.contrastive_learn.rotation if self.contrastive_learn.has_rotation else None

    @property
    def lorentz(self):
        return self.contrastive_learn.lorentz if self.contrastive_learn.has_lorentz else None

    def action_feat(self, action):
        if not self.discrete_action:
            return action.float()

        if action.ndim > 0 and action.shape[-1] == self.action_dim and action.dtype.is_floating_point:
            return action.float()

        return F.one_hot(action.long(), self.action_dim).float()

    def encode_state(self, state):
        embed = self.state_encoder(state)
        return l2norm(embed) if self.l2norm_embed else embed

    def encode_goal(self, goal):
        embed = self.goal_encoder(goal)
        return l2norm(embed) if self.l2norm_embed else embed

    def value(self, state_embed, goal_embed):
        return self.contrastive_learn(state_embed, goal_embed, return_contrastive_score = True)

    def predict_next(self, state, action):
        return self.world_model(self.encode_state(state), self.action_feat(action))

    # Q(s, a, g) = V(s', g)
    def q_value(self, state, action, goal):
        return self.value(self.predict_next(state, action), self.encode_goal(goal))

    def world_model_loss(self, state, action, next_state):
        embed = self.encode_state(state)
        pred_next_embed = self.world_model(embed, self.action_feat(action))

        target = self.encode_state(next_state)
        target = target.detach() if self.stop_grad_target else target

        return F.mse_loss(pred_next_embed, target)

    def sequence_world_model_loss(self, states, actions):
        # (b h + 1 d), (b h a) -> ()
        embed = self.encode_state(states)
        pred_embed = self.world_model.rollout(embed[:, 0], self.action_feat(actions))

        target = embed[:, 1:]
        target = target.detach() if self.stop_grad_target else target

        return F.mse_loss(pred_embed[:, 1:], target)

    def contrastive_loss(self, state, goal, delta_times = None, raw_discount = None, goal_states = None):
        return self.contrastive_learn(
            self.encode_state(state),
            self.encode_goal(goal),
            delta_times = delta_times,
            raw_discount = raw_discount,
            goal_states = goal_states
        )

    def q_contrastive_loss(self, state, action, goal):
        return self.q_contrastive_learn(self.predict_next(state, action), self.encode_goal(goal))

    def sequence_q_contrastive_loss(self, states, actions, goal):
        embed = self.encode_state(states[:, 0])
        pred_embed = self.world_model.rollout(embed, self.action_feat(actions))[:, -1]

        return self.q_contrastive_learn(pred_embed, self.encode_goal(goal))

    def losses(self, state, action, next_state, goal):
        wm_loss = self.world_model_loss(state, action, next_state)
        crl_loss = self.contrastive_loss(state, goal)
        q_loss = self.q_contrastive_loss(state, action, goal)

        total = (
            self.wm_loss_weight * wm_loss +
            self.crl_loss_weight * crl_loss +
            self.q_loss_weight * q_loss
        )

        return dict(loss = total, world_model_loss = wm_loss, contrastive_loss = crl_loss, q_loss = q_loss)

    def forward(self, state, action, next_state, goal):
        return self.losses(state, action, next_state, goal)['loss']

# latent planning

class WorldModelPlan(NamedTuple):
    actions: Tensor
    latents: Tensor
    score: Tensor
    waypoints: Tensor | None = None
    subgoal: Tensor | None = None
    selected_index: int | None = None

class WorldModelPlanner:
    def __init__(
        self,
        model: ContrastiveWorldModel,
        *,
        horizon = 3,
        num_samples = 256,
        num_elites = 32,
        num_iters = 8,
        discrete_action = True,
        num_actions: int | None = None,
        action_low = -1.,
        action_high = 1.,
        init_std = 1.,
        std_min = 1e-2,
        intermediate_weight = 0.,
        use_c_slerp = False,                # https://arxiv.org/abs/2610.20409
        c_slerp_kwargs: dict | None = None,
        use_h_bisect = False,               # H-Bisect (Gemini Neon et al.)
        h_bisect_kwargs: dict | None = None
    ):
        assert horizon >= 1
        assert num_samples > num_elites >= 1
        assert num_iters >= 1
        assert not (use_c_slerp and use_h_bisect), 'choose either use_c_slerp or use_h_bisect, not both'

        self.model = model
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_elites = num_elites
        self.num_iters = num_iters
        self.discrete_action = discrete_action
        self.num_actions = default(num_actions, model.action_dim)
        self.action_low = action_low
        self.action_high = action_high
        self.init_std = init_std
        self.std_min = std_min
        self.intermediate_weight = intermediate_weight
        self.use_c_slerp = use_c_slerp
        self.c_slerp_kwargs = default(c_slerp_kwargs, dict())
        self.use_h_bisect = use_h_bisect
        self.h_bisect_kwargs = default(h_bisect_kwargs, dict())

    def _score(self, latents, goal_embed):
        # (n, h + 1, d) -> (n,)
        n, h, _ = latents.shape
        goal_embed = repeat(goal_embed, 'd -> n h d', n = n, h = h)
        values = self.model.value(latents, goal_embed)

        score = values[:, -1]
        if self.intermediate_weight > 0.:
            score = score + self.intermediate_weight * values[:, 1:].mean(dim = -1)

        return score

    def _waypoint_scores(self, state_embed, waypoints):
        # one-step reachability, max over action candidates

        num_waypoints = waypoints.shape[0]

        if self.discrete_action:
            actions = arange(self.num_actions, device = waypoints.device)
            action_feat = self.model.action_feat(actions)
            action_feat = repeat(action_feat, 'a d -> n a d', n = num_waypoints)
        else:
            action_feat = torch.empty(
                (num_waypoints, self.num_samples, self.model.action_dim),
                device = waypoints.device
            ).uniform_(self.action_low, self.action_high)

        state_embed = repeat(state_embed, 'd -> n a d', n = num_waypoints, a = action_feat.shape[1])
        waypoints = repeat(waypoints, 'n d -> n a d', a = action_feat.shape[1])

        next_embed = self.model.world_model(state_embed, action_feat)
        values = self.model.value(next_embed, waypoints)

        return values.max(dim = -1).values

    @torch.no_grad()
    def _cem(self, state_embed, goal_embed):
        device = state_embed.device
        model = self.model

        if self.discrete_action:
            probs = torch.full((self.horizon, self.num_actions), 1. / self.num_actions, device = device)
        else:
            mean = torch.zeros((self.horizon, model.action_dim), device = device)
            std = torch.full_like(mean, self.init_std)

        best_score = tensor(float('-inf'), device = device)
        best_actions = best_latents = None
        init_latents = repeat(state_embed, 'd -> n d', n = self.num_samples)

        for _ in range(self.num_iters):
            if self.discrete_action:
                actions = torch.multinomial(probs, self.num_samples, replacement = True).t()  # n h
                action_feat = model.action_feat(actions)
            else:
                actions = (mean + std * torch.randn((self.num_samples, *mean.shape), device = device)).clamp(self.action_low, self.action_high)
                action_feat = actions

            latents = model.world_model.rollout(init_latents, action_feat)
            scores = self._score(latents, goal_embed)

            elite_indices = scores.topk(self.num_elites).indices
            elite_actions = actions[elite_indices]

            if self.discrete_action:
                counts = F.one_hot(elite_actions, self.num_actions).sum(dim = 0).float()
                probs = (counts + 1.) / (self.num_elites + self.num_actions)
            else:
                mean = elite_actions.mean(dim = 0)
                std = elite_actions.std(dim = 0).clamp(min = self.std_min)

            best_index = elite_indices[0]
            if scores[best_index] > best_score:
                best_score = scores[best_index]
                best_actions = actions[best_index]
                best_latents = latents[best_index]

        return best_actions, best_latents, best_score

    @torch.no_grad()
    def plan(
        self,
        state,
        goal = None,
        *,
        goal_embed = None,
        use_c_slerp: bool | None = None,
        use_h_bisect: bool | None = None,
        midpoint_fn = None,
        cond: Tensor | None = None
    ):
        model = self.model
        device = next(model.parameters()).device

        state = state if is_tensor(state) else tensor(state)
        state = rearrange(state, '... -> (...)').to(device)
        state_embed = model.encode_state(rearrange(state, '... -> 1 ...'))[0]

        if exists(goal_embed):
            goal_embed = goal_embed.to(device)
            goal_embed = goal_embed[0] if goal_embed.ndim > 1 else goal_embed
        else:
            assert exists(goal), 'either goal or goal_embed must be passed'
            goal = goal if is_tensor(goal) else tensor(goal)
            goal_embed = model.encode_goal(rearrange(goal, '... -> 1 ...').to(device))[0]

        use_c_slerp = default(use_c_slerp, self.use_c_slerp)
        use_h_bisect = default(use_h_bisect, self.use_h_bisect)
        assert not (use_c_slerp and use_h_bisect), 'choose either use_c_slerp or use_h_bisect, not both'

        if not use_c_slerp and not use_h_bisect:
            actions, latents, score = self._cem(state_embed, goal_embed)
            return WorldModelPlan(actions, latents, score)

        if use_h_bisect:
            cl = model.contrastive_learn
            assert getattr(cl, 'use_hyperbolic', False), 'h-bisect planning requires a hyperbolic contrastive critic'
            assert not exists(cl.phi_hyp), 'h-bisect world model planning requires hyperbolic_depth = 0'

            hb_kwargs = dict(self.h_bisect_kwargs)
            curvature = hb_kwargs.setdefault('curvature', cl.hyperbolic_curvature)
            hb_kwargs.setdefault('energy', cl.hyperbolic_energy)
            hb_kwargs.setdefault('lorentz', model.lorentz)
            if exists(midpoint_fn):
                hb_kwargs['midpoint_fn'] = midpoint_fn
            if exists(cond):
                hb_kwargs['cond'] = cond.to(device)

            plan = h_bisect_plan(
                hyperboloid_expmap_0(state_embed, curvature = curvature),
                hyperboloid_expmap_0(goal_embed, curvature = curvature),
                score_fn = lambda _, h_wps: self._waypoint_scores(state_embed, hyperboloid_logmap_0(h_wps, curvature = curvature)),
                **hb_kwargs
            )
            subgoal = default(plan.subgoal, plan.waypoints[-1])
            cem_goal = hyperboloid_logmap_0(subgoal, curvature = curvature)
        else:
            assert self.model.l2norm_embed, 'c-slerp planning requires normalized embeddings'

            plan = c_slerp_plan(
                state_embed,
                goal_embed,
                rotation = model.rotation,
                score_fn = self._waypoint_scores,
                **self.c_slerp_kwargs
            )
            subgoal = cem_goal = default(plan.subgoal, plan.waypoints[-1])

        actions, latents, score = self._cem(state_embed, cem_goal)

        return WorldModelPlan(
            actions,
            latents,
            score,
            waypoints = plan.waypoints,
            subgoal = subgoal,
            selected_index = plan.selected_index
        )
