from __future__ import annotations

import math
from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch import Tensor, arange, cat, stack, tensor
from torch import nn
from torch.nn import Identity, LayerNorm, Linear, Module, RMSNorm, Sequential, SiLU
import torch.nn.functional as F

from einops import einsum, rearrange, reduce, repeat
from ema_pytorch import EMA
from torch_einops_utils import masked_mean

from contrastive_rl_pytorch.contrastive_rl import (
    HyperboloidHead,
    hyperboloid_geodesic_dist,
    hyperboloid_minkowski_inner
)
from contrastive_rl_pytorch.survival import (
    multi_survival_distance_penalty,
    squeeze_last_if_singleton,
    survival_bce_loss,
    survival_distance_penalty
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def l2norm(t: Tensor, eps: float = 1e-8) -> Tensor:
    return F.normalize(t, dim = -1, eps = eps)

def decay_grad(t: Tensor, scale: float) -> Tensor:
    return scale * t + (1. - scale) * t.detach()

def clip_by_median_grad(per_traj: Tensor, probe: Tensor, mult: float) -> Tensor:
    grads, = torch.autograd.grad(per_traj.sum(), probe, retain_graph = True, only_inputs = True)
    gnorms = reduce(grads.float().square(), 'b h a -> b', 'sum').sqrt()
    cap = mult * gnorms.median()
    scale = (cap / gnorms.clamp(min = 1e-8)).clamp(max = 1.).detach()
    return per_traj * torch.where(cap > 0., scale, torch.ones_like(scale))

@contextmanager
def frozen(modules: Module | list[Module] | tuple[Module, ...], eval_mode: bool = True):
    mods = [modules] if isinstance(modules, Module) else [m for m in modules if exists(m)]
    prev_modes = [m.training for m in mods]
    prev_grads = [[p.requires_grad for p in m.parameters()] for m in mods]

    try:
        for m in mods:
            if eval_mode:
                m.eval()
            m.requires_grad_(False)
        yield
    finally:
        for m, mode, grads in zip(mods, prev_modes, prev_grads):
            for p, req in zip(m.parameters(), grads):
                p.requires_grad_(req)
            m.train(mode)

def make_ema(model: Module, beta: float) -> EMA:
    ema = EMA(
        model,
        beta = beta,
        min_value = beta,
        update_after_step = -1,
        update_every = 1,
        include_online_model = False
    )
    ema.initted.data.fill_(True)
    ema.ema_model.requires_grad_(False)
    ema.ema_model.eval()
    return ema

def separate_weight_decayable_params(modules):
    mods = [modules] if isinstance(modules, Module) else list(modules)
    wd_params, no_wd_params, seen = [], [], set()

    for m in mods:
        if not exists(m):
            continue
        for p in m.parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (wd_params if p.ndim >= 2 else no_wd_params).append(p)

    return wd_params, no_wd_params

# pairwise distances and parallel contrastive loss

def fast_pairwise_euclidean(u: Tensor, v: Tensor, eps: float = 1e-8) -> Tensor:
    # (..., i, d) x (..., j, d) -> (..., i, j) via BLAS, smooth gradients at u == v
    u_sq = reduce(u.square(), '... i d -> ... i 1', 'sum')
    v_sq = reduce(v.square(), '... j d -> ... 1 j', 'sum')
    dot = einsum(u, v, '... i d, ... j d -> ... i j')
    return ((u_sq + v_sq - 2. * dot).clamp(min = 0.) + eps).sqrt()

DISTANCE_TYPES = ('euclidean', 'cosine', 'dot', 'hyperbolic', 'hyperbolic_minkowski')

def pair_goal_distance(
    u: Tensor,
    v: Tensor,
    *,
    distance_type = 'euclidean',
    cosine_scale = 10.,
    hyperbolic_curvature = 0.5,
    hyperbolic_temperature = 1.,
    all_pairs = False,
    eps = 1e-8
) -> Tensor:
    assert distance_type in DISTANCE_TYPES, f'unknown distance_type {distance_type!r}'

    eq = '... i d, ... j d -> ... i j' if all_pairs else '... d, ... d -> ...'

    if distance_type == 'cosine':
        return -einsum(l2norm(u), l2norm(v), eq) * cosine_scale

    if distance_type == 'dot':
        return -einsum(u, v, eq) / math.sqrt(max(u.shape[-1], 1))

    if distance_type == 'hyperbolic':
        return hyperboloid_geodesic_dist(u, v, curvature = hyperbolic_curvature, all_pairs = all_pairs) / hyperbolic_temperature

    if distance_type == 'hyperbolic_minkowski':
        return -hyperboloid_minkowski_inner(u, v, all_pairs = all_pairs) / hyperbolic_temperature

    if all_pairs:
        return fast_pairwise_euclidean(u, v, eps = eps)

    return (reduce((u - v).square(), '... d -> ...', 'sum') + eps).sqrt()

def parallel_contrastive_loss(
    u: Tensor,                          # (b d) or (k b d)
    v: Tensor,                          # (b d) or (k b d) - shared across k by memoryless geometric property
    *,
    distance_type = 'euclidean',
    lse_reg_weight = 0.1,
    cosine_scale = 10.,
    hyperbolic_curvature = 0.5,
    hyperbolic_temperature = 1.,
    valid_mask: Tensor | None = None,   # (b,) or (k b)
    survival_mass: Tensor | None = None # (b,) or (k b) - mass-weighted InfoNCE (Li et al. 2026)
) -> Tensor:
    is_3d = u.ndim == 3

    if not is_3d:
        u = rearrange(u, 'b d -> 1 b d')
        if exists(valid_mask):
            valid_mask = rearrange(valid_mask, 'b -> 1 b')
        if exists(survival_mass) and survival_mass.ndim == 1:
            survival_mass = rearrange(survival_mass, 'b -> 1 b')

    if v.ndim == 2:
        v = rearrange(v, 'b d -> 1 b d')

    k, batch, _ = u.shape

    sim = -pair_goal_distance(
        u,
        v,
        distance_type = distance_type,
        cosine_scale = cosine_scale,
        hyperbolic_curvature = hyperbolic_curvature,
        hyperbolic_temperature = hyperbolic_temperature,
        all_pairs = True
    )

    labels = repeat(arange(batch, device = u.device), 'i -> (k i)', k = k)
    ce = F.cross_entropy(rearrange(sim, 'k i j -> (k i) j'), labels, reduction = 'none')
    loss_kb = rearrange(ce, '(k i) -> k i', k = k)

    if distance_type in ('cosine', 'hyperbolic', 'hyperbolic_minkowski'):
        ce_t = F.cross_entropy(rearrange(sim, 'k i j -> (k j) i'), labels, reduction = 'none')
        loss_kb = 0.5 * (loss_kb + rearrange(ce_t, '(k i) -> k i', k = k))

    # mass-weighted InfoNCE (Li et al. 2026, eq. 15 / A.21): weight InfoNCE rows unnormalized,
    # keeping log-sum-exp calibration unweighted across all anchors

    if exists(survival_mass):
        loss_kb = loss_kb * survival_mass.to(loss_kb.dtype)

    if distance_type != 'cosine' and lse_reg_weight > 0.:
        loss_kb = loss_kb + lse_reg_weight * sim.logsumexp(dim = -1).square()

    per_k = masked_mean(loss_kb, valid_mask, dim = -1) if exists(valid_mask) else loss_kb.mean(dim = -1)
    return per_k if is_3d else per_k[0]

# step weightings across imaginary rollout horizon

STEP_WEIGHT_MODES = (
    'uniform',
    'terminal',
    'exp_decay',
    'exp_grow',
    'linear_grow',
    'linear_decay',
    'td_lambda',
    'u_shaped'
)

def calc_step_weights(
    horizon: int,
    *,
    mode: str = 'uniform',
    decay: float = 0.85,
    td_lambda: float = 0.85,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32
) -> Tensor:
    assert horizon >= 1
    assert mode in STEP_WEIGHT_MODES, f'unknown step weight mode {mode!r}'
    assert 0. < decay <= 1. and 0. <= td_lambda <= 1.

    kw = dict(device = device, dtype = dtype)

    if horizon == 1:
        return torch.ones(1, **kw)

    if mode == 'uniform':
        return torch.full((horizon,), 1. / horizon, **kw)

    if mode == 'terminal':
        w = torch.zeros(horizon, **kw)
        w[-1] = 1.
        return w

    if mode == 'td_lambda':
        steps = arange(horizon - 1, **kw)
        prefix = (1. - td_lambda) * (td_lambda ** steps)
        terminal = tensor([td_lambda ** (horizon - 1)], **kw)
        return cat((prefix, terminal), dim = 0)

    steps = arange(horizon, **kw)

    if mode == 'exp_decay':
        w = decay ** steps
    elif mode == 'exp_grow':
        w = decay ** (horizon - 1 - steps)
    elif mode == 'linear_grow':
        w = steps + 1.
    elif mode == 'linear_decay':
        w = horizon - steps
    else:  # u_shaped
        w = (decay ** steps) + (decay ** (horizon - 1 - steps))

    return w / w.sum()

# building blocks

def normed_mlp_block(dim_in: int, dim_out: int) -> Sequential:
    return Sequential(Linear(dim_in, dim_out), LayerNorm(dim_out), SiLU())

class ResidualBlock(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = Sequential(
            LayerNorm(dim),
            Linear(dim, dim),
            SiLU(),
            Linear(dim, dim)
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)

class NormedResidualMLP(Module):
    def __init__(
        self,
        dim_in: int,
        dim_hidden: int,
        dim_out: int,
        *,
        depth: int = 3,
        small_init_out: bool = False
    ):
        super().__init__()
        assert depth >= 1

        self.proj_in = normed_mlp_block(dim_in, dim_hidden)
        self.blocks = Sequential(*[ResidualBlock(dim_hidden) for _ in range(depth - 1)])
        self.norm_out = LayerNorm(dim_hidden)
        self.proj_out = Linear(dim_hidden, dim_out)

        if small_init_out:
            nn.init.uniform_(self.proj_out.weight, -1e-3, 1e-3)
            nn.init.zeros_(self.proj_out.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj_out(self.norm_out(self.blocks(self.proj_in(x))))

class FiLM(Module):
    """Zero-initialized FiLM modulation: x * (scale + 1) + shift."""

    def __init__(self, dim: int, dim_cond: int | None = None):
        super().__init__()
        dim_cond = default(dim_cond, dim)
        self.norm = RMSNorm(dim_cond)
        self.to_scale_shift = Linear(dim_cond, dim * 2)

        nn.init.zeros_(self.to_scale_shift.weight)
        nn.init.zeros_(self.to_scale_shift.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, shift = self.to_scale_shift(self.norm(cond)).chunk(2, dim = -1)
        return x * (scale + 1.) + shift

class ActionRecirculate(Module):
    """Combines previous last hidden h_t^(L) and action a_t into the next first hidden h_{t+1}^(1)."""

    def __init__(
        self,
        dim_hidden: int,
        dim_action: int,
        *,
        mode: str = 'film'
    ):
        super().__init__()
        assert mode in ('film', 'concat', 'gated_res', 'add')

        self.mode = mode
        self.h_norm = RMSNorm(dim_hidden)

        if mode == 'film':
            self.act_enc = Sequential(Linear(dim_action, dim_hidden), SiLU())
            self.film = FiLM(dim_hidden, dim_hidden)
        elif mode == 'concat':
            self.proj = normed_mlp_block(dim_hidden + dim_action, dim_hidden)
        elif mode == 'gated_res':
            self.gate = Linear(dim_hidden + dim_action, dim_hidden)
            self.val = Linear(dim_hidden + dim_action, dim_hidden)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -1.5)
        else:
            self.act_enc = Linear(dim_action, dim_hidden)

    def forward(self, hidden: Tensor, action: Tensor) -> Tensor:
        h = self.h_norm(hidden)

        if self.mode == 'film':
            return self.film(h, self.act_enc(action))

        if self.mode == 'concat':
            return self.proj(cat((h, action), dim = -1))

        if self.mode == 'gated_res':
            ha = cat((h, action), dim = -1)
            return h + self.gate(ha).sigmoid() * self.val(ha)

        return h + self.act_enc(action)

# bounded mean-concentration Beta policy (SuperMimic continuous control style)

class MeanConcBetaActor(Module):
    def __init__(
        self,
        dim_in: int,
        dim_action: int,
        *,
        dim_hidden: int = 256,
        depth: int = 3,
        init_conc: float = 15.,
        min_conc: float = 2.,
        max_conc: float = 100.
    ):
        super().__init__()
        self.dim_action = dim_action
        self.min_conc = min_conc
        self.max_conc = max_conc
        self.init_conc_bias = math.log(max(init_conc - min_conc, 1e-3))
        self.net = NormedResidualMLP(dim_in, dim_hidden, dim_action * 2, depth = depth, small_init_out = True)

    def dist_and_mean(self, cond: Tensor):
        raw_mean, raw_conc = self.net(cond).chunk(2, dim = -1)
        mean = raw_mean.sigmoid().clamp(1e-3, 1. - 1e-3)
        conc = F.softplus(raw_conc + self.init_conc_bias).clamp(min = self.min_conc, max = self.max_conc)
        alpha = (mean * conc).clamp(min = 1.01)
        beta = ((1. - mean) * conc).clamp(min = 1.01)
        return torch.distributions.Beta(alpha, beta), mean

    def forward(self, cond: Tensor, *, deterministic: bool = False) -> tuple[Tensor, Tensor | None]:
        dist, mean = self.dist_and_mean(cond)

        if deterministic:
            return mean * 2. - 1., None

        action = dist.rsample().clamp(1e-5, 1. - 1e-5) * 2. - 1.
        entropy = (dist.entropy() + math.log(2.)).sum(dim = -1)
        return action, entropy

# shared-trunk recirculating latent encoder (last hidden -> first hidden)

class RecirculatingLatentEncoder(Module):
    """
    Encodes real state s_0 -> h_0^(1) -> core -> h_0^(L), then rolls out purely in
    latent space by recirculating the last hidden h_t^(L) + action a_t back into the
    first hidden h_{t+1}^(1) and passing through the same shared core.
    """

    def __init__(
        self,
        dim_state: int,
        dim_action: int,
        *,
        dim_hidden: int = 256,
        depth: int = 3,
        residual: bool = True,
        recirc_op: str = 'film',
        post_step_norm: bool = True
    ):
        super().__init__()
        assert depth >= 2

        self.dim_state = dim_state
        self.dim_action = dim_action
        self.dim_hidden = dim_hidden
        self.depth = depth
        self.residual = residual

        self.enc_in = normed_mlp_block(dim_state, dim_hidden)
        self.core = Sequential(*[normed_mlp_block(dim_hidden, dim_hidden) for _ in range(depth - 1)])
        self.enc_norm = LayerNorm(dim_hidden)

        self.recirculate = ActionRecirculate(dim_hidden, dim_action, mode = recirc_op)
        self.to_out = Linear(dim_hidden, dim_hidden)
        self.step_norm = LayerNorm(dim_hidden) if post_step_norm else Identity()

        if residual:
            nn.init.zeros_(self.to_out.weight)
            nn.init.zeros_(self.to_out.bias)

    def encode(self, state: Tensor) -> Tensor:
        return self.enc_norm(self.core(self.enc_in(state)))

    def step(self, hidden: Tensor, action: Tensor) -> Tensor:
        out = self.to_out(self.core(self.recirculate(hidden, action)))
        return self.step_norm(hidden + out if self.residual else out)

    def rollout(self, hidden: Tensor, actions: Tensor) -> Tensor:
        # (b d), (b k a) -> (b k d)
        preds = []
        for action in actions.unbind(dim = 1):
            hidden = self.step(hidden, action)
            preds.append(hidden)
        return stack(preds, dim = 1)

# latent-rollout contrastive RL (SuperMimic-style BPTT imagination in latent space)
# Liao et al. (2026, SuperMimic) - https://arxiv.org/abs/2610.28480

class ReprLosses(NamedTuple):
    total: Tensor
    crl: Tensor
    wm: Tensor
    rollout_crl: Tensor
    survival: Tensor | None = None

class ActorLossOutput(NamedTuple):
    loss: Tensor
    distances: Tensor
    dist_first: Tensor
    dist_last: Tensor
    entropy: Tensor
    survival_prob: Tensor | None = None
    survival_penalty: Tensor | None = None

class LatentRolloutContrastiveRL(Module):
    """
    Contrastive RL with optional latent-space model-based rollouts (default: model_based = True)
    and optional Safe-CRL survival mass prediction (Li et al. 2026, https://arxiv.org/abs/2608.26571).

    When model_based = True, uses a shared-trunk RecirculatingLatentEncoder (last -> first hidden,
    FiLM action conditioning, residual across time) and evaluates contrastive goal distance across
    all H imagined output hiddens in parallel. Setting model_based = False falls back cleanly to
    standard 1-step model-free Contrastive RL under the same API.

    When predict_survival = True, attaches a lightweight survival predictor Z_psi predicting
    survival probability in (0, 1) and adds -log(prob_survival + eps) to the goal distance term
    during policy extraction to push away from catastrophic failure.
    """

    def __init__(
        self,
        dim_state: int,
        dim_action: int,
        *,
        model_based = True,
        horizon = 8,
        dim_goal: int | None = None,
        dim_hidden = 256,
        dim_embed = 64,
        depth = 3,
        residual = True,
        recirc_op = 'film',
        post_step_norm = True,
        distance_type = 'euclidean',
        lse_reg_weight = 0.1,
        cosine_scale = 10.,
        hyperbolic_curvature = 0.5,
        hyperbolic_depth = 0,
        hyperbolic_temperature = 1.,
        ema_decay = 0.99,
        wm_loss_weight = 30.,
        wm_loss_decay = 0.8,
        wm_state_noise = 0.005,
        rollout_crl_weight = 1.,
        detach_wm_start = True,
        actor_entropy_weight = 0.05,
        bptt_grad_decay = 1.,
        imag_latent_noise = 0.,
        median_grad_clip = False,
        median_grad_clip_mult = 10.,
        predict_survival = False,
        num_survival_heads = 1,
        survival_loss_weight = 1.,
        survival_penalty_weight = 1.,
        survival_head_weights = None,
        survival_head_tolerances = None,
        survival_eps = 1e-6,
        survival_depth = 3,
        detach_survival_hidden = True
    ):
        super().__init__()
        assert horizon >= 1
        assert distance_type in DISTANCE_TYPES, f'unknown distance_type {distance_type!r}'
        assert hyperbolic_curvature > 0. and hyperbolic_depth >= 0 and hyperbolic_temperature > 0.
        assert 0. <= bptt_grad_decay <= 1.
        assert num_survival_heads >= 1
        assert survival_loss_weight >= 0. and survival_penalty_weight >= 0.
        assert survival_eps > 0. and survival_depth >= 1

        dim_goal = default(dim_goal, dim_state)

        self.model_based = model_based
        self.horizon = horizon
        self.dim_state = dim_state
        self.dim_goal = dim_goal
        self.dim_action = dim_action
        self.dim_hidden = dim_hidden
        self.dim_embed = dim_embed
        self.distance_type = distance_type
        self.lse_reg_weight = lse_reg_weight
        self.cosine_scale = cosine_scale
        self.hyperbolic_curvature = hyperbolic_curvature
        self.hyperbolic_depth = hyperbolic_depth
        self.hyperbolic_temperature = hyperbolic_temperature
        self.use_hyperbolic = distance_type in ('hyperbolic', 'hyperbolic_minkowski')
        self.wm_loss_weight = wm_loss_weight
        self.wm_loss_decay = wm_loss_decay
        self.wm_state_noise = wm_state_noise
        self.rollout_crl_weight = rollout_crl_weight
        self.detach_wm_start = detach_wm_start
        self.actor_entropy_weight = actor_entropy_weight
        self.bptt_grad_decay = bptt_grad_decay
        self.imag_latent_noise = imag_latent_noise
        self.median_grad_clip = median_grad_clip
        self.median_grad_clip_mult = median_grad_clip_mult
        self.num_survival_heads = num_survival_heads
        self.survival_loss_weight = survival_loss_weight
        self.survival_penalty_weight = survival_penalty_weight
        self.survival_head_weights = survival_head_weights
        self.survival_head_tolerances = survival_head_tolerances
        self.survival_eps = survival_eps
        self.detach_survival_hidden = detach_survival_hidden

        self.goal_encoder = NormedResidualMLP(dim_goal, dim_hidden, dim_embed, depth = depth)
        self.encoder = self.target_encoder = self.phi_head = self.state_action_encoder = None

        if model_based:
            self.encoder = RecirculatingLatentEncoder(
                dim_state,
                dim_action,
                dim_hidden = dim_hidden,
                depth = depth,
                residual = residual,
                recirc_op = recirc_op,
                post_step_norm = post_step_norm
            )
            self.target_encoder = make_ema(self.encoder, ema_decay)
            self.phi_head = Sequential(
                normed_mlp_block(dim_hidden, dim_hidden),
                Linear(dim_hidden, dim_embed)
            )
        else:
            self.state_action_encoder = NormedResidualMLP(dim_state + dim_action, dim_hidden, dim_embed, depth = depth)

        self.phi_hyp = self.psi_hyp = None
        if self.use_hyperbolic:
            self.phi_hyp = HyperboloidHead(dim_embed, curvature = self.hyperbolic_curvature, depth = hyperbolic_depth)
            self.psi_hyp = HyperboloidHead(dim_embed, curvature = self.hyperbolic_curvature, depth = hyperbolic_depth)

        self.survival_head = None
        if predict_survival:
            surv_in = dim_hidden if model_based else (dim_state + dim_action)
            self.survival_head = NormedResidualMLP(surv_in, dim_hidden, num_survival_heads, depth = survival_depth)

    @property
    def actor_input_dim(self) -> int:
        return (self.dim_hidden + self.dim_embed) if self.model_based else (self.dim_state + self.dim_goal)

    def train(self, mode = True):
        super().train(mode)
        if exists(self.target_encoder):
            self.target_encoder.ema_model.eval()
        return self

    @torch.no_grad()
    def update_ema(self):
        if exists(self.target_encoder):
            self.target_encoder.update()
        return self

    def survival_modules(self) -> list[Module]:
        return [self.survival_head] if exists(self.survival_head) else []

    def encoder_and_critic_modules(self) -> list[Module]:
        if not self.model_based:
            mods = [self.state_action_encoder, self.goal_encoder]
        else:
            mods = [
                self.encoder.enc_in,
                self.encoder.core,
                self.encoder.enc_norm,
                self.phi_head,
                self.goal_encoder
            ]

        if exists(self.phi_hyp):
            mods = mods + [self.phi_hyp, self.psi_hyp]

        return mods + self.survival_modules()

    def dynamics_modules(self) -> list[Module]:
        if not self.model_based:
            return []

        return [
            self.encoder.recirculate,
            self.encoder.to_out,
            self.encoder.step_norm
        ]

    def encode_state(self, state: Tensor, *, use_target: bool = False) -> Tensor:
        assert self.model_based, 'encode_state is only available when model_based = True'
        enc = self.target_encoder.ema_model if use_target else self.encoder
        return enc.encode(state)

    def encode_goal(self, goal: Tensor) -> Tensor:
        return self.goal_encoder(goal)

    def _map_critic_embeds(self, u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        if not exists(self.phi_hyp):
            return u, v

        return self.phi_hyp(u), self.psi_hyp(v)

    def _pair_distance(self, u: Tensor, v: Tensor) -> Tensor:
        u, v = self._map_critic_embeds(u, v)
        return pair_goal_distance(
            u,
            v,
            distance_type = self.distance_type,
            cosine_scale = self.cosine_scale,
            hyperbolic_curvature = self.hyperbolic_curvature,
            hyperbolic_temperature = self.hyperbolic_temperature
        )

    def _contrastive_loss(
        self,
        u: Tensor,
        v: Tensor,
        *,
        valid_mask: Tensor | None = None,
        survival_mass: Tensor | None = None
    ) -> Tensor:
        u, v = self._map_critic_embeds(u, v)
        return parallel_contrastive_loss(
            u,
            v,
            distance_type = self.distance_type,
            lse_reg_weight = self.lse_reg_weight,
            cosine_scale = self.cosine_scale,
            hyperbolic_curvature = self.hyperbolic_curvature,
            hyperbolic_temperature = self.hyperbolic_temperature,
            valid_mask = valid_mask,
            survival_mass = survival_mass
        )

    def goal_distance(self, hidden: Tensor, goal_embed: Tensor) -> Tensor:
        return self._pair_distance(self.phi_head(hidden), goal_embed)

    def predict_survival_logits(self, state_or_hidden: Tensor, action: Tensor | None = None) -> Tensor:
        assert exists(self.survival_head), 'survival prediction requires predict_survival = True'
        if self.model_based:
            out = self.survival_head(state_or_hidden)
        else:
            assert exists(action), 'action is required to predict survival when model_based = False'
            out = self.survival_head(cat((state_or_hidden, action), dim = -1))
        return squeeze_last_if_singleton(out) if self.num_survival_heads == 1 else out

    def predict_survival(self, state_or_hidden: Tensor, action: Tensor | None = None) -> Tensor:
        return self.predict_survival_logits(state_or_hidden, action).sigmoid()

    def _survival_loss(
        self,
        h_past: Tensor,
        pred_hiddens: Tensor,
        wm_weights: Tensor,
        valid_wm: Tensor | None,
        survival_target: Tensor | None,
        survival_weight: Tensor | None,
        seq_survival_target: Tensor | None,
        seq_survival_weight: Tensor | None
    ) -> Tensor:
        zero = h_past.new_zeros(())
        if not exists(self.survival_head):
            return zero

        terms = []
        hw = self.survival_head_weights if (self.num_survival_heads > 1 and exists(self.survival_head_weights)) else (
            torch.ones(self.num_survival_heads, device = h_past.device, dtype = h_past.dtype) if self.num_survival_heads > 1 else None
        )

        if exists(survival_target):
            h = h_past.detach() if self.detach_survival_hidden else h_past
            terms.append(survival_bce_loss(self.predict_survival_logits(h), survival_target, weight = survival_weight, head_weights = hw))

        if exists(seq_survival_target):
            h_seq = pred_hiddens.detach() if self.detach_survival_hidden else pred_hiddens
            logits = self.predict_survival_logits(h_seq)
            bce = F.binary_cross_entropy_with_logits(logits, seq_survival_target.to(logits.dtype), reduction = 'none')

            w = seq_survival_weight.to(logits.dtype) if exists(seq_survival_weight) else torch.ones_like(bce)
            if exists(valid_wm):
                vw = valid_wm.to(logits.dtype)
                if vw.ndim < w.ndim:
                    vw = vw.unsqueeze(-1)
                w = w * vw

            per_k = (bce * w).sum(dim = 0) / w.sum(dim = 0).clamp(min = 1.)
            if self.num_survival_heads > 1:
                hw_t = hw.to(device = per_k.device, dtype = per_k.dtype) if torch.is_tensor(hw) else per_k.new_tensor(hw)
                per_k = (per_k * hw_t).sum(dim = -1) / hw_t.sum().clamp(min = 1e-8)
            terms.append((per_k * wm_weights).sum())

        return sum(terms) / len(terms) if terms else zero

    def _apply_survival_penalty(
        self,
        dists: Tensor,
        state_or_hidden: Tensor,
        action: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        if not exists(self.survival_head) or self.survival_penalty_weight <= 0.:
            return dists, None, None

        prob = self.predict_survival(state_or_hidden, action)
        penalty = multi_survival_distance_penalty(
            prob,
            head_weights = self.survival_head_weights,
            head_tolerances = self.survival_head_tolerances,
            eps = self.survival_eps,
            multi_head = self.num_survival_heads > 1
        )
        return dists + self.survival_penalty_weight * penalty, prob.detach().mean(), penalty.detach().mean()

    def representation_loss(
        self,
        past_state: Tensor,                        # (b d_s)
        future_goal: Tensor,                       # (b d_g)
        seq_states: Tensor | None = None,          # (b k+1 d_s)
        seq_actions: Tensor | None = None,         # (b k d_a)
        seq_future_goal: Tensor | None = None,     # (b d_g)
        *,
        past_action: Tensor | None = None,         # (b d_a) - required when model_based = False
        valid_wm: Tensor | None = None,            # (b k)
        valid_crl: Tensor | None = None,           # (b k)
        survival_mass: Tensor | None = None,       # (b,) - MW-InfoNCE weights
        survival_target: Tensor | None = None,     # (b,) - Z-encoder target in [0, 1]
        survival_weight: Tensor | None = None,     # (b,) - optional censoring/validity weight
        seq_survival_mass: Tensor | None = None,   # (b k) - rollout MW-InfoNCE weights
        seq_survival_target: Tensor | None = None, # (b k) - rollout Z-encoder target in [0, 1]
        seq_survival_weight: Tensor | None = None  # (b k) - rollout censoring/validity weight
    ) -> ReprLosses:

        # regular 1-step model-free CRL

        if not self.model_based:
            assert exists(past_action), 'past_action is required when model_based = False'
            crl_loss = self._contrastive_loss(
                self.state_action_encoder(cat((past_state, past_action), dim = -1)),
                self.encode_goal(future_goal),
                survival_mass = survival_mass
            )

            zero = crl_loss.new_zeros(())
            surv_loss = zero

            if exists(self.survival_head) and exists(survival_target):
                surv_logits = self.predict_survival_logits(past_state, past_action)
                hw = self.survival_head_weights if (self.num_survival_heads > 1 and exists(self.survival_head_weights)) else (
                    torch.ones(self.num_survival_heads, device = surv_logits.device, dtype = surv_logits.dtype) if self.num_survival_heads > 1 else None
                )
                surv_loss = survival_bce_loss(surv_logits, survival_target, weight = survival_weight, head_weights = hw)

            total = crl_loss + self.survival_loss_weight * surv_loss
            return ReprLosses(total, crl_loss.detach(), zero, zero, surv_loss.detach())

        assert exists(seq_states) and exists(seq_actions) and exists(seq_future_goal), 'sequence batch is required when model_based = True'
        wm_horizon = seq_actions.shape[1]

        # 1. step-0 real-state contrastive loss

        h_past = self.encode_state(past_state)
        crl_loss = self._contrastive_loss(
            self.phi_head(h_past),
            self.encode_goal(future_goal),
            survival_mass = survival_mass
        )

        # 2. multi-step latent dynamics rollout loss against stop-grad EMA targets

        s_start = seq_states[:, 0]
        if self.training and self.wm_state_noise > 0.:
            s_start = s_start + torch.randn_like(s_start) * self.wm_state_noise

        h_start = self.encode_state(s_start)
        if self.detach_wm_start:
            h_start = h_start.detach()

        pred_hiddens = self.encoder.rollout(h_start, seq_actions)  # (b k d)

        with torch.no_grad():
            target_hiddens = self.encode_state(seq_states[:, 1:], use_target = True)

        step_err = F.mse_loss(pred_hiddens, target_hiddens, reduction = 'none').mean(dim = -1)  # (b k)
        wm_weights = calc_step_weights(wm_horizon, mode = 'exp_decay', decay = self.wm_loss_decay, device = seq_states.device, dtype = seq_states.dtype)

        per_k_wm = masked_mean(step_err, valid_wm, dim = 0) if exists(valid_wm) else step_err.mean(dim = 0)
        wm_loss = (per_k_wm * wm_weights).sum()

        # 3. parallel contrastive goal-distance calibration across all K rolled-out hiddens

        roll_crl_loss = crl_loss.new_zeros(())
        if self.rollout_crl_weight > 0.:
            u_roll = rearrange(self.phi_head(pred_hiddens), 'b k d -> k b d')
            v_fut = self.encode_goal(seq_future_goal)
            mask_kb = rearrange(valid_crl, 'b k -> k b') if exists(valid_crl) else None
            mass_kb = rearrange(seq_survival_mass, 'b k -> k b') if exists(seq_survival_mass) else None

            per_k_crl = self._contrastive_loss(u_roll, v_fut, valid_mask = mask_kb, survival_mass = mass_kb)
            roll_crl_loss = (per_k_crl * wm_weights).sum()

        # 4. survival prediction head trained on real and rolled-out latents

        surv_loss = self._survival_loss(
            h_past,
            pred_hiddens,
            wm_weights,
            valid_wm,
            survival_target,
            survival_weight,
            seq_survival_target,
            seq_survival_weight
        )

        total = (
            crl_loss
            + self.wm_loss_weight * wm_loss
            + self.rollout_crl_weight * roll_crl_loss
            + self.survival_loss_weight * surv_loss
        )
        return ReprLosses(total, crl_loss.detach(), wm_loss.detach(), roll_crl_loss.detach(), surv_loss.detach())

    def actor_loss(
        self,
        actor: Module,
        state: Tensor,                       # (b d_s)
        goal: Tensor,                        # (b d_g)
        *,
        horizon: int | None = None,
        weight_mode: str = 'uniform',
        step_decay: float = 0.85,
        td_lambda: float = 0.85
    ) -> ActorLossOutput:

        # regular 1-step model-free actor update

        if not self.model_based:
            with frozen([self.state_action_encoder, self.goal_encoder, self.phi_hyp, self.psi_hyp, self.survival_head], eval_mode = True):
                action, ent = actor(cat((state, goal), dim = -1), deterministic = False)
                with torch.no_grad():
                    z_g = self.encode_goal(goal)

                dist = self._pair_distance(self.state_action_encoder(cat((state, action), dim = -1)), z_g)
                obj_dist, surv_prob, surv_pen = self._apply_survival_penalty(dist, state, action)

                ent_mean = ent.mean()
                loss = obj_dist.mean() - self.actor_entropy_weight * ent_mean

            d_mean = dist.detach().mean()
            return ActorLossOutput(loss, rearrange(dist.detach(), 'b -> b 1'), d_mean, d_mean, ent_mean.detach(), surv_prob, surv_pen)

        # model-based latent rollout with parallel goal-distance supervision across all H hiddens

        horizon = default(horizon, self.horizon)
        assert horizon >= 1
        batch = state.shape[0]

        with frozen([self.encoder, self.phi_head, self.goal_encoder, self.phi_hyp, self.psi_hyp, self.survival_head], eval_mode = True):
            with torch.no_grad():
                h = self.encode_state(state)
                z_g = self.encode_goal(goal)

            out_hiddens, entropies = [], []
            action_probe = (
                torch.zeros((batch, horizon, self.dim_action), device = state.device, dtype = state.dtype, requires_grad = True)
                if self.median_grad_clip else None
            )

            for t in range(horizon):
                h_in = h + torch.randn_like(h) * self.imag_latent_noise if (self.imag_latent_noise > 0. and t > 0) else h
                action, ent = actor(cat((h_in, z_g), dim = -1), deterministic = False)

                if exists(action_probe):
                    action = action + action_probe[:, t]

                h_next = self.encoder.step(h, action)
                out_hiddens.append(h_next)
                entropies.append(ent)

                h = decay_grad(h_next, self.bptt_grad_decay) if (self.bptt_grad_decay < 1. and t < horizon - 1) else h_next

            all_hiddens = stack(out_hiddens, dim = 1)                                # (b h d)
            dists = self.goal_distance(all_hiddens, rearrange(z_g, 'b d -> b 1 d'))  # (b h)
            obj_dists, surv_prob, surv_pen = self._apply_survival_penalty(dists, all_hiddens)

            weights = calc_step_weights(
                horizon,
                mode = weight_mode,
                decay = step_decay,
                td_lambda = td_lambda,
                device = state.device,
                dtype = state.dtype
            )
            per_traj = einsum(obj_dists, weights, 'b h, h -> b')

            if self.median_grad_clip and per_traj.requires_grad:
                per_traj = clip_by_median_grad(per_traj, action_probe, self.median_grad_clip_mult)

            ent_mean = stack(entropies, dim = 1).mean()
            loss = per_traj.mean() - self.actor_entropy_weight * ent_mean

        return ActorLossOutput(
            loss = loss,
            distances = dists.detach(),
            dist_first = dists[:, 0].detach().mean(),
            dist_last = dists[:, -1].detach().mean(),
            entropy = ent_mean.detach(),
            survival_prob = surv_prob,
            survival_penalty = surv_pen
        )

    @torch.no_grad()
    def act(
        self,
        actor: Module,
        state: Tensor,
        goal: Tensor,
        *,
        deterministic: bool = True
    ) -> Tensor:
        single = state.ndim == 1
        if single:
            state, goal = rearrange(state, 'd -> 1 d'), rearrange(goal, 'd -> 1 d')

        cond = cat((self.encode_state(state), self.encode_goal(goal)), dim = -1) if self.model_based else cat((state, goal), dim = -1)
        action, _ = actor(cond, deterministic = deterministic)
        return action[0] if single else action
