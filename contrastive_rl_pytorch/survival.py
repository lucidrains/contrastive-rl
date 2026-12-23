from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np
import torch
from torch import Tensor, cat, is_tensor, stack
from torch import nn
from torch.nn import LayerNorm, Linear, Module, ModuleList, Sequential, SiLU
import torch.nn.functional as F

from einops import rearrange

# Arrive and Survive: Scaling Safe Goal-Conditioned Policy Learning from One-Bit Failure Signals
# Li et al. (2026) - https://arxiv.org/abs/2608.26571

DEFAULT_SUCCESS_KEYS = ('success', 'is_success')

# helpers

def exists(v):
    return v is not None

def cast_tuple(t):
    return (t,) if isinstance(t, str) else tuple(t)

def squeeze_last_if_singleton(t: Tensor) -> Tensor:
    return rearrange(t, '... 1 -> ...') if t.ndim > 0 and t.shape[-1] == 1 else t

def to_bool_array(v) -> np.ndarray:
    if is_tensor(v):
        return v.detach().cpu().numpy().astype(bool)
    return np.asarray(v, dtype = bool)

def is_scalar_value(v) -> bool:
    if isinstance(v, (bool, np.bool_, int, float)):
        return True
    return (isinstance(v, np.ndarray) or is_tensor(v)) and v.ndim == 0

def dict_has_success(d, keys: tuple[str, ...]) -> bool:
    if not isinstance(d, dict):
        return False

    for key in keys:
        if key in d:
            return bool(d[key])

    return False

# gymnasium info['success'] / info['is_success'] -> one-bit failure & survival signals

def extract_success_from_info(
    info,
    *,
    num_envs: int | None = None,
    success_keys: str | tuple[str, ...] = DEFAULT_SUCCESS_KEYS
) -> bool | np.ndarray:
    fallback = np.zeros(num_envs, dtype = bool) if exists(num_envs) else False

    if not exists(info):
        return fallback

    keys = cast_tuple(success_keys)

    if isinstance(info, (list, tuple)):
        return np.asarray([dict_has_success(d, keys) for d in info], dtype = bool)

    if not isinstance(info, dict):
        return fallback

    for key in keys:
        if key not in info:
            continue

        val = info[key]
        if is_scalar_value(val):
            flag = bool(val.item()) if is_tensor(val) else bool(val)
            return np.full(num_envs, flag, dtype = bool) if exists(num_envs) else flag

        arr = to_bool_array(val)
        if f'_{key}' in info:
            arr = arr & to_bool_array(info[f'_{key}'])
        return arr

    final_info = info.get('final_info')
    if not exists(final_info):
        return fallback

    if isinstance(final_info, dict):
        arr = extract_success_from_info(final_info, num_envs = num_envs, success_keys = keys)
        return to_bool_array(arr) & to_bool_array(info['_final_info']) if '_final_info' in info else arr

    return np.asarray([dict_has_success(d, keys) for d in final_info], dtype = bool)

def is_catastrophic_failure(
    terminated,
    info = None,
    *,
    success_keys: str | tuple[str, ...] = DEFAULT_SUCCESS_KEYS
):
    # terminated and not (info['success'] or info['is_success'])

    if is_tensor(terminated):
        term = terminated.bool()
        num_envs = term.shape[0] if term.ndim > 0 else None
        succ = extract_success_from_info(info, num_envs = num_envs, success_keys = success_keys)
        return term & ~torch.as_tensor(succ, device = term.device, dtype = torch.bool)

    if isinstance(terminated, np.ndarray) and terminated.ndim > 0:
        term = terminated.astype(bool)
        succ = extract_success_from_info(info, num_envs = term.shape[0], success_keys = success_keys)
        return term & ~to_bool_array(succ)

    return bool(terminated) and not bool(extract_success_from_info(info, success_keys = success_keys))

def survived_from_gym(
    terminated,
    truncated = False,
    info = None,
    *,
    success_keys: str | tuple[str, ...] = DEFAULT_SUCCESS_KEYS
):
    # at episode end: True iff info['success'/'is_success'] or (truncated and not terminated)

    failed = is_catastrophic_failure(terminated, info, success_keys = success_keys)
    return ~failed if (is_tensor(failed) or isinstance(failed, np.ndarray)) else not failed

# survival mass (hat_Z_t) and survival predictor targets

class SurvivalTargets(NamedTuple):
    survival_mass: Tensor      # realized survival mass hat_Z_t in [0, 1] for optional MW-InfoNCE (eq. 9, 15)
    survival_target: Tensor    # target survival probability in [0, 1] for Z-encoder BCE (eq. 19, A.40)
    survival_weight: Tensor    # validity / right-censoring weight in [0, 1]

class MultiSurvivalTargets(NamedTuple):
    survival_mass: Tensor        # (..., num_heads) per-head realized survival mass hat_Z_t^(m)
    survival_target: Tensor      # (..., num_heads) per-head target survival probability in [0, 1]
    survival_weight: Tensor      # (..., num_heads) per-head validity / right-censoring weight
    joint_survival_mass: Tensor  # (...) product across heads prod_m hat_Z_t^(m) for optional MW-InfoNCE

def calc_survival_targets(
    steps_to_end: Tensor,
    failed: Tensor | None = None,
    discount: float | Tensor = 0.99,
    *,
    survived: Tensor | None = None,
    truncated: Tensor | None = None,
    state_level: bool = False,
    monte_carlo: bool = False,
    censor_truncated: bool = True,
    eps: float = 1e-7
) -> SurvivalTargets:
    assert exists(failed) ^ exists(survived), 'pass exactly one of `failed` or `survived`'

    device = steps_to_end.device
    failed = ~survived.to(device = device, dtype = torch.bool) if exists(survived) else failed.to(device = device, dtype = torch.bool)
    is_truncated = truncated.to(device = device, dtype = torch.bool) & ~failed if exists(truncated) else torch.zeros_like(failed)
    gamma = discount.to(device = device, dtype = torch.float32) if is_tensor(discount) else torch.as_tensor(float(discount), device = device, dtype = torch.float32)

    pre_failure_steps = (steps_to_end if state_level else (steps_to_end - 1)).clamp(min = 0)
    observed_safe_steps = steps_to_end.clamp(min = 0)

    failed_mass = 1. - gamma ** pre_failure_steps.float()
    survival_mass = torch.where(failed, failed_mass, torch.ones_like(failed_mass))

    if not monte_carlo:
        # Rao-Blackwellized analytical expectation E_H[Y | tau] = hat_Z_tau (eq. A.40)
        trunc_weight = 1. - gamma ** observed_safe_steps.float()
        survival_weight = torch.where(is_truncated, trunc_weight, torch.ones_like(trunc_weight)) if censor_truncated else torch.ones_like(survival_mass)
        return SurvivalTargets(survival_mass, survival_mass, survival_weight)

    u = torch.rand(steps_to_end.shape, device = device, dtype = torch.float32)
    safe_gamma = gamma.clamp(min = eps, max = 1. - eps)
    horizon = (torch.log1p(-u.clamp(max = 1. - eps)) / safe_gamma.log()).floor().long() + 1

    survival_target = torch.where(failed, pre_failure_steps >= horizon, torch.ones_like(failed)).float()
    survival_weight = torch.where(is_truncated, observed_safe_steps >= horizon, torch.ones_like(failed)).float() if censor_truncated else torch.ones_like(survival_target)

    return SurvivalTargets(survival_mass, survival_target, survival_weight)

def calc_multi_survival_targets(
    steps_to_end: Tensor,
    failed: Tensor | None = None,
    discounts: float | Sequence[float] | Tensor = 0.99,
    *,
    survived: Tensor | None = None,
    truncated: Tensor | None = None,
    state_level: bool = False,
    monte_carlo: bool = False,
    censor_truncated: bool = True,
    eps: float = 1e-7
) -> MultiSurvivalTargets:
    """
    Factorized multi-head Safe-CRL targets across M distinct one-bit failure channels
    with per-head hazard discounts gamma_1, ..., gamma_M.
    Expects trailing head dimension M on `steps_to_end` and `failed`/`survived`.
    """
    device = steps_to_end.device
    num_heads = steps_to_end.shape[-1]

    if is_tensor(discounts):
        gamma = discounts.to(device = device, dtype = torch.float32)
    elif isinstance(discounts, (list, tuple)):
        assert len(discounts) == num_heads, f'expected {num_heads} discounts, got {len(discounts)}'
        gamma = torch.tensor(discounts, device = device, dtype = torch.float32)
    else:
        gamma = torch.full((num_heads,), float(discounts), device = device, dtype = torch.float32)

    out = calc_survival_targets(
        steps_to_end,
        failed = failed,
        discount = gamma,
        survived = survived,
        truncated = truncated,
        state_level = state_level,
        monte_carlo = monte_carlo,
        censor_truncated = censor_truncated,
        eps = eps
    )
    joint_mass = out.survival_mass.prod(dim = -1)
    return MultiSurvivalTargets(out.survival_mass, out.survival_target, out.survival_weight, joint_mass)

# policy extraction penalty and BCE loss

def _to_head_tensor(values: float | Sequence[float | None] | Tensor, num_heads: int, ref: Tensor) -> tuple[Tensor, Tensor]:
    if is_tensor(values):
        t = values.to(device = ref.device, dtype = ref.dtype)
        if t.ndim == 0:
            t = t.expand(num_heads)
        return t, torch.ones(num_heads, device = ref.device, dtype = torch.bool)

    if isinstance(values, (list, tuple)):
        assert len(values) == num_heads, f'expected {num_heads} head values, got {len(values)}'
        mask = torch.tensor([exists(v) for v in values], device = ref.device, dtype = torch.bool)
        vals = torch.tensor([float(v) if exists(v) else 1. for v in values], device = ref.device, dtype = ref.dtype)
        return vals, mask

    vals = torch.full((num_heads,), float(values), device = ref.device, dtype = ref.dtype)
    return vals, torch.ones(num_heads, device = ref.device, dtype = torch.bool)

def survival_distance_penalty(
    prob_survival: Tensor,
    *,
    tolerance: float | None = None,
    eps: float = 1e-6
) -> Tensor:
    # -log(prob_survival + eps) added to goal distance during policy extraction (Li et al. 2026, eq. 20)
    pen = -(prob_survival + eps).log()
    if exists(tolerance):
        assert 0. < float(tolerance) <= 1., f'tolerance must lie in (0, 1], got {tolerance}'
        pen = F.relu(pen - (-math.log(float(tolerance))))
    return pen

def multi_survival_distance_penalty(
    prob_survival: Tensor,
    *,
    head_weights: float | Sequence[float] | Tensor | None = None,
    head_tolerances: float | Sequence[float | None] | Tensor | None = None,
    eps: float = 1e-6,
    multi_head: bool | None = None
) -> Tensor:
    """
    Aggregates factorized Safe-CRL log-barrier penalties across M heads:
      sum_m w_m * pen(p_m; tau_m, eps)
    When single-head (no trailing head axis), matches `survival_distance_penalty`.
    """
    is_multi = multi_head if exists(multi_head) else (
        exists(head_weights) and isinstance(head_weights, (list, tuple, Tensor))
        or exists(head_tolerances) and isinstance(head_tolerances, (list, tuple, Tensor))
    )

    if not is_multi:
        tol = float(head_tolerances) if exists(head_tolerances) else None
        pen = survival_distance_penalty(prob_survival, tolerance = tol, eps = eps)
        return pen * float(head_weights) if exists(head_weights) else pen

    num_heads = prob_survival.shape[-1]
    pen = -(prob_survival + eps).log()

    if exists(head_tolerances):
        tols, has_tol = _to_head_tensor(head_tolerances, num_heads, prob_survival)
        thresh = -(tols.clamp(min = eps, max = 1.)).log()
        pen = torch.where(has_tol, F.relu(pen - thresh), pen)

    if exists(head_weights):
        weights, _ = _to_head_tensor(head_weights, num_heads, prob_survival)
        pen = pen * weights

    return pen.sum(dim = -1)

def survival_bce_loss(
    logits: Tensor,
    target: Tensor,
    weight: Tensor | None = None,
    *,
    head_weights: Sequence[float] | Tensor | None = None
) -> Tensor:
    if not exists(head_weights):
        logits = squeeze_last_if_singleton(logits)

    per_sample = F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction = 'none')

    if exists(head_weights):
        num_heads = logits.shape[-1]
        hw, _ = _to_head_tensor(head_weights, num_heads, logits)
        reduce_dims = tuple(range(per_sample.ndim - 1))

        if exists(weight):
            w = weight.to(logits.dtype)
            per_head = (per_sample * w).sum(dim = reduce_dims) / w.sum(dim = reduce_dims).clamp(min = 1.)
        else:
            per_head = per_sample.mean(dim = reduce_dims)

        return (per_head * hw).sum() / hw.sum().clamp(min = 1e-8)

    if not exists(weight):
        return per_sample.mean()

    weight = weight.to(logits.dtype)
    return (per_sample * weight).sum() / weight.sum().clamp(min = 1.)

# lightweight survival predictor Z_psi(x) -> logit(s), sigmoid(logit) = P(survive)

class SurvivalPredictor(Module):
    def __init__(
        self,
        dim_in: int,
        dim_hidden: int = 256,
        depth: int = 3,
        *,
        num_heads: int = 1
    ):
        super().__init__()
        assert depth >= 1 and num_heads >= 1
        self.num_heads = num_heads

        self.proj_in = Sequential(Linear(dim_in, dim_hidden), LayerNorm(dim_hidden), SiLU())
        self.blocks = ModuleList([
            Sequential(
                LayerNorm(dim_hidden),
                Linear(dim_hidden, dim_hidden),
                SiLU(),
                Linear(dim_hidden, dim_hidden)
            )
            for _ in range(depth - 1)
        ])
        self.norm_out = LayerNorm(dim_hidden)
        self.proj_out = Linear(dim_hidden, num_heads)

    def forward(self, x: Tensor) -> Tensor:
        h = self.proj_in(x)
        for block in self.blocks:
            h = h + block(h)
        out = self.proj_out(self.norm_out(h))
        return squeeze_last_if_singleton(out) if self.num_heads == 1 else out

    def prob(self, x: Tensor) -> Tensor:
        return self.forward(x).sigmoid()

    def joint_prob(self, x: Tensor) -> Tensor:
        p = self.prob(x)
        return p.prod(dim = -1) if self.num_heads > 1 else p

    def min_head_prob(self, x: Tensor) -> Tensor:
        p = self.prob(x)
        return p.amin(dim = -1) if self.num_heads > 1 else p

class TwinSurvivalPredictor(Module):
    """
    Pessimistic ensemble (default: twin min) Safe-CRL survival critic supporting
    single-head or factorized multi-head survival prediction with optional action encoding.
    """
    def __init__(
        self,
        dim_state: int,
        dim_action: int = 0,
        *,
        num_heads: int = 1,
        dim_action_embed: int = 64,
        dim_hidden: int = 256,
        depth: int = 3,
        num_ensemble: int = 2,
        separate_heads: bool = False
    ):
        super().__init__()
        assert num_heads >= 1 and num_ensemble >= 1
        self.dim_state = dim_state
        self.dim_action = dim_action
        self.num_heads = num_heads
        self.num_ensemble = num_ensemble
        self.separate_heads = bool(separate_heads and num_heads > 1)

        in_dim = dim_state + (dim_action_embed if dim_action > 0 else 0)

        self.action_encs = ModuleList([
            Sequential(
                Linear(dim_action, dim_action_embed),
                LayerNorm(dim_action_embed),
                SiLU(),
                Linear(dim_action_embed, dim_action_embed),
                LayerNorm(dim_action_embed),
                SiLU(),
            )
            if dim_action > 0 else nn.Identity()
            for _ in range(num_ensemble)
        ])

        # Multiplicative FiLM gating lets state-action safety boundaries (e.g. in_vicinity(s) AND moving(a)) sharpen rapidly
        self.state_films = ModuleList([
            Linear(dim_action_embed, dim_state * 2)
            if dim_action > 0 else nn.Identity()
            for _ in range(num_ensemble)
        ])
        if dim_action > 0:
            for film in self.state_films:
                nn.init.zeros_(film.weight)
                nn.init.zeros_(film.bias)

        if self.separate_heads:
            self.predictors = ModuleList([
                ModuleList([SurvivalPredictor(in_dim, dim_hidden = dim_hidden, depth = depth, num_heads = 1) for _ in range(num_heads)])
                for _ in range(num_ensemble)
            ])
        else:
            self.predictors = ModuleList([
                SurvivalPredictor(in_dim, dim_hidden = dim_hidden, depth = depth, num_heads = num_heads)
                for _ in range(num_ensemble)
            ])

    def _encode_in(self, idx: int, state: Tensor, action: Tensor | None = None) -> Tensor:
        if self.dim_action <= 0:
            return state
        assert exists(action), 'action is required when dim_action > 0'
        act_emb = self.action_encs[idx](action)
        scale, shift = self.state_films[idx](act_emb).chunk(2, dim = -1)
        mod_state = state * (1. + scale.tanh()) + shift
        return cat((mod_state, act_emb), dim = -1)

    def logits(self, state: Tensor, action: Tensor | None = None) -> tuple[Tensor, ...]:
        outs = []
        for idx, pred in enumerate(self.predictors):
            x = self._encode_in(idx, state, action)
            if self.separate_heads:
                outs.append(stack([head(x) for head in pred], dim = -1))
            else:
                outs.append(pred(x))
        return tuple(outs)

    def min_prob(self, state: Tensor, action: Tensor | None = None) -> Tensor:
        probs = stack([l.sigmoid() for l in self.logits(state, action)], dim = 0)
        return probs.amin(dim = 0)

    def joint_prob(self, state: Tensor, action: Tensor | None = None) -> Tensor:
        p = self.min_prob(state, action)
        return p.prod(dim = -1) if self.num_heads > 1 else p

    def penalty(
        self,
        state: Tensor,
        action: Tensor | None = None,
        *,
        head_weights: float | Sequence[float] | Tensor | None = None,
        head_tolerances: float | Sequence[float | None] | Tensor | None = None,
        eps: float = 1e-6
    ) -> Tensor:
        return multi_survival_distance_penalty(
            self.min_prob(state, action),
            head_weights = head_weights,
            head_tolerances = head_tolerances,
            eps = eps,
            multi_head = self.num_heads > 1
        )

    def loss(
        self,
        state: Tensor,
        action: Tensor | None,
        targets: SurvivalTargets | MultiSurvivalTargets | Tensor,
        *,
        weight: Tensor | None = None,
        head_weights: Sequence[float] | Tensor | None = None
    ) -> Tensor:
        if isinstance(targets, (SurvivalTargets, MultiSurvivalTargets)):
            tgt = targets.survival_target
            w = targets.survival_weight if not exists(weight) else weight
        else:
            tgt, w = targets, weight

        hw = head_weights
        if not exists(hw) and self.num_heads > 1:
            hw = torch.ones(self.num_heads, device = state.device, dtype = state.dtype)

        return sum(survival_bce_loss(l, tgt, weight = w, head_weights = hw) for l in self.logits(state, action))
