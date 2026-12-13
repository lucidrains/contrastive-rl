from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, is_tensor
from torch import nn
from torch.nn import LayerNorm, Linear, Module, Sequential, SiLU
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

# policy extraction penalty and BCE loss

def survival_distance_penalty(prob_survival: Tensor, *, eps: float = 1e-6) -> Tensor:
    # -log(prob_survival + eps) added to goal distance during policy extraction (Li et al. 2026, eq. 20)
    return -(prob_survival + eps).log()

def survival_bce_loss(logits: Tensor, target: Tensor, weight: Tensor | None = None) -> Tensor:
    logits = squeeze_last_if_singleton(logits)
    per_sample = F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction = 'none')

    if not exists(weight):
        return per_sample.mean()

    weight = weight.to(logits.dtype)
    return (per_sample * weight).sum() / weight.sum().clamp(min = 1.)

# lightweight survival predictor Z_psi(x) -> logit, sigmoid(logit) = P(survive)

class SurvivalPredictor(Module):
    def __init__(
        self,
        dim_in: int,
        dim_hidden: int = 256,
        depth: int = 3
    ):
        super().__init__()
        assert depth >= 1

        self.proj_in = Sequential(Linear(dim_in, dim_hidden), LayerNorm(dim_hidden), SiLU())
        self.blocks = nn.ModuleList([
            Sequential(
                LayerNorm(dim_hidden),
                Linear(dim_hidden, dim_hidden),
                SiLU(),
                Linear(dim_hidden, dim_hidden)
            )
            for _ in range(depth - 1)
        ])
        self.norm_out = LayerNorm(dim_hidden)
        self.proj_out = Linear(dim_hidden, 1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.proj_in(x)
        for block in self.blocks:
            h = h + block(h)
        return squeeze_last_if_singleton(self.proj_out(self.norm_out(h)))

    def prob(self, x: Tensor) -> Tensor:
        return self.forward(x).sigmoid()
