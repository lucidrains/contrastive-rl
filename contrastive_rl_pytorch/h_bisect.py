from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, arange, cat, stack
from torch.nn import LayerNorm, Linear, Module, Parameter, Sequential, SiLU
import torch.nn.functional as F

from einops import einsum, rearrange, reduce
from torch_einops_utils.device import fallback_from

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def l2norm(t: Tensor) -> Tensor:
    return F.normalize(t, dim = -1)

@fallback_from('mps')
def _matrix_exp(t: Tensor) -> Tensor:
    return torch.linalg.matrix_exp(t)

@fallback_from('mps')
def _cdist_exact(a: Tensor, b: Tensor) -> Tensor:
    return torch.cdist(a, b, p = 2., compute_mode = 'donot_use_mm_for_euclid_dist')

def _sinhc(z: Tensor) -> Tensor:
    z_sq = z.square()
    near_zero = z_sq < 0.0625
    safe_z = torch.where(near_zero, torch.ones_like(z), z)
    series = 1. + z_sq * (1. / 6. + z_sq * (1. / 120. + z_sq / 5040.))
    return torch.where(near_zero, series, safe_z.sinh() / safe_z)

# hyperboloid (Lorentz) model H^d_c - Klein et al. (2026) arXiv:2610.20009

def safe_norm(t: Tensor) -> Tensor:
    sq = reduce(t.square(), '... d -> ...', 'sum')
    is_pos = sq > 0.
    return torch.where(is_pos, torch.where(is_pos, sq, 1.).sqrt(), 0.)

def lift_to_hyperboloid(x_s: Tensor, curvature = 0.5) -> Tensor:
    # prepend time coordinate to place spatial vector on the hyperboloid
    x_0 = (reduce(x_s.square(), '... d -> ... 1', 'sum') + 1. / curvature).sqrt()
    return cat((x_0, x_s), dim = -1)

def hyperboloid_expmap_0(u: Tensor, curvature = 0.5, max_z = 35.) -> Tensor:
    # exponential map at the origin (uses Taylor series near zero)
    assert curvature > 0.

    z_sq = curvature * reduce(u.square(), '... d -> ... 1', 'sum')
    near_zero = z_sq < 0.0625

    z = torch.where(near_zero, 1., z_sq).sqrt().clamp(max = max_z)
    series = 1. + z_sq * (1. / 6. + z_sq * (1. / 120. + z_sq / 5040.))
    sinhc = torch.where(near_zero, series, z.sinh() / z)

    return lift_to_hyperboloid(sinhc * u, curvature)

def hyperboloid_logmap_0(x: Tensor, curvature = 0.5) -> Tensor:
    # exact inverse of hyperboloid_expmap_0: H^d_c -> T_o H^d_c (~ R^d)
    assert curvature > 0.

    sqrt_c = math.sqrt(curvature)
    x_s = x[..., 1:]
    a = sqrt_c * safe_norm(x_s)
    near_zero = a < 1e-3

    safe_a = torch.where(near_zero, torch.ones_like(a), a)
    a_sq = a.square()
    series = 1. - a_sq / 6. + (3. / 40.) * a_sq.square()
    ratio = torch.where(near_zero, series, safe_a.asinh() / safe_a)

    return x_s * rearrange(ratio, '... -> ... 1')

def hyperboloid_to_poincare(x: Tensor, curvature = 0.5, unit_ball = True) -> Tensor:
    # stereographic projection from H^d_c to the Poincare ball (unit ball by default)
    assert curvature > 0.

    sqrt_c = math.sqrt(curvature)
    x0, xs = x[..., :1], x[..., 1:]

    if unit_ball:
        return (sqrt_c * xs) / (sqrt_c * x0 + 1.).clamp(min = 1e-12)

    return xs / (x0 + 1. / sqrt_c).clamp(min = 1e-12)

def hyperboloid_minkowski_inner(x: Tensor, y: Tensor, *, all_pairs = False) -> Tensor:
    eq = '... i d, ... j d -> ... i j' if all_pairs else '... d, ... d -> ...'
    return einsum(x[..., 1:], y[..., 1:], eq) - einsum(x[..., :1], y[..., :1], eq)

def hyperboloid_geodesic_dist(
    x: Tensor,
    y: Tensor,
    *,
    curvature = 0.5,
    all_pairs = False,
    smoothened = True,
    eps = 1e-15
) -> Tensor:
    # cancellation-free hyperbolic geodesic distance
    assert curvature > 0.

    sqrt_c = math.sqrt(curvature)

    def polar(h: Tensor):
        t, s = h[..., 0], h[..., 1:]
        r = safe_norm(s)
        r_pos = r.clamp(min = eps)
        return t, r, (t + r).clamp(min = eps).sqrt(), r_pos.sqrt(), s / rearrange(r_pos, '... -> ... 1')

    x0, rx, ux, rx_s, x_hat = polar(x)
    y0, ry, uy, ry_s, y_hat = polar(y)

    if all_pairs:
        chord = _cdist_exact(x_hat, y_hat)
        x0, rx, ux, rx_s = (rearrange(t, '... i -> ... i 1') for t in (x0, rx, ux, rx_s))
        y0, ry, uy, ry_s = (rearrange(t, '... j -> ... 1 j') for t in (y0, ry, uy, ry_s))
    else:
        chord = safe_norm(x_hat - y_hat)

    radial = 0.5 * (rx - ry) * (1. + (rx + ry) / (x0 + y0).clamp(min = eps)) / (ux * uy)
    angular = 0.5 * sqrt_c * chord * rx_s * ry_s

    if smoothened:
        angular = torch.hypot(angular, torch.full_like(angular, 10. * torch.finfo(x.dtype).eps))

    return (2. / sqrt_c) * torch.hypot(radial, angular).asinh()

def hyperboloid_midpoint(x: Tensor, y: Tensor, *, curvature = 0.5) -> Tensor:
    # exact cancellation-free & overflow-free geodesic midpoint on H^d_c: (x + y) / (2 cosh(sqrt(c) d(x, y) / 2))
    assert curvature > 0.

    phi = rearrange(math.sqrt(curvature) * hyperboloid_geodesic_dist(x, y, curvature = curvature), '... -> ... 1')
    w = (-0.5 * phi).exp() / (1. + (-phi).exp())
    return lift_to_hyperboloid(w * (x[..., 1:] + y[..., 1:]), curvature)

def _hslerp_weights(phi: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    small = phi < 1e-3
    safe_phi = torch.where(small, torch.ones_like(phi), phi)

    denom_small = _sinhc(phi)
    wx_small = (1. - t) * _sinhc((1. - t) * phi) / denom_small
    wy_small = t * _sinhc(t * phi) / denom_small

    denom_large = -torch.expm1(-2. * safe_phi)
    wx_large = (-t * safe_phi).exp() * (-torch.expm1(-2. * (1. - t) * safe_phi)) / denom_large
    wy_large = (-(1. - t) * safe_phi).exp() * (-torch.expm1(-2. * t * safe_phi)) / denom_large

    return torch.where(small, wx_small, wx_large), torch.where(small, wy_small, wy_large)

def hslerp(x: Tensor, y: Tensor, t: Tensor, *, curvature = 0.5) -> Tensor:
    # overflow-free constant-speed geodesic interpolation on H^d_c
    assert curvature > 0.

    sqrt_c = math.sqrt(curvature)

    if x.ndim == 1 and y.ndim == 1 and t.ndim == 1:
        x_b, y_b, t_b = rearrange(x, 'd -> 1 d'), rearrange(y, 'd -> 1 d'), rearrange(t, 'k -> k 1')
    elif x.ndim == 2 and y.ndim == 2 and t.ndim == 1:
        x_b, y_b, t_b = rearrange(x, 'b d -> b 1 d'), rearrange(y, 'b d -> b 1 d'), rearrange(t, 'k -> 1 k 1')
    else:
        x_b, y_b = x, y
        t_b = rearrange(t, '... -> ... 1') if t.ndim == x.ndim - 1 else t

    phi = rearrange(sqrt_c * hyperboloid_geodesic_dist(x_b, y_b, curvature = curvature, smoothened = False), '... -> ... 1')
    wx, wy = _hslerp_weights(phi, t_b)
    return lift_to_hyperboloid(wx * x_b[..., 1:] + wy * y_b[..., 1:], curvature)

def _wrapped_normal_std(dphi: Tensor, alpha: float, sqrt_c: float, energy: str, eps: float) -> Tensor:
    dphi = dphi.clamp(min = eps)
    if energy == 'minkowski':
        return (alpha / (2. * dphi.cosh())).sqrt()
    coth = dphi.cosh() / dphi.sinh().clamp(min = eps)
    return (alpha / (2. * sqrt_c * coth)).sqrt()

def _sample_wrapped_normal(mean: Tensor, std: Tensor, curvature = 0.5, max_z = 35., generator = None) -> Tensor:
    # parallel-transport u ~ N(0, std^2 I) from T_o H^d_c to T_mean H^d_c (norm is preserved: ||v||_L = ||u||_2)
    sqrt_c = math.sqrt(curvature)
    x0, xs = mean[..., :1], mean[..., 1:]
    u = torch.empty_like(xs).normal_(generator = generator) * std
    dot = reduce(xs * u, '... d -> ... 1', 'sum')
    vs = u + (curvature * dot / (sqrt_c * x0 + 1.).clamp(min = 1e-12)) * xs
    z = rearrange((sqrt_c * safe_norm(u)).clamp(max = max_z), '... -> ... 1')
    return lift_to_hyperboloid(z.cosh() * xs + _sinhc(z) * vs, curvature)

# Lorentz isometry group SO^+(1, d): hyperbolic analogue of Cayley SO(d) transition

def lorentz_inverse(L: Tensor) -> Tensor:
    # exact inverse of L in SO^+(1, d): L^{-1} = J L^T J
    Lt = L.transpose(-1, -2).clone()
    Lt[..., 0, 1:] = -Lt[..., 0, 1:]
    Lt[..., 1:, 0] = -Lt[..., 1:, 0]
    return Lt

class LorentzIsometry(Module):
    def __init__(
        self,
        dim: int,
        *,
        mode: str = 'full',             # 'full' | 'rotation' | 'boost'
        max_boost: float = 1.5
    ):
        super().__init__()
        assert dim >= 1 and max_boost >= 0.
        assert mode in ('full', 'rotation', 'boost'), f'unknown lorentz mode {mode}'

        self.dim = dim
        self.mode = mode
        self.max_boost = max_boost

        self.rot_param = Parameter(torch.zeros(dim, dim)) if mode in ('full', 'rotation') else None
        self.boost_param = Parameter(torch.zeros(dim)) if mode in ('full', 'boost') else None

    def generator(self) -> Tensor:
        ref = default(self.rot_param, self.boost_param)
        X = torch.zeros(self.dim + 1, self.dim + 1, device = ref.device, dtype = ref.dtype)

        if exists(self.rot_param):
            X[1:, 1:] = self.rot_param - self.rot_param.T

        if exists(self.boost_param) and self.max_boost > 0.:
            b = self.boost_param
            bnorm = safe_norm(b)
            scale = torch.where(
                bnorm > 1e-7,
                self.max_boost * (bnorm / self.max_boost).tanh() / bnorm.clamp(min = 1e-7),
                torch.ones_like(bnorm)
            )
            b_capped = b * scale
            X[0, 1:] = b_capped
            X[1:, 0] = b_capped

        return X

    def matrix(self, power: float = 1.) -> Tensor:
        return _matrix_exp(power * self.generator())

    def powers(self, max_power: int) -> Tensor:
        X = self.generator()
        ks = arange(1, max_power + 1, device = X.device, dtype = X.dtype)
        return _matrix_exp(rearrange(ks, 'k -> k 1 1') * rearrange(X, 'i j -> 1 i j'))

    def forward(self, x: Tensor, *, power: float = 1., curvature: float | None = None) -> Tensor:
        L = self.matrix(power = power)
        y = einsum(L, x, 'i j, ... j -> ... i')
        return lift_to_hyperboloid(y[..., 1:], curvature) if exists(curvature) else y

# H-Bisect: Bank-Free Recursive Hyperbolic Bisection (Gemini Neon et al.)

class HyperbolicMidpointNet(Module):
    """Bank-free hyperbolic midpoint predictor M_theta(z0, zg[, cond]) -> H^d_c."""
    def __init__(
        self,
        dim: int,
        *,
        dim_cond: int = 0,
        dim_hidden: int = 128,
        depth: int = 3,
        curvature: float = 0.5
    ):
        super().__init__()
        assert dim >= 1 and dim_cond >= 0 and depth >= 2 and curvature > 0.

        self.dim = dim
        self.dim_cond = dim_cond
        self.curvature = curvature

        layers = [Linear(3 * dim + dim_cond, dim_hidden), LayerNorm(dim_hidden), SiLU()]
        for _ in range(depth - 2):
            layers += [Linear(dim_hidden, dim_hidden), LayerNorm(dim_hidden), SiLU()]
        layers.append(Linear(dim_hidden, dim))
        self.net = Sequential(*layers)

    def forward(self, z0: Tensor, zg: Tensor, cond: Tensor | None = None) -> Tensor:
        p0 = hyperboloid_to_poincare(z0, curvature = self.curvature)
        pg = hyperboloid_to_poincare(zg, curvature = self.curvature)
        ray = l2norm(hyperboloid_midpoint(z0, zg, curvature = self.curvature)[..., 1:])
        feats = (p0, pg, ray, cond) if exists(cond) else (p0, pg, ray)
        return hyperboloid_expmap_0(self.net(cat(feats, dim = -1)), curvature = self.curvature)

    def loss(self, za: Tensor, zb: Tensor, zm: Tensor, cond: Tensor | None = None) -> Tensor:
        pred = self.forward(za, zb, cond = cond)
        return hyperboloid_geodesic_dist(pred, zm.detach(), curvature = self.curvature).mean()

class HBisectPlan(NamedTuple):
    waypoints: Tensor
    num_waypoints: int
    selected_index: int | Tensor | None
    subgoal: Tensor | None

def h_bisect_plan(
    state_embed: Tensor,
    goal_embed: Tensor,
    midpoint_fn = None,                 # HyperbolicMidpointNet(z0, zg[, cond]) -> H^d_c (omit for closed-form H-Slerp)
    *,
    lorentz = None,                     # optional LorentzIsometry or (d+1, d+1) SO^+(1, d) matrix
    cond: Tensor | None = None,         # optional belief / context passed to midpoint_fn
    curvature = 0.5,
    num_waypoints = None,               # K (bisection depth), None -> infer
    max_num_waypoints = 4,              # K_max
    k_temperature = 0.1,                # eta, 0. -> argmax (when lorentz is provided)
    alpha = 0.,                         # wrapped-normal exploration weight, 0. -> deterministic
    threshold = -2.,                    # epsilon on score (higher = more reachable, e.g. -d_H >= threshold)
    energy = 'geodesic',                # 'geodesic' | 'minkowski'
    eps = 1e-7,
    score_fn = None,                    # (state, waypoints) -> score (higher = more reachable)
    generator = None
) -> HBisectPlan:
    """
    H-Bisect: bank-free recursive hyperbolic waypoint planning on H^d_c (Gemini Neon et al.).
    Drop-in hyperbolic counterpart to `c_slerp_plan`; accepts 1D `(d + 1,)` or batched 2D `(b, d + 1)`.
    """
    assert state_embed.ndim in (1, 2) and goal_embed.shape == state_embed.shape
    assert curvature > 0. and 0 <= default(num_waypoints, max_num_waypoints) and alpha >= 0.
    assert energy in ('geodesic', 'minkowski')

    unbatched = state_embed.ndim == 1
    z0, zg = (lift_to_hyperboloid(t[..., 1:], curvature) for t in (state_embed, goal_embed))

    if unbatched:
        z0, zg = rearrange(z0, 'd -> 1 d'), rearrange(zg, 'd -> 1 d')
        cond = rearrange(cond, 'd -> 1 d') if (exists(cond) and cond.ndim == 1) else cond

    batch, device, dtype = z0.shape[0], z0.device, z0.dtype
    sqrt_c = math.sqrt(curvature)
    max_k = int(default(num_waypoints, max_num_waypoints))

    has_lorentz = exists(lorentz)
    is_lorentz_module = isinstance(lorentz, LorentzIsometry)
    lorentz_powers = lorentz_gen = k_eff = None
    target_comoving = zg
    k = max_k

    # K-selection via Lorentz powers L^{k+1} (mirrors C-Slerp eqs. 12 - 14)

    if has_lorentz:
        num_cand = max_k + 1
        if is_lorentz_module:
            lorentz_gen = lorentz.generator().to(device = device, dtype = dtype)
            lorentz_powers = lorentz.powers(num_cand).to(device = device, dtype = dtype)
        else:
            L_mat = lorentz.to(device = device, dtype = dtype)
            lorentz_powers = stack([torch.linalg.matrix_power(L_mat, i) for i in range(1, num_cand + 1)])

        transformed_goals = lift_to_hyperboloid(einsum(lorentz_powers, zg, 'k i j, b j -> b k i')[..., 1:], curvature)

        if exists(num_waypoints):
            k = int(num_waypoints)
            target_comoving = transformed_goals[:, k]
            k_eff = torch.full((batch,), float(k + 1), device = device, dtype = dtype)
        else:
            z0_exp = rearrange(z0, 'b d -> b 1 d').expand_as(transformed_goals)
            alignments = (
                -hyperboloid_geodesic_dist(z0_exp, transformed_goals, curvature = curvature, smoothened = False)
                if energy == 'geodesic'
                else hyperboloid_minkowski_inner(z0_exp, transformed_goals)
            )

            if k_temperature > 0.:
                probs = (alignments / k_temperature).softmax(dim = -1)
                k_per_b = rearrange(torch.multinomial(probs, 1, generator = generator), 'b 1 -> b')
            else:
                k_per_b = alignments.argmax(dim = -1)

            k = int(k_per_b[0].item()) if unbatched else max_k
            if unbatched or is_lorentz_module:
                target_comoving = transformed_goals[arange(batch, device = device), k_per_b]
                k_eff = (k_per_b + 1).to(dtype)
            else:
                target_comoving = transformed_goals[:, k]
                k_eff = torch.full((batch,), float(k + 1), device = device, dtype = dtype)

    # generate K interior waypoints on H^d_c

    if k == 0:
        waypoints = rearrange(zg, 'b d -> b 1 d')
    elif exists(midpoint_fn):
        # recursive hyperbolic bisection: w_0 = z_g, w_m = M_theta(z_0, w_{m-1}[, cond])
        chain = [zg]
        sub = zg
        d_cur_sub = hyperboloid_geodesic_dist(z0, sub, curvature = curvature, smoothened = False)

        for _ in range(k):
            nxt = midpoint_fn(z0, sub, cond) if exists(cond) else midpoint_fn(z0, sub)

            if alpha > 0.:
                std = _wrapped_normal_std(0.5 * sqrt_c * d_cur_sub, alpha, sqrt_c, energy, eps)
                nxt = _sample_wrapped_normal(nxt, rearrange(std, 'b -> b 1'), curvature = curvature, generator = generator)

            d_cur_nxt = hyperboloid_geodesic_dist(z0, nxt, curvature = curvature, smoothened = False)
            valid = (d_cur_nxt > 1e-4) & (d_cur_nxt < d_cur_sub - 1e-4)
            sub = torch.where(rearrange(valid, 'b -> b 1'), nxt, sub)
            d_cur_sub = torch.where(valid, d_cur_nxt, d_cur_sub)
            chain.append(sub)

        chain.reverse()
        waypoints = stack(chain, dim = 1)
    else:
        # closed-form ambient hyperbolic slerp (H-Slerp / HC-Slerp)
        t = arange(1, k + 1, device = device, dtype = dtype) / (k + 1)
        comoving = hslerp(z0, target_comoving, t, curvature = curvature)

        if alpha > 0.:
            dphi = sqrt_c * hyperboloid_geodesic_dist(z0, target_comoving, curvature = curvature, smoothened = False) / (k + 1)
            std = _wrapped_normal_std(dphi, alpha, sqrt_c, energy, eps)
            comoving = _sample_wrapped_normal(comoving, rearrange(std, 'b -> b 1 1'), curvature = curvature, generator = generator)

        if has_lorentz:
            if is_lorentz_module and not exists(num_waypoints):
                exps = -(rearrange(t, 'k -> 1 k') * rearrange(k_eff, 'b -> b 1'))
                L_inv = _matrix_exp(rearrange(exps, 'b k -> b k 1 1') * rearrange(lorentz_gen, 'i j -> 1 1 i j'))
                means = lift_to_hyperboloid(einsum(L_inv, comoving, 'b k i j, b k j -> b k i')[..., 1:], curvature)
            else:
                L_inv = lorentz_inverse(lorentz_powers[:k])
                means = lift_to_hyperboloid(einsum(L_inv, comoving, 'k i j, b k j -> b k i')[..., 1:], curvature)
        else:
            means = comoving

        waypoints = cat((means, rearrange(zg, 'b d -> b 1 d')), dim = 1)

    # furthest reachable waypoint, eq. 15

    if unbatched:
        z0, waypoints = z0[0], waypoints[0]

    scores = score_fn(z0, waypoints) if exists(score_fn) else None
    selected_index = subgoal = None

    if exists(scores):
        positions = arange(k + 1, device = device)
        selected_index = torch.where(scores >= threshold, positions, -1).max(dim = -1).values.clamp(min = 0)

        if unbatched:
            selected_index = selected_index.item()
            subgoal = waypoints[selected_index]
        else:
            subgoal = waypoints[arange(batch, device = device), selected_index]

    return HBisectPlan(waypoints, k, selected_index, subgoal)
