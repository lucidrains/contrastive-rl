from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, arange, cat, stack
from torch.nn import LayerNorm, Linear, Module, Parameter, Sequential, SiLU
import torch.nn.functional as F

from einops import einsum, rearrange, reduce, repeat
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

def _sinhc_series(z_sq: Tensor) -> Tensor:
    return 1. + z_sq * (1. / 6. + z_sq * (1. / 120. + z_sq * (1. / 5040. + z_sq / 362880.)))

def _sinhc(z: Tensor) -> Tensor:
    z_sq = z.square()
    near_zero = z_sq < 0.0625
    safe_z = torch.where(near_zero, torch.ones_like(z), z)
    small_z_sq = torch.where(near_zero, z_sq, torch.zeros_like(z_sq))
    return torch.where(near_zero, _sinhc_series(small_z_sq), safe_z.sinh() / safe_z)

# hyperboloid (Lorentz) model - Klein et al. (2026) arXiv:2610.20009

def safe_norm(t: Tensor) -> Tensor:
    sq = reduce(t.square(), '... d -> ...', 'sum')
    is_pos = sq > 0.
    return torch.where(is_pos, torch.where(is_pos, sq, 1.).sqrt(), 0.)

def lift_to_hyperboloid(x_s: Tensor, curvature = 0.5) -> Tensor:
    x_0 = (reduce(x_s.square(), '... d -> ... 1', 'sum') + 1. / curvature).sqrt()
    return cat((x_0, x_s), dim = -1)

def hyperboloid_expmap_0(u: Tensor, curvature = 0.5, max_z = 35.) -> Tensor:
    assert curvature > 0.

    z_sq = curvature * reduce(u.square(), '... d -> ... 1', 'sum')
    near_zero = z_sq < 0.0625

    raw_z = torch.where(near_zero, 1., z_sq).sqrt()
    z = raw_z.clamp(max = max_z)
    small_z_sq = torch.where(near_zero, z_sq, torch.zeros_like(z_sq))
    sinhc = torch.where(near_zero, _sinhc_series(small_z_sq), z.sinh() / raw_z)

    return lift_to_hyperboloid(sinhc * u, curvature)

def hyperboloid_logmap_0(x: Tensor, curvature = 0.5) -> Tensor:
    assert curvature > 0.

    sqrt_c = math.sqrt(curvature)
    x_s = x[..., 1:]
    a = sqrt_c * safe_norm(x_s)
    near_zero = a < 1e-3

    safe_a = torch.where(near_zero, torch.ones_like(a), a)
    small_a_sq = torch.where(near_zero, a, torch.zeros_like(a)).square()
    series = 1. - small_a_sq / 6. + (3. / 40.) * small_a_sq.square()
    ratio = torch.where(near_zero, series, safe_a.asinh() / safe_a)

    return x_s * rearrange(ratio, '... -> ... 1')

def hyperboloid_to_poincare(x: Tensor, curvature = 0.5, unit_ball = True) -> Tensor:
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
    assert curvature > 0.

    phi = rearrange(math.sqrt(curvature) * hyperboloid_geodesic_dist(x, y, curvature = curvature), '... -> ... 1')
    weight = (-0.5 * phi).exp() / (1. + (-phi).exp())
    return lift_to_hyperboloid(weight * (x[..., 1:] + y[..., 1:]), curvature)

def _hslerp_weights(phi: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    small = phi < 1e-3
    safe_phi = torch.where(small, torch.ones_like(phi), phi)
    small_phi = torch.where(small, phi, torch.zeros_like(phi))

    denom_small = _sinhc(small_phi)
    wx_small = (1. - t) * _sinhc((1. - t) * small_phi) / denom_small
    wy_small = t * _sinhc(t * small_phi) / denom_small

    denom_large = -torch.expm1(-2. * safe_phi)
    wx_large = (-t * safe_phi).exp() * (-torch.expm1(-2. * (1. - t) * safe_phi)) / denom_large
    wy_large = (-(1. - t) * safe_phi).exp() * (-torch.expm1(-2. * t * safe_phi)) / denom_large

    return torch.where(small, wx_small, wx_large), torch.where(small, wy_small, wy_large)

def hslerp(x: Tensor, y: Tensor, t: Tensor | float, *, curvature = 0.5) -> Tensor:
    assert curvature > 0.

    sqrt_c = math.sqrt(curvature)
    t = t if torch.is_tensor(t) else torch.as_tensor(t, device = x.device, dtype = x.dtype)

    if t.ndim == 0:
        x_b, y_b, t_b = x, y, t
    elif x.ndim == 1 and y.ndim == 1 and t.ndim == 1:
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
        inv_cosh = (2. * (-dphi).exp()) / (1. + (-2. * dphi).exp())
        return (0.5 * alpha * inv_cosh).sqrt()

    return (0.5 * alpha * dphi.tanh() / sqrt_c).sqrt()

def _sample_wrapped_normal(mean: Tensor, std: Tensor, curvature = 0.5, max_z = 35., generator = None) -> Tensor:
    sqrt_c = math.sqrt(curvature)
    x0, xs = mean[..., :1], mean[..., 1:]

    u = torch.empty_like(xs).normal_(generator = generator) * std
    raw_z = rearrange(sqrt_c * safe_norm(u), '... -> ... 1')
    z = raw_z.clamp(max = max_z)
    u = u * torch.where(raw_z > max_z, max_z / raw_z.clamp(min = 1e-12), torch.ones_like(raw_z))

    dot = reduce(xs * u, '... d -> ... 1', 'sum')
    vs = u + (curvature * dot / (sqrt_c * x0 + 1.).clamp(min = 1e-12)) * xs
    return lift_to_hyperboloid(z.cosh() * xs + _sinhc(z) * vs, curvature)

# lorentz isometry group SO^+(1, d)

def lorentz_inverse(L: Tensor) -> Tensor:
    Lt = L.transpose(-1, -2).clone()
    Lt[..., 0, 1:] = -Lt[..., 0, 1:]
    Lt[..., 1:, 0] = -Lt[..., 1:, 0]
    return Lt

class LorentzIsometry(Module):
    def __init__(
        self,
        dim: int,
        *,
        mode: str = 'full',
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

# h-bisect: recursive hyperbolic bisection

class HyperbolicMidpointNet(Module):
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
        assert exists(cond) == (self.dim_cond > 0), 'cond must be passed iff dim_cond > 0'

        p0 = hyperboloid_to_poincare(z0, curvature = self.curvature)
        pg = hyperboloid_to_poincare(zg, curvature = self.curvature)
        ray = l2norm(hyperboloid_midpoint(z0, zg, curvature = self.curvature)[..., 1:])

        if exists(cond) and cond.ndim == 1 and p0.ndim > 1:
            cond = cond.expand(*p0.shape[:-1], -1)

        feats = (p0, pg, ray, cond) if exists(cond) else (p0, pg, ray)
        return hyperboloid_expmap_0(self.net(cat(feats, dim = -1)), curvature = self.curvature)

    def loss(self, za: Tensor, zb: Tensor, zm: Tensor, cond: Tensor | None = None) -> Tensor:
        pred = self.forward(za, zb, cond = cond)
        return hyperboloid_geodesic_dist(pred, zm.detach(), curvature = self.curvature).mean()

# h-bisect planning

class HBisectPlan(NamedTuple):
    waypoints: Tensor
    num_waypoints: int
    selected_index: int | Tensor | None
    subgoal: Tensor | None

def _select_lorentz_horizon(
    z0: Tensor,
    zg: Tensor,
    lorentz,
    *,
    curvature: float,
    num_waypoints: int | None,
    max_k: int,
    k_temperature: float,
    energy: str,
    unbatched: bool,
    generator
):
    batch, device, dtype = z0.shape[0], z0.device, z0.dtype
    is_module = isinstance(lorentz, LorentzIsometry)
    num_candidates = max_k + 1

    if is_module:
        lorentz_gen = lorentz.generator().to(device = device, dtype = dtype)
        lorentz_powers = lorentz.powers(num_candidates).to(device = device, dtype = dtype)
    else:
        lorentz_gen = None
        L_mat = lorentz.to(device = device, dtype = dtype)
        lorentz_powers = stack([torch.linalg.matrix_power(L_mat, i) for i in range(1, num_candidates + 1)])

    transformed_goals = lift_to_hyperboloid(einsum(lorentz_powers, zg, 'k i j, b j -> b k i')[..., 1:], curvature)

    if exists(num_waypoints):
        k = int(num_waypoints)
        target_comoving = transformed_goals[:, k]
        k_eff = torch.full((batch,), float(k + 1), device = device, dtype = dtype)
        return k, target_comoving, k_eff, lorentz_powers, lorentz_gen

    z0_exp = rearrange(z0, 'b d -> b 1 d').expand_as(transformed_goals)

    if energy == 'geodesic':
        alignments = -hyperboloid_geodesic_dist(z0_exp, transformed_goals, curvature = curvature, smoothened = False)
    else:
        alignments = hyperboloid_minkowski_inner(z0_exp, transformed_goals)

    if k_temperature > 0.:
        probs = (alignments / k_temperature).softmax(dim = -1)
        k_per_batch = rearrange(torch.multinomial(probs, 1, generator = generator), 'b 1 -> b')
    else:
        k_per_batch = alignments.argmax(dim = -1)

    k = int(k_per_batch[0].item()) if unbatched else max_k

    if unbatched or is_module:
        target_comoving = transformed_goals[arange(batch, device = device), k_per_batch]
        k_eff = (k_per_batch + 1).to(dtype)
    else:
        target_comoving = transformed_goals[:, k]
        k_eff = torch.full((batch,), float(k + 1), device = device, dtype = dtype)

    return k, target_comoving, k_eff, lorentz_powers, lorentz_gen

def _recursive_bisect(
    z0: Tensor,
    zg: Tensor,
    midpoint_fn,
    k: int,
    *,
    cond: Tensor | None,
    curvature: float,
    alpha: float,
    energy: str,
    eps: float,
    generator
) -> Tensor:
    sqrt_c = math.sqrt(curvature)
    chain = [zg]
    subgoal = zg
    dist_to_subgoal = hyperboloid_geodesic_dist(z0, subgoal, curvature = curvature, smoothened = False)

    for _ in range(k):
        proposal = midpoint_fn(z0, subgoal, cond) if exists(cond) else midpoint_fn(z0, subgoal)

        if alpha > 0.:
            std = _wrapped_normal_std(0.5 * sqrt_c * dist_to_subgoal, alpha, sqrt_c, energy, eps)
            proposal = _sample_wrapped_normal(proposal, rearrange(std, 'b -> b 1'), curvature = curvature, generator = generator)

        dist_to_proposal = hyperboloid_geodesic_dist(z0, proposal, curvature = curvature, smoothened = False)
        closer = (dist_to_proposal > 1e-4) & (dist_to_proposal < dist_to_subgoal - 1e-4)

        subgoal = torch.where(rearrange(closer, 'b -> b 1'), proposal, subgoal)
        dist_to_subgoal = torch.where(closer, dist_to_proposal, dist_to_subgoal)
        chain.append(subgoal)

    chain.reverse()
    return stack(chain, dim = 1)

def _hslerp_waypoints(
    z0: Tensor,
    zg: Tensor,
    target_comoving: Tensor,
    k: int,
    *,
    curvature: float,
    alpha: float,
    energy: str,
    eps: float,
    lorentz_powers: Tensor | None,
    lorentz_gen: Tensor | None,
    k_eff: Tensor | None,
    per_batch_lorentz: bool,
    generator
) -> Tensor:
    device, dtype = z0.device, z0.dtype
    sqrt_c = math.sqrt(curvature)

    t = arange(1, k + 1, device = device, dtype = dtype) / (k + 1)
    comoving = hslerp(z0, target_comoving, t, curvature = curvature)

    if alpha > 0.:
        dphi = sqrt_c * hyperboloid_geodesic_dist(z0, target_comoving, curvature = curvature, smoothened = False) / (k + 1)
        std = _wrapped_normal_std(dphi, alpha, sqrt_c, energy, eps)
        comoving = _sample_wrapped_normal(comoving, rearrange(std, 'b -> b 1 1'), curvature = curvature, generator = generator)

    if exists(lorentz_powers):
        if per_batch_lorentz:
            exps = -(rearrange(t, 'k -> 1 k') * rearrange(k_eff, 'b -> b 1'))
            L_inv = _matrix_exp(rearrange(exps, 'b k -> b k 1 1') * rearrange(lorentz_gen, 'i j -> 1 1 i j'))
            means = lift_to_hyperboloid(einsum(L_inv, comoving, 'b k i j, b k j -> b k i')[..., 1:], curvature)
        else:
            L_inv = lorentz_inverse(lorentz_powers[:k])
            means = lift_to_hyperboloid(einsum(L_inv, comoving, 'k i j, b k j -> b k i')[..., 1:], curvature)
    else:
        means = comoving

    return cat((means, rearrange(zg, 'b d -> b 1 d')), dim = 1)

def h_bisect_plan(
    state_embed: Tensor,
    goal_embed: Tensor,
    midpoint_fn = None,
    *,
    lorentz = None,
    cond: Tensor | None = None,
    curvature = 0.5,
    num_waypoints = None,
    max_num_waypoints = 4,
    k_temperature = 0.1,
    alpha = 0.,
    threshold = -2.,
    energy = 'geodesic',
    eps = 1e-7,
    score_fn = None,
    generator = None
) -> HBisectPlan:
    assert state_embed.ndim in (1, 2) and state_embed.shape[-1] >= 2 and goal_embed.shape == state_embed.shape
    assert curvature > 0. and 0 <= default(num_waypoints, max_num_waypoints) and k_temperature >= 0. and alpha >= 0.
    assert energy in ('geodesic', 'minkowski')

    unbatched = state_embed.ndim == 1
    z0, zg = (lift_to_hyperboloid(t[..., 1:], curvature) for t in (state_embed, goal_embed))

    if unbatched:
        z0, zg = rearrange(z0, 'd -> 1 d'), rearrange(zg, 'd -> 1 d')

    batch = z0.shape[0]
    if exists(cond) and cond.ndim == 1:
        cond = repeat(cond, 'd -> b d', b = batch)

    max_k = int(default(num_waypoints, max_num_waypoints))
    need_lorentz = exists(lorentz) and (not exists(midpoint_fn) or (unbatched and not exists(num_waypoints)))

    if need_lorentz:
        k, target_comoving, k_eff, lorentz_powers, lorentz_gen = _select_lorentz_horizon(
            z0,
            zg,
            lorentz,
            curvature = curvature,
            num_waypoints = num_waypoints,
            max_k = max_k,
            k_temperature = k_temperature,
            energy = energy,
            unbatched = unbatched,
            generator = generator
        )
    else:
        k, target_comoving = max_k, zg
        k_eff = lorentz_powers = lorentz_gen = None

    # generate waypoints

    if k == 0:
        waypoints = rearrange(zg, 'b d -> b 1 d')
    elif exists(midpoint_fn):
        waypoints = _recursive_bisect(
            z0,
            zg,
            midpoint_fn,
            k,
            cond = cond,
            curvature = curvature,
            alpha = alpha,
            energy = energy,
            eps = eps,
            generator = generator
        )
    else:
        waypoints = _hslerp_waypoints(
            z0,
            zg,
            target_comoving,
            k,
            curvature = curvature,
            alpha = alpha,
            energy = energy,
            eps = eps,
            lorentz_powers = lorentz_powers,
            lorentz_gen = lorentz_gen,
            k_eff = k_eff,
            per_batch_lorentz = exists(lorentz_gen) and not exists(num_waypoints) and not unbatched,
            generator = generator
        )

    # furthest reachable waypoint

    if unbatched:
        z0, waypoints = z0[0], waypoints[0]

    scores = score_fn(z0, waypoints) if exists(score_fn) else None
    selected_index = subgoal = None

    if exists(scores):
        positions = arange(k + 1, device = scores.device)
        selected_index = torch.where(scores >= threshold, positions, -1).max(dim = -1).values.clamp(min = 0)

        if unbatched:
            selected_index = selected_index.item()
            subgoal = waypoints[selected_index]
        else:
            subgoal = waypoints[arange(batch, device = z0.device), selected_index]

    return HBisectPlan(waypoints, k, selected_index, subgoal)
