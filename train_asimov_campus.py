# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "contrastive-rl-pytorch",
#     "einops>=0.8.2",
#     "ema-pytorch>=0.8.3",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "matplotlib",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.2.0",
#     "numpy",
#     "pillow",
#     "scipy",
#     "supermimic-pytorch>=0.4.4",
#     "torch>=2.5",
#     "torch-einops-utils>=0.2.10",
#     "tqdm",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# ///

"""
Asimov-1 4-building 3-story campus navigation with paved roads, courtyard walls,
and physically rough off-road terrain via symmetric Hyperbolic CRL (H^8_{0.5})
and exact 1-step edge ceiling (Klein et al. 2026; Wang et al. 2023).
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings
import xml.etree.ElementTree as ET
from collections import deque
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import NamedTuple

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
if sys.platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')

import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np

matplotlib.use('Agg')

from fire import Fire
from matplotlib import patches
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch import Tensor, cat, nn
from torch.nn import Module, SiLU
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange
from torch_einops_utils import cast_tensor, temp_eval
from torch_einops_utils.shape import default, divisible_by, exists

from contrastive_rl_pytorch import (
    HyperboloidHead,
    hyperboloid_geodesic_dist,
    multi_temp_infonce_loss,
    step_ceiling_loss,
)
from realistic_apartment import (
    ASIMOV_N_SUBSTEPS as N_SUBSTEPS,
    ASIMOV_PELVIS_H_NOM,
    ASIMOV_ROBOT_RADIUS,
    compute_asimov_home_pose,
)
import train_asimov_multistory as ms
from train_asimov_multistory import (
    DIM_HI_CMD,
    DIM_ONBOARD_3D,
    HI_MACRO_STEPS,
    HI_STEP_RANGE,
    LIDAR_CLR_SCALE,
    N_RAYS,
    NUM_FLOORS,
    RAMP_SLOPE_SCALE,
    STORY_H,
)
from train_asimov_skills import select_device

# constants & campus specs

CAMPUS_METRIC_SCALE = 0.12
CAMPUS_VOXEL_M = 0.40
CAMPUS_SUPPORT_RADIUS = 0.40
CAMPUS_FALL_PENALTY_W = 0.55

HF_BOUNDS = (-18.5, 18.5, -14.2, 15.7)
HF_RES = 0.14
HF_Z_BASE = -0.36
HF_ELEV_Z = 0.68

TWO_PI = 2. * math.pi


class BuildingSpec(NamedTuple):
    bid: int
    key: str
    label: str
    ox: float
    oy: float
    door_side: str
    wall_rgba: tuple[float, float, float, float]


CAMPUS_BUILDINGS = (
    BuildingSpec(0, 'b0', 'Alder (SW)', -10.0, -9.0, 'east', (0.82, 0.77, 0.71, 1.0)),
    BuildingSpec(1, 'b1', 'Birch (SE)', +10.0, -9.0, 'west', (0.76, 0.80, 0.83, 1.0)),
    BuildingSpec(2, 'b2', 'Cedar (NW)', -10.0, +9.0, 'east', (0.77, 0.82, 0.75, 1.0)),
    BuildingSpec(3, 'b3', 'Elm (NE)',   +10.0, +9.0, 'west', (0.84, 0.76, 0.74, 1.0)),
)

ROAD_SPECS = (
    ('road_south',  'South Ave',  -4.15, +4.15, -9.20, -6.80, (0.40, 0.43, 0.47, 1.0)),
    ('road_north',  'North Ave',  -4.15, +4.15, +8.80, +11.2, (0.40, 0.43, 0.47, 1.0)),
    ('road_stem_s', 'South Walk', -1.20, +1.20, -7.00, -3.40, (0.45, 0.47, 0.50, 1.0)),
    ('road_stem_n', 'North Walk', -1.20, +1.20, +4.90, +9.00, (0.45, 0.47, 0.50, 1.0)),
    ('road_quad_s', 'Quad South', -7.00, +7.00, -3.60, -1.20, (0.45, 0.47, 0.50, 1.0)),
    ('road_quad_n', 'Quad North', -7.00, +7.00, +2.70, +5.10, (0.45, 0.47, 0.50, 1.0)),
    ('road_quad_w', 'Quad West',  -7.00, -4.60, -1.40, +2.90, (0.45, 0.47, 0.50, 1.0)),
    ('road_quad_e', 'Quad East',  +4.60, +7.00, -1.40, +2.90, (0.45, 0.47, 0.50, 1.0)),
)

BENCHMARK_SPECS = (
    ('b0_f1_master',  'b3_f2_lounge',  'diag_multi'),
    ('b0_f1_office',  'b3_f2_studio',  'diag_multi'),
    ('b3_f1_guest',   'b0_f2_lounge',  'diag_multi'),
    ('b2_f1_master',  'b1_f2_lounge',  'diag_multi'),
    ('b1_f1_office',  'b2_f2_library', 'diag_multi'),
    ('b3_f2_lounge',  'b0_f1_master',  'diag_multi'),
    ('b0_f2_studio',  'b3_f1_office',  'diag_multi'),
    ('b2_f2_lounge',  'b1_f1_master',  'diag_multi'),
    ('b0_f1_guest',   'b2_f2_lounge',  'ns_multi'),
    ('b1_f1_master',  'b3_f2_library', 'ns_multi'),
    ('b2_f1_office',  'b0_f2_studio',  'ns_multi'),
    ('b3_f1_master',  'b1_f2_lounge',  'ns_multi'),
    ('b0_f1_master',  'b1_f2_lounge',  'ew_multi'),
    ('b1_f1_guest',   'b0_f2_library', 'ew_multi'),
    ('b2_f1_office',  'b3_f2_studio',  'ew_multi'),
    ('b3_f2_lounge',  'b2_f1_master',  'ew_multi'),
    ('b0_f0_dining',  'b3_f0_living',  'diag_f0'),
    ('b2_f0_kitchen', 'b1_f0_dining',  'diag_f0'),
    ('b0_f0_dining',  'b0_f2_lounge',  'local_2f'),
    ('b3_f2_lounge',  'b3_f0_dining',  'local_2f'),
)

# helpers

def lerp(a, b, t):
    return a + (b - a) * t

def in_box(x: float, y: float, x0: float, x1: float, y0: float, y1: float, pad: float = 0.) -> bool:
    return (x0 - pad <= x <= x1 + pad) and (y0 - pad <= y <= y1 + pad)

def box_dist_2d(gx, gy, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    dx = np.maximum(np.maximum(x0 - gx, gx - x1), 0.)
    dy = np.maximum(np.maximum(y0 - gy, gy - y1), 0.)
    return np.hypot(dx, dy)

def ray_bin(angle, yaw: float):
    frac = ((angle - yaw) % TWO_PI) / TWO_PI * N_RAYS
    return (round(float(frac)) % N_RAYS) if np.ndim(frac) == 0 else (np.round(frac).astype(np.int64) % N_RAYS)

def voxel_keys(pts: np.ndarray, vox_m: float) -> np.ndarray:
    idx = np.floor(pts / vox_m).astype(np.int64)
    return idx[:, 0] * 1_000_003 + idx[:, 1] * 1_009 + idx[:, 2]

def largest_scc_indices(n: int, eu: np.ndarray, ev: np.ndarray) -> np.ndarray:
    graph = csr_matrix((np.ones(len(eu), np.int8), (eu, ev)), shape = (n, n))
    _, labels = connected_components(graph, directed = True, connection = 'strong')
    return np.flatnonzero(labels == int(np.argmax(np.bincount(labels))))

def macro_cmd_to_target(pose: np.ndarray, action: np.ndarray) -> tuple[bool, np.ndarray]:
    ux, uy = float(action[0]), float(action[1])
    mag = math.hypot(ux, uy)
    if mag > 1.:
        ux, uy, mag = ux / mag, uy / mag, 1.
    if mag < 0.14:
        return True, pose[:2].copy()
    return False, np.array((pose[0] + HI_STEP_RANGE * ux, pose[1] + HI_STEP_RANGE * uy), np.float32)

def pct(items: list[dict], key: str = 'reached') -> float:
    return round(100. * float(np.mean([item[key] for item in items])), 1) if items else 0.

def resize_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.LANCZOS))

# rough off-road heightfield

class CampusHeightfield:
    """Rough rocky/muddy off-road heightfield recessed cleanly under buildings and roads."""

    def __init__(self, buildings: tuple[BuildingSpec, ...], surfaces: tuple, seed: int = 2026):
        self.x0, self.x1, self.y0, self.y1 = HF_BOUNDS
        self.cx, self.cy = 0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1)
        self.rx, self.ry = 0.5 * (self.x1 - self.x0), 0.5 * (self.y1 - self.y0)
        self.z_base, self.elev_z = HF_Z_BASE, HF_ELEV_Z
        self.ncol = round((self.x1 - self.x0) / HF_RES) + 1
        self.nrow = round((self.y1 - self.y0) / HF_RES) + 1

        gx, gy = np.meshgrid(
            np.linspace(self.x0, self.x1, self.ncol),
            np.linspace(self.y0, self.y1, self.nrow),
            indexing = 'xy',
        )

        dist_safe = np.full_like(gx, 99.)
        for b in buildings:
            dist_safe = np.minimum(dist_safe, box_dist_2d(
                gx, gy,
                b.ox + ms.HOUSE_X0 - 0.14, b.ox + ms.HOUSE_X1 + 0.14,
                b.oy + ms.HOUSE_Y0 - 0.14, b.oy + ms.HOUSE_Y1 + 0.14,
            ))
        for s in surfaces:
            if s.kind == 'road':
                dist_safe = np.minimum(dist_safe, box_dist_2d(
                    gx, gy, s.x0 - 0.04, s.x1 + 0.04, s.y0 - 0.04, s.y1 + 0.04
                ))

        rng = np.random.default_rng(seed)
        raw = (
            0.13 * np.sin(TWO_PI * gx / 0.72 + 0.4) * np.cos(TWO_PI * gy / 0.68 - 0.3)
            + 0.10 * np.sin(TWO_PI * (0.7 * gx + 0.7 * gy) / 0.54 + 1.1)
            + 0.09 * np.cos(TWO_PI * (0.6 * gx - 0.8 * gy) / 0.88 - 0.7)
            + 0.07 * np.sin(TWO_PI * gx / 1.45) * np.sin(TWO_PI * gy / 1.35)
            + rng.uniform(-0.085, 0.085, size = gx.shape)
        )
        blend = np.clip((dist_safe - 0.02) / 0.14, 0., 1.)
        z_world = lerp(-0.30, np.clip(raw - 0.03, -0.26, 0.25), blend)

        self.z_world = np.clip(z_world, self.z_base, self.z_base + self.elev_z).astype(np.float32)
        self.norm_grid = np.clip((self.z_world - self.z_base) / self.elev_z, 0., 1.).astype(np.float32)

        h = np.clip((self.z_world + 0.25) / 0.50, 0., 1.)
        rock = (h > 0.72).astype(np.float32)
        r = np.clip(0.24 + 0.30 * h + 0.05 * rng.normal(size = h.shape) + 0.12 * rock, 0.12, 0.75)
        g = np.clip(
            0.32 + 0.14 * (1. - np.abs(h - 0.5) * 2.) + 0.04 * rng.normal(size = h.shape) + 0.08 * rock,
            0.16, 0.68,
        )
        b_ch = np.clip(0.18 + 0.16 * h + 0.03 * rng.normal(size = h.shape) + 0.09 * rock, 0.10, 0.62)
        self.tex_rgb = (np.stack((r, g, b_ch), axis = -1) * 255.).clip(0, 255).astype(np.uint8)

    def z_at(self, x: float, y: float) -> float:
        u = ms.clamp((x - self.x0) / (self.x1 - self.x0), 0., 1.) * (self.ncol - 1)
        v = ms.clamp((y - self.y0) / (self.y1 - self.y0), 0., 1.) * (self.nrow - 1)
        c0, r0 = min(int(u), self.ncol - 2), min(int(v), self.nrow - 2)
        z = self.z_world
        z_lo = lerp(z[r0, c0], z[r0, c0 + 1], u - c0)
        z_hi = lerp(z[r0 + 1, c0], z[r0 + 1, c0 + 1], u - c0)
        return float(lerp(z_lo, z_hi, v - r0))

    def save_assets(self, out_dir: Path, *, overwrite: bool = False) -> tuple[Path, Path]:
        out_dir.mkdir(parents = True, exist_ok = True)
        hf_path, tex_path = out_dir / 'campus_hfield.png', out_dir / 'campus_rough_tex.png'
        hf_u8 = np.round(self.norm_grid[::-1] * 255.).clip(0, 255).astype(np.uint8)

        for path, img, mode in ((hf_path, hf_u8, 'L'), (tex_path, self.tex_rgb[::-1], 'RGB')):
            if overwrite or not (path.exists() and path.stat().st_size > 0):
                tmp = out_dir / f'.tmp_{os.getpid()}_{path.name}'
                Image.fromarray(img, mode = mode).save(tmp)
                os.replace(tmp, path)

        return hf_path.resolve(), tex_path.resolve()

# campus layout

class CampusWorldLayout(ms.MultiStoryWorldLayout):
    def __init__(
        self,
        buildings: tuple[BuildingSpec, ...],
        surfaces: tuple,
        obstacles: tuple,
        rooms: dict,
        hfield: CampusHeightfield,
        bounds: tuple[float, float, float, float, float, float],
        robot_radius: float = ASIMOV_ROBOT_RADIUS,
        grid_res: float = 0.14
    ):
        xmin, xmax, ymin, ymax, zmin, zmax = bounds
        self.buildings, self.surfaces, self.obstacles = buildings, surfaces, obstacles
        self.rooms, self.hfield = rooms, hfield
        self.cx, self.cy, self.cz = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)
        self.half_w, self.half_h, self.half_z = 0.5 * (xmax - xmin), 0.5 * (ymax - ymin), 0.5 * (zmax - zmin)
        self.robot_radius, self.grid_res = robot_radius, grid_res

        self._obs_lo = np.array([[b.cx - b.hx, b.cy - b.hy, b.cz - b.hz] for b in obstacles], np.float32)
        self._obs_hi = np.array([[b.cx + b.hx, b.cy + b.hy, b.cz + b.hz] for b in obstacles], np.float32)

        f0_surfs = [s for s in surfaces if s.floor == 0 and s.kind in ('floor', 'road')]
        pts_list, sid_list = [], []

        for si, s in enumerate(surfaces):
            gx, gy = np.meshgrid(
                np.arange(s.x0 + 0.06, s.x1 - 0.06 + 1e-4, grid_res, np.float32),
                np.arange(s.y0 + 0.06, s.y1 - 0.06 + 1e-4, grid_res, np.float32),
                indexing = 'ij',
            )
            fx, fy = gx.ravel(), gy.ravel()
            t = np.clip((fx - s.x0) / max(s.x1 - s.x0, 1e-6), 0., 1.)
            cand = np.stack((fx, fy, (s.z0 + t * (s.z1 - s.z0)).astype(np.float32)), axis = -1)
            ok = self.clearance_3d(cand) >= robot_radius + (0.05 if s.kind == 'ramp' else 0.07)

            if s.kind == 'road':
                for dx, dy in ((0.20, 0.), (-0.20, 0.), (0., 0.20), (0., -0.20)):
                    px, py = cand[:, 0] + dx, cand[:, 1] + dy
                    covered = np.zeros(len(cand), bool)
                    for s2 in f0_surfs:
                        covered |= (
                            (px >= s2.x0 - 0.02) & (px <= s2.x1 + 0.02)
                            & (py >= s2.y0 - 0.02) & (py <= s2.y1 + 0.02)
                        )
                    ok &= covered

            if ok.any():
                pts_list.append(cand[ok])
                sid_list.append(np.full(int(ok.sum()), si, np.int32))

        all_pts, all_sidx = np.concatenate(pts_list), np.concatenate(sid_list)
        _, uniq = np.unique(
            np.round(all_pts / (0.5 * grid_res)).astype(np.int64), axis = 0, return_index = True
        )
        uniq.sort()
        self.free_points, self.free_surf_idx = all_pts[uniq], all_sidx[uniq]

        fp = self.free_points
        self.room_free_points = {
            rn: fp[
                (fp[:, 0] >= rd.x0 + 0.02) & (fp[:, 0] <= rd.x1 - 0.02)
                & (fp[:, 1] >= rd.y0 + 0.02) & (fp[:, 1] <= rd.y1 - 0.02)
                & (np.abs(fp[:, 2] - rd.z) <= 0.15)
            ]
            for rn, rd in rooms.items()
        }
        ramp_ids = [i for i, s in enumerate(surfaces) if s.kind == 'ramp']
        self.ramp_free_points = fp[np.isin(self.free_surf_idx, ramp_ids)]

    def surface_at(self, x: float, y: float, z_hint: float) -> tuple[float, np.ndarray, int]:
        best_i, best_err, best_z = -1, 1e9, 0.
        for i, s in enumerate(self.surfaces):
            pad = 0.02 if s.kind == 'road' else 0.10
            if not in_box(x, y, s.x0, s.x1, s.y0, s.y1, pad):
                continue
            sz = s.z_at(x)
            err = abs(sz - z_hint)
            if sz <= z_hint + 0.45 and err < best_err:
                best_err, best_i, best_z = err, i, sz

        if best_i >= 0:
            return best_z, self.surfaces[best_i].normal, best_i
        return self.hfield.z_at(x, y), ms.WORLD_UP.copy(), -1

    def on_walkable(self, x: float, y: float, z: float, tol: float = 0.08) -> bool:
        return any(
            in_box(x, y, s.x0, s.x1, s.y0, s.y1, tol) and abs(z - s.z_at(x)) <= 0.45
            for s in self.surfaces
        )

    def building_at(self, x: float, y: float, pad: float = 0.2) -> BuildingSpec | None:
        for b in self.buildings:
            if in_box(
                x, y, b.ox + ms.HOUSE_X0, b.ox + ms.HOUSE_X1, b.oy + ms.HOUSE_Y0, b.oy + ms.HOUSE_Y1, pad
            ):
                return b
        return None

    def is_outdoors(self, x: float, y: float, z: float) -> bool:
        return z <= 0.45 and not exists(self.building_at(x, y, pad = 0.))

    def room_of(self, x: float, y: float, z: float) -> str:
        if self.is_outdoors(x, y, z) and not self.on_walkable(x, y, z):
            return 'OFF_ROAD'
        return super().room_of(x, y, z)

    def sample_point_in_room(
        self, room_name: str, rng: np.random.Generator, extra_pad: float = 0.10
    ) -> np.ndarray:
        pts, rd = self.room_free_points[room_name], self.rooms[room_name]
        clr = self.clearance_3d(pts)
        mask = clr >= self.robot_radius + extra_pad

        if not rd.is_hall:
            mask &= np.abs(pts[:, 1] - rd.y1) >= 0.45
        if room_name.startswith('road_'):
            cx, cy = 0.5 * (rd.x0 + rd.x1), 0.5 * (rd.y0 + rd.y1)
            hx, hy = 0.5 * (rd.x1 - rd.x0), 0.5 * (rd.y1 - rd.y0)
            mask &= (
                (np.abs(pts[:, 0] - cx) <= max(0.25, hx - 0.55))
                & (np.abs(pts[:, 1] - cy) <= max(0.25, hy - 0.55))
            )

        if mask.any():
            pool = pts[mask]
        elif (clr >= self.robot_radius + 0.05).any():
            pool = pts[clr >= self.robot_radius + 0.05]
        else:
            pool = pts
        return pool[int(rng.integers(0, len(pool)))].copy()


def build_campus_layout(seed: int = 2026) -> CampusWorldLayout:
    base = ms.build_multistory_layout(num_houses = 1)
    base_wall_rgba = (0.80, 0.78, 0.74, 1.0)
    z_top = 2 * STORY_H + ms.TOP_WALL_H
    surfaces, obstacles, rooms = [], [], {}

    for b in CAMPUS_BUILDINGS:
        px, b_short = f'{b.key}_', b.label.split()[0]

        for s in base.surfaces:
            surfaces.append(s._replace(
                name = f'{px}{s.name}', house_id = b.bid,
                x0 = s.x0 + b.ox, x1 = s.x1 + b.ox, y0 = s.y0 + b.oy, y1 = s.y1 + b.oy,
            ))

        door_wall = f'{b.door_side}_wall'
        for o in base.obstacles:
            if o.name == door_wall:
                wx = o.cx + b.ox
                for tag, ya, yb, z0 in (
                    ('s', b.oy + ms.HOUSE_Y0, b.oy + 0.30, 0.),
                    ('n', b.oy + 1.70, b.oy + ms.HOUSE_Y1, 0.),
                    ('above', b.oy + 0.30, b.oy + 1.70, ms.WALL_H),
                ):
                    ms._add_wall_y(
                        obstacles, f'{px}{b.door_side}_{tag}', wx, ya, yb, z0, z_top, rgba = b.wall_rgba
                    )
            else:
                rgba = b.wall_rgba if (o.kind == 'wall' and o.rgba == base_wall_rgba) else o.rgba
                obstacles.append(o._replace(
                    name = f'{px}{o.name}', cx = o.cx + b.ox, cy = o.cy + b.oy, rgba = rgba,
                ))

        for rn, rd in base.rooms.items():
            disp = f'{b_short} {rd.display.replace("Hallway", "Hall")}'
            rooms[f'{px}{rn}'] = rd._replace(
                name = f'{px}{rn}', display = disp, house_id = b.bid,
                x0 = rd.x0 + b.ox, x1 = rd.x1 + b.ox, y0 = rd.y0 + b.oy, y1 = rd.y1 + b.oy,
            )

    for rname, rdisp, rx0, rx1, ry0, ry1, col in ROAD_SPECS:
        surfaces.append(ms.WalkSurface(rname, -1, 0, 'road', rx0, rx1, ry0, ry1, 0., 0., 0.12, col))
        rooms[rname] = ms.RoomDef(rname, rdisp, -1, 0, rx0, rx1, ry0, ry1, 0., True)

    stone, pillar = (0.58, 0.55, 0.50, 1.0), (0.48, 0.45, 0.41, 1.0)
    for name, xa, xb, y, z1, rgba, th in (
        ('campus_wall_s',      -17.8, +17.8, -13.6, 1.20, stone,  0.24),
        ('campus_wall_n',      -17.8, +17.8, +15.1, 1.20, stone,  0.24),
        ('courtyard_wall_w',   -17.7, -7.48, +0.75, 1.20, stone,  0.22),
        ('courtyard_wall_e',   +7.48, +17.7, +0.75, 1.20, stone,  0.22),
        ('quad_monument_wall', -1.50, +1.50, +0.75, 1.05, pillar, 0.28),
        ('south_garden_w',     -3.90, -1.60, -11.8, 0.95, stone,  0.20),
        ('south_garden_e',     +1.60, +3.90, -11.8, 0.95, stone,  0.20),
        ('north_garden_w',     -3.90, -1.60, +13.3, 0.95, stone,  0.20),
        ('north_garden_e',     +1.60, +3.90, +13.3, 0.95, stone,  0.20),
    ):
        ms._add_wall_x(
            obstacles, name, xa, xb, y, 0., z1, kind = 'campus_wall', rgba = rgba, floor = 0, thick = th
        )

    for name, x in (('campus_wall_w', -17.8), ('campus_wall_e', +17.8)):
        ms._add_wall_y(
            obstacles, name, x, -13.6, +15.1, 0., 1.20,
            kind = 'campus_wall', rgba = stone, floor = 0, thick = 0.24,
        )
    for tag, px in (('gate_w_out', -7.48), ('gate_w_in', -4.02), ('gate_e_in', +4.02), ('gate_e_out', +7.48)):
        obstacles.append(ms.Box3D(tag, px, +0.75, 0.72, 0.22, 0.22, 0.72, 'campus_wall', pillar, 0))

    hfield = CampusHeightfield(CAMPUS_BUILDINGS, tuple(surfaces), seed = seed)
    bounds = (-18.0, 18.0, -13.8, 15.3, -0.2, 2 * STORY_H + 0.2)
    return CampusWorldLayout(CAMPUS_BUILDINGS, tuple(surfaces), tuple(obstacles), rooms, hfield, bounds)

# mujoco model & environment

def build_campus_model(lay: CampusWorldLayout, asset_dir: Path, *, include_visual: bool = True):
    hf_png, tex_png = lay.hfield.save_assets(asset_dir)
    root, wb, asset = ms._prepare_asimov_xml_root(1280, 720)
    hf = lay.hfield
    sub = ET.SubElement

    hf_sz = f'{hf.rx:.4f} {hf.ry:.4f} {hf.elev_z:.4f} 0.15'
    sub(asset, 'hfield', name = 'rough_terrain', file = str(hf_png), size = hf_sz)
    sub(asset, 'texture', name = 'rough_tex', type = '2d', file = str(tex_png))
    sub(asset, 'material', name = 'rough_mat', texture = 'rough_tex', specular = '0.06', shininess = '0.08')
    sub(
        asset, 'material', name = 'exterior_ground',
        rgba = '0.16 0.19 0.17 1.0', specular = '0.04', shininess = '0.08',
    )

    for pos, direction, diff in (
        (f'{lay.cx:.2f} {lay.cy + 14.:.2f} 22.',      '0 -0.45 -1',      '0.50 0.49 0.47'),
        (f'{lay.cx - 16.:.2f} {lay.cy - 12.:.2f} 18.', '0.35 0.30 -1',   '0.26 0.27 0.30'),
        (f'{lay.cx + 16.:.2f} {lay.cy + 4.:.2f} 14.',  '-0.30 -0.10 -1', '0.20 0.20 0.19'),
    ):
        sub(wb, 'light', pos = pos, dir = direction, directional = 'true', diffuse = diff, castshadow = 'false')

    if include_visual:
        sub(
            wb, 'geom', name = 'backdrop_ground', type = 'plane',
            pos = f'{lay.cx:.2f} {lay.cy:.2f} -0.38', size = '0 0 0.05',
            material = 'exterior_ground', contype = '0', conaffinity = '0', group = '0',
        )

    sub(
        wb, 'geom', name = 'rough_terrain_geom', type = 'hfield', hfield = 'rough_terrain',
        pos = f'{hf.cx:.4f} {hf.cy:.4f} {hf.z_base:.4f}', material = 'rough_mat',
        friction = '0.16 0.03 0.005', condim = '3', contype = '1', conaffinity = '1',
        group = '0' if include_visual else '1',
    )
    for nm, sz, rgba in (
        ('goal_marker', '0.42 0.015', '1.0 0.80 0.10 0.96'),
        ('goal_beacon', '0.07 0.95',  '1.0 0.82 0.14 0.72'),
    ):
        sub(
            wb, 'geom', name = nm, type = 'cylinder', pos = '0 0 -10',
            size = sz, rgba = rgba, contype = '0', conaffinity = '0', group = '5',
        )

    walk_body = sub(wb, 'body', name = 'walkable_surfaces', pos = '0 0 0')
    for s in lay.surfaces:
        run, dz, ht = s.x1 - s.x0, s.z1 - s.z0, 0.5 * s.slab_t
        ang = math.atan2(dz, run)
        q_str = ' '.join(f'{v:.6f}' for v in ms.pitch_quat_y(-ang))
        sz_str = f'{0.5 * math.hypot(run, dz):.5f} {0.5 * (s.y1 - s.y0):.5f} {ht:.5f}'
        px, py = 0.5 * (s.x0 + s.x1) + ht * math.sin(ang), 0.5 * (s.y0 + s.y1)
        pos_str = f'{px:.5f} {py:.5f} {0.5 * (s.z0 + s.z1) - ht * math.cos(ang):.5f}'
        ms._xml_box(
            walk_body, f'walk_{s.name}', pos_str, sz_str, '0.5 0.5 0.5 1.0',
            quat = q_str, group = '1', solid = True,
        )

        if not include_visual:
            continue
        ms._xml_box(
            walk_body, f'vis_{s.name}', pos_str, sz_str, ' '.join(f'{v:.3f}' for v in s.rgba), quat = q_str
        )

        if s.kind == 'ramp':
            for k in range(1, 12):
                fr = k / 12.
                sx = s.x0 + fr * run - 0.004 * math.sin(ang)
                sz = s.z0 + fr * dz + 0.004 * math.cos(ang)
                ms._xml_box(
                    walk_body, f'vis_{s.name}_st{k}', f'{sx:.4f} {py:.4f} {sz:.4f}',
                    f'0.03 {0.44 * (s.y1 - s.y0):.4f} 0.003', '0.96 0.92 0.85 0.85', quat = q_str,
                )
        elif s.kind == 'road':
            hx, hy = 0.5 * (s.x1 - s.x0), 0.5 * (s.y1 - s.y0)
            st_sz = (
                f'{max(0.1, hx - 0.2):.4f} 0.045 0.002'
                if hx >= hy else f'0.045 {max(0.1, hy - 0.2):.4f} 0.002'
            )
            ms._xml_box(
                walk_body, f'vis_{s.name}_stripe', f'{px:.4f} {py:.4f} 0.002', st_sz, '0.88 0.86 0.76 0.72'
            )

    obs_body, obs_names = sub(wb, 'body', name = 'campus_obstacles', pos = '0 0 0'), []
    for idx, b in enumerate(lay.obstacles):
        gn = f'obs_{idx}_{b.name}'
        obs_names.append(gn)
        pos_str, sz_str = f'{b.cx:.4f} {b.cy:.4f} {b.cz:.4f}', f'{b.hx:.4f} {b.hy:.4f} {b.hz:.4f}'
        sub(
            obs_body, 'geom', name = gn, type = 'box', pos = pos_str, size = sz_str,
            rgba = '0.6 0.6 0.6 1.0', contype = '1', conaffinity = '1', group = '4',
        )

        if not include_visual:
            continue
        if b.kind == 'cutaway_wall':
            for f in range(NUM_FLOORS):
                ms._xml_box(
                    obs_body, f'vis_{b.name}_f{f}', f'{b.cx:.4f} {b.cy:.4f} {f * STORY_H - 0.04:.4f}',
                    f'{b.hx:.4f} 0.06 0.05', '0.32 0.35 0.40 1.0',
                )
        else:
            ms._xml_box(obs_body, f'vis_{gn}', pos_str, sz_str, ' '.join(f'{v:.3f}' for v in b.rgba))

    model = ms._compile_xml(root)
    home_qpos, home_ctrl = compute_asimov_home_pose(model)
    pelvis_bid = ms.mj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'pelvis_link')

    robot_bodies = {pelvis_bid}
    while True:
        children = {
            bid for bid in range(1, model.nbody)
            if bid not in robot_bodies and int(model.body_parentid[bid]) in robot_bodies
        }
        if not children:
            break
        robot_bodies |= children

    handles = dict(
        pelvis_bid = pelvis_bid,
        robot_bodies = robot_bodies,
        obs_gids = {ms.mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in obs_names},
        rough_gid = ms.mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'rough_terrain_geom'),
        joint_lo = model.jnt_range[1:1 + ms.NUM_JOINTS, 0].copy(),
        joint_hi = model.jnt_range[1:1 + ms.NUM_JOINTS, 1].copy(),
        goal_marker = ms.mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'goal_marker'),
        goal_beacon = ms.mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'goal_beacon'),
    )
    return model, handles, home_qpos, home_ctrl


class AsimovCampusEnv(ms.AsimovMultiStoryEnv):
    def __init__(
        self,
        skill_ckpt: str | Path = './skills/asimov_multistory/ramp_omni.pt',
        asset_dir: str | Path = './videos/asimov_campus_crl_hyperbolic/assets',
        horizon: int = 1200,
        seed: int = 0,
        *,
        include_visual: bool = False,
        layout: CampusWorldLayout | None = None
    ):
        self.horizon, self.rng = int(horizon), np.random.default_rng(seed)
        self.layout = default(layout, build_campus_layout())
        self.controller = ms.RampSkillController(skill_ckpt)
        self.action_scale = self.controller.action_scale.copy()

        self.model, self.handles, self.home_qpos, self.home_ctrl = build_campus_model(
            self.layout, Path(asset_dir), include_visual = include_visual
        )
        self.pelvis_bid = int(self.handles['pelvis_bid'])
        self.obs_gids, self.robot_bodies = self.handles['obs_gids'], self.handles['robot_bodies']
        self.rough_gid = int(self.handles['rough_gid'])
        self.joint_lo, self.joint_hi = self.handles['joint_lo'], self.handles['joint_hi']

        self.data, self._vel_buf = mujoco.MjData(self.model), np.zeros(6, np.float64)
        self._ray_gid, self._ray_dist = np.full(N_RAYS, -1, np.int32), np.full(N_RAYS, -1., np.float64)
        self._multiray_has_normal = True
        self.step_count, self.kin = 0, {}

    def _extract_kin(self) -> dict:
        kin = super()._extract_kin()
        _, _, sidx = self.layout.surface_at(kin['x'], kin['y'], kin['pelvis_z'] - ASIMOV_PELVIS_H_NOM)
        kin['on_pavement'] = sidx >= 0
        return kin

    def sample_route_pair(
        self,
        rng: np.random.Generator | None = None,
        start_room: str | None = None,
        allow_ramp_start: bool = False,
        prefer_roads: bool = False
    ):
        r, lay = default(rng, self.rng), self.layout
        non_h = [rn for rn in lay.rooms if not lay.rooms[rn].is_hall]
        road_r = [rn for rn in lay.rooms if rn.startswith('road_')]
        hall_r = [rn for rn in lay.rooms if lay.rooms[rn].is_hall and not rn.startswith('road_')]

        if allow_ramp_start and not exists(start_room) and len(lay.ramp_free_points) > 0 and r.random() < 0.14:
            s_xyz = lay.ramp_free_points[int(r.integers(0, len(lay.ramp_free_points)))].copy()
            gr = non_h[int(r.integers(0, len(non_h)))]
            return lay.room_of(*s_xyz), s_xyz, gr, lay.sample_point_in_room(gr, r)

        if exists(start_room) and start_room in lay.rooms:
            sr = start_room
        else:
            u = float(r.random())
            if prefer_roads and u < 0.36:
                pool_s = road_r
            elif u < (0.56 if prefer_roads else 0.72):
                pool_s = non_h
            elif u < (0.82 if prefer_roads else 0.88):
                pool_s = hall_r
            else:
                pool_s = road_r
            sr = pool_s[int(r.integers(0, len(pool_s)))]

        s_bid = lay.rooms[sr].house_id
        cross = [rn for rn in non_h if lay.rooms[rn].house_id != s_bid]
        pool_g = cross if (cross and r.random() < 0.65) else [rn for rn in non_h if rn != sr]
        gr = pool_g[int(r.integers(0, len(pool_g)))]
        return sr, lay.sample_point_in_room(sr, r), gr, lay.sample_point_in_room(gr, r)

    def reset(
        self,
        start_xyz = None,
        start_yaw: float | None = None,
        goal_xyz = None,
        *,
        allow_ramp_start: bool = False,
        prefer_roads: bool = False
    ):
        if not (exists(start_xyz) and exists(goal_xyz)):
            _, s_def, _, g_def = self.sample_route_pair(
                allow_ramp_start = allow_ramp_start, prefer_roads = prefer_roads
            )
            start_xyz = default(start_xyz, s_def)
            goal_xyz = default(goal_xyz, g_def)

        if not exists(start_yaw):
            _, _, sidx = self.layout.surface_at(float(start_xyz[0]), float(start_xyz[1]), float(start_xyz[2]))
            if sidx >= 0 and self.layout.surfaces[sidx].kind == 'road':
                surf = self.layout.surfaces[sidx]
                axes = (0., math.pi) if (surf.x1 - surf.x0) >= (surf.y1 - surf.y0) else (math.pi / 2, -math.pi / 2)
                start_yaw = float(self.rng.choice(axes)) + float(self.rng.uniform(-0.35, 0.35))

        return super().reset(start_xyz = start_xyz, start_yaw = start_yaw, goal_xyz = goal_xyz)

    def step(self, action_cmd: np.ndarray, *, fail_on_collision: bool = True, on_substep_fn = None):
        act = np.clip(np.asarray(action_cmd, np.float32), -1., 1.)
        bid = self.model.geom_bodyid
        fell = hit_obs = touched_rough = False

        for sub in range(ms.LOW_STEPS_PER_HIGH):
            delta = self.controller.step(
                self.kin['proprio'], act, slope_fwd = self.kin['slope_fwd']
            ).astype(np.float64)
            self.data.ctrl[:] = np.clip(self.home_ctrl + self.action_scale * delta, self.joint_lo, self.joint_hi)

            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(self.model, self.data)
                for c in self.data.contact[:self.data.ncon]:
                    g1, g2 = int(c.geom1), int(c.geom2)
                    r1, r2 = int(bid[g1]) in self.robot_bodies, int(bid[g2]) in self.robot_bodies
                    hit_obs |= (g1 in self.obs_gids and r2) or (g2 in self.obs_gids and r1)
                    touched_rough |= (g1 == self.rough_gid and r2) or (g2 == self.rough_gid and r1)

            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                fell = True
                break

            self.kin = self._extract_kin()
            if exists(on_substep_fn):
                on_substep_fn(sub, self.kin, self.controller.active_label)

            if (
                self.kin['upright'] < ms.MIN_UPRIGHT
                or self.kin['pelvis_rel_h'] < ms.MIN_PELVIS_REL_H
                or self.kin['pelvis_z'] < -0.35
            ):
                fell = True
                break
            if hit_obs and fail_on_collision:
                break

        self.step_count += 1
        trunc = (self.step_count >= self.horizon) and not (fell or (hit_obs and fail_on_collision))
        return (*self._observe(), fell, trunc, hit_obs, touched_rough, self.controller.active_label)


def step_toward_target(env, local_sk, obs, pose, tgt_raw, is_hold, *, strict: bool = True, on_substep_fn = None):
    if is_hold:
        tgt_xy = pose[:2].copy()
    else:
        tgt_xy = ms.lidar_safe_target(obs, pose, float(tgt_raw[0] - pose[0]), float(tgt_raw[1] - pose[1]))
    return env.step(local_sk.step(obs, pose, tgt_xy), fail_on_collision = strict, on_substep_fn = on_substep_fn)

# parallel rollouts & exploration

def campus_worker_loop(conn, ramp_ckpt: str, local_ckpt: str, asset_dir: str, horizon_hi: int, seed: int):
    torch.set_num_threads(1)
    env = AsimovCampusEnv(
        ramp_ckpt, asset_dir = asset_dir, horizon = horizon_hi * HI_MACRO_STEPS + 8, seed = seed
    )
    local_sk = ms.LoadedLocalNavSkill(local_ckpt, device = 'cpu')
    halo_th = ms.HALO_M / LIDAR_CLR_SCALE
    st = SimpleNamespace(obs = None, pose = None, step_hi = 0)

    def do_reset(allow_ramp = False, prefer_roads = False, fixed = None):
        if exists(fixed):
            obs, pose, goal = env.reset(*fixed)
        else:
            obs, pose, goal = env.reset(allow_ramp_start = allow_ramp, prefer_roads = prefer_roads)
        local_sk.reset()
        st.obs, st.pose, st.step_hi = obs.copy(), pose.copy(), 0
        return obs, pose, goal

    conn.send('ready')
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == 'close':
                break
            if cmd == 'reset':
                conn.send(do_reset(*map(bool, payload)))
            elif cmd == 'reset_fixed':
                conn.send(do_reset(fixed = payload))
            elif cmd == 'next_goal':
                cur_r = env.layout.room_of(env.kin['x'], env.kin['y'], env.kin['z'])
                conn.send(env.sample_route_pair(start_room = cur_r if cur_r in env.layout.rooms else None)[3])
            elif cmd == 'step_macro':
                a_hi, strict = payload
                is_hold, tgt_raw = macro_cmd_to_target(st.pose, a_hi)
                fell_any = hit_any = halo_any = rough_any = False
                sub_xyz, sub_sk = [], []

                for _ in range(HI_MACRO_STEPS):
                    obs, pose, fell, _, hit, rough, sk = step_toward_target(
                        env, local_sk, st.obs, st.pose, tgt_raw, is_hold, strict = bool(strict)
                    )
                    st.obs, st.pose = obs.copy(), pose.copy()
                    sub_xyz.append(pose[:3].copy())
                    sub_sk.append(sk)
                    fell_any |= bool(fell)
                    hit_any |= bool(hit)
                    rough_any |= bool(rough)
                    halo_any |= bool(hit) or (float(obs[DIM_ONBOARD_3D:].min()) < halo_th)
                    if fell or (hit and strict):
                        break

                st.step_hi += 1
                trunc = (st.step_hi >= horizon_hi) and not (fell_any or (hit_any and strict))
                conn.send((st.obs, st.pose, fell_any, trunc, hit_any, halo_any, rough_any, sub_xyz, sub_sk))
    finally:
        conn.close()


class CampusRolloutState:
    def __init__(self, pool, lay, num_envs: int, horizon_hi: int, rng, device, *, collect_steps: int = 180):
        self.pool, self.lay = pool, lay
        self.num_envs, self.horizon_hi = num_envs, horizon_hi
        self.rng, self.device, self.collect_steps = rng, device, collect_steps
        self._ray_angs = ms.RAY_ANGLES.astype(np.float32)
        self.reset_state(allow_ramp_start = True, prefer_roads = True)

    def reset_state(self, *, allow_ramp_start: bool, prefer_roads: bool):
        init = self.pool.map('reset', [(allow_ramp_start, prefer_roads)] * self.num_envs)
        self.obs, self.pose, self.ep_goals = (np.stack(x) for x in zip(*init))
        self.ep_bufs = [dict(p = [self.pose[i, :3].copy()], h = []) for i in range(self.num_envs)]
        self.stay_cnt = np.zeros(self.num_envs, np.int64)
        self.since_goal = np.zeros(self.num_envs, np.int64)
        self.seg_left = np.zeros(self.num_envs, np.int64)
        self.seg_ang = np.zeros(self.num_envs, np.float32)
        self.ou_noise = np.zeros((self.num_envs, DIM_HI_CMD), np.float32)

    def _sample_heading(self, k: int):
        cardinals = (0., math.pi / 2, math.pi, -math.pi / 2)
        px, py = float(self.pose[k, 0]), float(self.pose[k, 1])
        yaw = math.atan2(float(self.pose[k, 4]), float(self.pose[k, 3]))
        bld = self.lay.building_at(px, py)

        if abs(float(self.obs[k, 11])) > 0.22:
            self.seg_left[k] = int(self.rng.integers(24, 42))
            base = 0. if abs(yaw) < math.pi / 2 else math.pi
            self.seg_ang[k] = base + float(self.rng.uniform(-0.14, 0.14))
        elif exists(bld) and (py - bld.oy) > 1.75:
            self.seg_left[k] = int(self.rng.integers(18, 36))
            self.seg_ang[k] = float(self.rng.choice(cardinals)) + float(self.rng.uniform(-0.18, 0.18))
        else:
            p_card, lo, hi, jit, span = (0.85, 14, 30, 0.12, 1.3) if not exists(bld) else (0.55, 16, 34, 0.16, 1.1)
            self.seg_left[k] = int(self.rng.integers(lo, hi))
            if self.rng.random() < p_card:
                self.seg_ang[k] = float(self.rng.choice(cardinals)) + float(self.rng.uniform(-jit, jit))
            else:
                self.seg_ang[k] = yaw + float(self.rng.uniform(-span, span))

    def _reactive_explore_acts(self) -> np.ndarray:
        for k in np.flatnonzero(self.seg_left <= 0):
            self._sample_heading(int(k))
        self.seg_left -= 1

        out = np.empty((self.num_envs, DIM_HI_CMD), np.float32)
        for i in range(self.num_envs):
            yaw = math.atan2(float(self.pose[i, 4]), float(self.pose[i, 3]))
            ldr = self.obs[i, DIM_ONBOARD_3D:]
            k_seg = ray_bin(float(self.seg_ang[i]), yaw)

            if abs(float(self.obs[i, 11])) > 0.22 or float(ldr[k_seg]) * LIDAR_CLR_SCALE >= 0.48:
                ang = float(self.seg_ang[i])
            else:
                w_angs = self._ray_angs + yaw
                ang_diff = np.abs(np.arctan2(np.sin(w_angs - self.seg_ang[i]), np.cos(w_angs - self.seg_ang[i])))
                ang = float(w_angs[int(np.argmax(ms.c3_min(ldr) - 0.52 * ang_diff))])

            mag = float(self.rng.uniform(0.84, 1.0))
            out[i] = (mag * math.cos(ang), mag * math.sin(ang))
        return out

    @torch.no_grad()
    def collect(self, policy, episodes: deque, *, strict: bool, is_warmup: bool, noise_std: float, eps_rand: float):
        if exists(policy):
            policy.eval()

        for _ in range(self.collect_steps):
            explore_acts = self._reactive_explore_acts()
            if is_warmup or not exists(policy):
                base_acts, sigma = explore_acts, 0.10
            else:
                obs_t = cast_tensor(self.obs, device = self.device)
                goals_n = ms.norm_xyz(cast_tensor(self.ep_goals, device = self.device), self.lay)
                base_acts, sigma = policy(obs_t, goals_n, deterministic = True).cpu().numpy(), noise_std

            self.ou_noise = 0.55 * self.ou_noise + self.rng.normal(0., sigma, base_acts.shape).astype(np.float32)
            raw = base_acts + self.ou_noise
            acts = (raw / np.maximum(1., np.linalg.norm(raw, axis = -1, keepdims = True))).astype(np.float32)

            if not is_warmup and exists(policy):
                rm = self.rng.random(self.num_envs) < eps_rand
                if eps_rand > 0.025:
                    rm[:2 if eps_rand > 0.05 else 1] = True
                acts[rm] = explore_acts[rm]

            results = self.pool.map('step_macro', [(acts[i], strict) for i in range(self.num_envs)])
            for i, (b, res) in enumerate(zip(self.ep_bufs, results)):
                next_o, next_p, fell, trunc, hit, halo, _, _, _ = res
                b['p'].append(next_p[:3].copy())
                b['h'].append(bool(halo))
                self.obs[i], self.pose[i] = next_o, next_p
                self.since_goal[i] += 1
                term_col = bool(strict and hit)

                if fell or term_col or trunc or len(b['h']) >= self.horizon_hi:
                    if len(b['h']) >= 2:
                        episodes.append((np.asarray(b['p'], np.float32), np.asarray(b['h'], bool), bool(fell)))
                    allow_ramp = is_warmup or (self.rng.random() < 0.18)
                    self.obs[i], self.pose[i], self.ep_goals[i] = self.pool.call(i, 'reset', (allow_ramp, True))
                    self.ou_noise[i] = 0.
                    self.stay_cnt[i] = self.since_goal[i] = self.seg_left[i] = 0
                    self.ep_bufs[i] = dict(p = [self.pose[i, :3].copy()], h = [])
                else:
                    near = ms.reached_goal_3d_np(self.pose[i, :3], self.ep_goals[i])
                    self.stay_cnt[i] = (self.stay_cnt[i] + 1) if near else 0
                    if self.stay_cnt[i] >= 2 or (not near and self.since_goal[i] >= 160):
                        self.ep_goals[i] = self.pool.call(i, 'next_goal')
                        self.stay_cnt[i] = self.since_goal[i] = 0

# empirical fall-weighted voxel transitions

def extract_transitions(episodes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sc_l, sn_l, ap_l, fp_l = [], [], [], []
    for p, h, fell in episodes:
        if len(p) <= 1:
            continue
        if fell:
            fp_l.append(p[-min(len(p), 2):])
            p, h = p[:-1], h[:-1]
        if len(p) == 0:
            continue

        ap_l.append(p)
        n_steps = len(p) - 1
        for k in (1, 2):
            if n_steps <= k:
                continue
            idxs = np.flatnonzero((~h[:n_steps]) if k == 1 else (~h[:n_steps - 1] & ~h[1:n_steps]))
            if idxs.size == 0:
                continue
            a, b = p[idxs], p[idxs + k]
            dist = (
                np.linalg.norm(b - a, axis = -1) if k == 1
                else np.linalg.norm(p[idxs + 1] - a, axis = -1) + np.linalg.norm(b - p[idxs + 1], axis = -1)
            )
            valid = (dist > 0.02) & (dist < 1.85)
            if valid.any():
                sc_l.append(a[valid])
                sn_l.append(b[valid])

    empty = np.zeros((0, 3), np.float32)
    return tuple(np.concatenate(xs).astype(np.float32) if xs else empty for xs in (sc_l, sn_l, ap_l, fp_l))


def build_voxel_transitions(
    s_cur, s_nxt, all_pts, fall_pts,
    vox_m: float = CAMPUS_VOXEL_M,
    scale: float = CAMPUS_METRIC_SCALE,
    fall_w: float = CAMPUS_FALL_PENALTY_W
):
    uniq_k, inv = np.unique(voxel_keys(all_pts, vox_m), return_inverse = True)
    n_vox = len(uniq_k)
    visits = np.bincount(inv, minlength = n_vox).astype(np.float32)
    centroids = np.stack([
        np.bincount(inv, weights = all_pts[:, d], minlength = n_vox) / np.maximum(visits, 1.)
        for d in range(3)
    ], axis = -1).astype(np.float32)

    falls = np.zeros(n_vox, np.float32)
    if len(fall_pts) > 0:
        fk = voxel_keys(fall_pts, vox_m)
        pos = np.searchsorted(uniq_k, fk)
        in_range = (pos < n_vox) & (uniq_k[np.minimum(pos, n_vox - 1)] == fk)
        if in_range.any():
            falls = np.bincount(pos[in_range], minlength = n_vox).astype(np.float32)

        tree, rad = cKDTree(centroids), 0.85
        for fp, nbrs in zip(fall_pts, tree.query_ball_point(fall_pts, r = rad)):
            if nbrs:
                d = np.linalg.norm(centroids[nbrs] - fp[None], axis = -1)
                np.add.at(falls, nbrs, 0.55 * np.clip(1. - d / rad, 0., 1.))

    p_surv = np.clip(visits / (visits + 2.5 * falls + 1e-4), 0.02, 1.).astype(np.float32)

    i_cur = np.searchsorted(uniq_k, voxel_keys(s_cur, vox_m))
    i_nxt = np.searchsorted(uniq_k, voxel_keys(s_nxt, vox_m))
    eu_raw, ev_raw = i_cur[i_cur != i_nxt], i_nxt[i_cur != i_nxt]
    _, first = np.unique(eu_raw.astype(np.int64) * n_vox + ev_raw.astype(np.int64), return_index = True)
    eu, ev = eu_raw[first], ev_raw[first]

    keep = largest_scc_indices(n_vox, eu, ev)
    remap = np.full(n_vox, -1, np.int64)
    remap[keep] = np.arange(len(keep))
    eu, ev = remap[eu], remap[ev]
    ok = (eu >= 0) & (ev >= 0)

    centroids, p_surv, eu, ev = centroids[keep], p_surv[keep], eu[ok], ev[ok]
    geom_cost = np.linalg.norm(centroids[ev] - centroids[eu], axis = -1).astype(np.float32) * scale
    surv_cost = (-fall_w * np.log(np.clip(p_surv[eu] * p_surv[ev], 0.02, 1.))).astype(np.float32)
    return centroids, eu, ev, geom_cost + surv_cost, p_surv


def scc_coverage(lay: CampusWorldLayout, centroids: np.ndarray) -> tuple[dict[str, list[int]], int]:
    per_building = {}
    for b in lay.buildings:
        in_xy = (
            (centroids[:, 0] >= b.ox + ms.HOUSE_X0) & (centroids[:, 0] <= b.ox + ms.HOUSE_X1)
            & (centroids[:, 1] >= b.oy + ms.HOUSE_Y0) & (centroids[:, 1] <= b.oy + ms.HOUSE_Y1)
        )
        per_building[b.key] = [
            int((in_xy & (np.abs(centroids[:, 2] - f * STORY_H) < 0.45)).sum())
            for f in range(NUM_FLOORS)
        ]
    road_vox = sum(lay.is_outdoors(*c) and lay.on_walkable(*c) for c in centroids)
    return per_building, int(road_vox)

# symmetric hyperbolic crl policy & fitting

class CampusHyperbolicCRLPolicy(Module):
    """Symmetric Hyperbolic H^d_c CRL + exact 1-step ceiling with 3-point chord support gating."""

    def __init__(
        self,
        lay: CampusWorldLayout,
        centroids: np.ndarray,
        p_surv: np.ndarray,
        *,
        distance_type: str = 'hyperbolic',
        hyperbolic_curvature: float = 0.5,
        num_heads: int = 12,
        dim_embed: int = 8,
        hidden_dim: int = 384
    ):
        super().__init__()
        assert distance_type in ('hyperbolic', 'euclidean')
        self.lay = lay
        self.distance_type = distance_type
        self.hyperbolic_curvature = hyperbolic_curvature
        self.num_heads = num_heads
        self.dim_embed = dim_embed
        self.centroids_np = np.asarray(centroids, np.float32)
        self.p_surv_np = np.asarray(p_surv, np.float32)

        self.register_buffer('centroids_t', torch.from_numpy(self.centroids_np))
        self.register_buffer('p_surv_t', torch.from_numpy(self.p_surv_np))
        self.register_buffer('freqs', torch.tensor((1., 2., 4., 8., 16., 32.)) * math.pi)

        self.hyp = (
            HyperboloidHead(dim_embed, curvature = hyperbolic_curvature, depth = 0)
            if distance_type == 'hyperbolic' else None
        )
        in_dim = 3 + 6 * len(self.freqs)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), SiLU(),
            nn.Linear(hidden_dim, num_heads * dim_embed),
        )
        self.invalidate_cache()

    def invalidate_cache(self):
        self._z_cache = self._goal_key = self._goal_dist = self._safe_tree = self._all_tree = None

    def _ensure_trees(self):
        if exists(self._safe_tree):
            return
        safe_mask = self.p_surv_np >= 0.85
        self._safe_tree = cKDTree(self.centroids_np[safe_mask] if safe_mask.any() else self.centroids_np)
        self._all_tree = cKDTree(self.centroids_np)

    def _chord_support(self, cur: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        max_safe_d = np.zeros(len(targets), np.float32)
        min_surv = np.ones(len(targets), np.float32)
        for frac in (0.33, 0.67, 1.0):
            qpts = lerp(cur[None, :], targets, frac)
            sd, _ = self._safe_tree.query(qpts)
            ad, ai = self._all_tree.query(qpts)
            max_safe_d = np.maximum(max_safe_d, sd)
            min_surv = np.minimum(min_surv, np.where(ad <= 0.45, self.p_surv_np[ai], 0.05))
        return max_safe_d, min_surv

    def encode_xyz(self, xyz: Tensor, *, return_tangent: bool = False):
        c = ms.norm_xyz(xyz, self.lay)
        ang = c[..., None] * self.freqs
        raw = self.net(cat((c, ang.sin().flatten(1), ang.cos().flatten(1)), dim = -1))
        phi = rearrange(raw, 'n (k d) -> k n d', k = self.num_heads, d = self.dim_embed)
        if exists(self.hyp):
            phi = self.hyp(phi)
        return (phi, raw) if return_tangent else phi

    def head_dist(self, phi_s: Tensor, phi_g: Tensor, *, all_pairs: bool = True) -> Tensor:
        if self.distance_type == 'hyperbolic':
            return hyperboloid_geodesic_dist(
                phi_s, phi_g, curvature = self.hyperbolic_curvature, all_pairs = all_pairs
            )
        return torch.cdist(phi_s, phi_g, p = 2.) if all_pairs else (phi_s - phi_g).norm(dim = -1)

    @torch.no_grad()
    def dist_all_to_goal(self, goal_xyz: np.ndarray) -> np.ndarray:
        key = tuple(round(float(v), 3) for v in goal_xyz)
        if self._goal_key == key and exists(self._goal_dist):
            return self._goal_dist
        if not exists(self._z_cache) or self.training:
            self._z_cache = self.encode_xyz(self.centroids_t).detach()

        goal_t = torch.as_tensor(goal_xyz, dtype = torch.float32, device = self.centroids_t.device)[None]
        phi_g = self.encode_xyz(goal_t)
        dv = self.head_dist(self._z_cache, phi_g, all_pairs = True).max(dim = 0).values[:, 0].cpu().numpy()
        self._goal_key, self._goal_dist = key, dv
        return dv

    @torch.no_grad()
    def eval_grid_distances(self, pts: np.ndarray, goal_xyz: np.ndarray) -> np.ndarray:
        self._ensure_trees()
        return self.dist_all_to_goal(np.asarray(goal_xyz, np.float32))[self._all_tree.query(pts)[1]]

    @torch.no_grad()
    def forward(self, obs: Tensor, goal_n: Tensor, *, deterministic: bool = True) -> Tensor:
        self._ensure_trees()
        obs_np = obs.detach().cpu().numpy()
        g_xyz_np = ms.unnorm_xyz(goal_n.detach().cpu(), self.lay).numpy()
        cur_xyz_np = ms.unnorm_xyz(obs[..., :3].detach().cpu(), self.lay).numpy()
        out = np.zeros((obs_np.shape[0], DIM_HI_CMD), np.float32)

        for bi in range(obs_np.shape[0]):
            cur, g_xyz = cur_xyz_np[bi], g_xyz_np[bi]
            dxy_g, dz_g = float(np.linalg.norm(g_xyz[:2] - cur[:2])), abs(float(g_xyz[2] - cur[2]))
            if dxy_g <= 0.42 and dz_g <= ms.GOAL_TOL_Z:
                continue

            cy, sy = float(obs_np[bi, 3]), float(obs_np[bi, 4])
            yaw = math.atan2(sy, cy)
            c3 = ms.c3_min(obs_np[bi, DIM_ONBOARD_3D:] * LIDAR_CLR_SCALE)
            sf, sl = float(obs_np[bi, 11]) * RAMP_SLOPE_SCALE, float(obs_np[bi, 12]) * RAMP_SLOPE_SCALE
            gx_z, gy_z = cy * sf - sy * sl, sy * sf + cy * sl

            if dxy_g <= 2.10 and dz_g <= 0.35:
                ang_g = math.atan2(float(g_xyz[1] - cur[1]), float(g_xyz[0] - cur[0]))
                safe_d, _ = self._chord_support(cur, g_xyz[None])
                if float(safe_d[0]) <= CAMPUS_SUPPORT_RADIUS and dxy_g <= float(c3[ray_bin(ang_g, yaw)]) - 0.16:
                    mag = min(dxy_g, HI_STEP_RANGE) / HI_STEP_RANGE
                    out[bi] = (mag * math.cos(ang_g), mag * math.sin(ang_g))
                    continue

            d_vox = self.dist_all_to_goal(g_xyz)
            dx = self.centroids_np[:, 0] - cur[0]
            dy = self.centroids_np[:, 1] - cur[1]
            dz = self.centroids_np[:, 2] - cur[2]
            rv = np.hypot(dx, dy)
            local = np.flatnonzero((rv <= 2.40) & (np.abs(dz - (gx_z * dx + gy_z * dy)) <= 0.44))
            ok_k = np.flatnonzero(c3 >= 0.44)
            if local.size == 0 or ok_k.size == 0:
                continue

            ks = ray_bin(np.arctan2(dy[local], dx[local]), yaw)
            vis = local[(rv[local] <= (c3[ks] - 0.14)) | (rv[local] <= 0.38)]
            vis = vis if vis.size > 0 else local
            vis_pts, vis_d = self.centroids_np[vis], d_vox[vis]

            r = np.minimum(np.array((0.60, 1.05, 1.50)), c3[ok_k, None] - 0.30)
            valid = r >= 0.34
            if not valid.any():
                continue

            r_m = r[valid]
            ang_m = np.broadcast_to(yaw + ms.RAY_ANGLES[ok_k, None], r.shape)[valid]
            ca, sa = np.cos(ang_m), np.sin(ang_m)
            ray_pts = np.stack((
                cur[0] + r_m * ca, cur[1] + r_m * sa, cur[2] + r_m * (gx_z * ca + gy_z * sa)
            ), axis = -1).astype(np.float32)

            nn_i = np.linalg.norm(ray_pts[:, None, :] - vis_pts[None, :, :], axis = -1).argmin(axis = -1)
            max_safe_d, min_surv = self._chord_support(cur, ray_pts)
            scores = (
                vis_d[nn_i]
                - 0.65 * np.log(np.clip(min_surv, 0.05, 1.))
                + 3.0 * np.maximum(0., max_safe_d - 0.28)
                + np.where(max_safe_d > CAMPUS_SUPPORT_RADIUS, 50. + 15. * max_safe_d, 0.)
            )
            if deterministic:
                best = int(np.argmin(scores))
            else:
                probs = np.exp(np.clip(-(scores - scores.min()) / 0.10, -20., 0.))
                best = int(np.random.choice(len(scores), p = probs / probs.sum()))

            mag = min(float(r_m[best]), HI_STEP_RANGE) / HI_STEP_RANGE
            out[bi] = (mag * float(ca[best]), mag * float(sa[best]))

        return torch.from_numpy(out).to(obs.device)


def fit_hyperbolic_crl(
    policy: CampusHyperbolicCRLPolicy,
    e_u: Tensor,
    e_v: Tensor,
    e_c: Tensor,
    *,
    crl_steps: int = 4500,
    temps: tuple[float, ...] = (1.5, 10.0),
    nce_weights: tuple[float, ...] = (0.16, 0.78)
) -> float:
    device = policy.centroids_t.device
    n_vox = len(policy.centroids_t)
    opt = AdamW(policy.parameters(), lr = 2.5e-3, weight_decay = 1e-4)
    sched = CosineAnnealingLR(opt, T_max = crl_steps, eta_min = 8e-5)

    policy.train()
    viol_mean = 0.
    for step in range(crl_steps):
        phi, raw_tan = policy.encode_xyz(policy.centroids_t, return_tangent = True)
        stiff = 0.25 + 4.75 * ((step / max(1, crl_steps - 1)) ** 1.5)

        d_edge = policy.head_dist(phi[:, e_u], phi[:, e_v], all_pairs = False)
        l_ceil = stiff * step_ceiling_loss(d_edge, step_cost = e_c[None, :], quad_weight = 1200., lin_weight = 24.)
        if step == crl_steps - 1:
            viol_mean = float(F.relu(d_edge - e_c[None, :]).detach().mean().item())

        s_idx = torch.randint(0, n_vox, (256,), device = device)
        g_idx = torch.randint(0, n_vox, (256,), device = device)
        dk = policy.head_dist(phi[:, s_idx], phi[:, g_idx], all_pairs = True)
        dist_mat = (
            dk[0] if policy.num_heads == 1
            else 0.12 * torch.logsumexp(dk / 0.12, dim = 0) - 0.12 * math.log(policy.num_heads)
        )
        l_nce = multi_temp_infonce_loss(
            dist_mat, temps = temps, weights = nce_weights, pos_weight = 0., symmetric = True
        )
        ms.step_opt(opt, l_nce + l_ceil + 1e-4 * raw_tan.square().mean(), policy.parameters(), max_norm = 2.0)
        sched.step()

    policy.eval()
    policy.invalidate_cache()
    return viol_mean

# benchmark evaluation

def build_benchmark_routes(lay: CampusWorldLayout, seed: int = 2026) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [
        dict(
            route = f'{lay.rooms[sr].display} -> {lay.rooms[gr].display}',
            category = category,
            start_room = sr,
            goal_room = gr,
            cross_building = (lay.rooms[sr].house_id != lay.rooms[gr].house_id),
            floor_delta = abs(lay.rooms[gr].floor - lay.rooms[sr].floor),
            start_xyz = lay.sample_point_in_room(sr, rng, extra_pad = 0.14),
            goal_xyz = lay.sample_point_in_room(gr, rng, extra_pad = 0.14),
            start_yaw = float(rng.uniform(-math.pi, math.pi)),
        )
        for sr, gr, category in BENCHMARK_SPECS
    ]


def summarize_route(ep, lay, xyz_arr, skills, reached, first_reach, fell, collided, rough_steps, frames = None) -> dict:
    path_len = float(np.linalg.norm(np.diff(xyz_arr, axis = 0), axis = -1).sum()) if len(xyz_arr) > 1 else 0.
    opt_dist = ms.get_geodesic_oracle(lay).shortest_path(
        np.asarray(ep['start_xyz'], np.float32), np.asarray(ep['goal_xyz'], np.float32)
    )
    out_pts = [p for p in xyz_arr if lay.is_outdoors(*p)]
    off_pts = [p for p in out_pts if not lay.on_walkable(*p, tol = 0.10)]
    on_road = round(100. * (1. - len(off_pts) / max(len(out_pts), 1)), 1) if out_pts else 100.

    return {
        **ep,
        'reached': bool(reached), 'first_reach': int(first_reach),
        'arrival_s': round(float(first_reach * ms.HIGH_STEP_DT), 2),
        'opt_dist': round(opt_dist, 2), 'path_len': round(path_len, 2),
        'spl': round(float(opt_dist / max(path_len, opt_dist, 1e-4)), 4) if reached else 0.,
        'fell': bool(fell), 'collided': bool(collided),
        'outdoor_steps': len(out_pts), 'on_road_pct': on_road,
        'touched_rough_steps': int(rough_steps),
        'traj_xyz': xyz_arr, 'traj_skills': skills, 'frames': default(frames, []),
    }


@torch.no_grad()
def eval_campus_suite(lay, policy, device, pool: ms.SubprocPool, *, max_steps: int = 1280, seed: int = 2026) -> dict:
    routes, n_w, results = build_benchmark_routes(lay, seed = seed), len(pool.conns), []

    with temp_eval(policy):
        for s_i in range(0, len(routes), n_w):
            chunk = routes[s_i : s_i + n_w]
            k = len(chunk)
            init = [
                pool.call(wi, 'reset_fixed', (ep['start_xyz'], ep['start_yaw'], ep['goal_xyz']))
                for wi in range(n_w) for ep in (chunk[wi] if wi < k else chunk[0],)
            ]
            obs_np, pose_np = np.stack([x[0] for x in init]), np.stack([x[1] for x in init])
            goals_np = np.stack([
                chunk[wi]['goal_xyz'] if wi < k else chunk[0]['goal_xyz'] for wi in range(n_w)
            ]).astype(np.float32)
            goals_n = ms.norm_xyz(cast_tensor(goals_np, device = device), lay)

            active = np.array([wi < k for wi in range(n_w)], bool)
            reached, fell_a, col_a = np.zeros(n_w, bool), np.zeros(n_w, bool), np.zeros(n_w, bool)
            first_reach = np.full(n_w, max_steps, np.int64)
            dwell, tick_cnt, rough_cnt = np.zeros(n_w, np.int64), np.zeros(n_w, np.int64), np.zeros(n_w, np.int64)
            trajs, skills = [[pose_np[wi, :3].copy()] for wi in range(n_w)], [[] for _ in range(n_w)]

            for _ in range(max_steps // HI_MACRO_STEPS):
                if not active.any():
                    break
                act_np = policy(cast_tensor(obs_np, device = device), goals_n, deterministic = True).cpu().numpy()
                act_np[~active] = 0.
                res = pool.map('step_macro', [(act_np[wi], True) for wi in range(n_w)])
                obs_np, pose_np = np.stack([r[0] for r in res]), np.stack([r[1] for r in res])

                for wi in np.flatnonzero(active):
                    rough_cnt[wi] += int(res[wi][6])
                    for p3, sk in zip(res[wi][7], res[wi][8]):
                        tick_cnt[wi] += 1
                        trajs[wi].append(p3)
                        skills[wi].append(sk)
                        if ms.reached_goal_3d_np(p3, goals_np[wi]):
                            if not reached[wi]:
                                first_reach[wi] = int(tick_cnt[wi])
                            reached[wi], dwell[wi] = True, dwell[wi] + 1
                            if dwell[wi] >= 3:
                                active[wi] = False
                                break

                    if active[wi] and (res[wi][4] or res[wi][2]):
                        col_a[wi], fell_a[wi] = bool(res[wi][4]), bool(res[wi][2] and not res[wi][4])
                        active[wi] = False

            for wi in range(k):
                results.append(summarize_route(
                    chunk[wi], lay, np.asarray(trajs[wi], np.float32), skills[wi],
                    bool(reached[wi]), int(first_reach[wi]), bool(fell_a[wi]),
                    bool(col_a[wi]), int(rough_cnt[wi]),
                ))

    out_r, ok = [r for r in results if r['outdoor_steps'] > 0], [r for r in results if r['reached']]
    return dict(
        num_routes = len(results),
        reach = pct(results),
        reach_cross = pct([r for r in results if r['cross_building']]),
        reach_diag_multi = pct([r for r in results if r['category'] == 'diag_multi']),
        on_road_pct = round(float(np.mean([r['on_road_pct'] for r in out_r])), 1) if out_r else 100.,
        col = pct(results, 'collided'),
        falls = pct(results, 'fell'),
        spl = round(float(np.mean([r['spl'] for r in results])), 4),
        arrival_s = round(float(np.mean([r['arrival_s'] for r in ok])), 2) if ok else 0.,
        results = results,
    )


def format_suite_log(tag: str, ev: dict) -> str:
    return (
        f'{tag} | reach={ev["reach"]:5.1f}% '
        f'(cross={ev["reach_cross"]:5.1f}% diagF1->F2={ev["reach_diag_multi"]:5.1f}%) '
        f'on_road={ev["on_road_pct"]:5.1f}% SPL={ev["spl"]:.3f} '
        f't={ev["arrival_s"]:.1f}s col={ev["col"]:4.1f}% fall={ev["falls"]:4.1f}%'
    )

# plots & showcase video

def set_campus_axes(ax, lay: CampusWorldLayout, title: str | None = None, **title_kw):
    ax.set(
        xlim = (lay.cx - lay.half_w, lay.cx + lay.half_w),
        ylim = (lay.cy - lay.half_h, lay.cy + lay.half_h),
        aspect = 'equal', xticks = [], yticks = [],
    )
    if exists(title):
        ax.set_title(title, **title_kw)


def draw_campus_floor_bg(ax, lay: CampusWorldLayout, floor: int):
    ax.set_facecolor('#2f3b2c')
    if floor == 0:
        hf = lay.hfield
        ax.imshow(
            hf.z_world, origin = 'lower', extent = [hf.x0, hf.x1, hf.y0, hf.y1],
            cmap = 'terrain', vmin = -0.32, vmax = 0.28, alpha = 0.50, zorder = 0,
        )

    zf = floor * STORY_H
    for s in lay.surfaces:
        show = (
            (s.kind == 'road' and floor == 0)
            or (s.kind == 'floor' and s.floor == floor)
            or (s.kind == 'ramp' and s.floor in (floor, floor - 1))
        )
        if not show:
            continue
        if s.kind == 'road':
            fc = '#cbd5e1'
        elif s.kind == 'floor':
            fc = '#f4ede2'
        else:
            fc = '#fde6d2' if s.floor == 0 else '#f9dbe6'
        ax.add_patch(patches.Rectangle(
            (s.x0, s.y0), s.x1 - s.x0, s.y1 - s.y0, facecolor = fc, edgecolor = '#475569', lw = 0.6, zorder = 1
        ))

    obs_colors = dict(furniture = '#a68769', guardrail = '#475569', campus_wall = '#57534e')
    for b in lay.obstacles:
        if b.cz - b.hz <= zf + 0.80 and b.cz + b.hz >= zf + 0.15:
            ax.add_patch(patches.Rectangle(
                (b.cx - b.hx, b.cy - b.hy), 2 * b.hx, 2 * b.hy,
                facecolor = obs_colors.get(b.kind, '#1c1917'), edgecolor = 'none',
                zorder = 3 if b.kind == 'furniture' else 4,
            ))

    for b in lay.buildings:
        ax.text(
            b.ox, b.oy - 2.6, b.label.upper(),
            fontsize = 7.2, color = '#111827', ha = 'center', fontweight = 'bold', alpha = 0.85, zorder = 6,
        )


@torch.no_grad()
def eval_distance_map(policy, lay: CampusWorldLayout, out_path: Path | None, title: str, fall_pts = None) -> dict:
    oracle, pts, rhos = ms.get_geodesic_oracle(lay), lay.free_points[::4], {}
    fig = plt.figure(figsize = (16.0, 9.2), dpi = 100) if exists(out_path) else None

    for row, rn in enumerate(('b3_f2_lounge', 'b0_f2_studio')):
        rpts = lay.room_free_points[rn]
        gxyz = rpts[int(np.argmin(((rpts - np.median(rpts, axis = 0)[None]) ** 2).sum(axis = -1)))]
        pred_d, true_d = policy.eval_grid_distances(pts, gxyz), oracle.all_distances_to(gxyz)[::4]
        finite = np.isfinite(true_d)
        rho = float(spearmanr(pred_d[finite], true_d[finite]).statistic)
        rhos[rn] = round(rho, 4)

        if not exists(fig):
            continue
        vmin, vmax = float(np.percentile(pred_d, 2)), float(np.percentile(pred_d, 98))
        for f in range(NUM_FLOORS):
            ax, zf = fig.add_subplot(2, 3, row * 3 + f + 1), f * STORY_H
            draw_campus_floor_bg(ax, lay, f)
            on_f = (np.abs(pts[:, 2] - zf) <= 0.16) | ((pts[:, 2] > zf) & (pts[:, 2] < zf + STORY_H))
            sc = ax.scatter(
                pts[on_f, 0], pts[on_f, 1], c = pred_d[on_f],
                cmap = 'viridis_r', vmin = vmin, vmax = vmax, s = 8, alpha = 0.92, zorder = 2,
            )
            if f == 0 and exists(fall_pts) and len(fall_pts) > 0:
                f0 = fall_pts[fall_pts[:, 2] < 0.45]
                if len(f0) > 0:
                    stride = max(1, len(f0) // 400)
                    ax.scatter(
                        f0[::stride, 0], f0[::stride, 1], c = '#ef4444', s = 7, marker = 'x', alpha = 0.72, zorder = 5
                    )
            if lay.rooms[rn].floor == f:
                ax.scatter([gxyz[0]], [gxyz[1]], c = '#fbbf24', edgecolors = '#111', s = 150, marker = '*', zorder = 8)
            set_campus_axes(ax, lay, f'Floor {f} (z={zf:.1f}m) -> {lay.rooms[rn].display} | rho={rho:.3f}')
            if f == 2:
                fig.colorbar(sc, ax = ax, fraction = 0.042, pad = 0.03)

    mean_rho = round(float(np.mean(list(rhos.values()))), 4)
    if exists(fig) and exists(out_path):
        fig.suptitle(
            f'{title} — Learned 4-Building Campus Geodesic Distance (mean Spearman rho = {mean_rho:.3f})',
            fontsize = 12.0, fontweight = 'bold',
        )
        fig.tight_layout(rect = [0, 0, 1, 0.96])
        out_path.parent.mkdir(parents = True, exist_ok = True)
        fig.savefig(str(out_path), bbox_inches = 'tight')
        plt.close(fig)
    return dict(per_room = rhos, mean_spearman = mean_rho)


def save_trajectory_gallery(lay: CampusWorldLayout, results: list[dict], out_path: Path, title: str):
    ok_diag = [r for r in results if r['category'] == 'diag_multi' and r['reached']]
    picks = [r for sr in ('b0_f1_master', 'b3_f2_lounge', 'b2_f1_master') for r in ok_diag if r['start_room'] == sr][:3]
    for r in ok_diag + [r for r in results if r['reached']]:
        if len(picks) >= 3:
            break
        if r not in picks:
            picks.append(r)

    fig = plt.figure(figsize = (16.2, 10.2), dpi = 100)
    for col_i, r in enumerate(picks[:3]):
        xyz, g = r['traj_xyz'], r['goal_xyz']
        ax = fig.add_subplot(2, 3, col_i + 1)
        draw_campus_floor_bg(ax, lay, 0)

        z_norm = np.clip(xyz[:, 2] / (2. * STORY_H), 0., 1.)
        for i in range(len(xyz) - 1):
            ax.plot(
                xyz[i:i + 2, 0], xyz[i:i + 2, 1],
                color = plt.cm.plasma(0.15 + 0.75 * float(z_norm[i])), lw = 2.4, zorder = 7,
            )
        ax.scatter([xyz[0, 0]], [xyz[0, 1]], c = '#22c55e', edgecolors = '#111', s = 75, zorder = 9)
        ax.scatter([g[0]], [g[1]], c = '#fbbf24', edgecolors = '#111', s = 155, marker = '*', zorder = 10)
        sub_t = (
            f'{r["route"]}\nopt={r["opt_dist"]:.1f}m len={r["path_len"]:.1f}m | '
            f'SPL={r["spl"]:.2f} road={r["on_road_pct"]:.0f}% t={r["arrival_s"]:.0f}s'
        )
        set_campus_axes(ax, lay, sub_t, fontsize = 9.0, color = '#15803d', fontweight = 'bold')

        ax3 = fig.add_subplot(2, 3, 3 + col_i + 1, projection = '3d')
        for s in lay.surfaces:
            if s.kind == 'road':
                c_s, alpha = '#94a3b8', 0.52
            elif s.kind == 'floor':
                c_s, alpha = '#e5dccb', 0.22
            else:
                c_s, alpha = ('#f59e0b' if s.floor == 0 else '#ec4899'), 0.42
            ax3.plot_surface(
                np.array([[s.x0, s.x1], [s.x0, s.x1]]),
                np.array([[s.y0, s.y0], [s.y1, s.y1]]),
                np.array([[s.z0, s.z1], [s.z0, s.z1]]),
                color = c_s, alpha = alpha, edgecolor = '#64748b', linewidth = 0.2,
            )
        for i, sk in enumerate(r['traj_skills']):
            ax3.plot(
                xyz[i:i + 2, 0], xyz[i:i + 2, 1], xyz[i:i + 2, 2] + 0.10,
                color = ms.SKILL_COLORS.get(sk, '#2563eb'), lw = 2.3,
            )
        ax3.scatter([xyz[0, 0]], [xyz[0, 1]], [xyz[0, 2] + 0.14], c = '#22c55e', edgecolors = '#111', s = 60, zorder = 10)
        ax3.scatter([g[0]], [g[1]], [g[2] + 0.14], c = '#fbbf24', edgecolors = '#111', s = 140, marker = '*', zorder = 10)
        ax3.set(
            xlim = (lay.cx - lay.half_w, lay.cx + lay.half_w),
            ylim = (lay.cy - lay.half_h, lay.cy + lay.half_h),
            zlim = (-0.2, 2 * STORY_H + 0.7), xticks = [], yticks = [], zticks = [0., STORY_H, 2 * STORY_H],
        )
        ax3.view_init(elev = 28, azim = -58)
        ax3.set_title(f'3D Skill Trace ({r["route"]})', fontsize = 8.5, fontweight = 'bold')

    handles = [patches.Patch(color = c, label = k) for k, c in ms.SKILL_COLORS.items()]
    fig.legend(handles = handles, loc = 'lower center', ncol = len(handles), frameon = True, fontsize = 8.2)
    fig.suptitle(title, fontsize = 11.5, fontweight = 'bold', y = 0.985)
    fig.subplots_adjust(left = 0.02, right = 0.98, bottom = 0.06, top = 0.91, wspace = 0.06, hspace = 0.16)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(str(out_path), bbox_inches = 'tight')
    plt.close(fig)


def make_frame_recorder(ren, vis_env, lay, cam_over, cam_follow, scene_opt, ep, goal_xyz, mode_tag):
    s_xyz = np.asarray(ep['start_xyz'], np.float64)
    sm = SimpleNamespace(
        look = np.array((s_xyz[0], s_xyz[1], s_xyz[2] + 0.70)),
        az = -80., dist = 3.2, el = -16., sub = 0, frames = [],
    )

    def on_sub(_s, kin, sk_lbl):
        cur, sm.sub = sm.sub, sm.sub + 1
        if not divisible_by(cur, 6):
            return

        sm.look = 0.82 * sm.look + 0.18 * np.array((kin['x'], kin['y'], kin['z'] + 0.70))
        bld = lay.building_at(kin['x'], kin['y'])
        if exists(bld):
            ly = kin['y'] - bld.oy
            if ly >= 1.75:
                az_t, d_t, el_t = -78., 3.1, -15.
            elif ly < 0.25:
                az_t, d_t, el_t = 90., 2.7, -10.
            else:
                az_t, d_t, el_t = math.degrees(kin['yaw']), 2.25, -11.
        else:
            az_t, d_t, el_t = math.degrees(kin['yaw']), 4.2, -24.

        sm.az += 0.12 * (((az_t - sm.az + 180.) % 360.) - 180.)
        sm.dist += 0.12 * (d_t - sm.dist)
        sm.el += 0.12 * (el_t - sm.el)
        cam_follow.lookat[:] = sm.look
        cam_follow.distance, cam_follow.azimuth, cam_follow.elevation = sm.dist, sm.az, sm.el

        if hasattr(ren, '_gl_context') and exists(ren._gl_context):
            ren._gl_context.make_current()
        ren.update_scene(vis_env.data, camera = cam_over, scene_option = scene_opt)
        left = ren.render().copy()
        ren.update_scene(vis_env.data, camera = cam_follow, scene_option = scene_opt)

        pil = Image.fromarray(np.concatenate((left, ren.render().copy()), axis = 1))
        draw = ImageDraw.Draw(pil)
        loc = lay.room_of(kin['x'], kin['y'], kin['z'])
        disp = lay.rooms[loc].display if loc in lay.rooms else loc.upper()
        d3 = float(np.linalg.norm(np.array((kin['x'], kin['y'], kin['z'])) - goal_xyz))
        surf = 'PAVED' if kin['on_pavement'] else 'ROUGH!'

        draw.rectangle([0, 0, 1280, 36], fill = (15, 19, 25))
        hud = f'ASIMOV-1 CAMPUS | {mode_tag} | {ep["route"]} | {disp} [{surf}] (z={kin["z"]:.2f}m) | d3D={d3:.1f}m'
        draw.text((14, 10), hud, fill = (238, 242, 248))
        draw.rectangle([1072, 6, 1268, 30], fill = ms.SKILL_RGB.get(sk_lbl, (100, 200, 140)))
        draw.text((1084, 11), f'SKILL: {sk_lbl}', fill = (255, 255, 255))
        sm.frames.append(np.asarray(pil))

    return sm, on_sub


@torch.no_grad()
def render_showcase_video(
    ramp_ckpt, local_ckpt, policy, device, results, out_mp4: Path,
    *, lay, asset_dir, num_clips: int = 2, max_steps: int = 1280, mode_tag: str = 'HYPERBOLIC CRL'
) -> list[dict]:
    ok = [r for r in results if r['reached'] and not r['collided'] and not r['fell']]
    pref = {
        ('b0_f1_master', 'b3_f2_lounge'): 0,
        ('b3_f2_lounge', 'b0_f1_master'): 1,
        ('b2_f1_master', 'b1_f2_lounge'): 2,
    }
    cands = sorted(
        ok, key = lambda r: (pref.get((r['start_room'], r['goal_room']), 99), -(r['opt_dist'] + 15. * r['spl']))
    )

    vis_env = AsimovCampusEnv(
        ramp_ckpt, asset_dir = asset_dir, horizon = max_steps, seed = 7777, include_visual = True, layout = lay
    )
    local_sk = ms.LoadedLocalNavSkill(local_ckpt, device = 'cpu')
    ren = mujoco.Renderer(vis_env.model, height = 520, width = 640)
    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = [1, 0, 1, 0, 0, 1]

    cam_over, cam_follow = mujoco.MjvCamera(), mujoco.MjvCamera()
    cam_over.type = cam_follow.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_over.lookat[:] = (lay.cx, lay.cy + 0.5, 1.5)
    cam_over.distance, cam_over.azimuth, cam_over.elevation = 37.0, -78., -48.

    all_frames, clip_meta, clips = [], [], 0
    try:
        with temp_eval(policy):
            for ep in cands:
                if clips >= num_clips:
                    break
                obs, pose, _ = vis_env.reset(
                    start_xyz = ep['start_xyz'], start_yaw = ep['start_yaw'], goal_xyz = ep['goal_xyz']
                )
                local_sk.reset()
                goal_xyz = np.asarray(ep['goal_xyz'], np.float32)
                goal_n = ms.norm_xyz(cast_tensor(goal_xyz, device = device)[None], lay)
                vis_env.model.geom_pos[vis_env.handles['goal_marker']] = (*goal_xyz[:2], float(goal_xyz[2]) + 0.015)
                vis_env.model.geom_pos[vis_env.handles['goal_beacon']] = (*goal_xyz[:2], float(goal_xyz[2]) + 0.85)

                sm, on_sub = make_frame_recorder(
                    ren, vis_env, lay, cam_over, cam_follow, scene_opt, ep, goal_xyz, mode_tag
                )
                traj_xyz, traj_sk = [pose[:3].copy()], []
                reached = fell = col = False
                first_reach, dwell, rough_cnt = max_steps, 0, 0
                is_hold, tgt_raw = True, pose[:2].copy()

                for st in range(1, max_steps + 1):
                    if divisible_by(st - 1, HI_MACRO_STEPS):
                        a_hi = policy(cast_tensor(obs, device = device)[None], goal_n, deterministic = True)[0].cpu().numpy()
                        is_hold, tgt_raw = macro_cmd_to_target(pose, a_hi)

                    obs, pose, tfell, _, hit, rough, sk = step_toward_target(
                        vis_env, local_sk, obs, pose, tgt_raw, is_hold, strict = True, on_substep_fn = on_sub
                    )
                    traj_xyz.append(pose[:3].copy())
                    traj_sk.append(sk)
                    rough_cnt += int(rough)
                    if hit or tfell:
                        col, fell = bool(hit), bool(tfell and not hit)
                        break
                    if ms.reached_goal_3d_np(pose[:3], goal_xyz):
                        if not reached:
                            first_reach = st
                        reached, dwell = True, dwell + 1
                        if dwell >= 3:
                            break

                ev = summarize_route(
                    ep, lay, np.asarray(traj_xyz, np.float32), traj_sk,
                    reached, first_reach, fell, col, rough_cnt, sm.frames,
                )
                if ev['reached'] and not ev['collided'] and not ev['fell'] and ev['frames']:
                    clips += 1
                    all_frames.extend(ev['frames'] + [ev['frames'][-1]] * 12)
                    meta_keys = ('route', 'opt_dist', 'path_len', 'spl', 'on_road_pct', 'arrival_s')
                    clip_meta.append({k: ev[k] for k in meta_keys})
                    print(
                        f'  [Clip {clips}/{num_clips}] {ep["route"]} | t={ev["arrival_s"]:.1f}s '
                        f'opt={ev["opt_dist"]:.1f}m SPL={ev["spl"]:.2f} road={ev["on_road_pct"]:.1f}%',
                        flush = True,
                    )
    finally:
        if hasattr(ren, '_gl_context') and exists(ren._gl_context):
            ren._gl_context.make_current()
        ren.close()

    if all_frames:
        out_mp4.parent.mkdir(parents = True, exist_ok = True)
        mp4_frames = [resize_frame(f, (1024, 416)) for f in all_frames[::2]]
        webp_frames = [resize_frame(f, (640, 260)) for f in all_frames[::7]]
        imageio.mimsave(str(out_mp4), mp4_frames, fps = 18, codec = 'libx264', quality = 6, macro_block_size = 1)
        imageio.mimsave(str(out_mp4.with_suffix('.webp')), webp_frames, fps = 5, loop = 0)
    return clip_meta


def save_reports(
    lay, policy, ev_final, meta, out_path: Path, asset_dir: Path, ramp_ckpt, local_ckpt, device,
    *, fall_pts = None, history = None, skip_video: bool = False, num_clips: int = 2, max_steps: int = 1280, t0: float = 0.
) -> dict:
    dtype = meta.get('distance_type', 'hyperbolic')
    dim, curv = meta.get('dim_embed', 8), meta.get('hyperbolic_curvature', 0.5)
    geom = f'Hyperbolic H^{dim}_{{{curv}}}' if dtype == 'hyperbolic' else f'Euclidean R^{dim}'
    tag = f'{geom} CRL + 1-Step Ceiling (K={meta.get("num_heads", 12)})'

    rho_final = eval_distance_map(policy, lay, out_path / 'campus_geodesic_map.png', tag, fall_pts = fall_pts)
    print('\n' + format_suite_log(f'[FINAL {tag}]', ev_final) + f' | rho={rho_final["mean_spearman"]:.4f}', flush = True)

    gallery_title = (
        f'Asimov-1 4-Building Campus — {tag} (reach={ev_final["reach"]:.1f}%, '
        f'diag={ev_final["reach_diag_multi"]:.0f}%, on_road={ev_final["on_road_pct"]:.1f}%, SPL={ev_final["spl"]:.3f})'
    )
    save_trajectory_gallery(lay, ev_final['results'], out_path / 'campus_trajectories.png', gallery_title)

    clip_meta = [] if skip_video else render_showcase_video(
        ramp_ckpt, local_ckpt, policy, device, ev_final['results'], out_path / f'asimov_campus_crl_{dtype}.mp4',
        lay = lay, asset_dir = asset_dir, num_clips = num_clips, max_steps = max_steps, mode_tag = f'{dtype.upper()} CRL',
    )
    r_keys = ('route', 'category', 'reached', 'opt_dist', 'path_len', 'spl', 'on_road_pct', 'touched_rough_steps', 'arrival_s')
    summary = dict(
        meta = meta,
        geodesic_spearman = rho_final,
        final = {k: v for k, v in ev_final.items() if k != 'results'},
        routes = [{**{k: r[k] for k in r_keys}, 'col': r['collided'], 'fell': r['fell']} for r in ev_final['results']],
        showcase_clips = clip_meta,
        history = default(history, []),
        total_s = round(perf_counter() - t0, 1),
    )
    (out_path / 'metrics.json').write_text(json.dumps(summary, indent = 2))
    return summary

# cli

def make_worker_args(ramp_ckpt, local_ckpt, asset_dir, horizon_hi: int, num_envs: int, seed: int):
    return [
        (str(ramp_ckpt), str(local_ckpt), str(asset_dir), horizon_hi, seed + 4000 + 100 * i)
        for i in range(num_envs)
    ]


def verify_campus(
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt',
    local_ckpt: str = './skills/asimov_multistory/local_nav.pt',
    out_dir: str = './videos/asimov_campus_crl_hyperbolic'
) -> dict:
    """Verify 3D connectivity, physics speed, and on-road vs off-road physical falls."""
    lay = build_campus_layout()
    comps = ms.get_geodesic_oracle(lay).connected_components()
    print(
        f'[Campus] buildings={len(lay.buildings)} rooms={len(lay.rooms)} '
        f'free_pts={len(lay.free_points)} ramp={ms.RAMP_ANGLE_DEG:.2f}deg comps={comps[:3]}',
        flush = True,
    )
    assert len(comps) == 1 or comps[0] >= 0.995 * len(lay.free_points)

    env = AsimovCampusEnv(ramp_ckpt, asset_dir = Path(out_dir) / 'assets', horizon = 200, seed = 0, layout = lay)
    local_sk = ms.LoadedLocalNavSkill(local_ckpt, device = 'cpu')

    t0 = perf_counter()
    env.reset(start_xyz = np.array([-3.0, -8.0, 0.]), start_yaw = 0., goal_xyz = np.array([3.5, -8.0, 0.]))
    for _ in range(250):
        mujoco.mj_step(env.model, env.data, nstep = N_SUBSTEPS)
    dt = perf_counter() - t0
    print(f'[Physics] 250 steps (5.0s sim) in {dt:.2f}s ({5.0 / dt:.2f}x realtime) | ngeom={env.model.ngeom}', flush = True)

    trials = (
        (False, (-3.4, -8.0, 0.),  0.,          ( 3.4, -8.0, 0.), 'South Ave E'),
        (False, ( 0.0, -6.5, 0.),  math.pi / 2, ( 0.0, -2.4, 0.), 'South Walk N'),
        (False, (-5.8, -1.5, 0.),  math.pi / 2, (-5.8,  3.8, 0.), 'Quad West N'),
        (False, (-6.0, +3.9, 0.),  0.,          (+6.0,  3.9, 0.), 'Quad North E'),
        (True,  (-2.0, -2.0, 0.),  math.pi / 2, (-2.0,  3.0, 0.), 'Central Meadow N1'),
        (True,  (+2.5, -2.0, 0.),  math.pi / 2, (+2.5,  3.0, 0.), 'Central Meadow N2'),
        (True,  (-5.0, +0.2, 0.),  0.,          (+4.0,  0.2, 0.), 'Central Meadow E'),
        (True,  (-2.5, -7.6, 0.),  math.pi / 2, (-2.5, -3.0, 0.), 'SW Lawn N'),
        (True,  (+2.5, -7.6, 0.),  math.pi / 2, (+2.5, -3.0, 0.), 'SE Lawn N'),
        (True,  (-2.5, +9.6, 0.), -math.pi / 2, (-2.5,  4.0, 0.), 'NW Lawn S'),
        (True,  (+2.5, +9.6, 0.), -math.pi / 2, (+2.5,  4.0, 0.), 'NE Lawn S'),
    )
    on_falls = off_falls = 0
    rough_dists = []

    for is_off, s_xyz, s_yaw, tgt, nm in trials:
        obs, pose, _ = env.reset(start_xyz = np.array(s_xyz), start_yaw = s_yaw, goal_xyz = np.array(tgt))
        local_sk.reset()
        fell_any, first_rough = False, None

        for _ in range(42):
            obs, pose, fell, _, hit, rough, _ = env.step(
                local_sk.step(obs, pose, np.array(tgt[:2])), fail_on_collision = True
            )
            if is_off and not exists(first_rough) and (rough or not lay.on_walkable(*pose[:3])):
                first_rough = pose[:2].copy()
            if fell or hit:
                fell_any = fell
                break

        if is_off:
            off_falls += int(fell_any)
            rough_dists.append(float(np.linalg.norm(pose[:2] - first_rough)) if exists(first_rough) else 0.)
        else:
            on_falls += int(fell_any)

        dist = float(np.linalg.norm(pose[:2] - np.array(s_xyz[:2])))
        print(f'  [{"Off-Road" if is_off else "On-Road ":8s} {nm:17s}] fell={fell_any} dist={dist:.2f}m', flush = True)

    med = float(np.median(rough_dists))
    print(f'[Falsification] On-Road falls={on_falls}/4 | Off-Road falls={off_falls}/7 (median={med:.2f}m)', flush = True)
    return dict(on_falls = on_falls, off_falls = off_falls, median_rough_dist = round(med, 3))


def train_campus_crl(
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt',
    local_ckpt: str = './skills/asimov_multistory/local_nav.pt',
    out_dir: str = './videos/asimov_campus_crl_hyperbolic',
    distance_type: str = 'hyperbolic',
    hyperbolic_curvature: float = 0.5,
    num_heads: int = 12,
    dim_embed: int = 8,
    explore_iters: int = 75,
    crl_steps: int = 4500,
    rounds: int = 2,
    closed_loop_iters: int = 12,
    target_reach: float = 80.0,
    num_envs: int = 8,
    horizon_hi: int = 420,
    collect_steps: int = 180,
    cache_buf: str | None = None,
    seed: int = 42,
    skip_video: bool = False,
    device: str | None = None
) -> dict:
    """Train Level-3 symmetric Hyperbolic CRL + exact 1-step ceiling on the 4-building campus."""
    assert distance_type in ('hyperbolic', 'euclidean')
    dev, rng, t0 = select_device(device), ms._seed_all(seed), perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    asset_dir = out_path / 'assets'

    lay = build_campus_layout()
    lay.hfield.save_assets(asset_dir, overwrite = True)
    build_benchmark_routes(lay)

    meta = dict(
        world = '4_building_3story_campus_rough_terrain',
        algorithm = f'{distance_type}_crl_symmetric_1step_ceiling',
        distance_type = distance_type,
        hyperbolic_curvature = hyperbolic_curvature,
        num_heads = num_heads,
        dim_embed = dim_embed,
        voxel_m = CAMPUS_VOXEL_M,
        metric_scale = CAMPUS_METRIC_SCALE,
        fall_penalty_w = CAMPUS_FALL_PENALTY_W,
        support_radius = CAMPUS_SUPPORT_RADIUS,
    )

    episodes: deque = deque(maxlen = 2400)
    cache_file = Path(default(cache_buf, str(out_path / 'explore_cache.pt')))
    ckpt_file = out_path / f'asimov_campus_crl_{distance_type}.pt'
    best_sc, best_pol, ev_final, base_tr, history = -1e9, None, None, None, []

    def merge_transitions():
        parts = ([base_tr] if exists(base_tr) else []) + ([extract_transitions(episodes)] if episodes else [])
        return tuple(np.concatenate(xs, axis = 0) for xs in zip(*parts))

    def suite_score(ev: dict) -> float:
        return (
            ev['reach'] + 0.60 * ev['reach_diag_multi'] + 0.30 * ev['on_road_pct']
            + 22.0 * ev['spl'] - 0.60 * ev['col'] - 1.20 * ev['falls']
        )

    worker_args = make_worker_args(ramp_ckpt, local_ckpt, asset_dir, horizon_hi, num_envs, seed)
    with ms.SubprocPool(campus_worker_loop, worker_args) as pool:
        rollouts = CampusRolloutState(pool, lay, num_envs, horizon_hi, rng, dev, collect_steps = collect_steps)

        if cache_file.exists():
            saved = torch.load(cache_file, map_location = 'cpu', weights_only = False)
            base_tr = tuple(saved[k].numpy() for k in ('s_cur', 's_nxt', 'all_pts', 'fall_pts'))
            print(
                f'[Campus Seed] Loaded {len(base_tr[0])} transitions & {len(base_tr[3])} falls from {cache_file}',
                flush = True,
            )
        else:
            for _ in tqdm(range(explore_iters), desc = '[Campus Explore]', unit = 'it'):
                rollouts.collect(None, episodes, strict = False, is_warmup = True, noise_std = 0.10, eps_rand = 1.0)

        for extra_try in range(6):
            sc_c, sn_c, ap_c, fp_c = merge_transitions()
            c_chk, eu_c, _, _, _ = build_voxel_transitions(sc_c, sn_c, ap_c, fp_c)
            bf, rd = scc_coverage(lay, c_chk)
            print(
                f'  [SCC #{extra_try + 1}] vox={len(c_chk)} edges={len(eu_c)} '
                f'floors={bf} road={rd} falls={len(fp_c)}',
                flush = True,
            )

            if min(min(v) for v in bf.values()) >= 110 and rd >= 550:
                if episodes:
                    torch.save(dict(
                        s_cur = torch.from_numpy(sc_c), s_nxt = torch.from_numpy(sn_c),
                        all_pts = torch.from_numpy(ap_c), fall_pts = torch.from_numpy(fp_c),
                    ), cache_file)
                break
            for _ in tqdm(range(18), desc = f'[Campus TopUp {extra_try + 1}]', unit = 'it'):
                rollouts.collect(None, episodes, strict = False, is_warmup = True, noise_std = 0.10, eps_rand = 1.0)

        all_fall_pts = np.zeros((0, 3), np.float32)
        for rnd in range(1, rounds + 1):
            s_cur_np, s_nxt_np, all_pts_np, all_fall_pts = merge_transitions()
            centroids, eu_np, ev_np, ec_np, p_surv_np = build_voxel_transitions(
                s_cur_np, s_nxt_np, all_pts_np, all_fall_pts
            )

            torch.manual_seed(seed + rnd - 1)
            policy = CampusHyperbolicCRLPolicy(
                lay, centroids, p_surv_np,
                distance_type = distance_type, hyperbolic_curvature = hyperbolic_curvature,
                num_heads = num_heads, dim_embed = dim_embed,
            ).to(dev)

            t_fit = perf_counter()
            viol_mean = fit_hyperbolic_crl(
                policy, torch.from_numpy(eu_np).to(dev), torch.from_numpy(ev_np).to(dev),
                torch.from_numpy(ec_np).to(dev), crl_steps = crl_steps,
            )
            rho = eval_distance_map(policy, lay, None, '')['mean_spearman']
            print(
                f'  [R{rnd} Fit] {crl_steps} steps ({perf_counter() - t_fit:.1f}s) | '
                f'viol={viol_mean:.5f} rho={rho:.4f}',
                flush = True,
            )

            ev = eval_campus_suite(lay, policy, dev, pool)
            ev_keys = ('reach', 'reach_cross', 'reach_diag_multi', 'on_road_pct', 'spl', 'col', 'falls')
            history.append(dict(
                round = rnd, elapsed_s = round(perf_counter() - t0, 1),
                voxels = len(centroids), edges = len(eu_np), viol = round(viol_mean, 5), rho = rho,
                **{k: ev[k] for k in ev_keys},
            ))

            if suite_score(ev) >= best_sc:
                best_sc, best_pol, ev_final = suite_score(ev), deepcopy(policy).cpu(), ev
                torch.save(dict(
                    policy = best_pol.state_dict(), centroids = best_pol.centroids_np,
                    p_surv = best_pol.p_surv_np, meta = meta, history = history,
                ), ckpt_file)

            tag = f'  [Campus CRL R{rnd}/{rounds}] ({perf_counter() - t0:4.0f}s) | vox={len(centroids)} rho={rho:.4f}'
            print(format_suite_log(tag, ev), flush = True)
            if ev['reach'] >= target_reach and ev['reach_diag_multi'] >= 75.0 and ev['falls'] <= 10.0:
                break

            if rnd < rounds:
                rollouts.reset_state(allow_ramp_start = False, prefer_roads = False)
                for _ in tqdm(range(closed_loop_iters), desc = f'[Campus ClosedLoop R{rnd}]', unit = 'it'):
                    rollouts.collect(
                        policy, episodes, strict = False, is_warmup = False, noise_std = 0.14, eps_rand = 0.28
                    )

    policy = best_pol.to(dev).eval()
    policy.invalidate_cache()
    return save_reports(
        lay, policy, ev_final, meta, out_path, asset_dir, ramp_ckpt, local_ckpt, dev,
        fall_pts = all_fall_pts, history = history, skip_video = skip_video, t0 = t0,
    )


def eval_and_render(
    ckpt_path: str = './videos/asimov_campus_crl_hyperbolic/asimov_campus_crl_hyperbolic.pt',
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt',
    local_ckpt: str = './skills/asimov_multistory/local_nav.pt',
    out_dir: str = './videos/asimov_campus_crl_hyperbolic',
    num_envs: int = 8,
    num_clips: int = 2,
    max_steps: int = 1280,
    seed: int = 42,
    skip_video: bool = False,
    device: str | None = None
) -> dict:
    """Evaluate a saved checkpoint on the 20-route campus suite and regenerate plots & video."""
    dev, t0, out_path = select_device(device), perf_counter(), Path(out_dir)
    asset_dir = out_path / 'assets'
    lay = build_campus_layout()
    lay.hfield.save_assets(asset_dir, overwrite = False)

    ck = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
    meta = dict(ck['meta'])
    policy = CampusHyperbolicCRLPolicy(
        lay, ck['centroids'], ck['p_surv'],
        distance_type = meta.get('distance_type', 'hyperbolic'),
        hyperbolic_curvature = meta.get('hyperbolic_curvature', 0.5),
        num_heads = meta.get('num_heads', 12),
        dim_embed = meta.get('dim_embed', 8),
    ).to(dev)
    policy.load_state_dict(ck['policy'])
    policy.eval()
    policy.invalidate_cache()

    cache_file = out_path / 'explore_cache.pt'
    fall_pts = None
    if cache_file.exists():
        fall_pts = torch.load(cache_file, map_location = 'cpu', weights_only = False)['fall_pts'].numpy()

    worker_args = make_worker_args(ramp_ckpt, local_ckpt, asset_dir, max_steps // HI_MACRO_STEPS + 8, num_envs, seed)
    with ms.SubprocPool(campus_worker_loop, worker_args) as pool:
        ev_final = eval_campus_suite(lay, policy, dev, pool, max_steps = max_steps)

    return save_reports(
        lay, policy, ev_final, meta, out_path, asset_dir, ramp_ckpt, local_ckpt, dev,
        fall_pts = fall_pts, skip_video = skip_video, num_clips = num_clips, max_steps = max_steps, t0 = t0,
    )


if __name__ == '__main__':
    import asimov_campus_tasks as tasks
    Fire(dict(
        verify_campus = verify_campus,
        train_campus_crl = train_campus_crl,
        eval_and_render = eval_and_render,
        train_stand_still_skill = tasks.train_stand_still_skill,
        train_manip_skill = tasks.train_manip_skill,
        train_option_crl = tasks.train_option_crl,
        run_flat_crl_ablation = tasks.run_flat_crl_ablation,
        eval_campus_tasks = tasks.eval_campus_tasks,
        run_campus_tasks = tasks.run_all,
    ))
