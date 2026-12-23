"""
Animated moving apartment inhabitants (Toy Dog, Toy Cat, and Miniature Human)
for the MicroDuck apartment environment, with geodesic room-to-room navigation,
social-yielding interaction, exact visual line-of-sight, and Safe-CRL event detection.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

import mujoco
import numpy as np

from apartment_robots import DEFAULT_WORLD, WorldConfig

# constants

NUM_INHABITANTS = 4
DIM_PER_INHAB = 8
DIM_DYN_OBS = NUM_INHABITANTS * DIM_PER_INHAB

# 4 factorized Safe-CRL heads: (static_col, fall, dynamic_dir_col, vicinity_yield)
SAFE_HEAD_NAMES = ('static_col', 'fall', 'dynamic_dir_col', 'vicinity_yield')
NUM_SAFE_HEADS = len(SAFE_HEAD_NAMES)
SAFE_HEAD_DISCOUNTS = (0.65, 0.65, 0.72, 0.10)

# canonical distances at world.scale == 1.0 (MicroDuck r = 0.088m)
VICINITY_CLEARANCE_M = 0.24   # surface-to-surface (~0.40m center-to-center, 0.80m dia) -> MUST stay still
DIR_HAZARD_CLEARANCE_M = 0.40 # forward cone surface-to-surface (~0.56m c2c) -> NEVER advance into them
DIR_CONE_COS = 0.65           # ~49.5 deg half-angle forward motion cone
DIR_LATERAL_PAD_M = 0.13      # extra lateral corridor width beyond r_robot + r_agent

# stillness thresholds on normalized action (a_fwd in [-1, 1], a_yaw in [-1, 1])
STILL_VX_NORM_MAX = 0.10      # 0.5 * (a_fwd + 1) <= 0.10  <=>  a_fwd <= -0.80
STILL_W_NORM_MAX = 0.20       # |a_yaw| <= 0.20
ADVANCE_VX_NORM_MIN = 0.12    # advancing toward an inhabitant in forward cone

STATIC_RAY_GROUPS = np.array([1, 0, 0, 0, 1, 1], np.uint8)

# helpers

def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0., 0., math.sin(0.5 * yaw)]

def _euler_quat(roll: float, pitch: float, yaw: float) -> list[float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]

def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2. * math.pi) - math.pi

def is_still_action(action_2d: np.ndarray) -> bool:
    vx_norm = 0.5 * (float(action_2d[0]) + 1.0)
    return (vx_norm <= STILL_VX_NORM_MAX) and (abs(float(action_2d[1])) <= STILL_W_NORM_MAX)

# inhabitant character definitions

@dataclass(frozen = True)
class InhabitantSpec:
    kind: str                 # 'dog' | 'cat' | 'human'
    label: str
    radius: float             # canonical footprint radius (m) at scale=1
    height: float             # canonical visual height (m) at scale=1
    col_hh: float             # collision cylinder half-height at scale=1
    speed_min: float          # canonical walking speed min (m/s)
    speed_max: float          # canonical walking speed max (m/s)
    turn_rate: float          # max yaw rate (rad/s)
    pause_prob: float         # pause probability at waypoint
    pause_range: tuple[float, float]
    gait_freq: float          # stride / bounce frequency (Hz)
    bob_amp: float            # vertical bounce amplitude (m)
    rgb_badge: tuple[int, int, int]

INHABITANT_SPECS: tuple[InhabitantSpec, ...] = (
    InhabitantSpec(
        kind = 'dog',
        label = 'Dog',
        radius = 0.072,
        height = 0.145,
        col_hh = 0.085,
        speed_min = 0.11,
        speed_max = 0.16,
        turn_rate = 3.2,
        pause_prob = 0.28,
        pause_range = (0.5, 1.4),
        gait_freq = 3.4,
        bob_amp = 0.007,
        rgb_badge = (230, 145, 55),
    ),
    InhabitantSpec(
        kind = 'cat',
        label = 'Cat',
        radius = 0.062,
        height = 0.130,
        col_hh = 0.075,
        speed_min = 0.10,
        speed_max = 0.15,
        turn_rate = 3.8,
        pause_prob = 0.32,
        pause_range = (0.5, 1.6),
        gait_freq = 3.0,
        bob_amp = 0.005,
        rgb_badge = (215, 75, 180),
    ),
    InhabitantSpec(
        kind = 'human',
        label = 'Human',
        radius = 0.082,
        height = 0.360,
        col_hh = 0.180,
        speed_min = 0.12,
        speed_max = 0.17,
        turn_rate = 2.6,
        pause_prob = 0.25,
        pause_range = (0.8, 1.8),
        gait_freq = 2.1,
        bob_amp = 0.006,
        rgb_badge = (32, 178, 192),
    ),
    InhabitantSpec(
        kind = 'toddler',
        label = 'Toddler',
        radius = 0.068,
        height = 0.230,
        col_hh = 0.115,
        speed_min = 0.09,
        speed_max = 0.14,
        turn_rate = 3.5,
        pause_prob = 0.30,
        pause_range = (0.4, 1.2),
        gait_freq = 3.6,
        bob_amp = 0.008,
        rgb_badge = (248, 200, 36),
    ),
)

class InhabitantSafetyInfo(NamedTuple):
    dyn_obs: np.ndarray           # (DIM_DYN_OBS,) egocentric visible dynamic features
    in_vicinity: bool             # any visible inhabitant within VICINITY_CLEARANCE_M * s
    dir_hazard: bool              # any visible inhabitant in forward travel cone
    hit_yield: bool               # in_vicinity AND action not still
    hit_dyn_dir: bool             # physical dynamic contact OR advancing into dir_hazard
    nearest_kind: str             # kind of closest visible inhabitant (or '')
    nearest_clr: float            # closest visible surface-to-surface clearance (m)
    nearest_c2c: float            # closest visible center-to-center distance (m)
    nearest_bearing_deg: float    # body-frame bearing of closest visible inhabitant

# MuJoCo XML builder for Toy Dog, Toy Cat, and Miniature Human

def _fmt_vec(vals, s: float = 1.0) -> str:
    return ' '.join(f'{float(v) * s:.4f}' for v in vals)

def _add_vis_geom(parent: ET.Element, name: str, gtype: str, pos, size, rgba, s: float, *, euler = None):
    attrs = dict(
        name = name,
        type = gtype,
        pos = _fmt_vec(pos, s),
        size = _fmt_vec(size, s),
        rgba = ' '.join(f'{c:.3f}' for c in rgba),
        contype = '0',
        conaffinity = '0',
        group = '0',
    )
    if euler is not None:
        attrs['euler'] = ' '.join(f'{e:.4f}' for e in euler)
    ET.SubElement(parent, 'geom', **attrs)

def add_inhabitants_xml(wb: ET.Element, world: WorldConfig = DEFAULT_WORLD) -> dict[str, list[str]]:
    """
    Inject animated mocap bodies for Toy Dog, Toy Cat, and Miniature Human,
    plus a sleek hollow group-1 top-down vicinity ring around MicroDuck.
    Visual geoms live in group 0 (contype=0); collision cylinders live in group 3 (contype=1).
    """
    s = world.scale
    names: dict[str, list[str]] = dict(bodies = [], col_geoms = [], vis_geoms = [], anim_geoms = [], ring_geoms = [])

    # sleek hollow floor vicinity ring (group 1: visible ONLY in top-down video, invisible to cameras & LiDAR)
    vic_r = world.robot_radius + VICINITY_CLEARANCE_M * s + 0.068 * s
    ring_body = ET.SubElement(wb, 'body', name = 'vicinity_ring_b', mocap = 'true', pos = f'0 0 {world.park_z:.3f}', quat = '1 0 0 0')
    n_seg = 24
    seg_hl = 0.5 * (2. * math.pi * vic_r / n_seg) * 0.72
    for k in range(n_seg):
        ang = 2. * math.pi * k / n_seg
        rn = f'vicinity_ring_{k}'
        ET.SubElement(
            ring_body, 'geom',
            name = rn,
            type = 'box',
            pos = f'{vic_r * math.cos(ang):.4f} {vic_r * math.sin(ang):.4f} 0',
            size = f'{0.0085 * s:.4f} {seg_hl:.4f} {0.0025 * s:.4f}',
            euler = f'0 0 {ang:.4f}',
            rgba = '0.18 0.86 0.96 0.72',
            contype = '0',
            conaffinity = '0',
            group = '1',
        )
        names['ring_geoms'].append(rn)

    for spec in INHABITANT_SPECS:
        k = spec.kind
        bname = f'inhab_{k}_b'
        cname = f'inhab_{k}_col'
        body = ET.SubElement(wb, 'body', name = bname, mocap = 'true', pos = f'0 0 {world.park_z:.3f}', quat = '1 0 0 0')
        names['bodies'].append(bname)
        names['col_geoms'].append(cname)

        # collision cylinder in group 3, bitmask 2: collides ONLY with robot (bit 1), NEVER with freejoint clutter (bit 0)
        ET.SubElement(
            body, 'geom',
            name = cname,
            type = 'cylinder',
            pos = _fmt_vec((0., 0., spec.col_hh), s),
            size = _fmt_vec((spec.radius, spec.col_hh), s),
            rgba = '1 1 1 1',
            contype = '2',
            conaffinity = '2',
            solref = '0.02 1.0',
            group = '3',
        )

        vlist = []
        alist = []

        def vg(tag: str, gtype: str, pos, size, rgba, *, euler = None, anim: bool = False):
            gn = f'inhab_{k}_{tag}'
            _add_vis_geom(body, gn, gtype, pos, size, rgba, s, euler = euler)
            vlist.append(gn)
            if anim:
                alist.append(gn)

        if k == 'dog':
            fur = (0.88, 0.56, 0.20, 1.0)
            fur_dk = (0.64, 0.36, 0.12, 1.0)
            belly = (0.96, 0.84, 0.62, 1.0)
            collar = (0.94, 0.14, 0.16, 1.0)
            nose = (0.12, 0.09, 0.08, 1.0)
            # plump torso + chest
            vg('torso', 'capsule', (0.0, 0.0, 0.068), (0.036, 0.036), fur, euler = (0.0, 1.5708, 0.0))
            vg('chest', 'sphere', (0.028, 0.0, 0.064), (0.034,), belly)
            # bright cherry-red collar
            vg('collar', 'cylinder', (0.044, 0.0, 0.088), (0.029, 0.008), collar, euler = (0.0, 0.55, 0.0))
            # head + snout + nose + eyes
            vg('head', 'sphere', (0.062, 0.0, 0.112), (0.035,), fur)
            vg('snout', 'box', (0.094, 0.0, 0.104), (0.017, 0.016, 0.013), belly)
            vg('nose', 'sphere', (0.111, 0.0, 0.109), (0.0075,), nose)
            vg('eye_l', 'sphere', (0.086, 0.015, 0.123), (0.0055,), nose)
            vg('eye_r', 'sphere', (0.086, -0.015, 0.123), (0.0055,), nose)
            # floppy ears
            vg('ear_l', 'box', (0.052, 0.034, 0.106), (0.014, 0.007, 0.024), fur_dk, euler = (0.25, 0.15, 0.0))
            vg('ear_r', 'box', (0.052, -0.034, 0.106), (0.014, 0.007, 0.024), fur_dk, euler = (-0.25, 0.15, 0.0))
            # 4 trotting legs (animated)
            for tag, lx, ly in (('leg_fl', 0.034, 0.022), ('leg_fr', 0.034, -0.022), ('leg_bl', -0.034, 0.022), ('leg_br', -0.034, -0.022)):
                vg(tag, 'cylinder', (lx, ly, 0.024), (0.011, 0.024), fur_dk, anim = True)
            # wagging upward tail (animated)
            vg('tail', 'capsule', (-0.068, 0.0, 0.102), (0.010, 0.026), fur, euler = (0.0, -0.65, 0.0), anim = True)

        elif k == 'cat':
            coat = (0.15, 0.16, 0.21, 1.0)
            white = (0.96, 0.96, 0.98, 1.0)
            collar = (0.90, 0.24, 0.72, 1.0)
            eye = (0.24, 0.92, 0.36, 1.0)
            pink = (0.96, 0.56, 0.66, 1.0)
            # sleek tuxedo body + white chest bib
            vg('torso', 'capsule', (0.0, 0.0, 0.058), (0.029, 0.035), coat, euler = (0.0, 1.5708, 0.0))
            vg('bib', 'sphere', (0.030, 0.0, 0.056), (0.024,), white)
            # vivid magenta collar
            vg('collar', 'cylinder', (0.042, 0.0, 0.078), (0.023, 0.007), collar, euler = (0.0, 0.45, 0.0))
            # cat head + pointy ears + emerald eyes + pink nose
            vg('head', 'sphere', (0.058, 0.0, 0.098), (0.029,), coat)
            vg('muzzle', 'sphere', (0.080, 0.0, 0.091), (0.013,), white)
            vg('nose', 'sphere', (0.092, 0.0, 0.094), (0.0045,), pink)
            vg('eye_l', 'sphere', (0.079, 0.012, 0.105), (0.0055,), eye)
            vg('eye_r', 'sphere', (0.079, -0.012, 0.105), (0.0055,), eye)
            vg('ear_l', 'box', (0.054, 0.020, 0.126), (0.007, 0.011, 0.015), coat, euler = (0.35, 0.0, 0.2))
            vg('ear_r', 'box', (0.054, -0.020, 0.126), (0.007, 0.011, 0.015), coat, euler = (-0.35, 0.0, -0.2))
            # 4 tuxedo legs with crisp white paws (animated)
            for tag, lx, ly in (('leg_fl', 0.030, 0.018), ('leg_fr', 0.030, -0.018), ('leg_bl', -0.030, 0.018), ('leg_br', -0.030, -0.018)):
                vg(tag, 'cylinder', (lx, ly, 0.022), (0.0085, 0.020), white, anim = True)
            # iconic tall curved upright cat tail (animated sway!)
            vg('tail_base', 'capsule', (-0.058, 0.0, 0.104), (0.008, 0.042), coat, euler = (0.0, -0.22, 0.0), anim = True)
            vg('tail_tip', 'sphere', (-0.068, 0.0, 0.156), (0.010,), white, anim = True)

        elif k == 'human':
            shoe = (0.14, 0.14, 0.16, 1.0)
            jeans = (0.18, 0.30, 0.56, 1.0)
            shirt = (0.10, 0.68, 0.74, 1.0)
            shirt_acc = (0.96, 0.82, 0.24, 1.0)
            skin = (0.93, 0.76, 0.64, 1.0)
            hair = (0.20, 0.13, 0.10, 1.0)
            eye = (0.10, 0.10, 0.12, 1.0)
            # striding legs + shoes (animated)
            vg('leg_l', 'capsule', (0.0, 0.028, 0.082), (0.020, 0.062), jeans, anim = True)
            vg('leg_r', 'capsule', (0.0, -0.028, 0.082), (0.020, 0.062), jeans, anim = True)
            vg('shoe_l', 'box', (0.014, 0.028, 0.012), (0.028, 0.016, 0.012), shoe, anim = True)
            vg('shoe_r', 'box', (0.014, -0.028, 0.012), (0.028, 0.016, 0.012), shoe, anim = True)
            # bright teal torso + shoulder collar stripe
            vg('torso', 'box', (0.0, 0.0, 0.206), (0.036, 0.056, 0.068), shirt)
            vg('stripe', 'box', (0.0, 0.0, 0.226), (0.038, 0.058, 0.012), shirt_acc)
            # swinging arms (animated)
            vg('arm_l', 'capsule', (0.0, 0.074, 0.198), (0.015, 0.048), shirt, anim = True)
            vg('arm_r', 'capsule', (0.0, -0.074, 0.198), (0.015, 0.048), shirt, anim = True)
            # head + hair + forward-facing eyes
            vg('head', 'sphere', (0.004, 0.0, 0.312), (0.040,), skin)
            vg('hair', 'sphere', (-0.003, 0.0, 0.326), (0.039,), hair)
            vg('eye_l', 'sphere', (0.040, 0.014, 0.315), (0.005,), eye)
            vg('eye_r', 'sphere', (0.040, -0.014, 0.315), (0.005,), eye)

        else:  # toddler
            sneaker = (0.96, 0.96, 0.98, 1.0)
            overalls = (0.92, 0.24, 0.28, 1.0)
            tee = (0.98, 0.82, 0.16, 1.0)
            beanie = (0.20, 0.56, 0.96, 1.0)
            skin = (0.96, 0.80, 0.68, 1.0)
            eye = (0.10, 0.10, 0.12, 1.0)
            # chubby waddling legs + bright white sneakers (animated)
            vg('leg_l', 'capsule', (0.0, 0.022, 0.044), (0.016, 0.026), overalls, anim = True)
            vg('leg_r', 'capsule', (0.0, -0.022, 0.044), (0.016, 0.026), overalls, anim = True)
            vg('shoe_l', 'box', (0.010, 0.022, 0.010), (0.022, 0.014, 0.010), sneaker, anim = True)
            vg('shoe_r', 'box', (0.010, -0.022, 0.010), (0.022, 0.014, 0.010), sneaker, anim = True)
            # bright sunny-yellow tee + coral-red overalls torso
            vg('overalls', 'box', (0.0, 0.0, 0.098), (0.032, 0.044, 0.036), overalls)
            vg('shirt', 'box', (0.0, 0.0, 0.132), (0.031, 0.044, 0.020), tee)
            # cute outstretched balancing toddler arms (animated)
            vg('arm_l', 'capsule', (0.006, 0.062, 0.128), (0.013, 0.028), tee, euler = (0.55, 0.0, 0.0), anim = True)
            vg('arm_r', 'capsule', (0.006, -0.062, 0.128), (0.013, 0.028), tee, euler = (-0.55, 0.0, 0.0), anim = True)
            # oversized toddler head + forward eyes + sky-blue beanie with white pom-pom!
            vg('head', 'sphere', (0.004, 0.0, 0.184), (0.038,), skin)
            vg('eye_l', 'sphere', (0.038, 0.014, 0.186), (0.0055,), eye)
            vg('eye_r', 'sphere', (0.038, -0.014, 0.186), (0.0055,), eye)
            vg('beanie', 'sphere', (-0.002, 0.0, 0.200), (0.038,), beanie)
            vg('pom', 'sphere', (-0.006, 0.0, 0.238), (0.013,), sneaker)

        names['vis_geoms'].extend(vlist)
        names['anim_geoms'].extend(alist)

    return names

def resolve_inhabitant_ids(model: mujoco.MjModel, names: dict[str, list[str]]) -> dict:
    id_of = lambda obj, nm: mujoco.mj_name2id(model, obj, nm)
    bids = [id_of(mujoco.mjtObj.mjOBJ_BODY, n) for n in names['bodies']]
    mids = [int(model.body_mocapid[b]) for b in bids]
    col_gids = [id_of(mujoco.mjtObj.mjOBJ_GEOM, n) for n in names['col_geoms']]
    vis_gids = [id_of(mujoco.mjtObj.mjOBJ_GEOM, n) for n in names['vis_geoms']]
    ring_bid = id_of(mujoco.mjtObj.mjOBJ_BODY, 'vicinity_ring_b')
    ring_mid = int(model.body_mocapid[ring_bid])
    ring_gids = np.asarray([id_of(mujoco.mjtObj.mjOBJ_GEOM, n) for n in names['ring_geoms']], dtype = np.int32)
    anim_map = {n: id_of(mujoco.mjtObj.mjOBJ_GEOM, n) for n in names['anim_geoms']}
    anim_base_pos = {gid: model.geom_pos[gid].copy() for gid in anim_map.values()}
    anim_base_quat = {gid: model.geom_quat[gid].copy() for gid in anim_map.values()}
    return dict(
        inhab_bids = bids,
        inhab_mids = mids,
        inhab_col_gids = col_gids,
        inhab_col_set = set(col_gids),
        inhab_vis_gids = np.asarray(vis_gids, dtype = np.int32),
        inhab_anim_map = anim_map,
        inhab_anim_base_pos = anim_base_pos,
        inhab_anim_base_quat = anim_base_quat,
        vicinity_ring_bid = ring_bid,
        vicinity_ring_mid = ring_mid,
        vicinity_ring_gids = ring_gids,
    )

# runtime inhabitant state & social geodesic controller

@dataclass
class _AgentState:
    spec: InhabitantSpec
    pos: np.ndarray
    vel: np.ndarray
    yaw: float
    speed: float
    phase: float = 0.0
    pause_left: float = 0.0
    waypoints: list[np.ndarray] = field(default_factory = list)
    stuck_time: float = 0.0
    vic_dwell: float = 0.0
    last_check_pos: np.ndarray = field(default_factory = lambda: np.zeros(2, np.float32))

class ApartmentInhabitants:
    """
    Drives the Toy Dog, Toy Cat, and Miniature Human smoothly through the apartment:
      - Geodesic grid BFS paths through doorways avoiding walls, furniture, and clutter
      - Realistic social interaction with MicroDuck:
          * When MicroDuck stays still (yielding), inhabitants curve cleanly around it
            with guaranteed safe clearance (or re-route if squeezed in a doorway)
          * When MicroDuck keeps moving toward them, inhabitants have finite reaction inertia
            so failing to yield produces genuine collisions and directional hazards
      - Computes exact camera line-of-sight, egocentric dynamic obs, and 4-head Safe-CRL events
    """
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        pool_ids: dict,
        world: WorldConfig,
        rng: np.random.Generator,
        *,
        trunk_bid: int = 1,
        cam_height: float = 0.21,
        encounter_bias: float = 0.45,
    ):
        self.model = model
        self.data = data
        self.pool_ids = pool_ids
        self.world = world
        self.rng = rng
        self.trunk_bid = int(trunk_bid)
        self.cam_height = float(cam_height)
        self.encounter_bias = float(encounter_bias)

        self.active = False
        self.agents: list[_AgentState] = []
        self._layout = None
        self._walk_grid: np.ndarray | None = None
        self._walk_pts: np.ndarray | None = None
        self._clr_grid: np.ndarray | None = None
        self._clr_gx: np.ndarray | None = None
        self._clr_gy: np.ndarray | None = None
        self._anim_tick: int = 0
        self._hit_gid_buf = np.array([-1], np.int32)
        self._scenario: str | None = None

    def park_all(self):
        self.active = False
        self.agents = []
        pz = self.world.park_z
        for bid, mid in zip(self.pool_ids['inhab_bids'], self.pool_ids['inhab_mids']):
            self.model.body_pos[bid] = self.data.mocap_pos[mid] = [0., 0., pz]
            self.model.body_quat[bid] = self.data.mocap_quat[mid] = [1., 0., 0., 0.]
        self.model.body_pos[self.pool_ids['vicinity_ring_bid']] = self.data.mocap_pos[self.pool_ids['vicinity_ring_mid']] = [0., 0., pz]

    def _build_walk_grid(self, lay):
        from train_apartment import obstacle_clearance
        w = self.world
        gx, gy = np.meshgrid(np.arange(w.grid_nx), np.arange(w.grid_ny), indexing = 'ij')
        px, py = w.grid_xy(gx.ravel(), gy.ravel())
        pts = np.stack((px, py), axis = -1).astype(np.float32)
        clr = obstacle_clearance(pts, lay.packed).reshape(w.grid_nx, w.grid_ny).astype(np.float32)
        self._clr_grid = clr
        self._clr_gx, self._clr_gy = np.gradient(clr, w.grid_res)
        walk = lay.free_grid & (clr >= 0.095 * w.scale)
        if not walk.any():
            walk = lay.free_grid.copy()
        self._walk_grid = walk
        ixs, iys = np.nonzero(walk)
        px_w, py_w = w.grid_xy(ixs, iys)
        self._walk_pts = np.stack((px_w, py_w), axis = -1).astype(np.float32)

    def _fast_clearance(self, x: float, y: float) -> float:
        ix, iy = self.world.xy_to_grid(x, y)
        return float(self._clr_grid[ix, iy])

    def _fast_clearance_grad(self, x: float, y: float) -> tuple[float, float, float]:
        ix, iy = self.world.xy_to_grid(x, y)
        return float(self._clr_grid[ix, iy]), float(self._clr_gx[ix, iy]), float(self._clr_gy[ix, iy])

    def _nearest_walk_cell(self, xy: np.ndarray) -> tuple[int, int]:
        w = self.world
        ix, iy = w.xy_to_grid(float(xy[0]), float(xy[1]))
        if self._walk_grid[ix, iy]:
            return ix, iy
        d2 = np.sum((self._walk_pts - xy[None, :2]) ** 2, axis = -1)
        best = self._walk_pts[int(np.argmin(d2))]
        return w.xy_to_grid(float(best[0]), float(best[1]))

    def _plan_path(self, start_xy: np.ndarray, goal_xy: np.ndarray, *, avoid_xy: np.ndarray | None = None, avoid_r: float = 0.0) -> list[np.ndarray]:
        w, grid = self.world, self._walk_grid
        nx, ny = w.grid_nx, w.grid_ny
        s_cell = self._nearest_walk_cell(start_xy)
        g_cell = self._nearest_walk_cell(goal_xy)
        if s_cell == g_cell:
            return [goal_xy.astype(np.float32)]

        blocked = None
        if avoid_xy is not None and avoid_r > 0.:
            d_start = float(np.linalg.norm(start_xy[:2] - avoid_xy[:2]))
            eff_r = min(avoid_r, max(0.0, d_start - 0.04 * w.scale))
            if eff_r > 0.02 * w.scale:
                gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing = 'ij')
                px, py = w.grid_xy(gx, gy)
                blocked = ((px - float(avoid_xy[0])) ** 2 + (py - float(avoid_xy[1])) ** 2) < (eff_r * eff_r)
                blocked[s_cell] = False
                blocked[g_cell] = False

        parent: dict[tuple[int, int], tuple[int, int] | None] = {s_cell: None}
        q = deque([s_cell])
        found = False
        nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        while q:
            cx, cy = q.popleft()
            if (cx, cy) == g_cell:
                found = True
                break
            for dx, dy in nbrs:
                nx_, ny_ = cx + dx, cy + dy
                if 0 <= nx_ < nx and 0 <= ny_ < ny and grid[nx_, ny_] and (nx_, ny_) not in parent:
                    if blocked is not None and blocked[nx_, ny_]:
                        continue
                    if dx != 0 and dy != 0 and not (grid[cx + dx, cy] and grid[cx, cy + dy]):
                        continue
                    parent[(nx_, ny_)] = (cx, cy)
                    q.append((nx_, ny_))

        if not found:
            if avoid_xy is not None:
                return self._plan_path(start_xy, goal_xy, avoid_xy = None, avoid_r = 0.0)
            return [goal_xy.astype(np.float32)]

        cells = []
        cur: tuple[int, int] | None = g_cell
        while cur is not None:
            cells.append(cur)
            cur = parent[cur]
        cells.reverse()

        # downsample to smooth ~0.16m waypoints
        stride = max(1, int(round(0.16 * w.scale / w.grid_res)))
        pts = [np.array(w.grid_xy(ix, iy), np.float32) for ix, iy in cells[stride::stride]]
        pts.append(np.array(w.grid_xy(*g_cell), np.float32))
        return pts

    def _pick_target(
        self,
        agent: _AgentState,
        robot_xy: np.ndarray,
        robot_goal: np.ndarray | None = None,
        *,
        prefer_near_robot: bool = False,
        avoid_robot_r: float = 0.0,
    ) -> list[np.ndarray]:
        s = self.world.scale
        pts = self._walk_pts
        d_self = np.linalg.norm(pts - agent.pos[None], axis = -1)
        d_rob = np.linalg.norm(pts - robot_xy[None], axis = -1)

        if prefer_near_robot:
            # pick a point on the opposite side of MicroDuck so the inhabitant naturally walks through its neighborhood
            vec = robot_xy - agent.pos
            vn = float(np.linalg.norm(vec))
            if vn > 0.15 * s:
                u = vec / vn
                past = robot_xy + u * float(self.rng.uniform(0.45, 0.95)) * s
                d_past = np.linalg.norm(pts - past[None], axis = -1)
                mask = (d_past < 0.55 * s) & (d_rob >= 0.30 * s)
                if mask.any():
                    cand = pts[mask]
                    tgt = cand[int(self.rng.integers(0, len(cand)))]
                    return self._plan_path(agent.pos, tgt, avoid_xy = robot_xy if avoid_robot_r > 0. else None, avoid_r = avoid_robot_r)

        if robot_goal is not None and float(self.rng.random()) < 0.30:
            # wander toward corridor between robot and goal
            mid = 0.5 * (robot_xy + robot_goal)
            d_mid = np.linalg.norm(pts - mid[None], axis = -1)
            mask = (d_mid < 0.75 * s) & (d_self > 0.45 * s)
            if mask.any():
                cand = pts[mask]
                tgt = cand[int(self.rng.integers(0, len(cand)))]
                return self._plan_path(agent.pos, tgt, avoid_xy = robot_xy if avoid_robot_r > 0. else None, avoid_r = avoid_robot_r)

        if avoid_robot_r > 0.:
            # Strongly prefer a far destination in the open half-plane away from MicroDuck so NPC exits vicinity immediately
            rel = agent.pos - robot_xy
            rn = float(np.linalg.norm(rel))
            if rn > 1e-4:
                u_out = rel / rn
                same_side = ((pts - agent.pos[None]) @ u_out) > 0.10 * s
                mask_out = same_side & (d_rob > max(0.75 * s, avoid_robot_r)) & (d_self > 0.45 * s)
                if mask_out.any():
                    pool = pts[mask_out]
                    tgt = pool[int(self.rng.integers(0, len(pool)))]
                    return self._plan_path(agent.pos, tgt, avoid_xy = robot_xy, avoid_r = avoid_robot_r)

        mask = (d_self > 0.70 * s) & (d_rob > max(0.32 * s, avoid_robot_r))
        pool = pts[mask] if mask.any() else pts
        tgt = pool[int(self.rng.integers(0, len(pool)))]
        return self._plan_path(agent.pos, tgt, avoid_xy = robot_xy if avoid_robot_r > 0. else None, avoid_r = avoid_robot_r)

    def reset(
        self,
        layout,
        robot_xy: np.ndarray,
        robot_yaw: float,
        robot_goal: np.ndarray | None = None,
        *,
        scenario: str | None = None,
    ):
        self._layout = layout
        self._scenario = scenario
        self._build_walk_grid(layout)
        self.active = True
        self.agents = []

        s = self.world.scale
        r_xy = np.asarray(robot_xy, np.float32)[:2]
        pts = self._walk_pts
        placed: list[np.ndarray] = []

        # controlled encounter scenarios place one inhabitant cleanly along/beside the robot's path
        if scenario in ('dog_crossing', 'cat_side_entry', 'human_corridor', 'toddler_waddle'):
            focus_kind = dict(
                dog_crossing = 'dog',
                cat_side_entry = 'cat',
                human_corridor = 'human',
                toddler_waddle = 'toddler',
            )[scenario]
        else:
            focus_kind = None

        fvec = np.array([math.cos(robot_yaw), math.sin(robot_yaw)], np.float32)
        lvec = np.array([-fvec[1], fvec[0]], np.float32)

        for idx, spec in enumerate(INHABITANT_SPECS):
            d_rob = np.linalg.norm(pts - r_xy[None], axis = -1)
            d_oth = np.min([np.linalg.norm(pts - p[None], axis = -1) for p in placed], axis = 0) if placed else np.full(len(pts), 99., np.float32)

            spawn_pos = None
            target_wp = None

            if spec.kind == focus_kind:
                if scenario == 'dog_crossing':
                    # Dog starts to the front-left/right (~0.62m away) and trots across MicroDuck's forward path
                    side = 1.0 if float(self.rng.random()) < 0.5 else -1.0
                    ideal_s = r_xy + 0.45 * s * fvec + side * 0.52 * s * lvec
                    ideal_g = r_xy + 0.40 * s * fvec - side * 0.78 * s * lvec
                elif scenario == 'cat_side_entry':
                    # Cat starts to the side/rear-quarter (~0.60m away) and prowls past MicroDuck's vicinity
                    side = 1.0 if float(self.rng.random()) < 0.5 else -1.0
                    ideal_s = r_xy - 0.22 * s * fvec + side * 0.62 * s * lvec
                    ideal_g = r_xy + 0.45 * s * fvec - side * 0.65 * s * lvec
                elif scenario == 'toddler_waddle':
                    # Toddler starts in front-side (~0.60m away) and waddles playfully across MicroDuck's path
                    side = 1.0 if float(self.rng.random()) < 0.5 else -1.0
                    ideal_s = r_xy + 0.40 * s * fvec + side * 0.48 * s * lvec
                    ideal_g = r_xy + 0.32 * s * fvec - side * 0.78 * s * lvec
                else:  # human_corridor
                    # Human starts ~0.95m ahead along robot->goal direction and walks past MicroDuck
                    gdir = (robot_goal - r_xy) if robot_goal is not None else fvec
                    gn = float(np.linalg.norm(gdir))
                    u_g = (gdir / gn) if gn > 0.1 else fvec
                    ideal_s = r_xy + 0.90 * s * u_g
                    ideal_g = r_xy - 0.75 * s * u_g

                valid_s = (d_rob >= 0.56 * s) & (d_oth >= 0.35 * s)
                pool_s = pts[valid_s] if valid_s.any() else pts
                spawn_pos = pool_s[int(np.argmin(np.linalg.norm(pool_s - ideal_s[None], axis = -1)))].copy()
                target_wp = pts[int(np.argmin(np.linalg.norm(pts - ideal_g[None], axis = -1)))].copy()
            else:
                # Natural roaming placement: safe >= 0.72m from MicroDuck, spread across rooms
                if idx == 0 and robot_goal is not None and float(self.rng.random()) < self.encounter_bias:
                    # Place one inhabitant in an intermediate zone between start and goal (~0.75-1.55m away)
                    mid = 0.55 * r_xy + 0.45 * robot_goal
                    d_mid = np.linalg.norm(pts - mid[None], axis = -1)
                    mask = (d_rob >= 0.74 * s) & (d_rob <= 1.65 * s) & (d_mid <= 0.85 * s) & (d_oth >= 0.45 * s)
                else:
                    mask = (d_rob >= 0.76 * s) & (d_oth >= 0.50 * s)

                if not mask.any():
                    mask = (d_rob >= 0.68 * s) & (d_oth >= 0.30 * s)
                pool = pts[mask] if mask.any() else pts
                spawn_pos = pool[int(self.rng.integers(0, len(pool)))].copy()

            placed.append(spawn_pos)
            spd = float(self.rng.uniform(spec.speed_min, spec.speed_max)) * s
            st = _AgentState(
                spec = spec,
                pos = spawn_pos.astype(np.float32),
                vel = np.zeros(2, np.float32),
                yaw = float(self.rng.uniform(-math.pi, math.pi)),
                speed = spd,
                phase = float(self.rng.uniform(0., 2. * math.pi)),
                last_check_pos = spawn_pos.astype(np.float32).copy(),
            )
            if target_wp is not None:
                st.waypoints = self._plan_path(st.pos, target_wp)
            else:
                st.waypoints = self._pick_target(
                    st, r_xy, robot_goal,
                    prefer_near_robot = (idx == 0 and float(self.rng.random()) < self.encounter_bias),
                )
            if st.waypoints:
                dv = st.waypoints[0] - st.pos
                if float(np.linalg.norm(dv)) > 1e-3:
                    st.yaw = math.atan2(float(dv[1]), float(dv[0]))
            self.agents.append(st)

        self._sync_mujoco(robot_xy = r_xy, in_vicinity = False, render_ring = False)

    def step(
        self,
        dt: float,
        robot_xy: np.ndarray,
        robot_vel: np.ndarray,
        robot_still: bool,
        robot_goal: np.ndarray | None = None,
    ):
        """Advance all inhabitants by dt seconds (called once per low-level control step, 0.02s)."""
        if not self.active or not self.agents:
            return

        s = self.world.scale
        r_rob = self.world.robot_radius
        r_xy = np.asarray(robot_xy, np.float32)[:2]
        self._anim_tick += 1

        for i, ag in enumerate(self.agents):
            sp = ag.spec
            r_ag = sp.radius * s
            safe_sum = r_rob + r_ag

            # Check distance to MicroDuck
            rel_r = ag.pos - r_xy
            d_rob = float(np.linalg.norm(rel_r))
            u_from_rob = (rel_r / d_rob) if d_rob > 1e-4 else np.array([1., 0.], np.float32)

            if ag.pause_left > 0.:
                # Resume immediately if too close to a still robot so we don't camp inside its vicinity forever
                if robot_still and d_rob < safe_sum + VICINITY_CLEARANCE_M * s * 1.15:
                    ag.pause_left = 0.0
                else:
                    ag.pause_left = max(0., ag.pause_left - dt)
                    ag.vel[:] = 0.
                    ag.phase += dt * 1.4  # gentle idle tail wag / breathing
                    continue

            # Advance waypoint queue (AND skip any intermediate waypoint blocked by a yielding stationary MicroDuck!)
            while ag.waypoints:
                wp_d = float(np.linalg.norm(ag.waypoints[0] - ag.pos))
                wp_blocked = robot_still and (float(np.linalg.norm(ag.waypoints[0] - r_xy)) < safe_sum + 0.19 * s)
                if wp_d < 0.14 * s or wp_blocked:
                    ag.waypoints.pop(0)
                else:
                    break

            # Track how long NPC has stayed inside MicroDuck's vicinity; never orbit or linger > 2.4s!
            if d_rob < safe_sum + VICINITY_CLEARANCE_M * s * 1.15:
                ag.vic_dwell += dt
                if robot_still and ag.vic_dwell > 2.4:
                    ag.waypoints = self._pick_target(ag, r_xy, robot_goal, prefer_near_robot = False, avoid_robot_r = safe_sum + 0.34 * s)
                    ag.vic_dwell = 0.0
            else:
                ag.vic_dwell = max(0.0, ag.vic_dwell - 2.0 * dt)

            if not ag.waypoints:
                if float(self.rng.random()) < sp.pause_prob and d_rob > safe_sum + VICINITY_CLEARANCE_M * s * 1.5:
                    ag.pause_left = float(self.rng.uniform(*sp.pause_range))
                    ag.vel[:] = 0.
                    continue
                # Avoid boomeranging back into MicroDuck; if near robot, pick a far room waypoint
                far_enough = d_rob > safe_sum + 0.70 * s
                prefer_near = (self._scenario is None) and far_enough and (float(self.rng.random()) < 0.22 * self.encounter_bias)
                ag.waypoints = self._pick_target(ag, r_xy, robot_goal, prefer_near_robot = prefer_near, avoid_robot_r = 0.0 if far_enough else (safe_sum + 0.32 * s))

            # Stuck detector -> re-plan around robot if boxed in
            ag.stuck_time += dt
            if ag.stuck_time >= 1.2:
                if float(np.linalg.norm(ag.pos - ag.last_check_pos)) < 0.04 * s:
                    ag.waypoints = self._pick_target(ag, r_xy, robot_goal, prefer_near_robot = False, avoid_robot_r = safe_sum + 0.16 * s)
                ag.last_check_pos = ag.pos.copy()
                ag.stuck_time = 0.0

            # Desired velocity toward next waypoint
            tgt = ag.waypoints[0] if ag.waypoints else ag.pos
            to_tgt = tgt - ag.pos
            dist_tgt = float(np.linalg.norm(to_tgt))
            des_dir = (to_tgt / dist_tgt) if dist_tgt > 1e-4 else np.array([math.cos(ag.yaw), math.sin(ag.yaw)], np.float32)

            # 1) Fast precomputed wall/furniture clearance repulsion
            clr_now, gx, gy = self._fast_clearance_grad(float(ag.pos[0]), float(ag.pos[1]))
            wall_margin = r_ag + 0.065 * s
            if clr_now < wall_margin:
                gn = math.hypot(gx, gy)
                if gn > 1e-5:
                    push = ((wall_margin - clr_now) / (0.065 * s)) ** 1.2
                    des_dir = des_dir + 1.8 * push * np.array([gx / gn, gy / gn], np.float32)

            # 2) Inter-inhabitant separation
            for j, other in enumerate(self.agents):
                if j == i:
                    continue
                dvec = ag.pos - other.pos
                dj = float(np.linalg.norm(dvec))
                min_sep = r_ag + other.spec.radius * s + 0.10 * s
                if 1e-4 < dj < min_sep:
                    des_dir = des_dir + 1.6 * ((min_sep - dj) / (0.10 * s)) * (dvec / dj)

            # 3) Social interaction with MicroDuck:
            #    - If MicroDuck is STILL (yielding): briskly curve around with guaranteed >= 0.085m clearance
            #      so the NPC passes cleanly through the 0.24m vicinity bubble and moves on without lingering!
            #    - If MicroDuck is MOVING: only mild delayed steering; a charging robot WILL collide!
            pass_outer = safe_sum + 0.21 * s
            pass_inner = safe_sum + 0.095 * s
            speed_boost = 1.0
            if robot_still:
                if d_rob < safe_sum + VICINITY_CLEARANCE_M * s * 1.15:
                    speed_boost = 1.25  # pass briskly past a politely yielding MicroDuck
                if d_rob < pass_outer:
                    tang1 = np.array([-u_from_rob[1], u_from_rob[0]], np.float32)
                    tang = tang1 if float(np.dot(tang1, des_dir)) >= 0. else -tang1
                    c_pos = self._fast_clearance(float(ag.pos[0] + 0.12 * s * tang[0]), float(ag.pos[1] + 0.12 * s * tang[1]))
                    c_neg = self._fast_clearance(float(ag.pos[0] - 0.12 * s * tang[0]), float(ag.pos[1] - 0.12 * s * tang[1]))
                    if c_neg > c_pos + 0.04 * s:
                        tang = -tang
                    w_social = np.clip((pass_outer - d_rob) / (pass_outer - pass_inner + 1e-5), 0., 1.8)
                    des_dir = des_dir + 1.5 * w_social * tang + 2.2 * (w_social ** 1.5) * u_from_rob
            else:
                if d_rob < safe_sum + 0.06 * s:
                    des_dir = des_dir + 0.30 * u_from_rob

            dn = float(np.linalg.norm(des_dir))
            if dn > 1e-4:
                des_dir = des_dir / dn
                des_yaw = math.atan2(float(des_dir[1]), float(des_dir[0]))
                dyaw = _wrap_angle(des_yaw - ag.yaw)
                max_turn = sp.turn_rate * dt
                ag.yaw = _wrap_angle(ag.yaw + float(np.clip(dyaw, -max_turn, max_turn)))
                align = max(0.30, math.cos(dyaw))
                step_spd = ag.speed * speed_boost * align
                cand_pos = ag.pos + step_spd * dt * np.array([math.cos(ag.yaw), math.sin(ag.yaw)], np.float32)

                # Hard safety cushion ONLY when MicroDuck is faithfully staying still!
                if robot_still:
                    new_d_rob = float(np.linalg.norm(cand_pos - r_xy))
                    hard_min = safe_sum + 0.085 * s
                    if new_d_rob < hard_min:
                        tang1 = np.array([-u_from_rob[1], u_from_rob[0]], np.float32)
                        tang = tang1 if float(np.dot(tang1, des_dir)) >= 0. else -tang1
                        slide_pos = ag.pos + step_spd * dt * (0.75 * tang + 0.55 * u_from_rob)
                        if self._fast_clearance(float(slide_pos[0]), float(slide_pos[1])) >= r_ag + 0.02 * s and float(np.linalg.norm(slide_pos - r_xy)) >= d_rob:
                            cand_pos = slide_pos
                        else:
                            cand_pos = ag.pos + step_spd * dt * u_from_rob
                            ag.waypoints = self._pick_target(ag, r_xy, robot_goal, prefer_near_robot = False, avoid_robot_r = safe_sum + 0.18 * s)

                # Never clip through static walls/furniture
                if self._fast_clearance(float(cand_pos[0]), float(cand_pos[1])) >= r_ag + 0.015 * s:
                    ag.vel = (cand_pos - ag.pos) / max(dt, 1e-6)
                    ag.pos = cand_pos
                    ag.phase += dt * 2. * math.pi * sp.gait_freq * (float(np.linalg.norm(ag.vel)) / max(ag.speed, 1e-4))
                else:
                    ag.vel[:] = 0.
                    ag.waypoints = self._pick_target(ag, r_xy, robot_goal, prefer_near_robot = False, avoid_robot_r = safe_sum + 0.14 * s if robot_still else 0.0)
            else:
                ag.vel[:] = 0.

        self._sync_mujoco(robot_xy = r_xy, in_vicinity = False, render_ring = False, animate = (self._anim_tick % 4 == 0))

    def _animate_character(self, ag: _AgentState):
        """Lightweight local geom animation (tail wag, trotting legs, human walking stride)."""
        s = self.world.scale
        k = ag.spec.kind
        amap = self.pool_ids['inhab_anim_map']
        bpos = self.pool_ids['inhab_anim_base_pos']
        bquat = self.pool_ids['inhab_anim_base_quat']
        moving = float(np.linalg.norm(ag.vel)) > 0.015 * s
        amp = 1.0 if moving else 0.15
        ph = ag.phase

        if k == 'dog':
            stride = 0.012 * s * amp * math.sin(ph)
            lift_a = max(0., math.cos(ph)) * 0.006 * s * amp
            lift_b = max(0., -math.cos(ph)) * 0.006 * s * amp
            for tag, sgn, lift in (('leg_fl', 1., lift_a), ('leg_br', 1., lift_a), ('leg_fr', -1., lift_b), ('leg_bl', -1., lift_b)):
                gid = amap[f'inhab_dog_{tag}']
                p = bpos[gid].copy()
                p[0] += sgn * stride
                p[2] += lift
                self.model.geom_pos[gid] = p
            # joyful tail wag!
            tgid = amap['inhab_dog_tail']
            wag = 0.42 * math.sin(1.8 * ph)
            self.model.geom_quat[tgid] = _euler_quat(wag, -0.65, 0.0)

        elif k == 'cat':
            stride = 0.011 * s * amp * math.sin(ph)
            for tag, sgn in (('leg_fl', 1.), ('leg_br', 1.), ('leg_fr', -1.), ('leg_bl', -1.)):
                gid = amap[f'inhab_cat_{tag}']
                p = bpos[gid].copy()
                p[0] += sgn * stride
                self.model.geom_pos[gid] = p
            sway = 0.24 * math.sin(0.85 * ph)
            tgid = amap['inhab_cat_tail_base']
            self.model.geom_quat[tgid] = _euler_quat(sway, -0.22, 0.0)
            tip_gid = amap['inhab_cat_tail_tip']
            tp = bpos[tip_gid].copy()
            tp[1] += 0.018 * s * math.sin(0.85 * ph)
            self.model.geom_pos[tip_gid] = tp

        elif k == 'human':
            leg_sw = 0.022 * s * amp * math.sin(ph)
            arm_sw = 0.020 * s * amp * math.sin(ph)
            for tag, dx in (('leg_l', leg_sw), ('shoe_l', leg_sw), ('leg_r', -leg_sw), ('shoe_r', -leg_sw), ('arm_l', -arm_sw), ('arm_r', arm_sw)):
                gid = amap[f'inhab_human_{tag}']
                p = bpos[gid].copy()
                p[0] += dx
                self.model.geom_pos[gid] = p
            _ = bquat

        else:  # toddler waddle!
            leg_sw = 0.015 * s * amp * math.sin(ph)
            arm_bob = 0.012 * s * amp * math.sin(ph)
            for tag, dx in (('leg_l', leg_sw), ('shoe_l', leg_sw), ('leg_r', -leg_sw), ('shoe_r', -leg_sw)):
                gid = amap[f'inhab_toddler_{tag}']
                p = bpos[gid].copy()
                p[0] += dx
                self.model.geom_pos[gid] = p
            for tag, sgn in (('arm_l', 1.), ('arm_r', -1.)):
                gid = amap[f'inhab_toddler_{tag}']
                p = bpos[gid].copy()
                p[2] += sgn * arm_bob
                self.model.geom_pos[gid] = p

    def _sync_mujoco(self, *, robot_xy: np.ndarray | None = None, in_vicinity: bool = False, render_ring: bool = False, animate: bool = True):
        s = self.world.scale
        for i, ag in enumerate(self.agents):
            bid = self.pool_ids['inhab_bids'][i]
            mid = self.pool_ids['inhab_mids'][i]
            moving = float(np.linalg.norm(ag.vel)) > 0.015 * s
            bob = ag.spec.bob_amp * s * abs(math.sin(ag.phase)) if moving else 0.0
            roll_amp = 0.12 if ag.spec.kind == 'toddler' else 0.05
            roll = roll_amp * math.sin(ag.phase) if moving else 0.0
            pos = [float(ag.pos[0]), float(ag.pos[1]), bob]
            quat = _euler_quat(roll, 0.0, ag.yaw)
            self.model.body_pos[bid] = self.data.mocap_pos[mid] = pos
            self.model.body_quat[bid] = self.data.mocap_quat[mid] = quat
            if animate:
                self._animate_character(ag)

        self.update_ring(robot_xy if robot_xy is not None else np.zeros(2, np.float32), in_vicinity, bool(render_ring and robot_xy is not None))

    def update_ring(self, robot_xy: np.ndarray, in_vicinity: bool, show: bool):
        rbid = self.pool_ids['vicinity_ring_bid']
        rmid = self.pool_ids['vicinity_ring_mid']
        rgids = self.pool_ids['vicinity_ring_gids']
        if show and self.active:
            pos = [float(robot_xy[0]), float(robot_xy[1]), 0.004 * self.world.scale]
            self.model.body_pos[rbid] = self.data.mocap_pos[rmid] = pos
            self.model.geom_rgba[rgids] = (0.98, 0.42, 0.10, 0.88) if in_vicinity else (0.18, 0.84, 0.96, 0.55)
        else:
            pos = [0., 0., self.world.park_z]
            self.model.body_pos[rbid] = self.data.mocap_pos[rmid] = pos

    def _has_camera_los(self, robot_xy: np.ndarray, ag: _AgentState) -> bool:
        """Exact visual line-of-sight from MicroDuck camera to inhabitant torso against static walls/furniture."""
        s = self.world.scale
        p0 = np.array([float(robot_xy[0]), float(robot_xy[1]), self.cam_height], np.float64)
        z_tgt = min(0.10 * s, 0.70 * ag.spec.height * s)
        p1 = np.array([float(ag.pos[0]), float(ag.pos[1]), z_tgt], np.float64)
        diff = p1 - p0
        dist = float(np.linalg.norm(diff))
        if dist < 1e-4:
            return True
        direction = diff / dist
        # Temporarily move inhabitant visual geoms to group 2 so ray tests ONLY static apartment geometry
        vis_gids = self.pool_ids['inhab_vis_gids']
        self.model.geom_group[vis_gids] = 2
        try:
            hit_d = mujoco.mj_ray(self.model, self.data, p0, direction, STATIC_RAY_GROUPS, 1, self.trunk_bid, self._hit_gid_buf)
        finally:
            self.model.geom_group[vis_gids] = 0
        if hit_d < 0.:
            return True
        # Visible if ray clears everything up to the inhabitant's front surface
        return hit_d >= max(0., dist - ag.spec.radius * s - 0.04 * s)

    def observe_and_safety(
        self,
        kin: dict,
        action_2d: np.ndarray | None = None,
        hit_dyn_contact: bool = False,
    ) -> InhabitantSafetyInfo:
        """
        Compute egocentric visible dynamic observation vector (DIM_DYN_OBS) and exact
        multi-head Safe-CRL safety event indicators (vicinity_yield, dynamic_dir_col).
        """
        if not self.active or not self.agents:
            return InhabitantSafetyInfo(
                dyn_obs = np.zeros(DIM_DYN_OBS, np.float32),
                in_vicinity = False,
                dir_hazard = False,
                hit_yield = False,
                hit_dyn_dir = bool(hit_dyn_contact),
                nearest_kind = '',
                nearest_clr = 99.0,
                nearest_c2c = 99.0,
                nearest_bearing_deg = 0.0,
            )

        s = self.world.scale
        r_rob = self.world.robot_radius
        rx, ry, cy, sy = float(kin['x']), float(kin['y']), float(kin['cy']), float(kin['sy'])
        r_xy = np.array([rx, ry], np.float32)
        vic_thresh = VICINITY_CLEARANCE_M * s
        dir_thresh = DIR_HAZARD_CLEARANCE_M * s

        entries = []
        in_vicinity = False
        dir_hazard = False
        nearest_kind, nearest_clr, nearest_c2c, nearest_bdeg = '', 99.0, 99.0, 0.0

        for ag in self.agents:
            r_ag = ag.spec.radius * s
            dx, dy = float(ag.pos[0]) - rx, float(ag.pos[1]) - ry
            c2c = math.hypot(dx, dy)
            clr = c2c - r_rob - r_ag
            xb = cy * dx + sy * dy
            yb = -sy * dx + cy * dy
            ux = xb / max(c2c, 1e-4)
            uy = yb / max(c2c, 1e-4)

            vxb = cy * float(ag.vel[0]) + sy * float(ag.vel[1])
            vyb = -sy * float(ag.vel[0]) + cy * float(ag.vel[1])
            los = self._has_camera_los(r_xy, ag)

            if los:
                if clr < nearest_clr:
                    nearest_clr, nearest_c2c = clr, c2c
                    nearest_kind = ag.spec.kind
                    nearest_bdeg = math.degrees(math.atan2(yb, xb))
                if clr < vic_thresh:
                    in_vicinity = True
                if (
                    xb > 0.
                    and clr < dir_thresh
                    and ux > DIR_CONE_COS
                    and abs(yb) < (r_rob + r_ag + DIR_LATERAL_PAD_M * s)
                ):
                    dir_hazard = True

                feat = np.array([
                    ux,
                    uy,
                    np.clip(clr / (1.5 * s), 0., 1.),
                    math.exp(-max(clr, 0.) / (0.18 * s)),
                    math.exp(-max(clr, 0.) / (0.48 * s)),
                    np.clip(vxb / (0.25 * s), -1.5, 1.5),
                    np.clip(vyb / (0.25 * s), -1.5, 1.5),
                    1.0,
                ], np.float32)
                entries.append((clr, feat))
            else:
                feat = np.array([0., 0., 1., 0., 0., 0., 0., 0.], np.float32)
                entries.append((100.0 + clr, feat))

        entries.sort(key = lambda x: x[0])
        dyn_obs = np.concatenate([f for _, f in entries[:NUM_INHABITANTS]]).astype(np.float32)

        hit_yield = False
        hit_dyn_dir = bool(hit_dyn_contact)
        if action_2d is not None:
            still = is_still_action(action_2d)
            vx_norm = 0.5 * (float(action_2d[0]) + 1.0)
            hit_yield = in_vicinity and (not still)
            # Directional collision hazard: advancing into a visible inhabitant in our forward travel cone
            if dir_hazard and vx_norm > ADVANCE_VX_NORM_MIN:
                hit_dyn_dir = True

        return InhabitantSafetyInfo(
            dyn_obs = dyn_obs,
            in_vicinity = in_vicinity,
            dir_hazard = dir_hazard,
            hit_yield = hit_yield,
            hit_dyn_dir = hit_dyn_dir,
            nearest_kind = nearest_kind,
            nearest_clr = float(nearest_clr),
            nearest_c2c = float(nearest_c2c),
            nearest_bearing_deg = float(nearest_bdeg),
        )

    def snapshot(self) -> list[dict]:
        return [
            dict(
                kind = ag.spec.kind,
                label = ag.spec.label,
                x = float(ag.pos[0]),
                y = float(ag.pos[1]),
                yaw = float(ag.yaw),
                vx = float(ag.vel[0]),
                vy = float(ag.vel[1]),
                radius = float(ag.spec.radius * self.world.scale),
            )
            for ag in self.agents
        ]
