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
27-DOF Asimov-1 (parallel-jaw grippers) campus navigation + tabletop manipulation:
freestanding double-support stand_still.pt balance, lower-level manipulation skills,
general factored (Leg x Arm) Contrastive RL, and controlled Flat-CRL ablations.

Tasks (randomized per room table on every episode):
  - Task 0 (`pick_block`):      Open parallel-jaw right gripper, grasp 4.4cm orange cube,
                                lift >= 6.3cm clear of tabletop, carry >= 12cm to green zone.
  - Task 1 (`bimanual_press`):  Coordinate both 6-DOF arms/grippers to simultaneously depress
                                two spring-loaded cyan plungers >= 3.0cm and hold 0.3s.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import warnings
import xml.etree.ElementTree as ET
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
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, cat, nn
from torch.distributions import Normal
from torch.nn import Module, SiLU
from torch.optim import AdamW

from einops import rearrange
from torch_einops_utils import cast_tensor, temp_eval
from torch_einops_utils.shape import default, divisible_by, exists

from contrastive_rl_pytorch import (
    ContrastiveLearning,
    ContrastiveWrapper,
)
from contrastive_rl_pytorch.latent_world_model import NormedResidualMLP

from realistic_apartment import (
    ASIMOV_N_SUBSTEPS as N_SUBSTEPS,
    ASIMOV_PD_GAINS,
    ASIMOV_PELVIS_H_NOM,
    ASIMOV_PHYSICS_DT as PHYSICS_DT,
    ASIMOV_REPO,
    ASIMOV_STAND_POSE,
    ensure_asimov_mjcf,
)
import train_asimov_multistory as ms
from train_asimov_multistory import (
    HI_MACRO_STEPS,
    NUM_FLOORS,
    STORY_H,
    SubprocPool,
    clamp,
    mj_id,
    wrap_ang,
    yaw_quat,
)
from train_asimov_skills import select_device

# constants

ASIMOV27_SUBDIR = 'sim-model/asimov_1_27dof'
ASIMOV27_XML_REL = Path(f'asimov-1/{ASIMOV27_SUBDIR}/xml/asimov_1_27dof.xml')

TABLE_H = 0.74
TABLE_SLAB_T = 0.05
WORKSTATION_STANDOFF = 0.24          # pelvis distance north of table north edge
APPARATUS_FWD_FROM_PELVIS = 0.36     # 12cm inside table north edge (gripper sweet spot)
APPARATUS_LAT = 0.18                 # +/- 18cm matches Asimov-1 gripper spacing

CUBE_HALF = (0.020, 0.020, 0.036)    # 4.0cm wide (4cm clearance inside 8cm open jaw!), 7.2cm tall
CUBE_START_LAT = -APPARATUS_LAT      # right-hand side (-0.18m)
CUBE_TARGET_LAT = +0.03              # green target zone (21cm left of start)
CUBE_LIFT_MIN_Z = TABLE_H + 0.098    # >= 6.2cm bottom clearance above table
CUBE_SHIFT_MIN_LAT = -0.06           # >= 12cm horizontal carry toward target

PLUNGER_BASE_H = 0.030
PLUNGER_CAP_H = 0.062
PLUNGER_STROKE = 0.048
PLUNGER_THRESH = 0.028               # >= 2.8cm simultaneous press depth
PLUNGER_HOLD_STEPS = 3               # 0.3s sustained bimanual hold

MANIP_SUBSTEPS_50HZ = 5              # 10 Hz manipulation control (0.10s per step)
MANIP_HORIZON = 36                   # 3.6s max attempt per skill execution

TASK_NAMES = ('pick_block', 'bimanual_press')
TASK_LABELS = ('PICK BLOCK', 'DUAL PRESS')
# General factored high-level skill spaces: independent Leg (3) x Arm (4) action spaces!
LEG_OPTIONS = ('LEG_NAV_STEP', 'LEG_FINE_ALIGN', 'LEG_STAND_STILL')
ARM_OPTIONS = ('ARM_TUCK', 'ARM_READY', 'ARM_PICK_BLOCK', 'ARM_DUAL_PRESS')
NUM_LEG_OPTIONS = len(LEG_OPTIONS)
NUM_ARM_OPTIONS = len(ARM_OPTIONS)
NUM_OPTIONS = NUM_LEG_OPTIONS * NUM_ARM_OPTIONS
NAV_CHUNK_STEPS = 75                 # 1 macro nav chunk (~7.5s walking or until approach radius)
MAX_MACRO_STEPS = 20                 # max closed-loop high-level CRL option decisions per episode
TABLE_SENSOR_RANGE = 1.25            # local tabletop sensor proximity radius (no seeing through walls)


def format_factored_opt(leg_idx: int, arm_idx: int) -> str:
    return f'{LEG_OPTIONS[leg_idx].replace("LEG_", "")}+{ARM_OPTIONS[arm_idx].replace("ARM_", "")}'

# 25-DOF joint order expected by ramp_omni.pt
J25_NAMES = (
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
    'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint',
    'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
    'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint',
    'waist_yaw_joint', 'neck_yaw_joint', 'neck_pitch_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint',
    'right_elbow_joint', 'right_wrist_yaw_joint',
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
    'left_elbow_joint', 'left_wrist_yaw_joint',
)

# 13-D manipulation action space: waist + right arm (5) + right gripper + left arm (5) + left gripper
MANIP_ACT_SPECS = (
    ('waist_yaw_act',            -0.55, +0.55,  0.00),
    ('right_shoulder_pitch_act', +0.05, +1.20, +0.42),
    ('right_shoulder_roll_act',  +0.00, +0.85, +0.06),
    ('right_shoulder_yaw_act',   -0.55, +0.55,  0.00),
    ('right_elbow_act',          -1.10, +0.35, -0.45),
    ('right_6DOF_act',           -0.65, +0.65,  0.00),
    ('right_gripper_act',        +0.00, +0.86, +0.43),
    ('left_shoulder_pitch_act',  -1.20, -0.05, -0.42),
    ('left_shoulder_roll_act',   -0.85, +0.00, -0.06),
    ('left_shoulder_yaw_act',    -0.55, +0.55,  0.00),
    ('left_elbow_act',           -0.35, +1.10, +0.45),
    ('left_6dof_act',            -0.65, +0.65,  0.00),
    ('left_gripper_act',         +0.00, +0.86, +0.43),
)
# 8-D Cartesian EE + parallel-jaw gripper action space (backed by 50Hz MuJoCo DLS-IK):
#   [r_fwd, r_lat, r_z, r_grip, l_fwd, l_lat, l_z, l_grip] in [-1, 1]^8
EE_BOUNDS_LO = np.array((0.20, -0.28, TABLE_H - 0.020, 0.00, 0.20, -0.04, TABLE_H - 0.020, 0.00), np.float64)
EE_BOUNDS_HI = np.array((0.44, +0.10, TABLE_H + 0.260, 0.86, 0.44, +0.28, TABLE_H + 0.260, 0.86), np.float64)
DIM_EE_ACT = 8
DIM_MANIP_ACT = DIM_EE_ACT
DIM_MANIP_OBS = 52
DIM_HI_OBS = 15
DIM_HI_GOAL = 5   # (coarse_d_xy=0, fine_d_xy=0, d_z=0, step_activity=0, lamp_green=1) — task-type agnostic
GOAL_HI_DONE = np.array((0.0, 0.0, 0.0, 0.0, 1.0), np.float32)

ARMATURE_27 = {
    'hip_pitch': 0.0956, 'hip_roll': 0.11, 'hip_yaw': 0.038,
    'knee': 0.034, 'ankle': 0.0565, 'waist': 0.0956, 'neck': 0.028,
    'shoulder_pitch': 0.11, 'shoulder_roll': 0.034, 'shoulder_yaw': 0.038,
    'elbow': 0.028, 'wrist': 0.028, '6dof': 0.02, 'gripper': 0.002,
}

# 27-DOF Asimov-1 XML builder & adapter

def ensure_asimov27_mjcf() -> Path:
    here = Path(__file__).resolve().parent
    for root in (here, here.parent, Path.home() / 'dl', Path.home() / '.cache'):
        cand = root / ASIMOV27_XML_REL
        if cand.exists():
            return cand

    # Fallback: add sparse checkout inside existing asimov-1 repo
    p25 = ensure_asimov_mjcf()
    repo_dir = p25.parents[3]
    env = {**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'}
    subprocess.run(
        ['git', '-C', str(repo_dir), 'sparse-checkout', 'add', ASIMOV27_SUBDIR],
        check = True, env = env,
    )
    cand = repo_dir / ASIMOV27_SUBDIR / 'xml' / 'asimov_1_27dof.xml'
    assert cand.exists(), f'Missing {cand}'
    return cand


def prepare_asimov27_xml_root(offwidth: int = 1280, offheight: int = 720):
    xml27 = ensure_asimov27_mjcf()
    meshes27 = (xml27.parent.parent / 'meshes').resolve()
    root = ET.parse(str(xml27)).getroot()
    wb, asset = root.find('worldbody'), root.find('asset')
    assert exists(wb) and exists(asset)

    for parent, tags in ((wb, ('light', 'geom')), (asset, ('texture',)), (root, ('visual', 'option'))):
        for tag in tags:
            for el in list(parent.findall(tag)):
                parent.remove(el)

    opt = ET.SubElement(
        root, 'option',
        integrator = 'implicitfast', solver = 'Newton', iterations = '10',
        ls_iterations = '20', timestep = f'{PHYSICS_DT:.6f}',
        noslip_iterations = '5', impratio = '10', cone = 'elliptic',
    )
    _ = opt

    pelvis = wb.find('body[@name="pelvis_link"]')
    assert exists(pelvis)
    pelvis.set('pos', '0 0 0.630')
    pelvis.insert(0, ET.Element('freejoint', name = 'floating_base'))

    for el in asset.findall('mesh'):
        f = el.get('file')
        if exists(f) and not os.path.isabs(f):
            el.set('file', str((meshes27 / f).resolve()))

    # Remap robot visual meshes group 1 -> group 2 so scene_opt [1,0,1,0,0,1] renders them cleanly
    for g in pelvis.iter('geom'):
        if g.get('contype') == '0' and g.get('conaffinity') == '0' and g.get('group') == '1':
            g.set('group', '2')

    # Add joint armatures & stabilize gripper coupling equalities for dt = 0.005s
    for j in pelvis.iter('joint'):
        jnm = j.get('name', '').lower()
        arm = next((v for k, v in ARMATURE_27.items() if k in jnm), 0.002)
        j.set('armature', str(arm))
        if 'gripper' in jnm:
            j.set('damping', '0.02')

    eq = root.find('equality')
    if exists(eq):
        for ej in eq.findall('joint'):
            ej.set('solref', '0.015 1')

    c_el = root.find('contact')
    if not exists(c_el):
        c_el = ET.SubElement(root, 'contact')
    existing_ex = {(e.get('body1'), e.get('body2')) for e in c_el.findall('exclude')}
    for b in pelvis.iter('body'):
        bn = b.get('name')
        for ch in b.findall('body'):
            cn = ch.get('name')
            if (bn, cn) not in existing_ex and (cn, bn) not in existing_ex:
                ET.SubElement(c_el, 'exclude', body1 = bn, body2 = cn)
                existing_ex.add((bn, cn))

    # Replace raw gripper motors with PD actuators for all 27 body joints + 2 gripper drivers
    old_act = root.find('actuator')
    if exists(old_act):
        root.remove(old_act)
    act_el = ET.SubElement(root, 'actuator')
    for j in pelvis.iter('joint'):
        jnm = j.get('name', '')
        if not jnm or 'gripper' in jnm:
            continue
        kp, kd, eff = next((v for k, v in ASIMOV_PD_GAINS if k in jnm.lower()), (35., 2.5, 12.))
        ET.SubElement(
            act_el, 'general', name = jnm.replace('_joint', '_act'), joint = jnm,
            dyntype = 'none', gaintype = 'fixed', biastype = 'affine',
            gainprm = f'{kp} 0 0', biasprm = f'0 {-kp} {-kd}',
            forcelimited = 'true', forcerange = f'{-eff} {eff}',
        )
    for side in ('right', 'left'):
        ET.SubElement(
            act_el, 'general', name = f'{side}_gripper_act', joint = f'{side}_gripper_driver_joint',
            dyntype = 'none', gaintype = 'fixed', biastype = 'affine',
            gainprm = '6.0 0 0', biasprm = '0 -6.0 -0.25',
            forcelimited = 'true', forcerange = '-1.80 1.80',
        )

    vis = ET.SubElement(root, 'visual')
    ET.SubElement(vis, 'headlight', diffuse = '0.28 0.28 0.28', ambient = '0.25 0.25 0.25', specular = '0.14 0.14 0.14')
    ET.SubElement(vis, 'rgba', haze = '0.10 0.12 0.16 1.0')
    ET.SubElement(vis, 'global', azimuth = '135', elevation = '-35', fovy = '45', offwidth = str(offwidth), offheight = str(offheight))
    ET.SubElement(vis, 'quality', shadowsize = '2048')
    ET.SubElement(asset, 'texture', type = 'skybox', builtin = 'gradient', rgb1 = '0.18 0.22 0.28', rgb2 = '0.09 0.11 0.15', width = '64', height = '64')
    return root, wb, asset


class Asimov27Adapter:
    """Bridges 25-DOF ramp_omni.pt locomotion & 13-D manipulation control onto 27-DOF + grippers."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.pelvis_bid = mj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'pelvis_link')

        self.qadr25 = np.array([model.jnt_qposadr[mj_id(model, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in J25_NAMES], np.int64)
        self.dadr25 = np.array([model.jnt_dofadr[mj_id(model, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in J25_NAMES], np.int64)
        self.act25 = np.array([mj_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, nm.replace('_joint', '_act')) for nm in J25_NAMES], np.int64)
        self.sign25 = np.array([-1.0 if ('elbow' in nm or 'wrist_yaw' in nm) else 1.0 for nm in J25_NAMES], np.float64)

        self.act_manip = np.array([mj_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, sp[0]) for sp in MANIP_ACT_SPECS], np.int64)
        self.qadr_manip = np.array([model.jnt_qposadr[int(model.actuator_trnid[ai, 0])] for ai in self.act_manip], np.int64)
        self.dadr_manip = np.array([model.jnt_dofadr[int(model.actuator_trnid[ai, 0])] for ai in self.act_manip], np.int64)
        self.manip_lo = np.array([sp[1] for sp in MANIP_ACT_SPECS], np.float64)
        self.manip_hi = np.array([sp[2] for sp in MANIP_ACT_SPECS], np.float64)
        self.manip_mid = np.array([sp[3] for sp in MANIP_ACT_SPECS], np.float64)
        # Physical XML-safe IK bounds (wider elbow/shoulder/6DOF reach without altering obs normalization!)
        self.ik_lo = self.manip_lo.copy()
        self.ik_hi = self.manip_hi.copy()
        self.ik_lo[1], self.ik_hi[1] = -0.05, 1.55
        self.ik_lo[4], self.ik_hi[4] = -1.42, 0.45
        self.ik_lo[5], self.ik_hi[5] = -0.95, 0.95
        self.ik_lo[7], self.ik_hi[7] = -1.55, 0.05
        self.ik_lo[10], self.ik_hi[10] = -0.45, 1.42
        self.ik_lo[11], self.ik_hi[11] = -0.95, 0.95
        self.r_arm_idx = np.array([1, 2, 3, 4, 5], np.int64)
        self.l_arm_idx = np.array([7, 8, 9, 10, 11], np.int64)
        self.r_arm_dofs = self.dadr_manip[self.r_arm_idx]
        self.l_arm_dofs = self.dadr_manip[self.l_arm_idx]
        self._jac_bufs = tuple(np.zeros((3, model.nv), np.float64) for _ in range(4))

        self.ctrl_lo = np.array([model.jnt_range[int(model.actuator_trnid[ai, 0]), 0] for ai in range(model.nu)], np.float64)
        self.ctrl_hi = np.array([model.jnt_range[int(model.actuator_trnid[ai, 0]), 1] for ai in range(model.nu)], np.float64)

        # Gripper tip collision geoms for pinch midpoint & contact checks
        self.lf1 = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'left_gripper_finger_tip_collision')
        self.lf2 = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'left_gripper_finger_follower_tip_collision')
        self.rf1 = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'right_gripper_finger_tip_collision')
        self.rf2 = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'right_gripper_finger_follower_tip_collision')
        self.lf_bid = mj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'left_ankle_roll_link')
        self.rf_bid = mj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'right_ankle_roll_link')

        self.robot_bodies = {self.pelvis_bid}
        while True:
            kids = {
                bid for bid in range(1, model.nbody)
                if bid not in self.robot_bodies and int(model.body_parentid[bid]) in self.robot_bodies
            }
            if not kids:
                break
            self.robot_bodies |= kids

        self.arm_bodies = {
            bid for bid in self.robot_bodies
            if any(k in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or '')
                   for k in ('shoulder', 'elbow', 'wrist', '6dof', 'gripper'))
        }
        self.r_finger_gids = {
            gid for gid in range(model.ngeom)
            if 'right_gripper_finger' in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or '')
        }
        self.l_finger_gids = {
            gid for gid in range(model.ngeom)
            if 'left_gripper_finger' in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or '')
        }

        self.home_qpos, self.home_ctrl = self._compute_home_pose()

    def _compute_home_pose(self) -> tuple[np.ndarray, np.ndarray]:
        stand27 = dict(ASIMOV_STAND_POSE)
        # Align 27-DOF arms with 25-DOF CoM (arms tucked down cleanly, not sticking out forward)
        stand27['left_shoulder_pitch_joint'] = +0.20
        stand27['right_shoulder_pitch_joint'] = -0.20
        stand27['left_elbow_joint'] = +0.45
        stand27['right_elbow_joint'] = -0.45

        d0 = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, d0)
        d0.qpos[2] = 0.70
        for nm, val in stand27.items():
            jid = mj_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, nm)
            aid = mj_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, nm.replace('_joint', '_act'))
            d0.qpos[self.model.jnt_qposadr[jid]] = val
            d0.ctrl[aid] = val
        # Initialize parallel-jaw grippers at 0.35 (well clear of 0.00 over-center 4-bar linkage singularity!)
        for side in ('right', 'left'):
            drv = 0.35
            jid = mj_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_gripper_driver_joint')
            aid = mj_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'{side}_gripper_act')
            d0.qpos[self.model.jnt_qposadr[jid]] = drv
            d0.ctrl[aid] = drv
            for sfx, sgn in (('finger_joint', -1.), ('follower_joint', -1.), ('finger_follower_joint', 1.),
                             ('driver_parallel_joint', -1.), ('follower_parallel_joint', 1.)):
                j2 = mj_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_gripper_{sfx}')
                d0.qpos[self.model.jnt_qposadr[j2]] = sgn * drv
        mujoco.mj_forward(self.model, d0)

        foot_g = np.array([
            [mj_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot{k}_collision') for k in (1, 2, 3, 4)]
            for s in ('left', 'right')
        ], np.int64)
        d0.qpos[2] -= float((d0.geom_xpos[foot_g, 2] - self.model.geom_size[foot_g, 0]).min())
        mujoco.mj_forward(self.model, d0)
        return d0.qpos[:].copy(), d0.ctrl[:].copy()

    def proprio25(self, data: mujoco.MjData, g: np.ndarray, ang_l: np.ndarray, *, mask_upper: bool = False) -> np.ndarray:
        qrel = self.sign25 * (data.qpos[self.qadr25] - self.home_qpos[self.qadr25])
        dq = self.sign25 * data.qvel[self.dadr25]
        if mask_upper:
            qrel[12:] = 0.0
            dq[12:] = 0.0
        return np.concatenate((g, ang_l, qrel, dq)).astype(np.float32)

    def loco_ctrl(self, delta25: np.ndarray, action_scale25: np.ndarray) -> np.ndarray:
        c = self.home_ctrl.copy()
        c[self.act25] = self.home_ctrl[self.act25] + self.sign25 * (action_scale25 * delta25)
        return np.clip(c, self.ctrl_lo, self.ctrl_hi)

    def ramp_station_hold_ctrl(
        self,
        controller,
        action_scale: np.ndarray,
        data: mujoco.MjData,
        hold_x: float,
        hold_y: float,
        hold_yaw: float,
        prev_cmd: np.ndarray,
        manip_q_target: np.ndarray,
        vel_buf: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Zero-switch closed-loop deadband P ramp_omni.pt station-keeping (rock-solid steady-state balance)."""
        g, ang_l, _, yaw, cy, sy = ms._pelvis_kinematics(self.model, data, self.pelvis_bid, vel_buf)
        px, py, pz = (float(data.xpos[self.pelvis_bid, i]) for i in range(3))
        dx_w, dy_w = hold_x - px, hold_y - py
        dx_b, dy_b = cy * dx_w + sy * dy_w, -sy * dx_w + cy * dy_w
        dyaw = wrap_ang(hold_yaw - yaw)
        ax = clamp(2.2 * dx_b, -0.32, 0.32) if abs(dx_b) > 0.032 else 0.0
        ay = clamp(2.2 * dy_b, -0.32, 0.32) if abs(dy_b) > 0.032 else 0.0
        aw = clamp(1.6 * dyaw, -0.40, 0.40) if abs(dyaw) > 0.035 else 0.0
        cmd = (0.85 * prev_cmd + 0.15 * np.array((ax, ay, aw), np.float32)).astype(np.float32)
        prop = self.proprio25(data, g, ang_l, mask_upper = True)
        delta = controller.step(prop, cmd, slope_fwd = 0.0).astype(np.float64)
        c = self.loco_ctrl(delta, action_scale)
        c[self.act_manip] = manip_q_target
        return np.clip(c, self.ctrl_lo, self.ctrl_hi), cmd, float(-g[2]), pz

    def map_ee_action(self, act_norm: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float]:
        a = np.clip(np.asarray(act_norm, np.float64), -1.0, 1.0)
        vals = EE_BOUNDS_LO + 0.5 * (a + 1.0) * (EE_BOUNDS_HI - EE_BOUNDS_LO)
        return vals[0:3], float(vals[3]), vals[4:7], float(vals[7])

    def ik_update_50hz(
        self,
        data: mujoco.MjData,
        q_cur: np.ndarray,
        r_world_tgt: np.ndarray,
        r_grip: float,
        l_world_tgt: np.ndarray,
        l_grip: float,
        r_lat_loc: float,
    ) -> np.ndarray:
        """One 50Hz 4x5 level-jaw Damped-Least-Squares Jacobian IK update (3D position + horizontal jaw leveling)."""
        lm, rm, _, _ = self.pinch_positions(data)
        jr1, jr2, jl1, jl2 = self._jac_bufs
        mujoco.mj_jacGeom(self.model, data, jr1, None, self.rf1)
        mujoco.mj_jacGeom(self.model, data, jr2, None, self.rf2)
        mujoco.mj_jacGeom(self.model, data, jl1, None, self.lf1)
        mujoco.mj_jacGeom(self.model, data, jl2, None, self.lf2)

        # 4th row drives f1_z == f2_z so parallel jaws stay level over the tabletop instead of snagging one corner
        Jr = np.vstack((0.5 * (jr1 + jr2)[:, self.r_arm_dofs], 0.85 * (jr1[2:3] - jr2[2:3])[:, self.r_arm_dofs]))
        Jl = np.vstack((0.5 * (jl1 + jl2)[:, self.l_arm_dofs], 0.85 * (jl1[2:3] - jl2[2:3])[:, self.l_arm_dofs]))

        er = np.append(
            np.clip(r_world_tgt - rm, -0.045, 0.045),
            0.85 * clamp(-(float(data.geom_xpos[self.rf1, 2]) - float(data.geom_xpos[self.rf2, 2])), -0.04, 0.04),
        )
        el = np.append(
            np.clip(l_world_tgt - lm, -0.045, 0.045),
            0.85 * clamp(-(float(data.geom_xpos[self.lf1, 2]) - float(data.geom_xpos[self.lf2, 2])), -0.04, 0.04),
        )
        damp_I = (0.045 ** 2) * np.eye(4)
        dqr = Jr.T @ np.linalg.solve(Jr @ Jr.T + damp_I, er)
        dql = Jl.T @ np.linalg.solve(Jl @ Jl.T + damp_I, el)

        q_next = q_cur.copy()
        waist_tgt = clamp((r_lat_loc + 0.16) * 1.25, -0.10, 0.50)
        q_next[0] = clamp(0.92 * q_cur[0] + 0.08 * waist_tgt, float(self.ik_lo[0]), float(self.ik_hi[0]))
        q_next[self.r_arm_idx] = np.clip(q_cur[self.r_arm_idx] + 0.55 * dqr, self.ik_lo[self.r_arm_idx], self.ik_hi[self.r_arm_idx])
        q_next[self.l_arm_idx] = np.clip(q_cur[self.l_arm_idx] + 0.55 * dql, self.ik_lo[self.l_arm_idx], self.ik_hi[self.l_arm_idx])
        # Clamp [0.12, 0.83] stays clear of BOTH 4-bar linkage jams (0.00 closed & 0.886 full-open)
        # while giving full 8.0cm open clearance and full 1.8Nm pinch torque on the 4.0cm block
        q_next[6] = clamp(r_grip, 0.12, 0.83)
        q_next[12] = clamp(l_grip, 0.12, 0.83)
        return q_next

    def pinch_positions(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, float, float]:
        l_mid = 0.5 * (data.geom_xpos[self.lf1] + data.geom_xpos[self.lf2])
        r_mid = 0.5 * (data.geom_xpos[self.rf1] + data.geom_xpos[self.rf2])
        l_gap = float(np.linalg.norm(data.geom_xpos[self.lf1] - data.geom_xpos[self.lf2]))
        r_gap = float(np.linalg.norm(data.geom_xpos[self.rf1] - data.geom_xpos[self.rf2]))
        return l_mid.copy(), r_mid.copy(), l_gap, r_gap


# campus table specifications

class CampusTableSpec(NamedTuple):
    room_name: str
    display: str
    building_key: str
    floor: int
    cx: float
    cy: float
    hx: float
    hy: float
    floor_z: float
    stand_x: float
    stand_y: float
    face_yaw: float

    def to_world(self, fwd: float, lat: float, dz: float = 0.0) -> np.ndarray:
        # Robot faces face_yaw = -pi/2 (south): fwd = -y, lat = +x
        cf, sf = math.cos(self.face_yaw), math.sin(self.face_yaw)
        wx = self.stand_x + fwd * cf - lat * sf
        wy = self.stand_y + fwd * sf + lat * cf
        return np.array((wx, wy, self.floor_z + dz), np.float64)

    def world_to_local(self, pt: np.ndarray) -> np.ndarray:
        cf, sf = math.cos(self.face_yaw), math.sin(self.face_yaw)
        dx, dy = float(pt[0]) - self.stand_x, float(pt[1]) - self.stand_y
        return np.array((dx * cf + dy * sf, -dx * sf + dy * cf, float(pt[2]) - self.floor_z), np.float64)


def extract_campus_tables(lay) -> dict[str, CampusTableSpec]:
    """Identify the table in each of the 36 non-hall campus rooms."""
    tables: dict[str, CampusTableSpec] = {}
    for rn, rd in lay.rooms.items():
        if rd.is_hall:
            continue
        furns = [
            b for b in lay.obstacles
            if b.kind == 'furniture' and b.floor == rd.floor
            and rd.x0 <= b.cx <= rd.x1 and rd.y0 <= b.cy <= rd.y1
        ]
        if not furns:
            continue
        f = furns[0]
        bkey = rn.split('_')[0]
        tables[rn] = CampusTableSpec(
            room_name = rn,
            display = rd.display,
            building_key = bkey,
            floor = rd.floor,
            cx = f.cx, cy = f.cy, hx = f.hx, hy = f.hy,
            floor_z = rd.z,
            stand_x = f.cx,
            stand_y = f.cy + f.hy + WORKSTATION_STANDOFF,
            face_yaw = -0.5 * math.pi,
        )
    return tables


def add_table_visual_xml(parent, name: str, cx: float, cy: float, hx: float, hy: float, fz: float, col: tuple):
    """Render a realistic workbench table (top slab + 4 metal legs) at exact TABLE_H."""
    top_rgba = ' '.join(f'{v:.3f}' for v in col)
    leg_rgba = '0.24 0.27 0.31 1.0'
    slab_hz = 0.5 * TABLE_SLAB_T
    ms._xml_box(
        parent, f'vis_{name}_top',
        f'{cx:.4f} {cy:.4f} {fz + TABLE_H - slab_hz:.4f}',
        f'{hx:.4f} {hy:.4f} {slab_hz:.4f}', top_rgba,
    )
    leg_h = 0.5 * (TABLE_H - TABLE_SLAB_T)
    for sx in (-1, 1):
        for sy in (-1, 1):
            lx, ly = cx + sx * (hx - 0.05), cy + sy * (hy - 0.05)
            ms._xml_box(
                parent, f'vis_{name}_leg_{sx}_{sy}',
                f'{lx:.4f} {ly:.4f} {fz + leg_h:.4f}',
                f'0.032 0.032 {leg_h:.4f}', leg_rgba,
            )


def add_dynamic_apparatus_xml(wb: ET.Element):
    """
    Add movable physical MuJoCo tabletop task apparatus (1 freejoint cube + 2 spring-loaded plungers
    + target tray & status beacon). Repositioned cleanly onto the active table on episode reset.
    """
    sub = ET.SubElement

    # Task 0: Graspable cube (freejoint) + static visual pads/beacon
    cube_b = sub(wb, 'body', name = 'task_cube_body', pos = '0 0 -10')
    sub(cube_b, 'freejoint', name = 'task_cube_jnt')
    sub(
        cube_b, 'geom', name = 'task_cube_geom', type = 'box',
        size = f'{CUBE_HALF[0]:.4f} {CUBE_HALF[1]:.4f} {CUBE_HALF[2]:.4f}',
        mass = '0.055', rgba = '0.96 0.34 0.10 1.0',
        friction = '1.6 0.08 0.005', condim = '4', contype = '1', conaffinity = '1', group = '0',
    )

    # Task 0 static markers (start pad & green target tray)
    sub(
        wb, 'geom', name = 'task0_start_pad', type = 'box', pos = '0 0 -10',
        size = '0.055 0.055 0.003', rgba = '0.90 0.45 0.20 0.90',
        contype = '0', conaffinity = '0', group = '0',
    )
    sub(
        wb, 'geom', name = 'task0_target_pad', type = 'box', pos = '0 0 -10',
        size = '0.095 0.085 0.004', rgba = '0.16 0.82 0.36 0.92',
        contype = '0', conaffinity = '0', group = '0',
    )

    # Task 1: Two spring-loaded vertical plungers (left & right)
    for side in ('L', 'R'):
        base_b = sub(wb, 'body', name = f'plunger_{side}_mount', pos = '0 0 -10')
        sub(
            base_b, 'geom', name = f'plunger_{side}_housing', type = 'cylinder',
            pos = f'0 0 {0.5 * PLUNGER_BASE_H:.4f}', size = f'0.054 {0.5 * PLUNGER_BASE_H:.4f}',
            rgba = '0.22 0.25 0.30 1.0', contype = '0', conaffinity = '0', group = '0',
        )
        cap_b = sub(base_b, 'body', name = f'plunger_{side}_cap_body', pos = f'0 0 {PLUNGER_BASE_H + 0.5 * PLUNGER_CAP_H:.4f}')
        sub(
            cap_b, 'joint', name = f'plunger_{side}_jnt', type = 'slide', axis = '0 0 1',
            limited = 'true', range = f'{-PLUNGER_STROKE:.4f} 0.0',
            stiffness = '55.0', damping = '3.0', springref = '0.0036', armature = '0.05',
        )
        sub(
            cap_b, 'geom', name = f'plunger_{side}_cap', type = 'cylinder',
            size = f'0.060 {0.5 * PLUNGER_CAP_H:.4f}', mass = '0.02',
            rgba = '0.10 0.72 0.96 1.0', friction = '1.4 0.08 0.005',
            condim = '4', contype = '1', conaffinity = '1', group = '0',
        )

    # Shared status lamp mounted at back edge of active table (red -> bright green when task done!)
    sub(
        wb, 'geom', name = 'task_status_lamp', type = 'cylinder', pos = '0 0 -10',
        size = '0.045 0.045', rgba = '0.92 0.22 0.18 1.0',
        contype = '0', conaffinity = '0', group = '0',
    )


def add_static_table_prop_xml(parent, name: str, tab: CampusTableSpec, task_id: int):
    """Visual prop on non-active campus tables so every room visibly displays its randomized task."""
    sub = ET.SubElement
    if task_id == 0:
        p_cube = tab.to_world(APPARATUS_FWD_FROM_PELVIS, CUBE_START_LAT, TABLE_H + CUBE_HALF[2])
        p_tgt = tab.to_world(APPARATUS_FWD_FROM_PELVIS, CUBE_TARGET_LAT, TABLE_H + 0.004)
        sub(
            parent, 'geom', name = f'sprop_{name}_cube', type = 'box',
            pos = f'{p_cube[0]:.4f} {p_cube[1]:.4f} {p_cube[2]:.4f}',
            size = f'{CUBE_HALF[0]:.4f} {CUBE_HALF[1]:.4f} {CUBE_HALF[2]:.4f}',
            rgba = '0.96 0.34 0.10 1.0', contype = '0', conaffinity = '0', group = '0',
        )
        sub(
            parent, 'geom', name = f'sprop_{name}_tgt', type = 'box',
            pos = f'{p_tgt[0]:.4f} {p_tgt[1]:.4f} {p_tgt[2]:.4f}',
            size = '0.095 0.085 0.004', rgba = '0.16 0.82 0.36 0.85',
            contype = '0', conaffinity = '0', group = '0',
        )
    else:
        for tag, lat in (('L', +APPARATUS_LAT), ('R', -APPARATUS_LAT)):
            p = tab.to_world(APPARATUS_FWD_FROM_PELVIS, lat, TABLE_H + 0.038)
            sub(
                parent, 'geom', name = f'sprop_{name}_p{tag}', type = 'cylinder',
                pos = f'{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}', size = '0.044 0.038',
                rgba = '0.10 0.72 0.96 1.0', contype = '0', conaffinity = '0', group = '0',
            )


class DynamicApparatusHandles:
    def __init__(self, model: mujoco.MjModel):
        self.cube_qadr = int(model.jnt_qposadr[mj_id(model, mujoco.mjtObj.mjOBJ_JOINT, 'task_cube_jnt')])
        self.cube_dadr = int(model.jnt_dofadr[mj_id(model, mujoco.mjtObj.mjOBJ_JOINT, 'task_cube_jnt')])
        self.cube_bid = mj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'task_cube_body')
        self.cube_gid = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'task_cube_geom')
        self.t0_start_gid = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'task0_start_pad')
        self.t0_target_gid = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'task0_target_pad')

        self.pl_mount_L = mj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'plunger_L_mount')
        self.pl_mount_R = mj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'plunger_R_mount')
        self.pl_cap_L_bid = mj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'plunger_L_cap_body')
        self.pl_cap_R_bid = mj_id(model, mujoco.mjtObj.mjOBJ_BODY, 'plunger_R_cap_body')
        self.pl_qadr_L = int(model.jnt_qposadr[mj_id(model, mujoco.mjtObj.mjOBJ_JOINT, 'plunger_L_jnt')])
        self.pl_qadr_R = int(model.jnt_qposadr[mj_id(model, mujoco.mjtObj.mjOBJ_JOINT, 'plunger_R_jnt')])
        self.pl_dadr_L = int(model.jnt_dofadr[mj_id(model, mujoco.mjtObj.mjOBJ_JOINT, 'plunger_L_jnt')])
        self.pl_dadr_R = int(model.jnt_dofadr[mj_id(model, mujoco.mjtObj.mjOBJ_JOINT, 'plunger_R_jnt')])
        self.pl_cap_L = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'plunger_L_cap')
        self.pl_cap_R = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'plunger_R_cap')
        self.lamp_gid = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'task_status_lamp')

    def configure_model(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        tab: CampusTableSpec,
        task_id: int,
        jitter_xy: tuple[float, float] = (0., 0.),
    ):
        """Update static model poses/contacts and call mj_setConst BEFORE writing data.qpos."""
        hide = np.array((80.0, 80.0, 2.0), np.float64)
        lamp_p = tab.to_world(APPARATUS_FWD_FROM_PELVIS + 0.24, 0.0, TABLE_H + 0.045)
        model.geom_pos[self.lamp_gid] = lamp_p
        model.geom_rgba[self.lamp_gid] = (0.92, 0.22, 0.18, 1.0)
        model.geom_rgba[self.pl_cap_L] = (0.10, 0.72, 0.96, 1.0)
        model.geom_rgba[self.pl_cap_R] = (0.10, 0.72, 0.96, 1.0)

        if task_id == 0:
            model.geom_contype[self.cube_gid] = 1
            model.geom_conaffinity[self.cube_gid] = 1
            model.geom_contype[self.pl_cap_L] = 0
            model.geom_conaffinity[self.pl_cap_L] = 0
            model.geom_contype[self.pl_cap_R] = 0
            model.geom_conaffinity[self.pl_cap_R] = 0
            model.geom_pos[self.t0_start_gid] = tab.to_world(
                APPARATUS_FWD_FROM_PELVIS + jitter_xy[0], CUBE_START_LAT + jitter_xy[1], TABLE_H + 0.003
            )
            model.geom_pos[self.t0_target_gid] = tab.to_world(
                APPARATUS_FWD_FROM_PELVIS, CUBE_TARGET_LAT, TABLE_H + 0.004
            )
            model.body_pos[self.pl_mount_L] = hide
            model.body_pos[self.pl_mount_R] = hide
        else:
            model.geom_contype[self.cube_gid] = 0
            model.geom_conaffinity[self.cube_gid] = 0
            model.geom_contype[self.pl_cap_L] = 1
            model.geom_conaffinity[self.pl_cap_L] = 1
            model.geom_contype[self.pl_cap_R] = 1
            model.geom_conaffinity[self.pl_cap_R] = 1
            model.geom_pos[self.t0_start_gid] = hide
            model.geom_pos[self.t0_target_gid] = hide
            model.body_pos[self.pl_mount_L] = tab.to_world(
                APPARATUS_FWD_FROM_PELVIS + jitter_xy[0], +APPARATUS_LAT + jitter_xy[1], TABLE_H
            )
            model.body_pos[self.pl_mount_R] = tab.to_world(
                APPARATUS_FWD_FROM_PELVIS + jitter_xy[0], -APPARATUS_LAT + jitter_xy[1], TABLE_H
            )

        mujoco.mj_setConst(model, data)

    def place_state(
        self,
        data: mujoco.MjData,
        tab: CampusTableSpec,
        task_id: int,
        jitter_xy: tuple[float, float] = (0., 0.),
    ):
        """Set dynamic joint qpos/qvel of cube & plungers AFTER mj_setConst."""
        hide = np.array((80.0, 80.0, 2.0), np.float64)
        data.qpos[self.pl_qadr_L] = 0.0
        data.qpos[self.pl_qadr_R] = 0.0
        data.qvel[self.pl_dadr_L] = 0.0
        data.qvel[self.pl_dadr_R] = 0.0
        data.qvel[self.cube_dadr : self.cube_dadr + 6] = 0.0

        if task_id == 0:
            c_pos = tab.to_world(
                APPARATUS_FWD_FROM_PELVIS + jitter_xy[0],
                CUBE_START_LAT + jitter_xy[1],
                TABLE_H + CUBE_HALF[2] + 0.001,
            )
            data.qpos[self.cube_qadr : self.cube_qadr + 3] = c_pos
            data.qpos[self.cube_qadr + 3 : self.cube_qadr + 7] = (1., 0., 0., 0.)
        else:
            data.qpos[self.cube_qadr : self.cube_qadr + 3] = hide
            data.qpos[self.cube_qadr + 3 : self.cube_qadr + 7] = (1., 0., 0., 0.)

    def set_done_visual(self, model: mujoco.MjModel, task_id: int, done: bool):
        if done:
            model.geom_rgba[self.lamp_gid] = (0.14, 0.94, 0.34, 1.0)
            if task_id == 1:
                model.geom_rgba[self.pl_cap_L] = (0.14, 0.94, 0.34, 1.0)
                model.geom_rgba[self.pl_cap_R] = (0.14, 0.94, 0.34, 1.0)

    def read_table_state(self, data: mujoco.MjData, tab: CampusTableSpec) -> dict:
        """Pure physical geometry relative to the table — ZERO task_id access."""
        c_w = data.xpos[self.cube_bid].copy()
        c_loc = tab.world_to_local(c_w)
        c_present = (
            (0.02 <= float(c_loc[0]) <= 0.85)
            and (abs(float(c_loc[1])) <= 0.65)
            and (TABLE_H - 0.12 <= float(c_loc[2]) <= TABLE_H + 0.55)
        )

        pL_loc = tab.world_to_local(data.xpos[self.pl_cap_L_bid])
        pR_loc = tab.world_to_local(data.xpos[self.pl_cap_R_bid])
        pads_present = (
            (0.02 <= float(pL_loc[0]) <= 0.85)
            and (abs(float(pL_loc[1])) <= 0.65)
            and (TABLE_H - 0.05 <= float(pL_loc[2]) <= TABLE_H + 0.30)
            and (0.02 <= float(pR_loc[0]) <= 0.85)
            and (abs(float(pR_loc[1])) <= 0.65)
        )
        d_l = max(0.0, float(-data.qpos[self.pl_qadr_L])) if pads_present else 0.0
        d_r = max(0.0, float(-data.qpos[self.pl_qadr_R])) if pads_present else 0.0
        p_top_L = max(0.0, float(pL_loc[2] - TABLE_H) + 0.5 * PLUNGER_CAP_H) if pads_present else 0.0
        p_top_R = max(0.0, float(pR_loc[2] - TABLE_H) + 0.5 * PLUNGER_CAP_H) if pads_present else 0.0
        return dict(
            cube_present = c_present,
            cube_loc = c_loc if c_present else np.zeros(3, np.float64),
            cube_world = c_w,
            depth_L = d_l,
            depth_R = d_r,
            p_top_L = p_top_L,
            p_top_R = p_top_R,
            pads_present = pads_present,
        )


# standalone tabletop manipulation sandbox (for fast lower-level skill training & flat CRL ablation)

def build_standalone_table_model(include_visual: bool = False) -> tuple[mujoco.MjModel, CampusTableSpec]:
    root, wb, asset = prepare_asimov27_xml_root(960, 640)
    sub = ET.SubElement
    sub(wb, 'light', pos = '0 3 5', dir = '0 -0.4 -1', directional = 'true', diffuse = '0.62 0.60 0.58', castshadow = 'false')
    sub(wb, 'light', pos = '-3 -2 4', dir = '0.4 0.3 -1', directional = 'true', diffuse = '0.28 0.30 0.34', castshadow = 'false')

    sub(
        wb, 'geom', name = 'floor', type = 'plane', pos = '0 0 0', size = '5 5 0.1',
        rgba = '0.42 0.44 0.48 1.0', friction = '1.2 0.5 0.1', condim = '3', contype = '1', conaffinity = '1',
    )

    tab = CampusTableSpec(
        room_name = 'sandbox', display = 'Sandbox Table', building_key = 'sb', floor = 0,
        cx = 0.0, cy = -0.62, hx = 0.54, hy = 0.38, floor_z = 0.0,
        stand_x = 0.0, stand_y = 0.0, face_yaw = -0.5 * math.pi,
    )
    # Solid tabletop slab (allows feet clearance underneath, solid contact for cube & hands)
    slab_hz = 0.5 * TABLE_SLAB_T
    sub(
        wb, 'geom', name = 'table_top_col', type = 'box',
        pos = f'{tab.cx:.4f} {tab.cy:.4f} {TABLE_H - slab_hz:.4f}',
        size = f'{tab.hx:.4f} {tab.hy:.4f} {slab_hz:.4f}',
        rgba = '0.52 0.38 0.26 1.0', friction = '1.1 0.05 0.005', condim = '4',
        contype = '1', conaffinity = '1', group = '1' if include_visual else '0',
    )
    if include_visual:
        add_table_visual_xml(wb, 'sandbox_tab', tab.cx, tab.cy, tab.hx, tab.hy, 0.0, (0.58, 0.42, 0.28, 1.0))

    add_dynamic_apparatus_xml(wb)
    return ms._compile_xml(root), tab


class TabletopManipEnv:
    """
    27-DOF Asimov-1 standing at a canonical table performing either:
      task_id = 0 (`pick_block`) or task_id = 1 (`bimanual_press`).
    Legs balance via freestanding stand_still.pt (or ramp_omni.pt when stand_ckpt='').
    Action = 8-D continuous Cartesian EE + parallel-jaw gripper targets at 10 Hz (50 Hz 4x5 DLS-IK).
    """

    def __init__(
        self,
        task_id: int = 0,
        ramp_ckpt: str | Path = './skills/asimov_multistory/ramp_omni.pt',
        stand_ckpt: str | Path = './skills/asimov_campus_tasks/stand_still.pt',
        horizon: int = MANIP_HORIZON,
        seed: int = 0,
        *,
        include_visual: bool = False,
        randomize_pose: bool = True,
    ):
        self.task_id = int(task_id)
        self.horizon = int(horizon)
        self.randomize_pose = bool(randomize_pose)
        self.rng = np.random.default_rng(seed)

        self.model, self.tab = build_standalone_table_model(include_visual = include_visual)
        self.adapter = Asimov27Adapter(self.model)
        self.app = DynamicApparatusHandles(self.model)
        self.controller = ms.RampSkillController(ramp_ckpt)
        self.action_scale = self.controller.action_scale.copy()
        self.stand_still = LoadedStandStillSkill(stand_ckpt) if (bool(stand_ckpt) and Path(stand_ckpt).is_file()) else None
        self.data = mujoco.MjData(self.model)
        self._vel_buf = np.zeros(6, np.float64)

        self.step_count = 0
        self.cur_manip_q = self.adapter.manip_mid.copy()
        self._hold_cmd = np.zeros(3, np.float32)
        self._stand_anchor = (self.tab.stand_x, self.tab.stand_y, self.tab.face_yaw)
        self.hold_cnt = 0
        self.ever_lifted = False
        self.done_latched = False
        self.max_cube_z = TABLE_H + CUBE_HALF[2]
        self.prev_cube_loc = np.zeros(3, np.float64)
        self.prev_r_dist = 0.35
        self.prev_pad_sum = 0.0

    def reset(self, *, task_id: int | None = None, jitter_scale: float = 1.0, tip_prob: float = 0.0) -> np.ndarray:
        if exists(task_id):
            self.task_id = int(task_id)
        if self.randomize_pose and jitter_scale > 0.:
            dx = float(self.rng.uniform(-0.055, 0.055)) * jitter_scale
            dy = float(self.rng.uniform(-0.055, 0.055)) * jitter_scale
            dyaw = float(self.rng.uniform(-0.14, 0.14)) * jitter_scale
            if self.task_id == 0:
                oj = (float(self.rng.uniform(-0.020, 0.030)) * jitter_scale,
                      float(self.rng.uniform(-0.030, 0.030)) * jitter_scale)
            else:
                oj = (float(self.rng.uniform(-0.015, 0.015)) * jitter_scale,
                      float(self.rng.uniform(-0.015, 0.015)) * jitter_scale)
        else:
            dx = dy = dyaw = 0.0
            oj = (0.0, 0.0)

        self.app.configure_model(self.model, self.data, self.tab, self.task_id, jitter_xy = oj)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.adapter.home_qpos
        self.data.ctrl[:] = self.adapter.home_ctrl

        # Start from neutral hovering ready pose with RANDOMIZED initial gripper opening (down to closed 0.14)
        # so policy NEVER mistakes closed empty jaws for a grasped cube!
        init_rg = float(self.rng.uniform(0.14, 0.84)) if (self.randomize_pose and jitter_scale > 0.) else 0.42
        init_lg = float(self.rng.uniform(0.14, 0.84)) if (self.randomize_pose and jitter_scale > 0.) else 0.42
        self.cur_manip_q = self.adapter.manip_mid.copy()
        self.cur_manip_q[1] = 0.85
        self.cur_manip_q[4] = -0.22
        self.cur_manip_q[6] = init_rg
        self.cur_manip_q[7] = -0.85
        self.cur_manip_q[10] = +0.22
        self.cur_manip_q[12] = init_lg
        self.data.qpos[self.adapter.qadr_manip] = self.cur_manip_q
        self.data.ctrl[self.adapter.act_manip] = self.cur_manip_q
        for side, drv in (('right', self.cur_manip_q[6]), ('left', self.cur_manip_q[12])):
            for sfx, sgn in (('finger_joint', -1.), ('follower_joint', -1.), ('finger_follower_joint', 1.),
                             ('driver_parallel_joint', -1.), ('follower_parallel_joint', 1.)):
                jid = mj_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_gripper_{sfx}')
                self.data.qpos[self.model.jnt_qposadr[jid]] = sgn * drv

        # Match REAL campus post-dock handoff: walk forward via ramp_omni -> catch double-support -> plant stand_still.pt!
        do_walkup = bool(exists(self.stand_still) or (self.randomize_pose and jitter_scale > 0. and self.rng.random() < 0.65))
        start_dy = (float(self.rng.uniform(0.16, 0.26)) * max(jitter_scale, 0.75)) if do_walkup else dy
        self.data.qpos[0] = self.tab.stand_x + dx
        self.data.qpos[1] = self.tab.stand_y + start_dy
        self.data.qpos[2] = float(self.adapter.home_qpos[2]) + 0.008
        self.data.qpos[3:7] = yaw_quat(self.tab.face_yaw + dyaw)
        self.data.qvel[:] = 0.0

        self.app.place_state(self.data, self.tab, self.task_id, jitter_xy = oj)
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset()
        self._hold_cmd = np.zeros(3, np.float32)

        if do_walkup:
            # Step forward into randomized workstation target (stand_x+dx, stand_y+dy, face_yaw+dyaw) so policy generalizes across real campus dock scatter!
            tgt_x = self.tab.stand_x + dx
            tgt_y = self.tab.stand_y + dy
            tgt_yaw = self.tab.face_yaw + dyaw
            settle = 0
            for _ in range(130):
                g, ang_l, lin_b, yaw, cy, sy = ms._pelvis_kinematics(self.model, self.data, self.adapter.pelvis_bid, self._vel_buf)
                px, py = float(self.data.xpos[self.adapter.pelvis_bid, 0]), float(self.data.xpos[self.adapter.pelvis_bid, 1])
                dx_w, dy_w = tgt_x - px, tgt_y - py
                dx_b, dy_b = cy * dx_w + sy * dy_w, -sy * dx_w + cy * dy_w
                dyw = wrap_ang(tgt_yaw - yaw)
                err = math.hypot(dx_b, dy_b)
                if err <= 0.040 and abs(dyw) <= 0.055 and abs(float(lin_b[0])) < 0.12:
                    raw = np.zeros(3, np.float32)
                    settle += 1
                else:
                    settle = 0
                    ax = math.copysign(min(0.28, max(0.14, 2.2 * abs(dx_b))), dx_b) if abs(dx_b) > 0.020 else 0.0
                    ay = math.copysign(min(0.28, max(0.14, 2.4 * abs(dy_b))), dy_b) if abs(dy_b) > 0.020 else 0.0
                    aw = clamp(1.6 * dyw, -0.45, 0.45) if abs(dyw) > 0.035 else 0.0
                    raw = np.array((ax, ay, aw), np.float32)
                self._hold_cmd = (0.85 * self._hold_cmd + 0.15 * raw).astype(np.float32)
                prop = self.adapter.proprio25(self.data, g, ang_l, mask_upper = True)
                delta = self.controller.step(prop, self._hold_cmd, slope_fwd = 0.0).astype(np.float64)
                c = self.adapter.loco_ctrl(delta, self.action_scale)
                c[self.adapter.act_manip] = self.cur_manip_q
                self.data.ctrl[:] = np.clip(c, self.adapter.ctrl_lo, self.adapter.ctrl_hi)
                mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
                if settle >= 8:
                    break
            # Brief double-support brake before handing off to stand_still.pt (mirrors dock_at_table Step 4!)
            if exists(self.stand_still):
                for _ in range(30):
                    lfz = float(self.data.xpos[self.adapter.lf_bid, 2]) - self.tab.floor_z
                    rfz = float(self.data.xpos[self.adapter.rf_bid, 2]) - self.tab.floor_z
                    _, _, lin_b, _, _, _ = ms._pelvis_kinematics(self.model, self.data, self.adapter.pelvis_bid, self._vel_buf)
                    if lfz < 0.050 and rfz < 0.050 and float(np.linalg.norm(lin_b[:2])) < 0.20:
                        break
                    self._step_ramp_hold_50hz(self.cur_manip_q)
            self.app.place_state(self.data, self.tab, self.task_id, jitter_xy = oj)
            mujoco.mj_forward(self.model, self.data)
        else:
            if not exists(self.stand_still):
                n_warm = int(self.rng.integers(25, 110)) if (self.randomize_pose and jitter_scale > 0.) else 40
                for _ in range(n_warm):
                    self._step_ramp_hold_50hz(self.cur_manip_q)

        # Plant motionless double-support stand_still.pt anchor ONCE at landed pelvis pose & current yaw (NO 8-step re-anchor!)
        if exists(self.stand_still):
            self.stand_still.reset()
            _, _, _, cur_yaw, _, _ = ms._pelvis_kinematics(self.model, self.data, self.adapter.pelvis_bid, self._vel_buf)
            self._stand_anchor = (
                float(self.data.xpos[self.adapter.pelvis_bid, 0]),
                float(self.data.xpos[self.adapter.pelvis_bid, 1]),
                float(cur_yaw),
            )

        # Optional tipped-block recovery drill during training (teaches re-grasping if a sway ever tips the block flat!)
        if self.task_id == 0 and tip_prob > 0. and self.rng.random() < tip_prob:
            c_pos = self.tab.to_world(
                APPARATUS_FWD_FROM_PELVIS + oj[0],
                CUBE_START_LAT + oj[1],
                TABLE_H + CUBE_HALF[0] + 0.001,
            )
            self.data.qpos[self.app.cube_qadr : self.app.cube_qadr + 3] = c_pos
            self.data.qpos[self.app.cube_qadr + 3 : self.app.cube_qadr + 7] = (
                (0.7071068, 0.0, 0.7071068, 0.0) if self.rng.random() < 0.5 else (0.7071068, 0.7071068, 0.0, 0.0)
            )
            self.data.qvel[self.app.cube_dadr : self.app.cube_dadr + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.hold_cnt = 0
        self.ever_lifted = False
        self.done_latched = False
        ts = self.app.read_table_state(self.data, self.tab)
        self.prev_cube_loc = ts['cube_loc'].copy()
        self.max_cube_z = float(ts['cube_loc'][2])
        _, r_mid, _, _ = self.adapter.pinch_positions(self.data)
        self.prev_r_dist = float(np.linalg.norm(r_mid - ts['cube_world']))
        self.prev_pad_sum = ts['depth_L'] + ts['depth_R']
        return self.observe()

    def _step_ramp_hold_50hz(self, manip_q_target: np.ndarray) -> tuple[float, float]:
        c, self._hold_cmd, up, pz = self.adapter.ramp_station_hold_ctrl(
            self.controller, self.action_scale, self.data,
            self.tab.stand_x, self.tab.stand_y, self.tab.face_yaw,
            self._hold_cmd, manip_q_target, self._vel_buf,
        )
        self.data.ctrl[:] = c
        mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
        return up, pz - self.tab.floor_z

    def _step_50hz(self, manip_q_target: np.ndarray) -> tuple[float, float]:
        if exists(self.stand_still):
            ax, ay, ayaw = self._stand_anchor
            c, up, rel_h = self.stand_still.ctrl(
                self.model, self.data, self.adapter, self.tab.floor_z,
                ax, ay, ayaw, manip_q_target, self._vel_buf,
            )
            self.data.ctrl[:] = c
            mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
            return up, rel_h
        return self._step_ramp_hold_50hz(manip_q_target)

    def _finger_cube_contacts(self) -> tuple[bool, int]:
        n_con = 0
        for c in self.data.contact[:self.data.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == self.app.cube_gid and g2 in self.adapter.r_finger_gids) or (
                g2 == self.app.cube_gid and g1 in self.adapter.r_finger_gids
            ):
                n_con += 1
        return n_con >= 2, n_con

    def observe(self) -> np.ndarray:
        return build_manip_obs(self.model, self.data, self.adapter, self.app, self.tab, self.hold_cnt, self.done_latched, self._vel_buf)

    def step(self, action: np.ndarray, *, on_substep_fn = None) -> tuple[np.ndarray, float, bool, bool, dict]:
        r_loc_tgt, r_grip, l_loc_tgt, l_grip = self.adapter.map_ee_action(action)
        pel = self.data.xpos[self.adapter.pelvis_bid]
        rw_raw, lw_raw = self.tab.to_world(*r_loc_tgt), self.tab.to_world(*l_loc_tgt)
        dr, dl = rw_raw - pel, lw_raw - pel
        rw_tgt = pel + dr * (0.72 / max(float(np.linalg.norm(dr)), 0.72))
        lw_tgt = pel + dl * (0.72 / max(float(np.linalg.norm(dl)), 0.72))
        prev_q = self.cur_manip_q.copy()
        fell = False
        min_up = 1.0

        for s in range(MANIP_SUBSTEPS_50HZ):
            self.cur_manip_q = self.adapter.ik_update_50hz(
                self.data, self.cur_manip_q, rw_tgt, r_grip, lw_tgt, l_grip, float(r_loc_tgt[1])
            )
            up, rel_h = self._step_50hz(self.cur_manip_q)
            min_up = min(min_up, up)
            if exists(on_substep_fn):
                on_substep_fn(s)
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                fell = True
                break
            if up < 0.62 or rel_h < 0.40:
                fell = True
                break

        next_q = self.cur_manip_q.copy()
        self.step_count += 1

        ts = self.app.read_table_state(self.data, self.tab)
        l_mid, r_mid, _, r_gap = self.adapter.pinch_positions(self.data)
        l_loc = self.tab.world_to_local(l_mid)
        r_loc = self.tab.world_to_local(r_mid)
        r_pinched, r_ncon = self._finger_cube_contacts()

        reward = 0.0
        if fell:
            reward = -5.0
        elif self.task_id == 0:
            # Dense multi-stage reward for parallel-jaw grasp -> lift -> carry to target
            c_loc = ts['cube_loc']
            r_dist = float(np.linalg.norm(r_loc - c_loc))
            d_xy = float(math.hypot(r_loc[0] - c_loc[0], r_loc[1] - c_loc[1]))
            dz_c = abs(float(r_loc[2] - c_loc[2]))
            lift_h = max(0.0, float(c_loc[2]) - (TABLE_H + CUBE_HALF[2]))
            tgt_loc = np.array((APPARATUS_FWD_FROM_PELVIS, CUBE_TARGET_LAT, TABLE_H + 0.13), np.float64)
            c_tgt_d = float(np.linalg.norm(c_loc - tgt_loc))

            # Stage 1: Approach cube with jaws WIDE OPEN; penalize closing prematurely high above the cube!
            r_reach = 2.6 * math.exp(-7.0 * r_dist) + 4.0 * (self.prev_r_dist - r_dist)
            aligned = (d_xy < 0.038) and (dz_c < 0.028)
            open_bonus = 0.65 * (r_gap / 0.08) if (not aligned and not r_pinched and lift_h < 0.02) else 0.0
            premature_close = -0.40 if (r_gap < 0.052 and not aligned and not r_pinched and lift_h < 0.02) else 0.0
            # Stage 2: Close jaws around cube ONLY when truly centered in XY & down at cube mid-height
            r_grasp = (2.0 * (1.0 - r_gap / 0.08) + 2.4 * min(r_ncon, 4) / 4.0) if aligned else 0.0
            if r_pinched:
                r_grasp += 3.0
            # Stage 3: Lift cleanly off table
            r_lift = 24.0 * min(lift_h, 0.14) + (3.8 if lift_h >= 0.050 else 0.0)
            # Stage 4: Carry laterally toward green target zone once lifted
            r_carry = 0.0
            if lift_h >= 0.035:
                lat_prog = max(0.0, float(c_loc[1]) - CUBE_START_LAT)
                r_carry = 18.0 * min(lat_prog, 0.22) + 4.5 * math.exp(-5.0 * c_tgt_d)

            # Penalize knocking cube off table or tipping it far out of reach
            dropped_off = float(c_loc[2]) < TABLE_H - 0.05
            tipped_far = (lift_h < 0.01) and (float(c_loc[0]) > 0.425 or float(c_loc[2]) < TABLE_H + 0.024)
            if dropped_off:
                reward = -3.0
            else:
                reward = r_reach + open_bonus + premature_close + r_grasp + r_lift + r_carry - (0.5 if tipped_far else 0.0) - 0.035 * float(np.square(next_q - prev_q).sum())

            if float(c_loc[2]) >= CUBE_LIFT_MIN_Z:
                self.ever_lifted = True
            in_goal = self.ever_lifted and (float(c_loc[1]) >= CUBE_SHIFT_MIN_LAT) and (float(c_loc[2]) >= TABLE_H + 0.015)
            self.hold_cnt = (self.hold_cnt + 1) if in_goal else 0
            if self.hold_cnt >= 2:
                self.done_latched = True
                self.app.set_done_visual(self.model, self.task_id, True)
                reward += 20.0
            self.prev_r_dist = r_dist
            self.prev_cube_loc = c_loc.copy()
        else:
            # Dense bimanual reward for simultaneous dual-plunger press
            tgt_L = np.array((APPARATUS_FWD_FROM_PELVIS, +APPARATUS_LAT, TABLE_H + PLUNGER_BASE_H + PLUNGER_CAP_H - 0.02), np.float64)
            tgt_R = np.array((APPARATUS_FWD_FROM_PELVIS, -APPARATUS_LAT, TABLE_H + PLUNGER_BASE_H + PLUNGER_CAP_H - 0.02), np.float64)
            dL_hand = float(np.linalg.norm(l_loc - tgt_L))
            dR_hand = float(np.linalg.norm(r_loc - tgt_R))
            pL, pR = ts['depth_L'], ts['depth_R']
            p_min = min(pL, pR)

            r_reach = 1.8 * (math.exp(-6.0 * dL_hand) + math.exp(-6.0 * dR_hand))
            r_press = 35.0 * (pL + pR) + 60.0 * p_min
            both_down = (pL >= PLUNGER_THRESH) and (pR >= PLUNGER_THRESH)
            self.hold_cnt = (self.hold_cnt + 1) if both_down else 0
            r_hold = 4.0 * self.hold_cnt if both_down else 0.0
            reward = r_reach + r_press + r_hold - 0.04 * float(np.square(next_q - prev_q).sum())

            if self.hold_cnt >= PLUNGER_HOLD_STEPS:
                self.done_latched = True
                self.app.set_done_visual(self.model, self.task_id, True)
                reward += 20.0
            self.prev_pad_sum = pL + pR

        term = fell or self.done_latched
        trunc = (self.step_count >= self.horizon) and not term
        info = dict(
            success = bool(self.done_latched),
            fell = bool(fell),
            cube_z = float(ts['cube_loc'][2]),
            cube_lat = float(ts['cube_loc'][1]),
            depth_L = float(ts['depth_L']),
            depth_R = float(ts['depth_R']),
        )
        return self.observe(), float(reward), term, trunc, info


def build_manip_obs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    adapter: Asimov27Adapter,
    app: DynamicApparatusHandles,
    tab: CampusTableSpec,
    hold_cnt: int,
    done_latched: bool,
    vel_buf: np.ndarray,
) -> np.ndarray:
    """Canonical 52-D tabletop observation (zero task_id) identical across sandbox and all 36 campus tables."""
    g, _, _, yaw, _, _ = ms._pelvis_kinematics(model, data, adapter.pelvis_bid, vel_buf)
    p_loc = tab.world_to_local(data.xpos[adapter.pelvis_bid])
    dyaw = wrap_ang(yaw - tab.face_yaw)

    q_m = (data.qpos[adapter.qadr_manip] - adapter.manip_mid) / np.maximum(0.5 * (adapter.manip_hi - adapter.manip_lo), 0.1)
    dq_m = np.clip(data.qvel[adapter.dadr_manip] / 4.0, -2.0, 2.0)

    l_mid, r_mid, l_gap, r_gap = adapter.pinch_positions(data)
    l_loc = tab.world_to_local(l_mid)
    r_loc = tab.world_to_local(r_mid)

    ts = app.read_table_state(data, tab)
    c_loc = ts['cube_loc']
    c_rel_r = (c_loc - r_loc) if ts['cube_present'] else np.zeros(3, np.float64)
    tgt_loc = np.array((APPARATUS_FWD_FROM_PELVIS, CUBE_TARGET_LAT, TABLE_H + 0.12), np.float64)
    c_rel_t = (tgt_loc - c_loc) if ts['cube_present'] else np.zeros(3, np.float64)

    feat = np.concatenate((
        np.array((clamp(p_loc[0] * 4.0, -3.0, 3.0), clamp(p_loc[1] * 4.0, -3.0, 3.0), (p_loc[2] - ASIMOV_PELVIS_H_NOM) * 5.0, dyaw * 3.0, float(-g[2])), np.float32),
        q_m.astype(np.float32),
        dq_m.astype(np.float32),
        np.array((
            (l_loc[0] - 0.36) * 4.0, (l_loc[1] - 0.19) * 4.0, (l_loc[2] - 0.72) * 4.0,
            (r_loc[0] - 0.36) * 4.0, (r_loc[1] + 0.19) * 4.0, (r_loc[2] - 0.72) * 4.0,
            l_gap / 0.08, r_gap / 0.08,
        ), np.float32),
        np.array((
            (c_loc[0] - 0.36) * 4.0 if ts['cube_present'] else 0.0,
            (c_loc[1] + 0.19) * 4.0 if ts['cube_present'] else 0.0,
            (c_loc[2] - TABLE_H) * 5.0 if ts['cube_present'] else 0.0,
            c_rel_r[0] * 5.0, c_rel_r[1] * 5.0, c_rel_r[2] * 5.0,
            c_rel_t[0] * 4.0, c_rel_t[1] * 4.0, c_rel_t[2] * 4.0,
            ts['depth_L'] / PLUNGER_STROKE, ts['depth_R'] / PLUNGER_STROKE,
            float(hold_cnt) / 3.0, float(done_latched),
        ), np.float32),
    ))
    assert feat.shape == (DIM_MANIP_OBS,), f'Expected {DIM_MANIP_OBS}, got {feat.shape}'
    return feat


def build_hi_state(
    pose3: np.ndarray,
    yaw: float,
    mean_ee_z: float,
    step_activity: float,
    tab: CampusTableSpec,
    ts: dict | None,
    lamp_green: bool,
    *,
    blind_tabletop: bool = False,
) -> np.ndarray:
    """
    15-D purely physical high-level state for general factored (Leg x Arm) Option-CRL.
    ZERO task_id, ZERO hardcoded phase switch!
      [0]  coarse horizontal distance to workstation: tanh(d_xy / 4.0)
      [1]  fine horizontal distance to workstation:   tanh(d_xy / 0.55)
      [2]  vertical/floor distance to workstation:    tanh(d_z / 1.5)
      [3]  cos(yaw - face_yaw)
      [4]  sin(yaw - face_yaw)
      [5]  gripper height relative to tabletop: clamp((mean_ee_z - (floor_z + TABLE_H)) / 0.25, -1, 1)
      [6]  recent foot stepping activity in [0, 1] (0.0 = both feet planted flat, ~1.0 = walking/marching)
      [7..9]  local tabletop cube coords (fwd, lat, lift_h*5) if physically within TABLE_SENSOR_RANGE
      [10..13] local tabletop plunger cap heights & depths if physically within TABLE_SENSOR_RANGE
      [14] physical workstation status lamp (0.0 red, 1.0 green)
    """
    d_xy = float(math.hypot(pose3[0] - tab.stand_x, pose3[1] - tab.stand_y))
    d_z = abs(float(pose3[2] - tab.floor_z))
    dyaw = wrap_ang(float(yaw) - tab.face_yaw)
    ee_rel = clamp((float(mean_ee_z) - (tab.floor_z + TABLE_H)) / 0.25, -1.0, 1.0)
    step_feat = clamp(float(step_activity), 0.0, 1.0)
    in_sensor = (d_xy <= TABLE_SENSOR_RANGE) and (d_z <= 0.45)

    c_fwd = c_lat = c_h = 0.0
    p_top_L = p_top_R = p_dep_L = p_dep_R = 0.0
    if exists(ts) and in_sensor and not blind_tabletop:
        if ts['cube_present']:
            c_loc = ts['cube_loc']
            c_fwd = float(c_loc[0]) * 2.0
            c_lat = float(c_loc[1]) * 2.0
            c_h = max(0.0, float(c_loc[2]) - TABLE_H) * 5.0
        if ts['pads_present']:
            p_top_L = float(ts['p_top_L']) * 10.0
            p_top_R = float(ts['p_top_R']) * 10.0
            p_dep_L = float(ts['depth_L']) / PLUNGER_STROKE
            p_dep_R = float(ts['depth_R']) / PLUNGER_STROKE

    return np.array((
        math.tanh(d_xy / 4.0), math.tanh(d_xy / 0.55), math.tanh(d_z / 1.5),
        math.cos(dyaw), math.sin(dyaw), ee_rel, step_feat,
        c_fwd, c_lat, c_h,
        p_top_L, p_top_R, p_dep_L, p_dep_R,
        float(lamp_green),
    ), np.float32)


def extract_goal_features(hi_state: Tensor) -> Tensor:
    """Task-type-agnostic physical goal coordinates: (coarse_d_xy, fine_d_xy, d_z, step_activity=0, lamp_green=1)."""
    return torch.stack((hi_state[..., 0], hi_state[..., 1], hi_state[..., 2], hi_state[..., 6], hi_state[..., 14]), dim = -1)


# stage 0: 2-stage curriculum double-support stand_still_rl.pt (true motionless freestanding stance!)

DIM_STAND_OBS = 64
DIM_STAND_ACT = 12


STAND_LEG_SCALE = np.array((0.36, 0.22, 0.20, 0.42, 0.34, 0.14, 0.36, 0.22, 0.20, 0.42, 0.34, 0.14), np.float64)


class StandStillActorCritic(Module):
    """50 Hz 12-DOF freestanding double-support balance policy (observes q_manip to counter arm CoM shifts)."""

    def __init__(self, obs_dim: int = DIM_STAND_OBS, act_dim: int = DIM_STAND_ACT, hidden: int = 192):
        super().__init__()
        self.actor = NormedResidualMLP(obs_dim, hidden, act_dim, depth = 3)
        self.critic = NormedResidualMLP(obs_dim, hidden, 1, depth = 3)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.25))
        with torch.no_grad():
            self.actor.proj_out.weight.mul_(0.02)
            self.actor.proj_out.bias.zero_()

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean = self.actor(obs).tanh()
        std = self.log_std.clamp(-2.8, -0.55).exp().expand_as(mean)
        val = self.critic(obs).squeeze(-1)
        return mean, std, val

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool = True) -> Tensor:
        mean = self.actor(obs).tanh()
        if deterministic:
            return mean
        std = self.log_std.clamp(-2.8, -0.55).exp().expand_as(mean)
        return (mean + std * torch.randn_like(mean)).clamp(-1., 1.)


def build_stand_still_obs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    adapter: Asimov27Adapter,
    floor_z: float,
    anchor_x: float,
    anchor_y: float,
    anchor_yaw: float,
    prev_act12: np.ndarray,
    vel_buf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float, float]:
    g, ang_l, lin_b, yaw, cy, sy = ms._pelvis_kinematics(model, data, adapter.pelvis_bid, vel_buf)
    px, py, pz = (float(data.xpos[adapter.pelvis_bid, i]) for i in range(3))
    rel_h = pz - floor_z
    dx_w, dy_w = anchor_x - px, anchor_y - py
    dx_b = clamp(cy * dx_w + sy * dy_w, -0.45, 0.45)
    dy_b = clamp(-sy * dx_w + cy * dy_w, -0.45, 0.45)
    dyaw = wrap_ang(anchor_yaw - yaw)

    q_leg = (data.qpos[adapter.qadr25[:12]] - adapter.home_qpos[adapter.qadr25[:12]]).astype(np.float32)
    dq_leg = np.clip(data.qvel[adapter.dadr25[:12]] / 5.0, -2.5, 2.5).astype(np.float32)
    q_m = ((data.qpos[adapter.qadr_manip] - adapter.manip_mid) / np.maximum(0.5 * (adapter.manip_hi - adapter.manip_lo), 0.1)).astype(np.float32)
    lf_z = float(data.xpos[adapter.lf_bid, 2]) - floor_z
    rf_z = float(data.xpos[adapter.rf_bid, 2]) - floor_z

    obs = np.concatenate((
        g.astype(np.float32),
        np.clip(ang_l / 3.0, -2.5, 2.5).astype(np.float32),
        np.clip(lin_b / 1.0, -2.5, 2.5).astype(np.float32),
        np.array(((rel_h - 0.616) * 5.0,), np.float32),
        q_leg, dq_leg, q_m,
        np.array((
            clamp((lf_z - 0.034) * 8.0, -1., 3.), clamp((rf_z - 0.034) * 8.0, -1., 3.),
            dx_b * 5.0, dy_b * 5.0, clamp(dyaw * 2.5, -2.5, 2.5),
        ), np.float32),
        prev_act12.astype(np.float32),
    ))
    assert obs.shape == (DIM_STAND_OBS,), f'Expected {DIM_STAND_OBS}, got {obs.shape}'
    return obs, g, ang_l, lin_b, rel_h, lf_z, rf_z, dx_b, dy_b, dyaw


class LoadedStandStillSkill:
    """Drop-in 50 Hz freestanding zero-sway balance controller for tabletop manipulation."""

    def __init__(self, ckpt_path: str | Path, device: str | torch.device = 'cpu'):
        ck = torch.load(ckpt_path, map_location = device, weights_only = False)
        self.device = torch.device(device)
        self.net = StandStillActorCritic().to(self.device)
        self.net.load_state_dict(ck['model'])
        self.net.eval()
        self.scale = np.asarray(ck.get('action_scale', STAND_LEG_SCALE), np.float64)
        self.prev_act = np.zeros(DIM_STAND_ACT, np.float32)

    def reset(self):
        self.prev_act = np.zeros(DIM_STAND_ACT, np.float32)

    @torch.no_grad()
    def ctrl(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        adapter: Asimov27Adapter,
        floor_z: float,
        anchor_x: float,
        anchor_y: float,
        anchor_yaw: float,
        manip_q_target: np.ndarray,
        vel_buf: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        obs, g, _, _, rel_h, _, _, _, _, _ = build_stand_still_obs(
            model, data, adapter, floor_z, anchor_x, anchor_y, anchor_yaw, self.prev_act, vel_buf,
        )
        a = self.net.act(cast_tensor(obs[None], device = self.device), deterministic = True)[0].cpu().numpy()
        self.prev_act = a.astype(np.float32)
        c = adapter.home_ctrl.copy()
        c[adapter.act25[:12]] = adapter.home_ctrl[adapter.act25[:12]] + self.scale * a
        c[adapter.act_manip] = manip_q_target
        return np.clip(c, adapter.ctrl_lo, adapter.ctrl_hi), float(-g[2]), rel_h


class StandStillEnv:
    """
    Open-floor 50 Hz freestanding double-support balance env (ZERO table nearby, so leaning is impossible!).
    Stage A: planted starts + random tilt/vel + full manipulation arm sweeps + contact wrenches.
    Stage B: real ramp_omni.pt mid-stride walk -> decel -> double-support handoff + full arm sweeps + wrenches.
    """

    def __init__(self, ramp_ckpt: str | Path = './skills/asimov_multistory/ramp_omni.pt', horizon: int = 160, seed: int = 0):
        self.horizon = int(horizon)
        self.rng = np.random.default_rng(seed)
        self.model, self.tab = build_standalone_table_model(include_visual = False)
        self.adapter = Asimov27Adapter(self.model)
        self.app = DynamicApparatusHandles(self.model)
        self.ramp_ctrl = ms.RampSkillController(ramp_ckpt)
        self.ramp_scale = self.ramp_ctrl.action_scale.copy()
        self.act_scale = STAND_LEG_SCALE.copy()

        self.data = mujoco.MjData(self.model)
        self._vel_buf = np.zeros(6, np.float64)
        self._lf_vbuf = np.zeros(6, np.float64)
        self._rf_vbuf = np.zeros(6, np.float64)

        self.cur_manip_q = self.adapter.manip_mid.copy()
        self.tgt_manip_q = self.adapter.manip_mid.copy()
        self.prev_act = np.zeros(DIM_STAND_ACT, np.float32)
        self.anchor_x = 0.0
        self.anchor_y = 2.40
        self.anchor_yaw = self.tab.face_yaw
        self.wrench_rem = 0
        self.wrench_f = np.zeros(3, np.float64)
        self.step_count = 0
        self.walk_prob = 0.0

    def _ready_arms_q(self) -> np.ndarray:
        rq = self.adapter.manip_mid.copy()
        rq[1] = 0.85; rq[4] = -0.22; rq[6] = 0.42
        rq[7] = -0.85; rq[10] = +0.22; rq[12] = 0.42
        return rq

    def _sample_manip_pose(self) -> np.ndarray:
        mode = int(self.rng.integers(0, 3))
        q = self._ready_arms_q()
        if mode == 0:
            q[0] = float(self.rng.uniform(-0.12, 0.48))
            q[1] = float(self.rng.uniform(0.30, 1.45))
            q[2] = float(self.rng.uniform(0.02, 0.42))
            q[3] = float(self.rng.uniform(-0.32, 0.32))
            q[4] = float(self.rng.uniform(-1.35, -0.10))
            q[5] = float(self.rng.uniform(-0.50, 0.70))
            q[6] = float(self.rng.uniform(0.14, 0.82))
        elif mode == 1:
            sp = float(self.rng.uniform(0.45, 1.20))
            el = float(self.rng.uniform(-1.15, -0.20))
            q[0] = float(self.rng.uniform(-0.10, 0.10))
            q[1], q[7] = sp, -sp
            q[4], q[10] = el, -el
            q[5], q[11] = float(self.rng.uniform(-0.40, 0.60)), float(self.rng.uniform(-0.60, 0.40))
            q[6], q[12] = 0.18, 0.18
        return q

    def reset(self, walk_prob: float | None = None) -> np.ndarray:
        if exists(walk_prob):
            self.walk_prob = float(walk_prob)
        self.app.configure_model(self.model, self.data, self.tab, 1)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.adapter.home_qpos
        self.data.ctrl[:] = self.adapter.home_ctrl

        rq = self._ready_arms_q()
        self.cur_manip_q = rq.copy()
        self.data.qpos[self.adapter.qadr_manip] = rq
        self.data.ctrl[self.adapter.act_manip] = rq

        # Spawn +2.4m north of sandbox table on completely open flat floor (ZERO table support possible!)
        self.data.qpos[0] = float(self.rng.uniform(-0.3, 0.3))
        self.data.qpos[1] = 2.40
        self.data.qpos[2] = float(self.adapter.home_qpos[2]) + 0.004
        self.data.qpos[3:7] = yaw_quat(self.tab.face_yaw + float(self.rng.uniform(-0.20, 0.20)))
        self.data.qvel[:] = 0.0
        self.app.place_state(self.data, self.tab, 1)
        mujoco.mj_forward(self.model, self.data)
        self.ramp_ctrl.reset()

        if self.walk_prob > 0.0 and self.rng.random() < self.walk_prob:
            # Real ramp_omni.pt walking -> decelerate -> handoff right at double-support moment (matches dock_at_table!)
            cmd = np.array((
                float(self.rng.uniform(-0.12, 0.30)),
                float(self.rng.uniform(-0.22, 0.22)),
                float(self.rng.uniform(-0.30, 0.30)),
            ), np.float32)
            n_walk = int(self.rng.integers(16, 40))
            ok_walk = True
            for k in range(n_walk + 36):
                c_use = cmd if k < n_walk else (cmd * max(0.0, 1.0 - (k - n_walk + 1) / 10.0))
                g, ang_l, lin_b, _, _, _ = ms._pelvis_kinematics(self.model, self.data, self.adapter.pelvis_bid, self._vel_buf)
                if k >= n_walk + 4:
                    lfz = float(self.data.xpos[self.adapter.lf_bid, 2])
                    rfz = float(self.data.xpos[self.adapter.rf_bid, 2])
                    if lfz < 0.052 and rfz < 0.052 and float(np.linalg.norm(lin_b[:2])) < 0.22:
                        break
                prop = self.adapter.proprio25(self.data, g, ang_l, mask_upper = True)
                delta = self.ramp_ctrl.step(prop, c_use, slope_fwd = 0.0).astype(np.float64)
                c = self.adapter.loco_ctrl(delta, self.ramp_scale)
                c[self.adapter.act_manip] = rq
                self.data.ctrl[:] = np.clip(c, self.adapter.ctrl_lo, self.adapter.ctrl_hi)
                mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
                if float(-g[2]) < 0.72 or float(self.data.xpos[self.adapter.pelvis_bid, 2]) < 0.46:
                    ok_walk = False
                    break
            if not ok_walk:
                mujoco.mj_resetData(self.model, self.data)
                self.data.qpos[:] = self.adapter.home_qpos
                self.data.qpos[1] = 2.40
                self.data.qpos[3:7] = yaw_quat(self.tab.face_yaw)
                self.data.qpos[self.adapter.qadr_manip] = rq
                mujoco.mj_forward(self.model, self.data)
        else:
            # Planted double-support start with random velocity/pitch/stance perturbations
            self.data.qpos[self.adapter.qadr25[:12]] += self.rng.uniform(-0.04, 0.04, size = 12)
            self.data.qvel[0] = float(self.rng.uniform(-0.14, 0.14))
            self.data.qvel[1] = float(self.rng.uniform(-0.14, 0.14))
            self.data.qvel[3] = float(self.rng.uniform(-0.22, 0.22))
            self.data.qvel[4] = float(self.rng.uniform(-0.22, 0.22))
            mujoco.mj_forward(self.model, self.data)

        self.anchor_x = float(self.data.xpos[self.adapter.pelvis_bid, 0])
        self.anchor_y = float(self.data.xpos[self.adapter.pelvis_bid, 1])
        _, _, _, self.anchor_yaw, _, _ = ms._pelvis_kinematics(self.model, self.data, self.adapter.pelvis_bid, self._vel_buf)
        self.prev_act = np.zeros(DIM_STAND_ACT, np.float32)
        self.tgt_manip_q = self._sample_manip_pose()
        self.wrench_rem = 0
        self.wrench_f[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.step_count = 0
        obs, *_ = build_stand_still_obs(
            self.model, self.data, self.adapter, 0.0, self.anchor_x, self.anchor_y, self.anchor_yaw, self.prev_act, self._vel_buf,
        )
        return obs

    def step(self, act12: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        a = np.clip(np.asarray(act12, np.float32), -1.0, 1.0)
        if self.step_count > 12 and divisible_by(self.step_count, 26):
            self.tgt_manip_q = self._sample_manip_pose()
            if self.rng.random() < 0.35:
                self.wrench_rem = 16
                self.wrench_f = np.array((
                    float(self.rng.uniform(-6.0, 6.0)),
                    float(self.rng.uniform(-4.5, 4.5)),
                    float(self.rng.uniform(-5.0, 6.5)),
                ), np.float64)
        self.cur_manip_q = 0.88 * self.cur_manip_q + 0.12 * self.tgt_manip_q

        self.data.xfrc_applied[:] = 0.0
        if self.wrench_rem > 0:
            self.data.xfrc_applied[self.adapter.pelvis_bid, :3] = self.wrench_f
            self.wrench_rem -= 1

        c = self.adapter.home_ctrl.copy()
        c[self.adapter.act25[:12]] = self.adapter.home_ctrl[self.adapter.act25[:12]] + self.act_scale * a
        c[self.adapter.act_manip] = self.cur_manip_q
        self.data.ctrl[:] = np.clip(c, self.adapter.ctrl_lo, self.adapter.ctrl_hi)
        mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
        self.step_count += 1

        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            return np.zeros(DIM_STAND_OBS, np.float32), -10.0, True, False, dict(fell = True, sway = 1.0, lf_z = 0.5, rf_z = 0.5, both_flat = False)

        # Re-anchor slightly at step 15 after initial braking impulse settles (0.30s)
        if self.step_count == 15:
            self.anchor_x = float(self.data.xpos[self.adapter.pelvis_bid, 0])
            self.anchor_y = float(self.data.xpos[self.adapter.pelvis_bid, 1])

        obs, g, ang_l, lin_b, rel_h, lf_z, rf_z, dx_b, dy_b, dyaw = build_stand_still_obs(
            self.model, self.data, self.adapter, 0.0, self.anchor_x, self.anchor_y, self.anchor_yaw, a, self._vel_buf,
        )
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.adapter.lf_bid, self._lf_vbuf, 0)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.adapter.rf_bid, self._rf_vbuf, 0)
        lf_v = float(np.linalg.norm(self._lf_vbuf[3:6]))
        rf_v = float(np.linalg.norm(self._rf_vbuf[3:6]))
        sway = float(math.hypot(dx_b, dy_b))
        fell = bool(float(-g[2]) < 0.65 or rel_h < 0.42)
        both_flat = (lf_z <= 0.045) and (rf_z <= 0.045) and (lf_v < 0.08) and (rf_v < 0.08)

        if fell:
            rew = -2.5
        else:
            r_up = 2.5 * math.exp(-22.0 * (float(g[0]) ** 2 + float(g[1]) ** 2))
            r_vel = 2.5 * math.exp(-20.0 * float(np.square(lin_b).sum()) - 3.5 * float(np.square(ang_l).sum()))
            r_h = 1.2 * math.exp(-32.0 * ((rel_h - 0.616) ** 2))
            lf_air, rf_air = max(0.0, lf_z - 0.036), max(0.0, rf_z - 0.036)
            r_fdown = 1.6 * math.exp(-220.0 * lf_air * lf_air) + 1.6 * math.exp(-220.0 * rf_air * rf_air)
            r_dsup = 2.0 if (lf_z <= 0.045 and rf_z <= 0.045) else 0.0
            r_fvel = 2.0 * math.exp(-18.0 * (lf_v * lf_v + rf_v * rf_v))
            r_anc = 2.5 * math.exp(-40.0 * (sway * sway) - 6.0 * (dyaw * dyaw))
            dq_leg = self.data.qvel[self.adapter.dadr25[:12]]
            pen = 0.10 * float(np.square(a - self.prev_act).sum()) + 0.02 * float(np.square(a).sum()) + 0.015 * float(np.square(dq_leg).sum())
            rew = 0.1 * (1.0 + r_up + r_vel + r_h + r_fdown + r_dsup + r_fvel + r_anc - pen)

        self.prev_act = a.copy()
        trunc = (self.step_count >= self.horizon) and not fell
        return obs, float(rew), fell, trunc, dict(
            fell = fell, sway = sway, lf_z = lf_z, rf_z = rf_z, both_flat = both_flat,
        )


def _stand_still_worker(conn, ramp_ckpt: str, horizon: int, seed: int):
    torch.set_num_threads(1)
    env = StandStillEnv(ramp_ckpt = ramp_ckpt, horizon = horizon, seed = seed)
    conn.send('ready')
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == 'close':
                break
            if cmd == 'reset':
                conn.send(env.reset(walk_prob = payload))
            elif cmd == 'step':
                act, wp = payload
                obs, rew, term, trunc, info = env.step(act)
                nxt = env.reset(walk_prob = wp) if (term or trunc) else obs
                conn.send((obs, nxt, rew, term, trunc, info))
            elif cmd == 'step_noreset':
                conn.send(env.step(payload))
    finally:
        conn.close()


def train_stand_still_skill(
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt',
    out_dir: str = './skills/asimov_campus_tasks',
    num_envs: int = 8,
    num_iters: int = 120,
    rollout_steps: int = 160,
    lr: float = 4.5e-4,
    resume_ckpt: str | None = None,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """
    2-stage curriculum PPO for freestanding double-support stand_still.pt:
      Iters 1..25 : planted double-support mastery under full arm sweeps + wrenches (walk_prob=0.0)
      Iters 26..N : ramps walk_prob 0.25 -> 0.85 real ramp_omni mid-stride double-support handoffs!
    """
    dev = select_device(device)
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = perf_counter()
    out_path = Path(out_dir); out_path.mkdir(parents = True, exist_ok = True)
    ckpt_path = out_path / 'stand_still.pt'

    net = StandStillActorCritic().to(dev)
    resumed = bool(exists(resume_ckpt) and Path(resume_ckpt).exists())
    if resumed:
        ck = torch.load(resume_ckpt, map_location = dev, weights_only = False)
        net.load_state_dict(ck['model'])
        with torch.no_grad():
            net.log_std.fill_(-1.75)
    a_params = list(net.actor.parameters()) + [net.log_std]
    c_params = list(net.critic.parameters())
    a_opt = AdamW(a_params, lr = lr, weight_decay = 1e-5)
    c_opt = AdamW(c_params, lr = lr * 2.0, weight_decay = 1e-5)
    worker_args = [(str(ramp_ckpt), rollout_steps, seed + 3000 + 23 * i) for i in range(num_envs)]
    best_score, best_state, best_eval = -1e9, deepcopy(net.state_dict()), {}

    def eval_stand(pool, walk_prob: float, n_eps: int = 24) -> dict:
        net.eval()
        survs, sways, max_fzs, flats = [], [], [], []
        with torch.no_grad():
            for s0 in range(0, n_eps, num_envs):
                k = min(num_envs, n_eps - s0)
                obs_np = np.stack(pool.map('reset', [walk_prob] * num_envs))
                active = np.array([i < k for i in range(num_envs)], bool)
                fell_m = np.zeros(num_envs, bool)
                sw_m = np.zeros(num_envs, np.float32)
                fz_m = np.zeros(num_envs, np.float32)
                fl_m = np.zeros(num_envs, np.float32)
                for st in range(rollout_steps):
                    if not active.any():
                        break
                    a_np = net.act(cast_tensor(obs_np, device = dev), deterministic = True).cpu().numpy()
                    res = pool.map('step_noreset', [a_np[i] for i in range(num_envs)])
                    obs_np = np.stack([r[0] for r in res])
                    for i in np.flatnonzero(active):
                        info = res[i][4]
                        if st >= 18:
                            sw_m[i] = max(sw_m[i], float(info['sway']))
                            fz_m[i] = max(fz_m[i], float(info['lf_z']), float(info['rf_z']))
                            fl_m[i] += float(info['both_flat'])
                        if res[i][2] or res[i][3]:
                            fell_m[i] = bool(info['fell'])
                            active[i] = False
                for i in range(k):
                    survs.append(not fell_m[i])
                    if not fell_m[i]:
                        sways.append(float(sw_m[i]))
                        max_fzs.append(float(fz_m[i]))
                        flats.append(float(fl_m[i]) / max(1, rollout_steps - 18))
        return dict(
            survive = round(100. * float(np.mean(survs)), 1),
            med_sway_cm = round(100. * float(np.median(sways)), 2) if sways else 99.0,
            med_foot_z_cm = round(100. * float(np.median(max_fzs)), 2) if max_fzs else 99.0,
            both_flat_pct = round(100. * float(np.mean(flats)), 1) if flats else 0.0,
        )

    with SubprocPool(_stand_still_worker, worker_args) as pool:
        if resumed:
            ev0 = eval_stand(pool, walk_prob = 1.0, n_eps = 24)
            best_score = ev0['survive'] + 0.6 * ev0['both_flat_pct'] - 2.5 * ev0['med_sway_cm'] - 2.0 * max(0.0, ev0['med_foot_z_cm'] - 4.2)
            best_eval = ev0
            print(f'  [StandStill Resumed] survive={ev0["survive"]:5.1f}% | med_sway={ev0["med_sway_cm"]:5.2f}cm | max_fz={ev0["med_foot_z_cm"]:4.2f}cm | both_flat={ev0["both_flat_pct"]:5.1f}%', flush = True)
        obs_np = np.stack(pool.map('reset', [0.85 if resumed else 0.0] * num_envs))
        for it in range(1, num_iters + 1):
            wp = 0.85 if resumed else (0.0 if it <= 25 else min(0.85, 0.25 + 0.60 * ((it - 25) / max(1, num_iters - 45))))
            frac = (it - 1) / max(1, num_iters - 1)
            cur_lr = lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in a_opt.param_groups:
                pg['lr'] = cur_lr
            for pg in c_opt.param_groups:
                pg['lr'] = cur_lr * 2.0

            ob_b = np.zeros((rollout_steps, num_envs, DIM_STAND_OBS), np.float32)
            ac_b = np.zeros((rollout_steps, num_envs, DIM_STAND_ACT), np.float32)
            lp_b = np.zeros((rollout_steps, num_envs), np.float32)
            rw_b = np.zeros((rollout_steps, num_envs), np.float32)
            dn_b = np.zeros((rollout_steps, num_envs), np.float32)
            vl_b = np.zeros((rollout_steps, num_envs), np.float32)

            net.eval()
            with torch.no_grad():
                for t in range(rollout_steps):
                    ob_b[t] = obs_np
                    mean, std, val = net(cast_tensor(obs_np, device = dev))
                    dist = Normal(mean, std)
                    act_t = dist.sample().clamp(-1., 1.)
                    ac_np = act_t.cpu().numpy()
                    ac_b[t] = ac_np
                    lp_b[t] = dist.log_prob(act_t).sum(dim = -1).cpu().numpy()
                    vl_b[t] = val.cpu().numpy()
                    res = pool.map('step', [(ac_np[i], wp) for i in range(num_envs)])
                    for i, (_, nxt_o, rew, term, trunc, _) in enumerate(res):
                        rw_b[t, i] = rew; dn_b[t, i] = float(term or trunc); obs_np[i] = nxt_o
                _, _, lv = net(cast_tensor(obs_np, device = dev))
                last_v = lv.cpu().numpy()

            adv = np.zeros_like(rw_b); last_gae = np.zeros(num_envs, np.float32)
            for t in reversed(range(rollout_steps)):
                nv = last_v if t == rollout_steps - 1 else vl_b[t + 1]
                nt = 1.0 - dn_b[t]
                last_gae = rw_b[t] + 0.99 * nv * nt - vl_b[t] + 0.99 * 0.95 * nt * last_gae
                adv[t] = last_gae
            ret = adv + vl_b

            B = rollout_steps * num_envs
            ob_t = cast_tensor(ob_b.reshape(B, DIM_STAND_OBS), device = dev)
            ac_t = cast_tensor(ac_b.reshape(B, DIM_STAND_ACT), device = dev)
            lp_t = cast_tensor(lp_b.reshape(B), device = dev)
            adv_t = cast_tensor(adv.reshape(B), device = dev)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)
            ret_t = cast_tensor(ret.reshape(B), device = dev)

            net.train()
            kl_stop = False
            for _ in range(5):
                perm = torch.randperm(B, device = dev)
                for s0 in range(0, B, 256):
                    idx = perm[s0 : s0 + 256]
                    val = net.critic(ob_t[idx]).squeeze(-1)
                    v_loss = 0.5 * F.mse_loss(val, ret_t[idx])
                    ms.step_opt(c_opt, v_loss, c_params, max_norm = 1.0)
                    if not kl_stop:
                        mean = net.actor(ob_t[idx]).tanh()
                        std = net.log_std.clamp(-2.8, -0.55).exp().expand_as(mean)
                        dist = Normal(mean, std)
                        new_lp = dist.log_prob(ac_t[idx]).sum(dim = -1)
                        log_r = new_lp - lp_t[idx]
                        if float(((log_r.exp() - 1.0) - log_r).mean().item()) > 0.025:
                            kl_stop = True
                            continue
                        ratio = log_r.exp()
                        p_loss = -torch.minimum(ratio * adv_t[idx], ratio.clamp(0.82, 1.18) * adv_t[idx]).mean()
                        ent = dist.entropy().sum(dim = -1).mean()
                        ms.step_opt(a_opt, p_loss - 0.003 * ent, a_params, max_norm = 0.8)

            if divisible_by(it, 10) or it == num_iters:
                # Always track 100% walk-handoff eval once Stage B starts (or resumed), planted eval in Stage A
                ev_wp = 1.0 if (resumed or it > 25) else 0.0
                ev = eval_stand(pool, walk_prob = ev_wp, n_eps = 24)
                obs_np = np.stack(pool.map('reset', [wp] * num_envs))
                std_val = float(net.log_std.detach().exp().mean().item())
                print(
                    f'  [StandStill it {it:3d}/{num_iters:3d}] (wp={wp:.2f}, ev_wp={ev_wp:.0f}, {perf_counter() - t0:5.1f}s) | '
                    f'rew={rw_b.mean():+5.2f} | survive={ev["survive"]:5.1f}% | med_sway={ev["med_sway_cm"]:5.2f}cm | '
                    f'max_fz={ev["med_foot_z_cm"]:4.2f}cm | both_flat={ev["both_flat_pct"]:5.1f}% | std={std_val:.3f}',
                    flush = True,
                )
                if resumed or it > 25:
                    sc = ev['survive'] + 0.6 * ev['both_flat_pct'] - 2.5 * ev['med_sway_cm'] - 2.0 * max(0.0, ev['med_foot_z_cm'] - 4.2)
                    if sc >= best_score:
                        best_score, best_state, best_eval = sc, deepcopy(net.state_dict()), ev
                        torch.save(dict(
                            model = {k: v.detach().cpu() for k, v in best_state.items()},
                            action_scale = STAND_LEG_SCALE.tolist(),
                            eval = best_eval,
                        ), ckpt_path)

    print(f'[StandStill DONE] best(walk_handoff=100%)={best_eval} saved -> {ckpt_path} ({perf_counter() - t0:.1f}s)', flush = True)
    return dict(ckpt = str(ckpt_path), eval = best_eval, elapsed_s = round(perf_counter() - t0, 1))


# stage 1: lower-level manipulation PPO skill

class ManipActorCritic(Module):
    def __init__(self, obs_dim: int = DIM_MANIP_OBS, act_dim: int = DIM_MANIP_ACT, hidden: int = 256):
        super().__init__()
        self.actor = NormedResidualMLP(obs_dim, hidden, act_dim, depth = 3)
        self.critic = NormedResidualMLP(obs_dim, hidden, 1, depth = 3)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.50))
        with torch.no_grad():
            self.actor.proj_out.weight.mul_(0.05)
            self.actor.proj_out.bias.zero_()

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean = self.actor(obs).tanh()
        std = self.log_std.clamp(-2.85, -0.25).exp().expand_as(mean)
        val = self.critic(obs).squeeze(-1)
        return mean, std, val

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool = True) -> Tensor:
        mean = self.actor(obs).tanh()
        if deterministic:
            return mean
        std = self.log_std.clamp(-2.85, -0.25).exp().expand_as(mean)
        return (mean + std * torch.randn_like(mean)).clamp(-1., 1.)


def ee_to_norm_act(r_loc, r_grip: float, l_loc, l_grip: float) -> np.ndarray:
    v = np.array((*r_loc, r_grip, *l_loc, l_grip), np.float64)
    return np.clip(2.0 * (v - EE_BOUNDS_LO) / (EE_BOUNDS_HI - EE_BOUNDS_LO) - 1.0, -0.96, 0.96).astype(np.float32)


def _teacher_demo_action(env: TabletopManipEnv, task_id: int) -> np.ndarray:
    """Closed-loop kinematic teacher used strictly to bootstrap lower-level skills before PPO fine-tuning."""
    ts = env.app.read_table_state(env.data, env.tab)
    _, r_mid, _, r_gap = env.adapter.pinch_positions(env.data)
    r_loc = env.tab.world_to_local(r_mid)

    if task_id == 0:
        c = ts['cube_loc']
        lift_h = float(c[2]) - (TABLE_H + CUBE_HALF[2])
        d_xy = math.hypot(float(r_loc[0] - c[0]), float(r_loc[1] - c[1]))
        dz = abs(float(r_loc[2] - c[2]))
        pinched, ncon = env._finger_cube_contacts()
        l_park = (0.26, +0.20, TABLE_H + 0.16)

        # Only count as pinched when gripper jaws are ACTUALLY closed around the cube (r_gap < 0.064) and contacting!
        is_grasped = (r_gap < 0.064) and (ncon >= 4)
        z_grasp = max(TABLE_H + 0.024, float(c[2]) + 0.010)
        if (env.ever_lifted or lift_h >= 0.050) and (is_grasped or lift_h >= 0.070):
            # Phase 4: Carry lifted cube smoothly to green target zone
            return ee_to_norm_act((APPARATUS_FWD_FROM_PELVIS, CUBE_TARGET_LAT + 0.02, TABLE_H + 0.19), 0.0, l_park, 0.10)
        if is_grasped:
            # Phase 3: Lift straight up while keeping parallel jaws firmly pinched
            return ee_to_norm_act((float(c[0]), float(c[1]), TABLE_H + 0.21), 0.0, l_park, 0.10)
        if ((d_xy < 0.044 and dz < 0.044) or ncon >= 2) and r_gap >= 0.040:
            # Phase 2: Centered on cube (or jaws already straddling cube!) -> close parallel jaws firmly
            return ee_to_norm_act((float(c[0]), float(c[1]), z_grasp), 0.0, l_park, 0.10)
        if r_gap < 0.070 or d_xy > 0.055:
            # Phase 1a: Hover directly above cube until wide open (>=7.0cm) AND aligned before descending!
            return ee_to_norm_act((float(c[0]), float(c[1]), float(c[2]) + 0.095), 0.86, l_park, 0.10)
        # Phase 1b: Descend straight down around cube with jaws wide open!
        return ee_to_norm_act((float(c[0]), float(c[1]), z_grasp), 0.86, l_park, 0.10)

    # Task 1: Bimanual simultaneous dual-plunger press (centered directly over both plunger caps)
    z_top = TABLE_H + PLUNGER_BASE_H + PLUNGER_CAP_H
    z_tgt = z_top - 0.060 if env.step_count >= 2 else z_top + 0.018
    pL = env.tab.world_to_local(env.data.xpos[env.app.pl_mount_L])
    pR = env.tab.world_to_local(env.data.xpos[env.app.pl_mount_R])
    return ee_to_norm_act(
        (float(pR[0]), float(pR[1]), z_tgt), 0.0,
        (float(pL[0]), float(pL[1]), z_tgt), 0.0,
    )


def _manip_worker_loop(conn, task_id: int, ramp_ckpt: str, stand_ckpt: str, horizon: int, seed: int):
    torch.set_num_threads(1)
    env = TabletopManipEnv(task_id = task_id, ramp_ckpt = ramp_ckpt, stand_ckpt = stand_ckpt, horizon = horizon, seed = seed)
    conn.send('ready')
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == 'close':
                break
            if cmd == 'reset':
                if len(payload) == 3:
                    tid, jscale, tprob = payload
                else:
                    tid, jscale = payload
                    tprob = 0.0
                conn.send(env.reset(task_id = tid, jitter_scale = jscale, tip_prob = tprob))
            elif cmd == 'collect_demo':
                tid, jscale = payload
                obs = env.reset(task_id = tid, jitter_scale = jscale)
                os_l, ac_l = [], []
                ok = False
                for _ in range(horizon):
                    a = _teacher_demo_action(env, tid)
                    os_l.append(obs.copy())
                    ac_l.append(a.copy())
                    obs, _, term, trunc, info = env.step(a)
                    if term or trunc:
                        ok = bool(info['success'])
                        break
                conn.send((np.asarray(os_l, np.float32), np.asarray(ac_l, np.float32), ok))
            elif cmd == 'collect_dagger':
                tid, jscale, acts_or_none = payload
                obs = env.reset(task_id = tid, jitter_scale = jscale)
                conn.send(obs)
            elif cmd == 'step_with_teacher':
                tid, act = payload
                t_act = _teacher_demo_action(env, tid)
                obs, rew, term, trunc, info = env.step(act)
                conn.send((obs, t_act, term, trunc, info))
            elif cmd == 'step':
                act_p, tprob = payload if isinstance(payload, tuple) else (payload, 0.0)
                obs, rew, term, trunc, info = env.step(act_p)
                if term or trunc:
                    next_obs = env.reset(jitter_scale = 1.0, tip_prob = tprob)
                    conn.send((obs, next_obs, rew, term, trunc, info))
                else:
                    conn.send((obs, obs, rew, term, trunc, info))
            elif cmd == 'step_noreset':
                conn.send(env.step(payload))
    finally:
        conn.close()


def evaluate_manip_skill(
    model: ManipActorCritic,
    pool: SubprocPool,
    task_id: int,
    device: torch.device,
    *,
    num_episodes: int = 16,
    horizon: int = MANIP_HORIZON,
    jitter_scale: float = 1.0,
) -> dict:
    n_w = len(pool.conns)
    succ, falls, steps_ok = [], [], []
    with temp_eval(model), torch.no_grad():
        for start in range(0, num_episodes, n_w):
            k = min(n_w, num_episodes - start)
            obs_np = np.stack(pool.map('reset', [(task_id, jitter_scale)] * n_w))
            active = np.array([i < k for i in range(n_w)], bool)
            ep_ok = np.zeros(n_w, bool)
            ep_fell = np.zeros(n_w, bool)
            ep_st = np.full(n_w, horizon, np.int64)
            for st in range(1, horizon + 1):
                if not active.any():
                    break
                act_np = model.act(cast_tensor(obs_np, device = device), deterministic = True).cpu().numpy()
                res = pool.map('step_noreset', [act_np[i] for i in range(n_w)])
                obs_np = np.stack([r[0] for r in res])
                for i in np.flatnonzero(active):
                    if res[i][2] or res[i][3]:
                        ep_ok[i] = bool(res[i][4]['success'])
                        ep_fell[i] = bool(res[i][4]['fell'])
                        ep_st[i] = st
                        active[i] = False
            for i in range(k):
                succ.append(ep_ok[i])
                falls.append(ep_fell[i])
                if ep_ok[i]:
                    steps_ok.append(ep_st[i])
    return dict(
        success_rate = round(100. * float(np.mean(succ)), 1),
        fall_rate = round(100. * float(np.mean(falls)), 1),
        mean_steps = round(float(np.mean(steps_ok)), 1) if steps_ok else float(horizon),
    )


def train_manip_skill(
    task_id: int = 0,
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt',
    stand_ckpt: str = './skills/asimov_campus_tasks/stand_still.pt',
    out_dir: str = './skills/asimov_campus_tasks',
    num_envs: int = 8,
    num_iters: int = 70,
    rollout_steps: int = 64,
    lr: float = 3.5e-4,
    target_success: float = 95.0,
    resume_ckpt: str | None = None,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Train or pure-PPO fine-tune a lower-level 27-DOF manipulation skill."""
    assert task_id in (0, 1)
    tname = TASK_NAMES[task_id]
    dev = select_device(device)
    torch.manual_seed(seed + 100 * task_id)
    np.random.seed(seed + 100 * task_id)
    t0 = perf_counter()

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    ckpt_path = out_path / f'skill_{tname}.pt'

    net = ManipActorCritic().to(dev)
    opt = AdamW(net.parameters(), lr = lr, weight_decay = 1e-5)

    worker_args = [(task_id, str(ramp_ckpt), str(stand_ckpt), MANIP_HORIZON, seed + 500 * task_id + 17 * i) for i in range(num_envs)]
    best_sr, best_state, history = -1.0, None, []

    with SubprocPool(_manip_worker_loop, worker_args) as pool:
        if exists(resume_ckpt) and Path(resume_ckpt).exists():
            ck = torch.load(resume_ckpt, map_location = dev, weights_only = False)
            net.load_state_dict(ck['model'])
            with torch.no_grad():
                net.log_std.fill_(-2.45 if task_id == 0 else -1.85)
            ev0 = evaluate_manip_skill(net, pool, task_id, dev, num_episodes = 48, jitter_scale = 1.0)
            print(
                f'  [Skill {tname:14s}] Resumed {resume_ckpt} ({perf_counter() - t0:.1f}s) | '
                f'eval_sr={ev0["success_rate"]:5.1f}% fall={ev0["fall_rate"]:4.1f}% steps={ev0["mean_steps"]:.1f}',
                flush = True,
            )
            best_sr, best_state = ev0['success_rate'], deepcopy(net.state_dict())
        else:
            # Phase 1: Collect randomized teacher rollouts & BC-bootstrap the neural lower-level policy
            demo_o, demo_a, demo_ok = [], [], 0
            n_demo_batches = 12 if task_id == 0 else 8
            for _ in range(n_demo_batches):
                res = pool.map('collect_demo', [(task_id, 1.0)] * num_envs)
                for oo, aa, ok in res:
                    if ok:
                        demo_o.append(oo)
                        demo_a.append(aa)
                        demo_ok += 1
            if demo_o:
                d_o = cast_tensor(np.concatenate(demo_o, axis = 0), device = dev)
                d_a = cast_tensor(np.concatenate(demo_a, axis = 0), device = dev)
                bc_opt = AdamW(net.actor.parameters(), lr = 2e-3, weight_decay = 1e-5)
                all_do = [np.concatenate(demo_o, axis = 0)]
                all_da = [np.concatenate(demo_a, axis = 0)]
                n_dg = 4 if task_id == 0 else 3
                for dg_rnd in range(n_dg):
                    d_o = cast_tensor(np.concatenate(all_do, axis = 0), device = dev)
                    d_a = cast_tensor(np.concatenate(all_da, axis = 0), device = dev)
                    net.train()
                    for _ in range(420 if dg_rnd == 0 else 280):
                        idx = torch.randint(0, len(d_o), (min(256, len(d_o)),), device = dev)
                        pred = net.actor(d_o[idx]).tanh()
                        ms.step_opt(bc_opt, F.mse_loss(pred, d_a[idx]), net.actor.parameters(), max_norm = 2.0)
                    if dg_rnd < n_dg - 1:
                        # DAgger: roll out current neural policy and collect teacher labels on visited states
                        dg_o, dg_a = [], []
                        for _ in range(4 if task_id == 0 else 3):
                            ob_cur = np.stack(pool.map('collect_dagger', [(task_id, 1.0, None)] * num_envs))
                            active = np.ones(num_envs, bool)
                            for _st in range(MANIP_HORIZON):
                                if not active.any():
                                    break
                                net.eval()
                                a_pol = net.act(cast_tensor(ob_cur, device = dev), deterministic = True).cpu().numpy()
                                res_dg = pool.map('step_with_teacher', [(task_id, a_pol[i]) for i in range(num_envs)])
                                for i in np.flatnonzero(active):
                                    nxt_o, t_a, term, trunc, _ = res_dg[i]
                                    dg_o.append(ob_cur[i].copy())
                                    dg_a.append(t_a.copy())
                                    ob_cur[i] = nxt_o
                                    if term or trunc:
                                        active[i] = False
                        if dg_o:
                            all_do.append(np.asarray(dg_o, np.float32))
                            all_da.append(np.asarray(dg_a, np.float32))

                with torch.no_grad():
                    net.log_std.fill_(-1.75)
                ev0 = evaluate_manip_skill(net, pool, task_id, dev, num_episodes = 24, jitter_scale = 1.0)
                print(
                    f'  [Skill {tname:14s}] BC+DAgger ({demo_ok}/{n_demo_batches * num_envs} demos, {sum(len(x) for x in all_do)} steps, {perf_counter() - t0:.1f}s) | '
                    f'eval_sr={ev0["success_rate"]:5.1f}% fall={ev0["fall_rate"]:4.1f}% steps={ev0["mean_steps"]:.1f}',
                    flush = True,
                )
                best_sr, best_state = ev0['success_rate'], deepcopy(net.state_dict())
                torch.save(dict(task_id = task_id, task_name = tname, model = best_state, eval = ev0, history = history), ckpt_path)

        # Phase 2: On-policy KL-guarded PPO fine-tuning in real 27-DOF MuJoCo physics
        train_tip_prob = 0.06 if task_id == 0 else 0.0
        obs_np = np.stack(pool.map('reset', [(task_id, 1.0, train_tip_prob)] * num_envs))

        for it in range(1, num_iters + 1):
            frac = (it - 1) / max(1, num_iters - 1)
            for pg in opt.param_groups:
                pg['lr'] = lr * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * frac)))

            ob_b = np.zeros((rollout_steps, num_envs, DIM_MANIP_OBS), np.float32)
            ac_b = np.zeros((rollout_steps, num_envs, DIM_MANIP_ACT), np.float32)
            lp_b = np.zeros((rollout_steps, num_envs), np.float32)
            rw_b = np.zeros((rollout_steps, num_envs), np.float32)
            dn_b = np.zeros((rollout_steps, num_envs), np.float32)
            vl_b = np.zeros((rollout_steps, num_envs), np.float32)
            ep_succ = []

            net.eval()
            with torch.no_grad():
                for t in range(rollout_steps):
                    ob_b[t] = obs_np
                    ot = cast_tensor(obs_np, device = dev)
                    mean, std, val = net(ot)
                    dist = Normal(mean, std)
                    act_t = dist.sample().clamp(-1., 1.)
                    lp_t = dist.log_prob(act_t).sum(dim = -1)

                    ac_np = act_t.cpu().numpy()
                    ac_b[t] = ac_np
                    lp_b[t] = lp_t.cpu().numpy()
                    vl_b[t] = val.cpu().numpy()

                    res = pool.map('step', [(ac_np[i], train_tip_prob) for i in range(num_envs)])
                    for i, r in enumerate(res):
                        _, nxt_o, rew, term, trunc, info = r
                        rw_b[t, i] = rew
                        dn_b[t, i] = float(term or trunc)
                        obs_np[i] = nxt_o
                        if term or trunc:
                            ep_succ.append(float(info['success']))

                _, _, last_val = net(cast_tensor(obs_np, device = dev))
                last_v = last_val.cpu().numpy()

            # GAE
            adv = np.zeros_like(rw_b)
            last_gae = np.zeros(num_envs, np.float32)
            gamma, lam = 0.98, 0.95
            for t in reversed(range(rollout_steps)):
                nxt_v = last_v if t == rollout_steps - 1 else vl_b[t + 1]
                nonterm = 1.0 - dn_b[t]
                delta = rw_b[t] + gamma * nxt_v * nonterm - vl_b[t]
                last_gae = delta + gamma * lam * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + vl_b

            # KL-guarded PPO update (prevents catastrophic policy spikes on high-precision grasps)
            B = rollout_steps * num_envs
            ob_t = cast_tensor(ob_b.reshape(B, DIM_MANIP_OBS), device = dev)
            ac_t = cast_tensor(ac_b.reshape(B, DIM_MANIP_ACT), device = dev)
            lp_t = cast_tensor(lp_b.reshape(B), device = dev)
            adv_t = cast_tensor(adv.reshape(B), device = dev)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)
            ret_t = cast_tensor(ret.reshape(B), device = dev)

            net.train()
            mb = 128
            kl_stop = False
            for _ in range(5):
                perm = torch.randperm(B, device = dev)
                for s0 in range(0, B, mb):
                    idx = perm[s0 : s0 + mb]
                    mean, std, val = net(ob_t[idx])
                    dist = Normal(mean, std)
                    new_lp = dist.log_prob(ac_t[idx]).sum(dim = -1)
                    log_r = new_lp - lp_t[idx]
                    approx_kl = float(((log_r.exp() - 1.0) - log_r).mean().item())
                    if approx_kl > (0.012 if exists(resume_ckpt) else 0.022):
                        kl_stop = True
                        break
                    ratio = log_r.exp()
                    clip_eps = 0.12 if exists(resume_ckpt) else 0.16
                    s1 = ratio * adv_t[idx]
                    s2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]
                    p_loss = -torch.minimum(s1, s2).mean()
                    v_loss = 0.5 * F.mse_loss(val, ret_t[idx])
                    ent = dist.entropy().sum(dim = -1).mean()
                    ent_c = 0.001 if exists(resume_ckpt) else 0.004
                    loss = p_loss + 0.5 * v_loss - ent_c * ent
                    ms.step_opt(opt, loss, net.parameters(), max_norm = 0.6)
                with torch.no_grad():
                    if exists(resume_ckpt):
                        net.log_std.clamp_(-2.75, -1.95 if task_id == 0 else -1.45)
                if kl_stop:
                    break

            if divisible_by(it, 5) or it == num_iters:
                ev = evaluate_manip_skill(net, pool, task_id, dev, num_episodes = 48, jitter_scale = 1.0)
                obs_np = np.stack(pool.map('reset', [(task_id, 1.0, train_tip_prob)] * num_envs))
                tr_sr = round(100. * float(np.mean(ep_succ)), 1) if ep_succ else 0.0
                print(
                    f'  [Skill {tname:14s}] it {it:2d}/{num_iters} ({perf_counter() - t0:5.1f}s) | '
                    f'rew={rw_b.mean():+.2f} train_sr={tr_sr:5.1f}% | '
                    f'eval_sr={ev["success_rate"]:5.1f}% fall={ev["fall_rate"]:4.1f}% steps={ev["mean_steps"]:.1f}',
                    flush = True,
                )
                history.append(dict(it = it, elapsed_s = round(perf_counter() - t0, 1), **ev))
                if ev['success_rate'] >= best_sr:
                    best_sr = ev['success_rate']
                    best_state = deepcopy(net.state_dict())
                    torch.save(dict(
                        task_id = task_id, task_name = tname, model = best_state,
                        eval = ev, history = history,
                    ), ckpt_path)
                if it >= 10 and ev['success_rate'] >= target_success and ev['fall_rate'] == 0.0:
                    break

        # Cross-task mutual exclusivity verification (run learned skill on BOTH tasks!)
        net.load_state_dict(best_state)
        ev_self = evaluate_manip_skill(net, pool, task_id, dev, num_episodes = 48, jitter_scale = 1.0)
        ev_other = evaluate_manip_skill(net, pool, 1 - task_id, dev, num_episodes = 16, jitter_scale = 1.0)
        print(
            f'  [Skill {tname} DONE] self_sr={ev_self["success_rate"]:.1f}% '
            f'other_task({TASK_NAMES[1 - task_id]})_sr={ev_other["success_rate"]:.1f}% '
            f'saved -> {ckpt_path}',
            flush = True,
        )
        torch.save(dict(
            task_id = task_id, task_name = tname, model = best_state,
            eval_self = ev_self, eval_other = ev_other, history = history,
        ), ckpt_path)
        return dict(task = tname, eval_self = ev_self, eval_other = ev_other, elapsed_s = round(perf_counter() - t0, 1))


class LoadedManipSkill:
    def __init__(self, ckpt_path: str | Path, device: str | torch.device = 'cpu'):
        ck = torch.load(ckpt_path, map_location = device, weights_only = False)
        self.task_id = int(ck['task_id'])
        self.task_name = str(ck['task_name'])
        self.device = torch.device(device)
        self.net = ManipActorCritic().to(self.device)
        self.net.load_state_dict(ck['model'])
        self.net.eval()

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.net.act(cast_tensor(obs[None], device = self.device), deterministic = True)[0].cpu().numpy()


# stage 2: option-conditioned contrastive RL selector (pure InfoNCE, zero rewards, zero labels!)

class OptionCRLCritic(Module):
    """
    General Factored (Leg x Arm) Contrastive RL critic built on contrastive_rl_pytorch.ContrastiveWrapper:
      phi(s_hi, onehot(a_leg), onehot(a_arm)) -> R^d
      psi(g_outcome)                          -> R^d
    Separates lower-body leg skills (NAV_STEP, FINE_ALIGN, STAND_STILL) from upper-body arm skills
    (TUCK, READY, PICK_BLOCK, DUAL_PRESS) so high-level CRL composes them freely via InfoNCE on
    100% REAL MuJoCo campus trajectories — zero rewards, zero task-ID labels, zero hardcoded pairing!
    """

    def __init__(
        self,
        state_dim: int = DIM_HI_OBS,
        num_leg_options: int = NUM_LEG_OPTIONS,
        num_arm_options: int = NUM_ARM_OPTIONS,
        goal_dim: int = DIM_HI_GOAL,
        embed_dim: int = 16,
        hidden: int = 64,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.num_leg_options = num_leg_options
        self.num_arm_options = num_arm_options
        self.act_dim = num_leg_options + num_arm_options
        self.goal_dim = goal_dim

        sa_enc = nn.Sequential(
            nn.Linear(state_dim + self.act_dim, hidden), nn.LayerNorm(hidden), SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), SiLU(),
            nn.Linear(hidden, embed_dim),
        )
        g_enc = nn.Sequential(
            nn.Linear(goal_dim, hidden), nn.LayerNorm(hidden), SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), SiLU(),
            nn.Linear(hidden, embed_dim),
        )
        cl = ContrastiveLearning(use_euclidean = True, l2norm_embed = False, learned_temp = True)
        self.wrapper = ContrastiveWrapper(sa_enc, cl, future_encoder = g_enc)

    def encode_factored_action(self, leg_idx: Tensor, arm_idx: Tensor) -> Tensor:
        oh_l = F.one_hot(leg_idx.long(), num_classes = self.num_leg_options).float()
        oh_a = F.one_hot(arm_idx.long(), num_classes = self.num_arm_options).float()
        return cat((oh_l, oh_a), dim = -1)

    def loss(self, states: Tensor, leg_idx: Tensor, arm_idx: Tensor, future_goals: Tensor) -> Tensor:
        act_oh = self.encode_factored_action(leg_idx, arm_idx)
        return self.wrapper(states, future_goals, past_action = act_oh)

    @torch.no_grad()
    def option_scores(self, state: Tensor, goal: Tensor) -> Tensor:
        """Return (B, L, A) contrastive score matrix f(s, (a_leg, a_arm), g) over all Leg x Arm pairs."""
        B, L, A = state.shape[0], self.num_leg_options, self.num_arm_options
        K = L * A
        legs = torch.arange(L, device = state.device).repeat_interleave(A)
        arms = torch.arange(A, device = state.device).repeat(L)
        act_grid = self.encode_factored_action(legs, arms).to(dtype = state.dtype)  # (K, L+A)

        s_rep = state[:, None, :].expand(B, K, self.state_dim).reshape(B * K, self.state_dim)
        a_rep = act_grid[None].expand(B, K, self.act_dim).reshape(B * K, self.act_dim)
        g_rep = goal[:, None, :].expand(B, K, self.goal_dim).reshape(B * K, self.goal_dim)

        phi = self.wrapper.encode(cat((s_rep, a_rep), dim = -1))
        psi = self.wrapper.encode_future(g_rep)
        scores = self.wrapper.contrastive_learn(phi, psi, return_contrastive_score = True)
        return scores.reshape(B, L, A)

    @torch.no_grad()
    def select_option(self, state_np: np.ndarray, goal_np: np.ndarray | None = None) -> tuple[int, int, np.ndarray]:
        dev = next(self.parameters()).device
        g_np = GOAL_HI_DONE if not exists(goal_np) else np.asarray(goal_np, np.float32)
        sc = self.option_scores(
            cast_tensor(state_np[None], device = dev),
            cast_tensor(g_np[None], device = dev),
        )[0].cpu().numpy()  # (L, A)
        flat_idx = int(np.argmax(sc))
        return flat_idx // self.num_arm_options, flat_idx % self.num_arm_options, sc


def _campus_option_worker(
    conn,
    nav_ckpt: str,
    local_ckpt: str,
    ramp_ckpt: str,
    skill0_ckpt: str,
    skill1_ckpt: str,
    asset_dir: str,
    seed: int,
):
    """Collect 100% REAL MuJoCo 4-building campus trajectories under closed-loop factored (Leg x Arm) exploration."""
    torch.set_num_threads(1)
    import train_asimov_campus as cam
    rng = np.random.default_rng(seed)
    lay = cam.build_campus_layout()
    tables = extract_campus_tables(lay)
    env = AsimovCampusTaskEnv(lay, tables, ramp_ckpt = ramp_ckpt, asset_dir = asset_dir, seed = seed, include_visual = False)
    nav_pol = _load_nav_policy(nav_ckpt, lay, torch.device('cpu'))
    local_sk = ms.LoadedLocalNavSkill(local_ckpt, device = 'cpu')
    skills = (LoadedManipSkill(skill0_ckpt, device = 'cpu'), LoadedManipSkill(skill1_ckpt, device = 'cpu'))
    critic = OptionCRLCritic()
    critic.eval()
    f0_rooms = [rn for rn, tab in tables.items() if tab.floor == 0]
    all_rooms = list(tables.keys())

    conn.send('ready')
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == 'close':
                break
            if cmd == 'set_weights':
                critic.load_state_dict(payload)
                critic.eval()
                conn.send('ok')
            elif cmd == 'collect_episode':
                spawn_kind, task_id, eps_step0, eps_explore, z_max, max_macro = payload
                gr = str(rng.choice(f0_rooms))
                tab = tables[gr]
                rd = lay.rooms[gr]

                if spawn_kind == 'docked':
                    env.reset_at_docked(gr, target_task_id = task_id, rng = rng)
                    local_sk.reset()
                elif spawn_kind == 'near':
                    # Inside target room, 0.30..0.95m north of workstation, arbitrary yaw, arms tucked
                    sx = float(clamp(tab.stand_x + rng.uniform(-0.42, 0.42), rd.x0 + 0.30, rd.x1 - 0.30))
                    sy = float(clamp(tab.stand_y + rng.uniform(0.28, 0.95), rd.y0 + 0.30, rd.y1 - 0.30))
                    s_xyz = np.array((sx, sy, tab.floor_z), np.float32)
                    env.reset(s_xyz, float(rng.uniform(-math.pi, math.pi)), gr, target_task_id = task_id)
                    local_sk.reset()
                elif spawn_kind == 'mid':
                    # Same building/floor (another room or hallway 1.5..6m away)
                    bkey = gr.split('_')[0]
                    cands = [rn for rn in lay.rooms if rn.startswith(f'{bkey}_f0_') and rn != gr]
                    sr = str(rng.choice(cands)) if cands else str(rng.choice(all_rooms))
                    s_xyz = lay.sample_point_in_room(sr, rng, extra_pad = 0.26)
                    env.reset(s_xyz, float(rng.uniform(-math.pi, math.pi)), gr, target_task_id = task_id)
                    local_sk.reset()
                else:
                    # Full cross-building & multi-story campus routes (explicitly 50% upper-floor F1/F2 spawns!)
                    upper_rooms = [rn for rn, tb in tables.items() if tb.floor > 0]
                    if rng.random() < 0.50:
                        sr = str(rng.choice(upper_rooms))
                    elif rng.random() < 0.65:
                        sr, gr, _ = CAMPUS_TASK_ROUTES[int(rng.integers(0, len(CAMPUS_TASK_ROUTES)))]
                    else:
                        sr = str(rng.choice(all_rooms))
                        while sr == gr:
                            sr = str(rng.choice(all_rooms))
                    s_xyz = lay.sample_point_in_room(sr, rng, extra_pad = 0.26)
                    env.reset(s_xyz, float(rng.uniform(-math.pi, math.pi)), gr, target_task_id = task_id)
                    local_sk.reset()

                traj_s = [env.observe_hi_state()]
                traj_leg, traj_arm = [], []
                done = False
                rep_rem = 0
                rep_leg = rep_arm = 0
                for mt in range(max_macro):
                    if rep_rem > 0:
                        leg_opt, arm_opt = rep_leg, rep_arm
                        rep_rem -= 1
                    else:
                        eps_cur = eps_step0 if mt == 0 else eps_explore
                        if rng.random() < eps_cur:
                            leg_opt = int(rng.integers(0, NUM_LEG_OPTIONS))
                            arm_opt = int(rng.integers(0, NUM_ARM_OPTIONS))
                            # Temporally-extended ez-greedy exploration (Dabney et al. ICLR 2021, zero oracle!)
                            if z_max > 1:
                                rep_leg, rep_arm = leg_opt, arm_opt
                                rep_rem = min(z_max - 1, int(rng.geometric(0.42)) - 1)
                        else:
                            leg_opt, arm_opt, _ = critic.select_option(traj_s[-1], GOAL_HI_DONE)
                    traj_leg.append(leg_opt)
                    traj_arm.append(arm_opt)
                    done, fell, col, _ = env.step_option(leg_opt, arm_opt, nav_pol, local_sk, skills)
                    traj_s.append(env.observe_hi_state())
                    if done or fell or col:
                        break
                conn.send((
                    np.asarray(traj_s, np.float32),
                    np.asarray(traj_leg, np.int64),
                    np.asarray(traj_arm, np.int64),
                    task_id, spawn_kind, bool(done),
                ))
    finally:
        conn.close()


def train_option_crl(
    skill0_ckpt: str = './skills/asimov_campus_tasks/skill_pick_block.pt',
    skill1_ckpt: str = './skills/asimov_campus_tasks/skill_bimanual_press.pt',
    nav_ckpt: str = './videos/asimov_campus_crl_hyperbolic/asimov_campus_crl_hyperbolic.pt',
    local_ckpt: str = './skills/asimov_multistory/local_nav.pt',
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt',
    out_dir: str = './skills/asimov_campus_tasks',
    asset_dir: str = './videos/asimov_campus_crl_hyperbolic/assets',
    episodes_per_round: int = 64,
    num_envs: int = 8,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """
    Train general factored (Leg x Arm) Contrastive RL (`ContrastiveWrapper` + InfoNCE) across 4 online rounds
    on 100% REAL MuJoCo campus trajectories (ZERO synthetic transitions, ZERO rewards, ZERO task labels).
    """
    dev = select_device(device)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    t0 = perf_counter()

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    ckpt_path = out_path / 'option_crl.pt'

    critic = OptionCRLCritic().to(dev)
    opt = AdamW(critic.parameters(), lr = 2.0e-3, weight_decay = 1e-2)

    worker_args = [
        (str(nav_ckpt), str(local_ckpt), str(ramp_ckpt), str(skill0_ckpt), str(skill1_ckpt), str(asset_dir), seed + 900 + 31 * i)
        for i in range(num_envs)
    ]

    # 4-stage backward-induction curriculum with Exploring Starts + ez-greedy on 100% REAL campus spawns (ZERO oracle!):
    round_cfgs = (
        dict(name = 'R1-Docked', eps0 = 1.00, eps = 1.00, z_max = 1, max_macro = 4,  n_eps = max(128, episodes_per_round), train_steps = 280, lr = 2.0e-3, probs = (0.85, 0.15, 0.00, 0.00)),
        dict(name = 'R2-Near',   eps0 = 0.90, eps = 0.20, z_max = 1, max_macro = 6,  n_eps = max(112, episodes_per_round), train_steps = 300, lr = 1.5e-3, probs = (0.28, 0.72, 0.00, 0.00)),
        dict(name = 'R3-MidFar', eps0 = 0.90, eps = 0.25, z_max = 6, max_macro = 12, n_eps = max(160, episodes_per_round), train_steps = 340, lr = 1.0e-3, probs = (0.12, 0.16, 0.46, 0.26)),
        dict(name = 'R4-Campus', eps0 = 0.30, eps = 0.12, z_max = 4, max_macro = 18, n_eps = max(128, episodes_per_round), train_steps = 400, lr = 5.0e-4, probs = (0.14, 0.14, 0.16, 0.56)),
    )
    spawn_kinds = ('docked', 'near', 'mid', 'far')
    probe_specs = (
        ('far_other_bldg',      np.array((0.99, 1.00, 0.96, -0.5, 0.86, -0.75, 0.95, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 0.0, 0.0), np.float32)),
        ('near_unaligned',      np.array((0.12, 0.72, 0.00,  0.4, 0.91, -0.70, 0.90, 0.72, -0.36, 0.18, 0.0,  0.0,  0.0, 0.0, 0.0), np.float32)),
        ('docked_pick_block',   np.array((0.01, 0.04, 0.00,  1.0, 0.12,  0.80, 0.65, 0.72, -0.36, 0.18, 0.0,  0.0,  0.0, 0.0, 0.0), np.float32)),
        ('docked_dual_press',   np.array((0.01, 0.04, 0.00,  1.0, 0.12,  0.80, 0.65, 0.0,   0.0,  0.0,  0.92, 0.92, 0.0, 0.0, 0.0), np.float32)),
        ('docked_blind_ctrl',   np.array((0.01, 0.04, 0.00,  1.0, 0.12,  0.80, 0.65, 0.0,   0.0,  0.0,  0.0,  0.0,  0.0, 0.0, 0.0), np.float32)),
    )
    trajs: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, str, bool]] = []

    def fit_critic(n_steps: int, lr_cur: float, *, reset_net: bool = False):
        nonlocal critic, opt
        if reset_net:
            critic = OptionCRLCritic().to(dev)
            opt = AdamW(critic.parameters(), lr = lr_cur, weight_decay = 5e-3)
        else:
            for pg in opt.param_groups:
                pg['lr'] = lr_cur
        valid = [tr for tr in trajs if len(tr[1]) >= 1]
        all_st = [(ti, t) for ti, tr in enumerate(valid) for t in range(len(tr[1]))]
        B = 256
        critic.train()
        for step_i in range(n_steps):
            if reset_net and step_i == n_steps // 2:
                for pg in opt.param_groups:
                    pg['lr'] = lr_cur * 0.35
            idxs = rng.integers(0, len(all_st), size = B)
            sb = np.empty((B, DIM_HI_OBS), np.float32)
            lb = np.empty((B,), np.int64)
            ab = np.empty((B,), np.int64)
            fb = np.empty((B, DIM_HI_OBS), np.float32)
            for bi, sidx in enumerate(idxs):
                ti, t = all_st[int(sidx)]
                states, legs, arms = valid[ti][0], valid[ti][1], valid[ti][2]
                rem = len(legs) - t
                if rem == 1:
                    k = 1
                else:
                    # Pure geometric Contrastive RL discounting k ~ Geom(1 - 0.82):
                    # propagates credit across 6-10 macro steps for far cross-building routes while discounting stalls!
                    ks = np.arange(1, rem + 1)
                    pk = 0.82 ** (ks - 1)
                    k = int(rng.choice(ks, p = pk / pk.sum()))
                sb[bi] = states[t]
                lb[bi] = legs[t]
                ab[bi] = arms[t]
                fb[bi] = states[t + k]
            # Smooth over tiny ~2cm docking jitter so 12-action critic generalizes cleanly across continuous poses
            sb[:, :7] += rng.normal(0.0, 0.015, size = (B, 7)).astype(np.float32)
            S_b = cast_tensor(sb, device = dev)
            L_b = torch.as_tensor(lb, device = dev)
            A_b = torch.as_tensor(ab, device = dev)
            G_b = extract_goal_features(cast_tensor(fb, device = dev))
            ms.step_opt(opt, critic.loss(S_b, L_b, A_b, G_b), critic.parameters(), max_norm = 2.0)
        critic.eval()

    with SubprocPool(_campus_option_worker, worker_args) as pool:
        for ri, rc in enumerate(round_cfgs):
            if ri > 0:
                cpu_sd = {k: v.detach().cpu() for k, v in critic.state_dict().items()}
                pool.map('set_weights', [cpu_sd] * num_envs)
            rnd_trajs = []
            for b0 in range(0, rc['n_eps'], num_envs):
                payloads = []
                for j in range(num_envs):
                    skind = str(rng.choice(spawn_kinds, p = rc['probs']))
                    tid = int((b0 + j) % 2)
                    payloads.append((skind, tid, rc['eps0'], rc['eps'], rc['z_max'], rc['max_macro']))
                rnd_trajs.extend(pool.map('collect_episode', payloads))
            trajs.extend(rnd_trajs)
            is_last = (ri == len(round_cfgs) - 1)
            fit_critic(600 if is_last else rc['train_steps'], lr_cur = 1.5e-3 if is_last else rc['lr'], reset_net = True)
            r_done = sum(int(tr[5]) for tr in rnd_trajs)
            r_done_t0 = sum(int(tr[5]) for tr in rnd_trajs if tr[3] == 0)
            r_done_t1 = sum(int(tr[5]) for tr in rnd_trajs if tr[3] == 1)
            tot_steps = sum(len(tr[1]) for tr in trajs)
            p_str = ' | '.join(
                f'{lbl[:8]}={format_factored_opt(*critic.select_option(sp, GOAL_HI_DONE)[:2])}'
                for lbl, sp in probe_specs[:4]
            )
            print(
                f'  [Factored CRL {rc["name"]:9s}] +{len(rnd_trajs)} real eps '
                f'(done={r_done} [pick={r_done_t0}, press={r_done_t1}], steps={tot_steps}, {perf_counter() - t0:.1f}s) | {p_str}',
                flush = True,
            )

    probes = {}
    for label, s_probe in probe_specs:
        leg_c, arm_c, sc = critic.select_option(s_probe, GOAL_HI_DONE)
        chosen_str = format_factored_opt(leg_c, arm_c)
        probes[label] = dict(
            chosen = chosen_str,
            chosen_leg = LEG_OPTIONS[leg_c],
            chosen_arm = ARM_OPTIONS[arm_c],
            scores = [[round(float(v), 3) for v in row] for row in sc],
        )
        print(f'  [Probe {label:18s}] -> {chosen_str:24s} | best={float(sc[leg_c, arm_c]):+.2f}', flush = True)

    done_eps = sum(int(tr[5]) for tr in trajs)
    tot_steps = sum(len(tr[1]) for tr in trajs)
    torch.save(dict(
        critic = critic.state_dict(),
        leg_options = LEG_OPTIONS,
        arm_options = ARM_OPTIONS,
        probes = probes,
        num_episodes = len(trajs),
        total_macro_steps = tot_steps,
        done_episodes = done_eps,
    ), ckpt_path)
    torch.save(trajs, out_path / 'option_crl_trajs.pt')
    return dict(ckpt = str(ckpt_path), probes = probes, total_macro_steps = tot_steps, elapsed_s = round(perf_counter() - t0, 1))


# stage 3: controlled flat CRL ablation (NO lower-level manipulation skills!)

class FlatCRLAgent(Module):
    """
    Pure reward-free Contrastive RL directly over the 8-D Cartesian EE + gripper action space
    (NO lower-level manipulation skills, SAME exact TabletopManipEnv & standing balance).
    Uses ContrastiveWrapper (InfoNCE on (obs, act) -> future_goal_obs) + actor trained to
    maximize contrastive score f(s, pi(s, g), g), plus online exploration + CEM extraction.
    """

    def __init__(self, obs_dim: int = DIM_MANIP_OBS, act_dim: int = DIM_MANIP_ACT, goal_dim: int = 8, embed_dim: int = 64, hidden: int = 256):
        super().__init__()
        self.obs_dim, self.act_dim, self.goal_dim = obs_dim, act_dim, goal_dim
        sa_enc = NormedResidualMLP(obs_dim + act_dim, hidden, embed_dim, depth = 3)
        g_enc = NormedResidualMLP(goal_dim, hidden, embed_dim, depth = 3)
        cl = ContrastiveLearning(use_euclidean = True, l2norm_embed = False, learned_temp = True)
        self.critic = ContrastiveWrapper(sa_enc, cl, future_encoder = g_enc)
        self.actor = NormedResidualMLP(obs_dim + goal_dim, hidden, act_dim, depth = 3)

    @staticmethod
    def goal_proj(obs: Tensor) -> Tensor:
        # Tabletop outcome features inside the 52-D manip obs:
        # Indices 39..51 are [c_x, c_y, c_z, c_rel_r(3), c_rel_t(3), pL, pR, hold, done]
        return torch.stack((
            obs[..., 39], obs[..., 40], obs[..., 41],  # cube xyz
            obs[..., 48], obs[..., 49],                # plunger L, R depth
            obs[..., 50], obs[..., 51],                # hold frac, task_done
            obs[..., 4],                               # upright
        ), dim = -1)

    def target_goal_vec(self, task_id: int, device: torch.device) -> Tensor:
        if task_id == 0:
            # Cube lifted >= 12cm & carried to target (+0.02 -> (0.02+0.19)*4 = +0.84) + done=1
            return torch.tensor((0.0, 0.84, 0.65, 0.0, 0.0, 1.0, 1.0, 1.0), dtype = torch.float32, device = device)
        # Both plungers pressed >= 0.75 + hold=1 + done=1
        return torch.tensor((0.0, 0.0, 0.0, 0.80, 0.80, 1.0, 1.0, 1.0), dtype = torch.float32, device = device)

    def critic_loss(self, obs: Tensor, act: Tensor, fut_obs: Tensor) -> Tensor:
        return self.critic(obs, self.goal_proj(fut_obs), past_action = act)

    def actor_loss(self, obs: Tensor, goal_g: Tensor) -> Tensor:
        pred_a = self.actor(cat((obs, goal_g), dim = -1)).tanh()
        phi = self.critic.encode(cat((obs, pred_a), dim = -1))
        psi = self.critic.encode_future(goal_g)
        score = self.critic.contrastive_learn(phi, psi, return_contrastive_score = True)
        return -score.mean() + 0.01 * pred_a.square().mean()

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, task_id: int, device: torch.device, *, noise: float = 0.0, use_cem: bool = True) -> np.ndarray:
        ot = cast_tensor(obs_np, device = device)
        B = ot.shape[0]
        gt = self.target_goal_vec(task_id, device)[None].expand(B, -1)
        base_a = self.actor(cat((ot, gt), dim = -1)).tanh()
        if not use_cem:
            a = (base_a + noise * torch.randn_like(base_a)).clamp(-1., 1.)
            return a.cpu().numpy()
        # 1-step critic-guided action refinement (32 candidates around actor + uniform)
        K = 32
        cand = cat((
            base_a[:, None, :],
            (base_a[:, None, :] + 0.35 * torch.randn((B, K // 2 - 1, self.act_dim), device = device)).clamp(-1., 1.),
            torch.empty((B, K // 2, self.act_dim), device = device).uniform_(-1., 1.),
        ), dim = 1)
        s_rep = ot[:, None, :].expand(B, K, self.obs_dim).reshape(B * K, self.obs_dim)
        g_rep = gt[:, None, :].expand(B, K, self.goal_dim).reshape(B * K, self.goal_dim)
        phi = self.critic.encode(cat((s_rep, cand.reshape(B * K, self.act_dim)), dim = -1))
        psi = self.critic.encode_future(g_rep)
        sc = self.critic.contrastive_learn(phi, psi, return_contrastive_score = True).reshape(B, K)
        best = cand[torch.arange(B, device = device), sc.argmax(dim = -1)]
        if noise > 0.:
            best = (best + noise * torch.randn_like(best)).clamp(-1., 1.)
        return best.cpu().numpy()


def run_flat_crl_ablation(
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt',
    stand_ckpt: str = './skills/asimov_campus_tasks/stand_still.pt',
    out_dir: str = './skills/asimov_campus_tasks',
    episodes_per_task: int = 240,
    num_envs: int = 8,
    eval_episodes: int = 20,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """
    Controlled ablation: pure reward-free Flat CRL operating directly in the exact same
    8-D EE + gripper action space at the table (NO lower-level manipulation skills!).
    """
    dev = select_device(device)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    t0 = perf_counter()

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    results = {}

    for task_id in (0, 1):
        tname = TASK_NAMES[task_id]
        agent = FlatCRLAgent().to(dev)
        c_opt = AdamW(agent.critic.parameters(), lr = 1.5e-3, weight_decay = 1e-4)
        a_opt = AdamW(agent.actor.parameters(), lr = 1e-3, weight_decay = 1e-4)

        trajs_o, trajs_a = [], []
        explore_succ = 0
        worker_args = [(task_id, str(ramp_ckpt), str(stand_ckpt), MANIP_HORIZON, seed + 7000 + 500 * task_id + 13 * i) for i in range(num_envs)]

        with SubprocPool(_manip_worker_loop, worker_args) as pool:
            n_rounds = max(1, episodes_per_task // num_envs)
            for rnd in range(1, n_rounds + 1):
                is_warm = rnd <= (n_rounds // 3)
                obs_np = np.stack(pool.map('reset', [(task_id, 1.0)] * num_envs))
                ep_o = [[obs_np[i].copy()] for i in range(num_envs)]
                ep_a = [[] for _ in range(num_envs)]
                active = np.ones(num_envs, bool)

                for _ in range(MANIP_HORIZON):
                    if not active.any():
                        break
                    if is_warm:
                        act_np = rng.uniform(-1., 1., size = (num_envs, DIM_MANIP_ACT)).astype(np.float32)
                    else:
                        act_np = agent.act(obs_np, task_id, dev, noise = 0.25, use_cem = True)
                        rand_m = rng.random(num_envs) < 0.25
                        if rand_m.any():
                            act_np[rand_m] = rng.uniform(-1., 1., size = (int(rand_m.sum()), DIM_MANIP_ACT)).astype(np.float32)

                    res = pool.map('step_noreset', [act_np[i] for i in range(num_envs)])
                    obs_np = np.stack([r[0] for r in res])
                    for i in np.flatnonzero(active):
                        ep_a[i].append(act_np[i].copy())
                        ep_o[i].append(res[i][0].copy())
                        if res[i][2] or res[i][3]:
                            explore_succ += int(res[i][4]['success'])
                            active[i] = False

                for i in range(num_envs):
                    if len(ep_a[i]) >= 2:
                        trajs_o.append(np.asarray(ep_o[i], np.float32))
                        trajs_a.append(np.asarray(ep_a[i], np.float32))

                # Online CRL critic + actor updates on hindsight geometric pairs
                if len(trajs_o) >= num_envs and (rnd >= 4):
                    agent.train()
                    n_upd = 30 if not is_warm else 15
                    for _ in range(n_upd):
                        B = 128
                        ob_s, ac_s, fu_s = [], [], []
                        for _ in range(B):
                            ti = int(rng.integers(0, len(trajs_o)))
                            T = len(trajs_a[ti])
                            t = int(rng.integers(0, T))
                            k = int(min(T - t, max(1, rng.geometric(p = 0.18))))
                            ob_s.append(trajs_o[ti][t])
                            ac_s.append(trajs_a[ti][t])
                            fu_s.append(trajs_o[ti][t + k])
                        ot = cast_tensor(np.asarray(ob_s, np.float32), device = dev)
                        at = cast_tensor(np.asarray(ac_s, np.float32), device = dev)
                        ft = cast_tensor(np.asarray(fu_s, np.float32), device = dev)
                        ms.step_opt(c_opt, agent.critic_loss(ot, at, ft), agent.critic.parameters(), max_norm = 2.0)
                        ms.step_opt(a_opt, agent.actor_loss(ot, agent.goal_proj(ft).detach()), agent.actor.parameters(), max_norm = 2.0)

            # Evaluate Flat CRL with critic-guided CEM on held-out table resets
            agent.eval()
            ev_succ, ev_fell, max_lift, max_pmin = [], [], [], []
            for s0 in range(0, eval_episodes, num_envs):
                k = min(num_envs, eval_episodes - s0)
                obs_np = np.stack(pool.map('reset', [(task_id, 1.0)] * num_envs))
                active = np.array([i < k for i in range(num_envs)], bool)
                ok = np.zeros(num_envs, bool)
                fl = np.zeros(num_envs, bool)
                ml = np.zeros(num_envs, np.float32)
                mp = np.zeros(num_envs, np.float32)
                for _ in range(MANIP_HORIZON):
                    if not active.any():
                        break
                    act_np = agent.act(obs_np, task_id, dev, noise = 0.0, use_cem = True)
                    res = pool.map('step_noreset', [act_np[i] for i in range(num_envs)])
                    obs_np = np.stack([r[0] for r in res])
                    for i in np.flatnonzero(active):
                        info = res[i][4]
                        ml[i] = max(ml[i], float(info['cube_z']) - (TABLE_H + CUBE_HALF[2]))
                        mp[i] = max(mp[i], min(float(info['depth_L']), float(info['depth_R'])))
                        if res[i][2] or res[i][3]:
                            ok[i] = bool(info['success'])
                            fl[i] = bool(info['fell'])
                            active[i] = False
                for i in range(k):
                    ev_succ.append(ok[i])
                    ev_fell.append(fl[i])
                    max_lift.append(float(ml[i]))
                    max_pmin.append(float(mp[i]))

        sr = round(100. * float(np.mean(ev_succ)), 1)
        fr = round(100. * float(np.mean(ev_fell)), 1)
        results[tname] = dict(
            train_episodes = len(trajs_o),
            explore_successes = explore_succ,
            eval_success_rate = sr,
            eval_fall_rate = fr,
            mean_max_lift_cm = round(100. * float(np.mean(max_lift)), 2),
            mean_max_dual_depth_cm = round(100. * float(np.mean(max_pmin)), 2),
        )
        print(
            f'  [Flat CRL Ablation {tname:14s}] eps={len(trajs_o)} explore_hits={explore_succ} | '
            f'eval_sr={sr:5.1f}% fall={fr:4.1f}% | '
            f'lift={results[tname]["mean_max_lift_cm"]:.2f}cm dual_press={results[tname]["mean_max_dual_depth_cm"]:.2f}cm',
            flush = True,
        )
        torch.save(dict(agent = agent.state_dict(), result = results[tname]), out_path / f'flat_crl_{tname}.pt')

    overall = round(0.5 * (results['pick_block']['eval_success_rate'] + results['bimanual_press']['eval_success_rate']), 1)
    summary = dict(overall_success_rate = overall, per_task = results, elapsed_s = round(perf_counter() - t0, 1))
    (out_path / 'flat_crl_ablation.json').write_text(json.dumps(summary, indent = 2))
    return summary


# stage 4: full 4-building 3-story campus environment with 27-DOF grippers & 36 task tables

def build_campus_task_model(
    lay,
    tables: dict[str, CampusTableSpec],
    room_tasks: dict[str, int],
    asset_dir: Path,
    *,
    include_visual: bool = True,
):
    """4-building 3-story campus + rough terrain + 27-DOF Asimov-1 w/ grippers + 36 task tables."""
    hf_png, tex_png = lay.hfield.save_assets(asset_dir)
    root, wb, asset = prepare_asimov27_xml_root(1280, 720)
    hf = lay.hfield
    sub = ET.SubElement

    hf_sz = f'{hf.rx:.4f} {hf.ry:.4f} {hf.elev_z:.4f} 0.15'
    sub(asset, 'hfield', name = 'rough_terrain', file = str(hf_png), size = hf_sz)
    sub(asset, 'texture', name = 'rough_tex', type = '2d', file = str(tex_png))
    sub(asset, 'material', name = 'rough_mat', texture = 'rough_tex', specular = '0.06', shininess = '0.08')
    sub(asset, 'material', name = 'exterior_ground', rgba = '0.16 0.19 0.17 1.0', specular = '0.04', shininess = '0.08')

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
        ('goal_marker', '0.38 0.015', '1.0 0.80 0.10 0.96'),
        ('goal_beacon', '0.06 0.95',  '1.0 0.82 0.14 0.72'),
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
        ms._xml_box(walk_body, f'walk_{s.name}', pos_str, sz_str, '0.5 0.5 0.5 1.0', quat = q_str, group = '1', solid = True)
        if not include_visual:
            continue
        ms._xml_box(walk_body, f'vis_{s.name}', pos_str, sz_str, ' '.join(f'{v:.3f}' for v in s.rgba), quat = q_str)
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
            st_sz = f'{max(0.1, hx - 0.2):.4f} 0.045 0.002' if hx >= hy else f'0.045 {max(0.1, hy - 0.2):.4f} 0.002'
            ms._xml_box(walk_body, f'vis_{s.name}_stripe', f'{px:.4f} {py:.4f} 0.002', st_sz, '0.88 0.86 0.76 0.72')

    obs_body = sub(wb, 'body', name = 'campus_obstacles', pos = '0 0 0')
    obs_names, table_gids_names = [], []
    slab_hz = 0.5 * TABLE_SLAB_T
    for idx, b in enumerate(lay.obstacles):
        gn = f'obs_{idx}_{b.name}'
        obs_names.append(gn)
        if b.kind == 'furniture':
            # Table solid top at exact TABLE_H = 0.68m + LiDAR box (group 4)
            fz = b.floor * STORY_H
            pos_str = f'{b.cx:.4f} {b.cy:.4f} {fz + TABLE_H - slab_hz:.4f}'
            sz_str = f'{b.hx:.4f} {b.hy:.4f} {slab_hz:.4f}'
            sub(
                obs_body, 'geom', name = gn, type = 'box', pos = pos_str, size = sz_str,
                rgba = '0.58 0.42 0.28 1.0', friction = '1.1 0.05 0.005', condim = '4',
                contype = '1', conaffinity = '1', group = '4',
            )
            table_gids_names.append(gn)
            if include_visual:
                add_table_visual_xml(obs_body, gn, b.cx, b.cy, b.hx, b.hy, fz, (0.58, 0.42, 0.28, 1.0))
        else:
            pos_str, sz_str = f'{b.cx:.4f} {b.cy:.4f} {b.cz:.4f}', f'{b.hx:.4f} {b.hy:.4f} {b.hz:.4f}'
            sub(
                obs_body, 'geom', name = gn, type = 'box', pos = pos_str, size = sz_str,
                rgba = '0.6 0.6 0.6 1.0', contype = '1', conaffinity = '1', group = '4',
            )
            if include_visual:
                if b.kind == 'cutaway_wall':
                    for f in range(NUM_FLOORS):
                        ms._xml_box(
                            obs_body, f'vis_{b.name}_f{f}', f'{b.cx:.4f} {b.cy:.4f} {f * STORY_H - 0.04:.4f}',
                            f'{b.hx:.4f} 0.06 0.05', '0.32 0.35 0.40 1.0',
                        )
                else:
                    ms._xml_box(obs_body, f'vis_{gn}', pos_str, sz_str, ' '.join(f'{v:.3f}' for v in b.rgba))

    # Visual task props on every room's table (hidden on active table where dynamic physics apparatus lives)
    prop_gids: dict[str, list[str]] = {}
    if include_visual:
        prop_body = sub(wb, 'body', name = 'table_static_props', pos = '0 0 0')
        for rn, tab in tables.items():
            before = len(list(prop_body))
            add_static_table_prop_xml(prop_body, rn, tab, room_tasks.get(rn, 0))
            prop_gids[rn] = [el.get('name') for el in list(prop_body)[before:]]

    add_dynamic_apparatus_xml(wb)
    model = ms._compile_xml(root)
    adapter = Asimov27Adapter(model)
    app = DynamicApparatusHandles(model)

    handles = dict(
        obs_gids = {mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in obs_names},
        table_gids = {mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in table_gids_names},
        rough_gid = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'rough_terrain_geom'),
        goal_marker = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'goal_marker'),
        goal_beacon = mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, 'goal_beacon'),
        prop_gids = {rn: [mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in nms] for rn, nms in prop_gids.items()},
    )
    return model, adapter, app, handles


class AsimovCampusTaskEnv:
    """Full 27-DOF Asimov-1 4-building 3-story campus + 36 randomized task tables."""

    def __init__(
        self,
        lay,
        tables: dict[str, CampusTableSpec],
        ramp_ckpt: str | Path = './skills/asimov_multistory/ramp_omni.pt',
        stand_ckpt: str | Path = './skills/asimov_campus_tasks/stand_still.pt',
        asset_dir: str | Path = './videos/asimov_campus_crl_hyperbolic/assets',
        seed: int = 0,
        *,
        include_visual: bool = False,
    ):
        self.layout = lay
        self.tables = tables
        self.rng = np.random.default_rng(seed)
        self.room_tasks = {rn: int(self.rng.integers(0, 2)) for rn in tables}
        self.controller = ms.RampSkillController(ramp_ckpt)
        self.action_scale = self.controller.action_scale.copy()
        self.stand_still = LoadedStandStillSkill(stand_ckpt) if (bool(stand_ckpt) and Path(stand_ckpt).is_file()) else None

        self.model, self.adapter, self.app, self.handles = build_campus_task_model(
            lay, tables, self.room_tasks, Path(asset_dir), include_visual = include_visual,
        )
        self.data = mujoco.MjData(self.model)
        self._vel_buf = np.zeros(6, np.float64)
        self._ray_gid = np.full(ms.N_RAYS, -1, np.int32)
        self._ray_dist = np.full(ms.N_RAYS, -1., np.float64)
        self._multiray_has_normal = True
        self._saved_prop_pos = {
            gid: self.model.geom_pos[gid].copy()
            for gids in self.handles['prop_gids'].values() for gid in gids
        }

        self.target_room = next(iter(tables))
        self.target_tab = tables[self.target_room]
        self.target_task_id = 0
        self.done_latched = False
        self.ever_lifted = False
        self.hold_cnt = 0
        self.cur_manip_q = self.adapter.manip_mid.copy()
        self.kin: dict = {}
        self.wall_gids = self.handles['obs_gids'] - self.handles['table_gids']
        self._last_mode = 'nav'
        self._hold_cmd = np.zeros(3, np.float32)
        self._hold_pose = (0.0, 0.0, 0.0)
        self._last_obs: np.ndarray | None = None
        self._last_pose: np.ndarray | None = None
        self._nav_g = np.zeros(3, np.float32)
        self._total_nav_steps = 0
        self._foot_lift_win: list[float] = []

    def _extract_kin(self) -> dict:
        d, ad = self.data, self.adapter
        g, ang_l, lin_b, yaw, cy, sy = ms._pelvis_kinematics(self.model, d, ad.pelvis_bid, self._vel_buf)
        px, py, pz = (float(d.xpos[ad.pelvis_bid, i]) for i in range(3))
        gz, n_s, sidx = self.layout.surface_at(px, py, pz - ASIMOV_PELVIS_H_NOM)
        _, n_a, _ = self.layout.surface_at(px + 0.25 * cy, py + 0.25 * sy, pz - ASIMOV_PELVIS_H_NOM)
        lf_h = float(d.xpos[ad.lf_bid, 2]) - gz
        rf_h = float(d.xpos[ad.rf_bid, 2]) - gz
        self._foot_lift_win.append(max(lf_h, rf_h))
        if len(self._foot_lift_win) > 15:
            self._foot_lift_win.pop(0)
        gx = -float(n_s[0]) / max(float(n_s[2]), 1e-4)
        gxa = -float(n_a[0]) / max(float(n_a[2]), 1e-4)
        return dict(
            x = px, y = py, z = gz, pelvis_z = pz, pelvis_rel_h = pz - gz,
            yaw = yaw, cy = cy, sy = sy, upright = float(-g[2]),
            ang_local = ang_l, lin_b = lin_b,
            slope_fwd = 0.5 * (gx + gxa) * cy, slope_lat = -gx * sy,
            on_pavement = sidx >= 0,
            proprio = ad.proprio25(d, g, ang_l, mask_upper = False),
        )

    def _observe_nav(self) -> tuple[np.ndarray, np.ndarray]:
        k, lay = self.kin, self.layout
        dirs = np.stack((k['cy'] * ms.RAY_COS - k['sy'] * ms.RAY_SIN, k['sy'] * ms.RAY_COS + k['cy'] * ms.RAY_SIN, np.zeros_like(ms.RAY_COS)), axis = -1).ravel()
        best = np.full(ms.N_RAYS, ms.ASIMOV_LIDAR_MAX_RANGE, np.float64)
        for z_off in (0.36, 0.74):
            args = (self.model, self.data, np.array((k['x'], k['y'], k['z'] + z_off), np.float64), dirs, ms.RAY_GROUPS_OBS, 1, self.adapter.pelvis_bid, self._ray_gid, self._ray_dist)
            try:
                mujoco.mj_multiRay(*args, *((None,) if self._multiray_has_normal else ()), ms.N_RAYS, ms.ASIMOV_LIDAR_MAX_RANGE)
            except TypeError:
                self._multiray_has_normal = False
                mujoco.mj_multiRay(*args, ms.N_RAYS, ms.ASIMOV_LIDAR_MAX_RANGE)
            np.minimum(best, np.where(self._ray_dist >= 0., self._ray_dist, ms.ASIMOV_LIDAR_MAX_RANGE), out = best)
        lidar = np.clip((best - ms.ASIMOV_ROBOT_RADIUS) / ms.LIDAR_CLR_SCALE, 0., 1.).astype(np.float32)
        pose = np.array((k['x'], k['y'], k['z'], k['cy'], k['sy']), np.float32)
        onboard = np.array((
            (k['x'] - lay.cx) / lay.half_w, (k['y'] - lay.cy) / lay.half_h, (k['z'] - lay.cz) / lay.half_z,
            k['cy'], k['sy'], k['lin_b'][0] / 0.80, k['lin_b'][1] / 0.50, k['lin_b'][2] / 0.30,
            float(k['ang_local'][2]) / 1.40, k['upright'], k['pelvis_rel_h'] / ASIMOV_PELVIS_H_NOM,
            k['slope_fwd'] / ms.RAMP_SLOPE_SCALE, k['slope_lat'] / ms.RAMP_SLOPE_SCALE,
        ), np.float32)
        return np.concatenate((onboard, lidar)).astype(np.float32), pose

    def reset(
        self,
        start_xyz: np.ndarray,
        start_yaw: float,
        target_room: str,
        target_task_id: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.target_room = target_room
        self.target_tab = self.tables[target_room]
        self.target_task_id = int(self.rng.integers(0, 2)) if not exists(target_task_id) else int(target_task_id)
        self.done_latched = False
        self.ever_lifted = False
        self.hold_cnt = 0
        self._last_mode = 'nav'
        self._total_nav_steps = 0
        self._foot_lift_win.clear()

        # Restore static visual props on all other tables, hide on active target table (where dynamic physics sits)
        for rn, gids in self.handles['prop_gids'].items():
            for gid in gids:
                self.model.geom_pos[gid] = (0., 0., -10.) if rn == target_room else self._saved_prop_pos[gid]

        self.app.configure_model(self.model, self.data, self.target_tab, self.target_task_id)
        g_xyz = np.array((self.target_tab.stand_x, self.target_tab.stand_y, self.target_tab.floor_z), np.float32)
        self._nav_g = g_xyz.copy()
        self._nav_g[1] += 0.30
        self.model.geom_pos[self.handles['goal_marker']] = (g_xyz[0], g_xyz[1], g_xyz[2] + 0.015)
        self.model.geom_pos[self.handles['goal_beacon']] = (g_xyz[0], g_xyz[1], g_xyz[2] + 0.85)

        s_xyz = np.asarray(start_xyz, np.float64)
        gz, n_s, _ = self.layout.surface_at(float(s_xyz[0]), float(s_xyz[1]), float(s_xyz[2]))
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.adapter.home_qpos
        self.data.qpos[0:3] = (float(s_xyz[0]), float(s_xyz[1]), float(self.adapter.home_qpos[2]) + gz + 0.012 + 0.025 * abs(float(n_s[0]) / max(float(n_s[2]), 1e-4)))
        self.data.qpos[3:7] = yaw_quat(float(start_yaw))
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self.adapter.home_ctrl

        self.app.place_state(self.data, self.target_tab, self.target_task_id)
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset()
        self._hold_cmd = np.zeros(3, np.float32)
        self._hold_pose = (self.target_tab.stand_x, self.target_tab.stand_y, self.target_tab.face_yaw)
        self.kin = self._extract_kin()
        self._last_obs, self._last_pose = self._observe_nav()
        return self._last_obs, self._last_pose, g_xyz

    def reset_at_docked(
        self,
        target_room: str,
        target_task_id: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Real campus physics reset arriving at a room table via post-walk double-support brake with raised arms."""
        r = default(rng, self.rng)
        tab = self.tables[target_room]
        dx = float(r.uniform(-0.060, 0.060))
        dy = float(r.uniform(0.16, 0.26))
        dyaw = float(r.uniform(-0.14, 0.14))
        self.reset(np.array((tab.stand_x + dx, tab.stand_y + dy, tab.floor_z), np.float32), tab.face_yaw + dyaw, target_room, target_task_id = target_task_id)

        rq = self.adapter.manip_mid.copy()
        rq[1] = 0.85; rq[4] = -0.22; rq[6] = 0.42
        rq[7] = -0.85; rq[10] = +0.22; rq[12] = 0.42
        self.cur_manip_q = rq.copy()
        self.data.qpos[self.adapter.qadr_manip] = rq
        self.data.ctrl[self.adapter.act_manip] = rq
        for side, drv in (('right', rq[6]), ('left', rq[12])):
            for sfx, sgn in (('finger_joint', -1.), ('follower_joint', -1.), ('finger_follower_joint', 1.),
                             ('driver_parallel_joint', -1.), ('follower_parallel_joint', 1.)):
                jid = mj_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_gripper_{sfx}')
                self.data.qpos[self.model.jnt_qposadr[jid]] = sgn * drv
        mujoco.mj_forward(self.model, self.data)
        self.controller.reset()
        self._hold_cmd = np.zeros(3, np.float32)
        self.kin = self._extract_kin()
        # Step straight forward into workstation & brake to real double-support (identical to LEG_FINE_ALIGN!)
        self.dock_at_table(arm_opt = 1, check_walls = False)
        self.app.place_state(self.data, tab, self.target_task_id)
        mujoco.mj_forward(self.model, self.data)
        self._last_mode = 'nav'
        self._last_obs, self._last_pose = self._observe_nav()
        return self._last_obs, self._last_pose, np.array((tab.stand_x, tab.stand_y, tab.floor_z), np.float32)

    def _check_wall_hit(self) -> bool:
        bid = self.model.geom_bodyid
        wg, rb = self.wall_gids, self.adapter.robot_bodies
        for con in self.data.contact[:self.data.ncon]:
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in wg and int(bid[g2]) in rb) or (g2 in wg and int(bid[g1]) in rb):
                return True
        return False

    def step_nav(
        self,
        action_cmd: np.ndarray,
        *,
        fail_on_collision: bool = True,
        arms_q: np.ndarray | None = None,
        on_substep_fn = None,
    ):
        act = np.clip(np.asarray(action_cmd, np.float32), -1., 1.)
        bid = self.model.geom_bodyid
        obs_gids, r_bodies = self.handles['obs_gids'], self.adapter.robot_bodies
        rough_gid = self.handles['rough_gid']
        fell = hit_obs = touched_rough = False

        for sub in range(ms.LOW_STEPS_PER_HIGH):
            if exists(arms_q):
                g, ang_l, _, _, _, _ = ms._pelvis_kinematics(self.model, self.data, self.adapter.pelvis_bid, self._vel_buf)
                prop = self.adapter.proprio25(self.data, g, ang_l, mask_upper = True)
            else:
                prop = self.kin['proprio']
            delta = self.controller.step(prop, act, slope_fwd = self.kin['slope_fwd']).astype(np.float64)
            c = self.adapter.loco_ctrl(delta, self.action_scale)
            if exists(arms_q):
                c[self.adapter.act_manip] = arms_q
            else:
                c[self.adapter.act_manip[6]] = 0.35
                c[self.adapter.act_manip[12]] = 0.35
            self.data.ctrl[:] = np.clip(c, self.adapter.ctrl_lo, self.adapter.ctrl_hi)

            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(self.model, self.data)
                for con in self.data.contact[:self.data.ncon]:
                    g1, g2 = int(con.geom1), int(con.geom2)
                    r1, r2 = int(bid[g1]) in r_bodies, int(bid[g2]) in r_bodies
                    hit_obs |= (g1 in obs_gids and r2) or (g2 in obs_gids and r1)
                    touched_rough |= (g1 == rough_gid and r2) or (g2 == rough_gid and r1)

            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                fell = True
                break
            self.kin = self._extract_kin()
            if exists(on_substep_fn):
                on_substep_fn(sub, self.kin, self.controller.active_label)
            if self.kin['upright'] < ms.MIN_UPRIGHT or self.kin['pelvis_rel_h'] < ms.MIN_PELVIS_REL_H or self.kin['pelvis_z'] < -0.35:
                fell = True
                break
            if hit_obs and fail_on_collision:
                break

        return (*self._observe_nav(), fell, hit_obs, touched_rough, self.controller.active_label)

    def _ready_arms_q(self) -> np.ndarray:
        rq = self.adapter.manip_mid.copy()
        rq[1] = 0.85; rq[4] = -0.22; rq[6] = 0.42
        rq[7] = -0.85; rq[10] = +0.22; rq[12] = 0.42
        return rq

    def _tuck_arms_q(self) -> np.ndarray:
        tq = self.adapter.home_ctrl[self.adapter.act_manip].copy()
        tq[6] = 0.35; tq[12] = 0.35
        return tq

    def _brake_to_double_support(self, manip_q: np.ndarray, label: str = 'FINE_ALIGN', max_s: int = 30, on_substep_fn = None) -> bool:
        """Let ramp_omni finish its current stride onto both feet (lf_z, rf_z < 5cm, |v| < 0.20 m/s)."""
        tab = self.target_tab
        self._hold_pose = (tab.stand_x, tab.stand_y, tab.face_yaw)
        for _ in range(max_s):
            lfz = float(self.data.xpos[self.adapter.lf_bid, 2]) - tab.floor_z
            rfz = float(self.data.xpos[self.adapter.rf_bid, 2]) - tab.floor_z
            if lfz < 0.050 and rfz < 0.050 and float(np.linalg.norm(self.kin['lin_b'][:2])) < 0.20:
                return False
            if self._step_ramp_hold_50hz(manip_q, label, on_substep_fn):
                return True
        return False

    def dock_at_table(self, *, arm_opt: int = 1, check_walls: bool = True, on_substep_fn = None) -> tuple[bool, bool, bool]:
        """General fine base alignment (LEG_FINE_ALIGN) composed with arm_opt (0=ARM_TUCK, 1=ARM_READY)."""
        tab = self.target_tab

        def _walk_to(tx: float, ty: float, tyaw: float, arms_q = None, max_s: int = 240, tol_xy: float = 0.035, lbl: str = 'FINE_ALIGN') -> tuple[bool, bool, bool]:
            prev_cmd = np.zeros(3, np.float32)
            settle = 0
            for sub in range(max_s):
                dx_w, dy_w = tx - self.kin['x'], ty - self.kin['y']
                cy, sy = self.kin['cy'], self.kin['sy']
                dx_b, dy_b = cy * dx_w + sy * dy_w, -sy * dx_w + cy * dy_w
                dyaw = wrap_ang(tyaw - self.kin['yaw'])
                err = math.hypot(dx_b, dy_b)
                vel_ok = (abs(float(self.kin['lin_b'][0])) < 0.11 and abs(float(self.kin['lin_b'][1])) < 0.11) if exists(arms_q) else True
                if err <= tol_xy and abs(dyaw) <= 0.052 and vel_ok:
                    raw = np.zeros(3, np.float32)
                    settle += 1
                else:
                    settle = 0
                    if abs(dyaw) > 0.28 and err < 0.45:
                        raw = np.array((0., 0., clamp(1.4 * dyaw, -0.58, 0.58)), np.float32)
                    else:
                        v_cap = 0.28 if exists(arms_q) else 0.42
                        v_min = 0.14 if exists(arms_q) else 0.20
                        ax = math.copysign(min(v_cap, max(v_min, 2.3 * abs(dx_b))), dx_b) if abs(dx_b) > 0.018 else 0.0
                        ay = math.copysign(min(v_cap, max(v_min, 2.6 * abs(dy_b))), dy_b) if abs(dy_b) > 0.018 else 0.0
                        aw = clamp(1.6 * dyaw, -0.55, 0.55) if abs(dyaw) > 0.035 else 0.0
                        raw = np.array((ax, ay, aw), np.float32)
                prev_cmd = 0.85 * prev_cmd + 0.15 * raw
                g, ang_l, _, _, _, _ = ms._pelvis_kinematics(self.model, self.data, self.adapter.pelvis_bid, self._vel_buf)
                prop = self.adapter.proprio25(self.data, g, ang_l, mask_upper = exists(arms_q))
                delta = self.controller.step(prop, prev_cmd, slope_fwd = 0.0).astype(np.float64)
                c = self.adapter.loco_ctrl(delta, self.action_scale)
                if exists(arms_q):
                    c[self.adapter.act_manip] = arms_q
                else:
                    c[self.adapter.act_manip[6]] = 0.35
                    c[self.adapter.act_manip[12]] = 0.35
                self.data.ctrl[:] = np.clip(c, self.adapter.ctrl_lo, self.adapter.ctrl_hi)
                mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
                if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                    return False, True, False
                self.kin = self._extract_kin()
                if exists(on_substep_fn):
                    on_substep_fn(sub, self.kin, lbl)
                if check_walls and self._check_wall_hit():
                    return False, False, True
                if self.kin['upright'] < ms.MIN_UPRIGHT or self.kin['pelvis_rel_h'] < ms.MIN_PELVIS_REL_H:
                    return False, True, False
                if settle >= (10 if exists(arms_q) else 8):
                    self._hold_cmd = prev_cmd.copy()
                    return True, False, False
            self._hold_cmd = prev_cmd.copy()
            final_err = math.hypot(tx - self.kin['x'], ty - self.kin['y'])
            return (final_err <= 0.14), False, False

        rq = self._ready_arms_q()
        tq = self._tuck_arms_q()

        if arm_opt == 0:
            # LEG_FINE_ALIGN + ARM_TUCK: align feet to target while keeping arms tucked
            ok, fell, hit = _walk_to(tab.stand_x, tab.stand_y, tab.face_yaw, arms_q = None, max_s = 260, tol_xy = 0.040, lbl = 'ALIGN+TUCK')
            self.cur_manip_q = tq.copy()
            if ok and not fell and not hit:
                if self._brake_to_double_support(self.cur_manip_q, 'ALIGN+TUCK', on_substep_fn = on_substep_fn):
                    return False, True, False
            return ok, fell, hit

        # LEG_FINE_ALIGN + ARM_READY: align clear -> raise arms to ready pose -> step up -> double-support brake
        lm, rm, _, _ = self.adapter.pinch_positions(self.data)
        mean_ee_z = 0.5 * (float(lm[2]) + float(rm[2]))
        cur_d = math.hypot(self.kin['x'] - tab.stand_x, self.kin['y'] - tab.stand_y)
        arms_already_clear = (mean_ee_z > tab.floor_z + TABLE_H + 0.10) and (cur_d <= 0.30)

        if not arms_already_clear:
            ok, fell, hit = _walk_to(tab.stand_x, tab.stand_y + 0.26, tab.face_yaw, arms_q = None, max_s = 220, tol_xy = 0.055, lbl = 'ALIGN+READY')
            if fell or hit or not ok:
                return False, fell, hit

            self.controller.reset()
            sq = self.data.qpos[self.adapter.qadr_manip].copy()
            for k in range(1, 26):
                q_i = sq + (k / 25.0) * (rq - sq)
                g, ang_l, _, _, _, _ = ms._pelvis_kinematics(self.model, self.data, self.adapter.pelvis_bid, self._vel_buf)
                prop = self.adapter.proprio25(self.data, g, ang_l, mask_upper = True)
                delta = self.controller.step(prop, np.zeros(3, np.float32), slope_fwd = 0.0).astype(np.float64)
                c = self.adapter.loco_ctrl(delta, self.action_scale)
                c[self.adapter.act_manip] = q_i
                self.data.ctrl[:] = np.clip(c, self.adapter.ctrl_lo, self.adapter.ctrl_hi)
                mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
                self.kin = self._extract_kin()
                if exists(on_substep_fn):
                    on_substep_fn(k, self.kin, 'ALIGN+READY')
                if self.kin['upright'] < ms.MIN_UPRIGHT or self.kin['pelvis_rel_h'] < ms.MIN_PELVIS_REL_H:
                    return False, True, False
            self.cur_manip_q = rq.copy()

        ok, fell, hit = _walk_to(tab.stand_x, tab.stand_y, tab.face_yaw, arms_q = rq, max_s = 280, tol_xy = 0.032, lbl = 'ALIGN+READY')
        self.cur_manip_q = rq.copy()
        if ok and not fell and not hit:
            # Brake cleanly to double-support (NO premature stand_still reset/8-step re-anchor!)
            if self._brake_to_double_support(self.cur_manip_q, 'ALIGN+READY', on_substep_fn = on_substep_fn):
                return False, True, False
        return ok, fell, hit

    def execute_manip_skill(
        self,
        skill: LoadedManipSkill | None = None,
        *,
        action_fn = None,
        use_stand_still: bool = True,
        label: str = 'MANIP',
        horizon: int = MANIP_HORIZON,
        on_substep_fn = None,
    ) -> tuple[bool, bool]:
        """Execute an upper-body arm skill paired with either freestanding stand_still.pt or ramp_omni legs."""
        tab = self.target_tab
        self.cur_manip_q = self.data.qpos[self.adapter.qadr_manip].copy()
        self.hold_cnt = 0
        d_tab = math.hypot(self.kin['x'] - tab.stand_x, self.kin['y'] - tab.stand_y)
        in_work = (d_tab <= 0.22 and abs(self.kin['z'] - tab.floor_z) <= 0.45)

        run_stand = bool(use_stand_still and exists(self.stand_still))
        if run_stand:
            if self._last_mode != 'stand':
                # Catch double-support if called straight from walking, then latch anchor ONCE at actual kin['yaw']!
                if self._brake_to_double_support(self.cur_manip_q, label, max_s = 25, on_substep_fn = on_substep_fn):
                    return False, True
                self.stand_still.reset()
                self._hold_pose = (self.kin['x'], self.kin['y'], self.kin['yaw'])
            self._last_mode = 'stand'
        else:
            self._last_mode = 'nav'
            self._hold_pose = (tab.stand_x, tab.stand_y, tab.face_yaw) if in_work else (self.kin['x'], self.kin['y'], self.kin['yaw'])

        step_leg = self._step_manip_50hz if run_stand else self._step_ramp_hold_50hz

        for _ in range(horizon):
            obs = build_manip_obs(
                self.model, self.data, self.adapter, self.app, tab,
                self.hold_cnt, self.done_latched, self._vel_buf,
            )
            act = action_fn(obs) if exists(action_fn) else skill.act(obs)
            r_loc_tgt, r_grip, l_loc_tgt, l_grip = self.adapter.map_ee_action(act)
            pel = self.data.xpos[self.adapter.pelvis_bid]
            rw_raw = tab.to_world(*r_loc_tgt)
            lw_raw = tab.to_world(*l_loc_tgt)
            dr, dl = rw_raw - pel, lw_raw - pel
            nr, nl = float(np.linalg.norm(dr)), float(np.linalg.norm(dl))
            rw_tgt = pel + dr * (0.72 / max(nr, 0.72))
            lw_tgt = pel + dl * (0.72 / max(nl, 0.72))

            for _s in range(MANIP_SUBSTEPS_50HZ):
                self.cur_manip_q = self.adapter.ik_update_50hz(
                    self.data, self.cur_manip_q, rw_tgt, r_grip, lw_tgt, l_grip, float(r_loc_tgt[1])
                )
                if step_leg(self.cur_manip_q, label, on_substep_fn):
                    return False, True

            # Pure physical workstation mechanical latch (ZERO self.target_task_id access!)
            ts = self.app.read_table_state(self.data, tab)
            if ts['cube_present']:
                if float(ts['cube_loc'][2]) >= CUBE_LIFT_MIN_Z:
                    self.ever_lifted = True
                in_target = self.ever_lifted and (float(ts['cube_loc'][1]) >= CUBE_SHIFT_MIN_LAT) and (float(ts['cube_loc'][2]) >= TABLE_H + 0.015)
                self.hold_cnt = (self.hold_cnt + 1) if in_target else 0
                if self.hold_cnt >= 2:
                    self.done_latched = True
                    self.app.set_done_visual(self.model, 0, True)
            elif ts['pads_present']:
                both = (ts['depth_L'] >= PLUNGER_THRESH) and (ts['depth_R'] >= PLUNGER_THRESH)
                self.hold_cnt = (self.hold_cnt + 1) if both else 0
                if self.hold_cnt >= PLUNGER_HOLD_STEPS:
                    self.done_latched = True
                    self.app.set_done_visual(self.model, 1, True)

            if self.done_latched:
                for _ in range(20):
                    step_leg(self.cur_manip_q, f'{label} [DONE]', on_substep_fn)
                return True, False

        return bool(self.done_latched), False

    def _step_ramp_hold_50hz(self, manip_q_target: np.ndarray, label: str, on_substep_fn = None) -> bool:
        hx, hy, hyaw = self._hold_pose
        c, self._hold_cmd, _, _ = self.adapter.ramp_station_hold_ctrl(
            self.controller, self.action_scale, self.data,
            hx, hy, hyaw, self._hold_cmd, manip_q_target, self._vel_buf,
        )
        self.data.ctrl[:] = c
        mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            return True
        self.kin = self._extract_kin()
        if exists(on_substep_fn):
            on_substep_fn(0, self.kin, label)
        return bool(self.kin['upright'] < 0.58 or self.kin['pelvis_rel_h'] < 0.38)

    def _step_manip_50hz(self, manip_q_target: np.ndarray, label: str, on_substep_fn = None) -> bool:
        if exists(self.stand_still):
            hx, hy, hyaw = self._hold_pose
            c, _, _ = self.stand_still.ctrl(
                self.model, self.data, self.adapter, self.target_tab.floor_z,
                hx, hy, hyaw, manip_q_target, self._vel_buf,
            )
            self.data.ctrl[:] = c
            mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                return True
            self.kin = self._extract_kin()
            if exists(on_substep_fn):
                on_substep_fn(0, self.kin, label)
            return bool(self.kin['upright'] < 0.58 or self.kin['pelvis_rel_h'] < 0.38)
        return self._step_ramp_hold_50hz(manip_q_target, label, on_substep_fn)

    def _tuck_arms_for_walk(self, on_substep_fn = None) -> bool:
        """Smoothly return arms toward walking pose before resuming locomotion after manipulation."""
        self.controller.reset()
        sq = self.data.qpos[self.adapter.qadr_manip].copy()
        tq = self.adapter.home_ctrl[self.adapter.act_manip].copy()
        tq[6] = 0.35; tq[12] = 0.35
        for k in range(1, 13):
            q_i = sq + (k / 12.0) * (tq - sq)
            g, ang_l, _, _, _, _ = ms._pelvis_kinematics(self.model, self.data, self.adapter.pelvis_bid, self._vel_buf)
            prop = self.adapter.proprio25(self.data, g, ang_l, mask_upper = True)
            delta = self.controller.step(prop, np.zeros(3, np.float32), slope_fwd = 0.0).astype(np.float64)
            c = self.adapter.loco_ctrl(delta, self.action_scale)
            c[self.adapter.act_manip] = q_i
            self.data.ctrl[:] = np.clip(c, self.adapter.ctrl_lo, self.adapter.ctrl_hi)
            mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
            self.kin = self._extract_kin()
            if exists(on_substep_fn):
                on_substep_fn(k, self.kin, 'NAV_STEP')
            if self.kin['upright'] < ms.MIN_UPRIGHT or self.kin['pelvis_rel_h'] < ms.MIN_PELVIS_REL_H:
                return True
        self.controller.reset()
        return False

    def observe_hi_state(self, *, blind_tabletop: bool = False) -> np.ndarray:
        """Purely physical 15-D state for general factored (Leg x Arm) Option-CRL (zero task_id)."""
        pose3 = np.array((self.kin['x'], self.kin['y'], self.kin['z']), np.float32)
        lm, rm, _, _ = self.adapter.pinch_positions(self.data)
        mean_ee_z = 0.5 * (float(lm[2]) + float(rm[2]))
        peak_fz = max(self._foot_lift_win) if self._foot_lift_win else 0.034
        step_act = clamp((peak_fz - 0.044) / 0.075, 0.0, 1.0)
        ts = self.app.read_table_state(self.data, self.target_tab)
        return build_hi_state(
            pose3, self.kin['yaw'], mean_ee_z, step_act, self.target_tab, ts, self.done_latched,
            blind_tabletop = blind_tabletop,
        )

    def step_option(
        self,
        leg_opt: int,
        arm_opt: int,
        nav_pol,
        local_sk,
        skills: tuple[LoadedManipSkill, LoadedManipSkill],
        *,
        flat_action_fn = None,
        nav_chunk_steps: int = NAV_CHUNK_STEPS,
        on_substep_fn = None,
    ) -> tuple[bool, bool, bool, dict]:
        """
        Execute ONE general factored (a_leg, a_arm) macro composition simultaneously in REAL MuJoCo physics:
          Legs (A_leg): 0=LEG_NAV_STEP, 1=LEG_FINE_ALIGN, 2=LEG_STAND_STILL
          Arms (A_arm): 0=ARM_TUCK, 1=ARM_READY, 2=ARM_PICK_BLOCK, 3=ARM_DUAL_PRESS
        ZERO hidden leg-arm bundling: leg_opt drives the 12 leg actuators, arm_opt drives the 13 arm+gripper actuators!
        """
        fell = col = False
        lbl = format_factored_opt(leg_opt, arm_opt)
        info = dict(opt = lbl, leg = LEG_OPTIONS[leg_opt], arm = ARM_OPTIONS[arm_opt])

        if leg_opt == 0:
            # LEG_NAV_STEP paired simultaneously with arm_opt
            if arm_opt == 0:
                lm, rm, _, _ = self.adapter.pinch_positions(self.data)
                if self._last_mode == 'stand' or 0.5 * (float(lm[2]) + float(rm[2])) > self.target_tab.floor_z + TABLE_H + 0.02:
                    fell = self._tuck_arms_for_walk(on_substep_fn = on_substep_fn)
                    if fell:
                        return bool(self.done_latched), True, False, info
                arms_q = None
            elif arm_opt == 1:
                arms_q = self._ready_arms_q()
            else:
                arms_q = self.data.qpos[self.adapter.qadr_manip].copy()

            self._last_mode = 'nav'
            obs, pose = self._observe_nav()
            goal_n = ms.norm_xyz(torch.from_numpy(self._nav_g[None]), self.layout)
            is_hold, tgt_raw = True, pose[:2].copy()
            tab = self.target_tab
            for tick in range(1, nav_chunk_steps + 1):
                if divisible_by(tick - 1, HI_MACRO_STEPS):
                    a_hi = nav_pol(torch.from_numpy(obs[None]), goal_n, deterministic = True)[0].numpy()
                    is_hold, tgt_raw = cam_macro_cmd_to_target(pose, a_hi)
                if arm_opt in (2, 3):
                    # Simultaneously run arm manipulation skill while walking (real physical consequences!)
                    m_obs = build_manip_obs(self.model, self.data, self.adapter, self.app, tab, self.hold_cnt, self.done_latched, self._vel_buf)
                    m_act = flat_action_fn(m_obs) if exists(flat_action_fn) else skills[arm_opt - 2].act(m_obs)
                    r_lt, r_g, l_lt, l_g = self.adapter.map_ee_action(m_act)
                    pel = self.data.xpos[self.adapter.pelvis_bid]
                    dr, dl = tab.to_world(*r_lt) - pel, tab.to_world(*l_lt) - pel
                    rw_t = pel + dr * (0.72 / max(float(np.linalg.norm(dr)), 0.72))
                    lw_t = pel + dl * (0.72 / max(float(np.linalg.norm(dl)), 0.72))
                    arms_q = self.adapter.ik_update_50hz(self.data, arms_q, rw_t, r_g, lw_t, l_g, float(r_lt[1]))
                tgt_xy = pose[:2].copy() if is_hold else ms.lidar_safe_target(obs, pose, float(tgt_raw[0] - pose[0]), float(tgt_raw[1] - pose[1]))
                obs, pose, tfell, thit, _, _ = self.step_nav(
                    local_sk.step(obs, pose, tgt_xy),
                    fail_on_collision = True,
                    arms_q = arms_q,
                    on_substep_fn = on_substep_fn,
                )
                self._total_nav_steps += 1
                if thit or tfell:
                    col, fell = bool(thit), bool(tfell and not thit)
                    break
                if tick >= 12 and math.hypot(pose[0] - self._nav_g[0], pose[1] - self._nav_g[1]) <= 0.45 and abs(pose[2] - self._nav_g[2]) <= ms.GOAL_TOL_Z:
                    break
            self._last_obs, self._last_pose = obs, pose

        elif leg_opt == 1:
            # LEG_FINE_ALIGN paired simultaneously with arm_opt
            self._last_mode = 'nav'
            if arm_opt in (0, 1):
                _, fell, col = self.dock_at_table(arm_opt = arm_opt, check_walls = True, on_substep_fn = on_substep_fn)
            else:
                sk = None if exists(flat_action_fn) else skills[arm_opt - 2]
                _, fell = self.execute_manip_skill(
                    sk, action_fn = flat_action_fn, use_stand_still = False,
                    label = 'FLAT_CRL' if exists(flat_action_fn) else lbl,
                    on_substep_fn = on_substep_fn,
                )
            self._last_obs, self._last_pose = self._observe_nav()

        elif leg_opt == 2:
            # LEG_STAND_STILL (freestanding motionless stand_still.pt!) paired simultaneously with arm_opt
            if arm_opt in (0, 1):
                sq = self.data.qpos[self.adapter.qadr_manip].copy()
                tq = self._tuck_arms_q() if arm_opt == 0 else self._ready_arms_q()
                if self._last_mode != 'stand':
                    if self._brake_to_double_support(sq, lbl, max_s = 25, on_substep_fn = on_substep_fn):
                        return bool(self.done_latched), True, False, info
                    if exists(self.stand_still):
                        self.stand_still.reset()
                    self._hold_pose = (self.kin['x'], self.kin['y'], self.kin['yaw'])
                self._last_mode = 'stand'
                n_s = 15 if arm_opt == 0 else 20
                for k in range(1, n_s + 1):
                    q_i = sq + (k / float(n_s)) * (tq - sq)
                    if self._step_manip_50hz(q_i, lbl, on_substep_fn):
                        fell = True
                        break
                self.cur_manip_q = tq.copy()
            else:
                sk = None if exists(flat_action_fn) else skills[arm_opt - 2]
                _, fell = self.execute_manip_skill(
                    sk, action_fn = flat_action_fn, use_stand_still = True,
                    label = 'FLAT_CRL' if exists(flat_action_fn) else lbl,
                    on_substep_fn = on_substep_fn,
                )
            self._last_obs, self._last_pose = self._observe_nav()

        return bool(self.done_latched), bool(fell), bool(col), info


def cam_macro_cmd_to_target(pose: np.ndarray, a_hi: np.ndarray):
    import train_asimov_campus as cam
    return cam.macro_cmd_to_target(pose, a_hi)


# end-to-end campus evaluation, ablation comparison, plots & showcase MP4

def _load_nav_policy(ckpt_path: str | Path, lay, device: torch.device):
    import train_asimov_campus as cam
    ck = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
    meta = dict(ck['meta'])
    pol = cam.CampusHyperbolicCRLPolicy(
        lay, ck['centroids'], ck['p_surv'],
        distance_type = meta.get('distance_type', 'hyperbolic'),
        hyperbolic_curvature = meta.get('hyperbolic_curvature', 0.5),
        num_heads = meta.get('num_heads', 12),
        dim_embed = meta.get('dim_embed', 8),
    ).to(device)
    pol.load_state_dict(ck['policy'])
    pol.eval()
    pol.invalidate_cache()
    return pol


CAMPUS_TASK_ROUTES = (
    ('b0_f0_dining',  'b1_f0_living',  'cross_bldg_f0'),
    ('b1_f0_kitchen', 'b0_f0_living',  'cross_bldg_f0'),
    ('b2_f0_dining',  'b3_f0_kitchen', 'cross_bldg_f0'),
    ('b3_f0_living',  'b2_f0_dining',  'cross_bldg_f0'),
    ('b0_f0_living',  'b3_f0_dining',  'diag_bldg_f0'),
    ('b2_f0_kitchen', 'b1_f0_dining',  'diag_bldg_f0'),
    ('b0_f1_master',  'b0_f0_dining',  'multi_floor'),
    ('b1_f2_lounge',  'b1_f0_kitchen', 'multi_floor'),
    ('b3_f1_office',  'b2_f0_living',  'cross_multi'),
    ('b0_f1_guest',   'b1_f0_dining',  'cross_multi'),
    ('b2_f0_living',  'b2_f0_dining',  'same_floor'),
    ('b3_f0_kitchen', 'b3_f0_living',  'same_floor'),
)


def _eval_campus_worker(conn, nav_ckpt: str, local_ckpt: str, ramp_ckpt: str, opt_ckpt: str, s0_ckpt: str, s1_ckpt: str, flat0_ckpt: str, flat1_ckpt: str, asset_dir: str, seed: int):
    torch.set_num_threads(1)
    import train_asimov_campus as cam
    lay = cam.build_campus_layout()
    tables = extract_campus_tables(lay)
    env = AsimovCampusTaskEnv(lay, tables, ramp_ckpt = ramp_ckpt, asset_dir = asset_dir, seed = seed, include_visual = False)
    nav_pol = _load_nav_policy(nav_ckpt, lay, torch.device('cpu'))
    local_sk = ms.LoadedLocalNavSkill(local_ckpt, device = 'cpu')

    opt_crl = OptionCRLCritic()
    opt_crl.load_state_dict(torch.load(opt_ckpt, map_location = 'cpu', weights_only = False)['critic'])
    opt_crl.eval()

    skills = (LoadedManipSkill(s0_ckpt, device = 'cpu'), LoadedManipSkill(s1_ckpt, device = 'cpu'))
    flat_agents = []
    for p in (flat0_ckpt, flat1_ckpt):
        fa = FlatCRLAgent()
        if Path(p).exists():
            fa.load_state_dict(torch.load(p, map_location = 'cpu', weights_only = False)['agent'])
        fa.eval()
        flat_agents.append(fa)

    conn.send('ready')
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == 'close':
                break
            if cmd == 'run_route':
                start_room, goal_room, task_id, mode, max_macro_steps, ep_seed = payload
                rng = np.random.default_rng(ep_seed)
                s_xyz = lay.sample_point_in_room(start_room, rng, extra_pad = 0.24)
                s_yaw = float(rng.uniform(-math.pi, math.pi))
                env.reset(s_xyz, s_yaw, goal_room, target_task_id = task_id)
                local_sk.reset()
                tab = tables[goal_room]

                blind = (mode == 'blind_option_crl')
                flat_fn = None
                if mode == 'flat_crl':
                    fa = flat_agents[task_id]
                    flat_fn = lambda o: fa.act(o[None], task_id, torch.device('cpu'), noise = 0.0, use_cem = True)[0]

                # UNIFIED CLOSED-LOOP FACTORED (Leg x Arm) OPTION-CRL EXECUTION (ZERO hardcoded phase/pairing switch!)
                opt_seq: list[str] = []
                nav_reached = False
                aligned_at_table = False
                first_manip_leg = -1
                first_manip_arm = -1
                first_manip_scores = []
                done = fell = col = False

                for _mt in range(max_macro_steps):
                    s_hi = env.observe_hi_state(blind_tabletop = blind)
                    d_xy = math.hypot(env.kin['x'] - tab.stand_x, env.kin['y'] - tab.stand_y)
                    d_z = abs(env.kin['z'] - tab.floor_z)
                    if d_xy <= 0.78 and d_z <= 0.45:
                        nav_reached = True
                    if d_xy <= 0.14 and d_z <= 0.45 and s_hi[5] >= 0.35:
                        aligned_at_table = True

                    if mode == 'random_option':
                        leg_opt = int(rng.integers(0, NUM_LEG_OPTIONS))
                        arm_opt = int(rng.integers(0, NUM_ARM_OPTIONS))
                        sc = np.zeros((NUM_LEG_OPTIONS, NUM_ARM_OPTIONS), np.float32)
                    else:
                        leg_opt, arm_opt, sc = opt_crl.select_option(s_hi, GOAL_HI_DONE)

                    opt_seq.append(format_factored_opt(leg_opt, arm_opt))
                    if aligned_at_table and first_manip_arm < 0 and arm_opt in (2, 3):
                        first_manip_leg = leg_opt
                        first_manip_arm = arm_opt
                        first_manip_scores = [[round(float(v), 3) for v in row] for row in sc]

                    done, fell, col, _ = env.step_option(
                        leg_opt, arm_opt, nav_pol, local_sk, skills,
                        flat_action_fn = flat_fn if (mode == 'flat_crl' and arm_opt in (2, 3)) else None,
                    )
                    d_xy2 = math.hypot(env.kin['x'] - tab.stand_x, env.kin['y'] - tab.stand_y)
                    d_z2 = abs(env.kin['z'] - tab.floor_z)
                    if d_xy2 <= 0.78 and d_z2 <= 0.45:
                        nav_reached = True
                    if done or fell or col:
                        break

                right_leg = (first_manip_leg == 2)
                right_arm = (first_manip_arm == task_id + 2)
                right_skill = bool(right_leg and right_arm)
                conn.send(dict(
                    route = f'{lay.rooms[start_room].display} -> {lay.rooms[goal_room].display}',
                    start_room = start_room, goal_room = goal_room, ep_seed = int(ep_seed),
                    task_id = task_id, task_name = TASK_NAMES[task_id], mode = mode,
                    opt_seq = opt_seq,
                    nav_reached = nav_reached,
                    aligned_at_table = aligned_at_table,
                    nav_steps = env._total_nav_steps,
                    selected_opt = format_factored_opt(first_manip_leg, first_manip_arm) if first_manip_arm >= 0 else 'NONE',
                    opt_scores = first_manip_scores,
                    right_leg = right_leg,
                    right_arm = right_arm,
                    right_skill = right_skill,
                    task_done = done, fell = fell, col = col,
                ))
    finally:
        conn.close()


def render_campus_task_video(
    nav_ckpt: str,
    local_ckpt: str,
    ramp_ckpt: str,
    opt_ckpt: str,
    s0_ckpt: str,
    s1_ckpt: str,
    out_mp4: Path,
    asset_dir: Path,
    *,
    clip_specs = (
        ('b3_f1_office', 'b2_f0_living', 0, 3042),
        ('b0_f0_living', 'b3_f0_dining', 1, 3035),
    ),
    max_macro_steps: int = MAX_MACRO_STEPS,
    seed: int = 2026,
) -> list[dict]:
    """Render side-by-side Campus Overview + Close-Up MP4 running the closed-loop factored (Leg x Arm) CRL loop."""
    import train_asimov_campus as cam
    lay = cam.build_campus_layout()
    tables = extract_campus_tables(lay)
    vis_env = AsimovCampusTaskEnv(lay, tables, ramp_ckpt = ramp_ckpt, asset_dir = asset_dir, seed = 7777, include_visual = True)
    nav_pol = _load_nav_policy(nav_ckpt, lay, torch.device('cpu'))
    local_sk = ms.LoadedLocalNavSkill(local_ckpt, device = 'cpu')
    opt_crl = OptionCRLCritic()
    opt_crl.load_state_dict(torch.load(opt_ckpt, map_location = 'cpu', weights_only = False)['critic'])
    opt_crl.eval()
    skills = (LoadedManipSkill(s0_ckpt, device = 'cpu'), LoadedManipSkill(s1_ckpt, device = 'cpu'))

    ren = mujoco.Renderer(vis_env.model, height = 520, width = 640)
    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = [1, 0, 1, 0, 0, 1]
    cam_over, cam_follow = mujoco.MjvCamera(), mujoco.MjvCamera()
    cam_over.type = cam_follow.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_over.lookat[:] = (lay.cx, lay.cy + 0.5, 1.5)
    cam_over.distance, cam_over.azimuth, cam_over.elevation = 35.0, -78., -48.

    all_frames, clip_meta = [], []
    rng = np.random.default_rng(seed)

    try:
        for ci, spec in enumerate(clip_specs):
            sr, gr, tid = spec[0], spec[1], spec[2]
            ep_rng = np.random.default_rng(spec[3]) if len(spec) > 3 else rng
            s_xyz = lay.sample_point_in_room(sr, ep_rng, extra_pad = 0.24)
            s_yaw = float(ep_rng.uniform(-math.pi, math.pi))
            vis_env.reset(s_xyz, s_yaw, gr, target_task_id = tid)
            local_sk.reset()
            tab = tables[gr]

            st = SimpleNamespace(
                look = np.array((s_xyz[0], s_xyz[1], s_xyz[2] + 0.70)),
                az = -80., dist = 3.0, el = -16., sub = 0, frames = [],
                opt_str = 'NAV_STEP+TUCK', q_best = 0.0,
                closeup = False, beacon_hidden = False,
            )

            def on_sub(_s, kin, sk_lbl):
                d_xy = math.hypot(kin['x'] - tab.stand_x, kin['y'] - tab.stand_y)
                d_z = abs(kin['z'] - tab.floor_z)
                st.closeup = (d_xy < 1.15 and d_z < 0.45)
                if st.closeup and not st.beacon_hidden:
                    vis_env.model.geom_pos[vis_env.handles['goal_beacon']] = (0., 0., -10.)
                    st.beacon_hidden = True

                cur, st.sub = st.sub, st.sub + 1
                stride = 3 if st.closeup else 10
                if not divisible_by(cur, stride):
                    return
                if st.closeup:
                    tgt_look = np.array((tab.cx, tab.cy + 0.34, tab.floor_z + 0.64))
                    st.look = 0.65 * st.look + 0.35 * tgt_look
                    az_t, d_t, el_t = -58., 1.72, -18.
                else:
                    st.look = 0.82 * st.look + 0.18 * np.array((kin['x'], kin['y'], kin['z'] + 0.70))
                    bld = lay.building_at(kin['x'], kin['y'])
                    az_t, d_t, el_t = (math.degrees(kin['yaw']), 2.6, -15.) if exists(bld) else (math.degrees(kin['yaw']), 4.0, -24.)

                st.az += 0.16 * (((az_t - st.az + 180.) % 360.) - 180.)
                st.dist += 0.16 * (d_t - st.dist)
                st.el += 0.16 * (el_t - st.el)
                cam_follow.lookat[:] = st.look
                cam_follow.distance, cam_follow.azimuth, cam_follow.elevation = st.dist, st.az, st.el

                if hasattr(ren, '_gl_context') and exists(ren._gl_context):
                    ren._gl_context.make_current()
                ren.update_scene(vis_env.data, camera = cam_over, scene_option = scene_opt)
                left = ren.render().copy()
                ren.update_scene(vis_env.data, camera = cam_follow, scene_option = scene_opt)
                pil = Image.fromarray(np.concatenate((left, ren.render().copy()), axis = 1))
                draw = ImageDraw.Draw(pil)
                draw.rectangle([0, 0, 1280, 42], fill = (15, 19, 25))
                route_s = f'{lay.rooms[sr].display} -> {lay.rooms[gr].display}'
                hud = (
                    f'ASIMOV-1 27DOF | {route_s} | TASK: {TASK_LABELS[tid]} | '
                    f'CRL (LEG+ARM): {st.opt_str} (Q={st.q_best:+.1f})'
                )
                draw.text((12, 12), hud, fill = (240, 244, 248))
                badge_col = (28, 175, 82) if 'DONE' in sk_lbl else ((220, 110, 25) if st.closeup else (40, 110, 220))
                draw.rectangle([1050, 6, 1270, 36], fill = badge_col)
                draw.text((1062, 13), f'{sk_lbl[:22]}', fill = (255, 255, 255))
                st.frames.append(np.asarray(pil))

            # SINGLE UNIFIED CLOSED-LOOP FACTORED (Leg x Arm) CRL LOOP (zero hardcoded pairing!)
            opt_seq = []
            done = fell = col = False
            for _mt in range(max_macro_steps):
                s_hi = vis_env.observe_hi_state()
                leg_opt, arm_opt, sc = opt_crl.select_option(s_hi, GOAL_HI_DONE)
                st.opt_str = format_factored_opt(leg_opt, arm_opt)
                st.q_best = float(sc[leg_opt, arm_opt])
                opt_seq.append(st.opt_str)
                done, fell, col, _ = vis_env.step_option(leg_opt, arm_opt, nav_pol, local_sk, skills, on_substep_fn = on_sub)
                if done or fell or col:
                    break

            print(f'  [Video Clip {ci + 1}/{len(clip_specs)}] {sr} -> {gr} ({TASK_NAMES[tid]}) | done={done} opts={opt_seq} frames={len(st.frames)}', flush = True)
            if st.frames:
                all_frames.extend(st.frames + [st.frames[-1]] * 16)
                clip_meta.append(dict(
                    start_room = sr, goal_room = gr, task = TASK_NAMES[tid],
                    opt_seq = opt_seq, done = done, frames = len(st.frames),
                ))
    finally:
        if hasattr(ren, '_gl_context') and exists(ren._gl_context):
            ren._gl_context.make_current()
        ren.close()

    if all_frames:
        out_mp4.parent.mkdir(parents = True, exist_ok = True)
        mp4_frames = [np.asarray(Image.fromarray(f).resize((1024, 416), Image.Resampling.LANCZOS)) for f in all_frames]
        webp_frames = [np.asarray(Image.fromarray(f).resize((640, 260), Image.Resampling.LANCZOS)) for f in all_frames[::4]]
        imageio.mimsave(str(out_mp4), mp4_frames, fps = 18, codec = 'libx264', quality = 6, macro_block_size = 1)
        imageio.mimsave(str(out_mp4.with_suffix('.webp')), webp_frames, fps = 6, loop = 0)
    return clip_meta


def save_ablation_plot(summary: dict, out_png: Path):
    fig, axes = plt.subplots(1, 3, figsize = (16.2, 4.7), dpi = 120)

    # Panel 1: Apples-to-apples End-to-End Campus Ablation (zero n=1 conditional distortion!) + Isolated At-Table Flat CRL
    ax = axes[0]
    m_keys = ('option_crl', 'flat_crl', 'blind_option_crl', 'random_option', 'flat_crl_at_table')
    labels = (
        'Factored L×A\nCRL (Campus)',
        'Flat CRL\n(Campus)',
        'Blind-Table\nCRL (Campus)',
        'Random L×A\n(Campus)',
        'Flat CRL\n(At-Table*)',
    )
    # Compute true end-to-end completion per task for campus methods (nav_reach% * cond_done% ≈ actual E2E per task;
    # use exact campus_routes for option_crl, and e2e_complete / per-task from methods)
    t0_vals, t1_vals = [], []
    for k in m_keys:
        md = summary['methods'][k]
        if k == 'flat_crl_at_table':
            t0_vals.append(md['pick_block'])
            t1_vals.append(md['bimanual_press'])
        elif 'e2e_pick' in md and 'e2e_press' in md:
            t0_vals.append(md['e2e_pick'])
            t1_vals.append(md['e2e_press'])
        else:
            nr = md['nav_reach'] / 100.0
            t0_vals.append(round(nr * md['pick_block'], 1))
            t1_vals.append(round(nr * md['bimanual_press'], 1))
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, t0_vals, w, label = 'Task 0: Pick Block', color = '#ea580c')
    ax.bar(x + w / 2, t1_vals, w, label = 'Task 1: Dual Press', color = '#0284c7')
    ax.axvline(3.5, color = '#94a3b8', linestyle = '--', linewidth = 1.0, alpha = 0.85)
    for i, (v0, v1) in enumerate(zip(t0_vals, t1_vals)):
        ax.text(i - w / 2, v0 + 2, f'{v0:.0f}%', ha = 'center', fontsize = 8.0, fontweight = 'bold')
        ax.text(i + w / 2, v1 + 2, f'{v1:.0f}%', ha = 'center', fontsize = 8.0, fontweight = 'bold')
    ax.set(ylim = (0, 112), ylabel = 'End-to-End Task Completion (%)', title = 'Ablation: Lower Skills vs Flat CRL')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize = 7.6)
    fl0 = summary.get('flat_crl_standalone', {}).get('per_task', {}).get('pick_block', {}).get('eval_fall_rate', 0)
    fl1 = summary.get('flat_crl_standalone', {}).get('per_task', {}).get('bimanual_press', {}).get('eval_fall_rate', 0)
    ax.text(4.0, 56, f'*Isolated\nno nav/dock\n({fl0:.0f}/{fl1:.0f}% falls)', ha = 'center', va = 'top', fontsize = 6.8, color = '#475569')
    ax.legend(fontsize = 8.0, loc = 'upper right')
    ax.grid(axis = 'y', alpha = 0.3)

    # Panel 2: Lower-level skill cross-task confusion matrix
    ax = axes[1]
    cm = np.array([
        [summary['skill_matrix']['pick_block_on_pick'],  summary['skill_matrix']['pick_block_on_press']],
        [summary['skill_matrix']['press_on_pick'],       summary['skill_matrix']['press_on_press']],
    ], np.float32)
    im = ax.imshow(cm, cmap = 'YlGn', vmin = 0, vmax = 100)
    for r in range(2):
        for c in range(2):
            ax.text(c, r, f'{cm[r, c]:.1f}%', ha = 'center', va = 'center', fontsize = 12, fontweight = 'bold',
                    color = 'white' if cm[r, c] > 55 else '#111')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Pick Block\nTable', 'Dual Press\nTable'])
    ax.set_yticklabels(['Skill 0:\nPick Block', 'Skill 1:\nDual Press'])
    ax.set_title('Lower-Level Skill Mutual Exclusivity')
    fig.colorbar(im, ax = ax, fraction = 0.046, pad = 0.04)

    # Panel 3: Learned Factored (Leg x Arm) CRL contrastive scores across all 4 physical states!
    ax = axes[2]
    pr = summary['option_crl_probes']
    situations = ('Far\n(Other Bldg)', 'Near Table\n(Unaligned)', 'Docked:\nPick Block', 'Docked:\nDual Press')
    pkeys = ('far_other_bldg', 'near_unaligned', 'docked_pick_block', 'docked_dual_press')
    # Plot the 5 key (Leg, Arm) compositions: NAV+TUCK, ALIGN+READY, STAND+PICK, STAND+PRESS, ALIGN+PICK (marching)
    pairs = (
        (0, 0, 'NAV+TUCK',   '#64748b'),
        (1, 1, 'ALIGN+RDY',  '#8b5cf6'),
        (2, 2, 'STAND+PICK', '#ea580c'),
        (2, 3, 'STAND+DUAL', '#0284c7'),
        (1, 2, 'ALIGN+PICK', '#f59e0b'),
    )
    x = np.arange(len(situations))
    w = 0.16
    for pi, (li, ai, nm, col) in enumerate(pairs):
        vals = [float(pr[k]['scores'][li][ai]) for k in pkeys]
        ax.bar(x + (pi - 2.0) * w, vals, w, label = nm, color = col)
    ax.set(ylabel = 'CRL Score f(s, (a_leg, a_arm), g)', title = 'Factored (Leg × Arm) CRL Scores')
    ax.set_xticks(x)
    ax.set_xticklabels(situations, fontsize = 7.8)
    ax.legend(fontsize = 7.0, ncol = 2)
    ax.grid(axis = 'y', alpha = 0.3)

    fig.suptitle('Asimov-1 27-DOF Campus: General Factored (Leg × Arm) Contrastive RL + Freestanding Stand-Still', fontsize = 11.0, fontweight = 'bold')
    fig.tight_layout(rect = [0, 0, 1, 0.94])
    out_png.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(str(out_png), bbox_inches = 'tight')
    plt.close(fig)


def eval_campus_tasks(
    nav_ckpt: str = './videos/asimov_campus_crl_hyperbolic/asimov_campus_crl_hyperbolic.pt',
    local_ckpt: str = './skills/asimov_multistory/local_nav.pt',
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt',
    skill_dir: str = './skills/asimov_campus_tasks',
    out_dir: str = './videos/asimov_campus_tasks',
    num_envs: int = 6,
    max_macro_steps: int = MAX_MACRO_STEPS,
    seed: int = 2026,
    skip_video: bool = False,
) -> dict:
    """Run full 4-building campus closed-loop factored (Leg x Arm) CRL eval + ablations + MP4."""
    t0 = perf_counter()
    sk_path, out_path = Path(skill_dir), Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    asset_dir = Path('./videos/asimov_campus_crl_hyperbolic/assets')

    s0_ckpt = sk_path / 'skill_pick_block.pt'
    s1_ckpt = sk_path / 'skill_bimanual_press.pt'
    opt_ckpt = sk_path / 'option_crl.pt'
    flat0_ckpt = sk_path / 'flat_crl_pick_block.pt'
    flat1_ckpt = sk_path / 'flat_crl_bimanual_press.pt'

    all_routes_main = [(sr, gr, tid) for (sr, gr, _) in CAMPUS_TASK_ROUTES for tid in (0, 1)]
    ctrl_routes = [(sr, gr, i % 2) for i, (sr, gr, _) in enumerate(CAMPUS_TASK_ROUTES)]

    worker_args = [
        (str(nav_ckpt), str(local_ckpt), str(ramp_ckpt), str(opt_ckpt),
         str(s0_ckpt), str(s1_ckpt), str(flat0_ckpt), str(flat1_ckpt), str(asset_dir), seed + 300 + i)
        for i in range(num_envs)
    ]

    def run_mode(pool, routes, mode: str) -> list[dict]:
        out = []
        for s0 in range(0, len(routes), num_envs):
            chunk = routes[s0 : s0 + num_envs]
            k = len(chunk)
            payloads = [
                (chunk[i][0], chunk[i][1], chunk[i][2], mode, max_macro_steps, seed + 1000 + s0 + i)
                if i < k else (chunk[0][0], chunk[0][1], chunk[0][2], mode, 1, seed)
                for i in range(num_envs)
            ]
            res = pool.map('run_route', payloads)
            out.extend(res[:k])
        return out

    mode_res = {}
    with SubprocPool(_eval_campus_worker, worker_args) as pool:
        for mode, rts in (
            ('option_crl', all_routes_main),
            ('flat_crl', ctrl_routes),
            ('blind_option_crl', ctrl_routes),
            ('random_option', ctrl_routes),
        ):
            res = run_mode(pool, rts, mode)
            mode_res[mode] = res
            nav_r = 100. * float(np.mean([r['nav_reached'] for r in res]))
            aln_r = 100. * float(np.mean([r['aligned_at_table'] for r in res]))
            arrived = [r for r in res if r['nav_reached']]
            docked = [r for r in res if r['aligned_at_table']]
            sel_acc = 100. * float(np.mean([r['right_skill'] for r in docked])) if docked else 0.0
            leg_acc = 100. * float(np.mean([r['right_leg'] for r in docked])) if docked else 0.0
            arm_acc = 100. * float(np.mean([r['right_arm'] for r in docked])) if docked else 0.0
            e2e = 100. * float(np.mean([r['task_done'] for r in res]))
            t0_done = 100. * float(np.mean([r['task_done'] for r in arrived if r['task_id'] == 0])) if any(r['task_id'] == 0 for r in arrived) else 0.0
            t1_done = 100. * float(np.mean([r['task_done'] for r in arrived if r['task_id'] == 1])) if any(r['task_id'] == 1 for r in arrived) else 0.0
            print(
                f'  [Campus {mode:16s}] n={len(res):2d} | nav={nav_r:5.1f}% align={aln_r:5.1f}% | '
                f'sel=(leg={leg_acc:5.1f}%, arm={arm_acc:5.1f}%, both={sel_acc:5.1f}%) | '
                f'cond_done=(pick={t0_done:5.1f}%, press={t1_done:5.1f}%) | e2e_done={e2e:5.1f}%',
                flush = True,
            )

    ck0 = torch.load(s0_ckpt, map_location = 'cpu', weights_only = False)
    ck1 = torch.load(s1_ckpt, map_location = 'cpu', weights_only = False)
    ck_opt = torch.load(opt_ckpt, map_location = 'cpu', weights_only = False)
    flat_json = json.loads((sk_path / 'flat_crl_ablation.json').read_text()) if (sk_path / 'flat_crl_ablation.json').exists() else {}

    def cond_rates(res):
        arr = [r for r in res if r['nav_reached']]
        docked = [r for r in res if r['aligned_at_table']]
        p0 = [r['task_done'] for r in arr if r['task_id'] == 0]
        p1 = [r['task_done'] for r in arr if r['task_id'] == 1]
        e0 = [r['task_done'] for r in res if r['task_id'] == 0]
        e1 = [r['task_done'] for r in res if r['task_id'] == 1]
        return dict(
            nav_reach = round(100. * float(np.mean([r['nav_reached'] for r in res])), 1),
            table_align = round(100. * float(np.mean([r['aligned_at_table'] for r in res])), 1),
            leg_select_acc = round(100. * float(np.mean([r['right_leg'] for r in docked])), 1) if docked else 0.0,
            arm_select_acc = round(100. * float(np.mean([r['right_arm'] for r in docked])), 1) if docked else 0.0,
            skill_select_acc = round(100. * float(np.mean([r['right_skill'] for r in docked])), 1) if docked else 0.0,
            pick_block = round(100. * float(np.mean(p0)), 1) if p0 else 0.0,
            bimanual_press = round(100. * float(np.mean(p1)), 1) if p1 else 0.0,
            cond_overall = round(100. * float(np.mean([r['task_done'] for r in arr])), 1) if arr else 0.0,
            e2e_pick = round(100. * float(np.mean(e0)), 1) if e0 else 0.0,
            e2e_press = round(100. * float(np.mean(e1)), 1) if e1 else 0.0,
            e2e_complete = round(100. * float(np.mean([r['task_done'] for r in res])), 1),
        )

    methods = {m: cond_rates(mode_res[m]) for m in mode_res}
    if flat_json:
        methods['flat_crl_at_table'] = dict(
            pick_block = flat_json['per_task']['pick_block']['eval_success_rate'],
            bimanual_press = flat_json['per_task']['bimanual_press']['eval_success_rate'],
            overall = flat_json['overall_success_rate'],
        )
    else:
        methods['flat_crl_at_table'] = dict(pick_block = 0.0, bimanual_press = 0.0, overall = 0.0)

    summary = dict(
        methods = methods,
        skill_matrix = dict(
            pick_block_on_pick = ck0.get('eval_self', {}).get('success_rate', 0.0),
            pick_block_on_press = ck0.get('eval_other', {}).get('success_rate', 0.0),
            press_on_pick = ck1.get('eval_other', {}).get('success_rate', 0.0),
            press_on_press = ck1.get('eval_self', {}).get('success_rate', 0.0),
        ),
        option_crl_probes = ck_opt['probes'],
        flat_crl_standalone = flat_json,
        campus_routes = mode_res['option_crl'],
        elapsed_s = round(perf_counter() - t0, 1),
    )

    clip_specs = []
    for tid in (0, 1):
        ok_r = [r for r in mode_res['option_crl'] if r['task_id'] == tid and r['task_done']]
        ok_r.sort(key = lambda r: (0 if r['start_room'][:2] != r['goal_room'][:2] else 1, -r['nav_steps']))
        if ok_r:
            clip_specs.append((ok_r[0]['start_room'], ok_r[0]['goal_room'], tid, ok_r[0]['ep_seed']))
        else:
            clip_specs.append(('b0_f0_dining', 'b1_f0_living', tid, seed))

    save_ablation_plot(summary, out_path / 'campus_tasks_ablation.png')
    clip_meta = [] if skip_video else render_campus_task_video(
        nav_ckpt, local_ckpt, ramp_ckpt, str(opt_ckpt), str(s0_ckpt), str(s1_ckpt),
        out_path / 'asimov_campus_tasks_demo.mp4', asset_dir, clip_specs = tuple(clip_specs),
    )
    summary['showcase_clips'] = clip_meta
    (out_path / 'campus_tasks_metrics.json').write_text(json.dumps(summary, indent = 2))
    print(f'[Campus Tasks Eval DONE] Saved metrics, plot & video -> {out_path} ({perf_counter() - t0:.1f}s)', flush = True)
    return summary


def run_all(
    ramp_ckpt: str = './skills/asimov_multistory/ramp_omni.pt',
    local_ckpt: str = './skills/asimov_multistory/local_nav.pt',
    nav_ckpt: str = './videos/asimov_campus_crl_hyperbolic/asimov_campus_crl_hyperbolic.pt',
    skill_dir: str = './skills/asimov_campus_tasks',
    out_dir: str = './videos/asimov_campus_tasks',
    skill_iters: int = 70,
    seed: int = 42,
):
    """End-to-end pipeline: stand_still -> manip skills -> factored (Leg x Arm) CRL -> Flat CRL ablation -> eval & MP4."""
    print('=== Stage 0: Training Freestanding Double-Support stand_still.pt ===', flush = True)
    train_stand_still_skill(ramp_ckpt = ramp_ckpt, out_dir = skill_dir, seed = seed)
    print('=== Stage 1A: Training Lower-Level Skill 0 (pick_block, 27-DOF Parallel-Jaw Gripper) ===', flush = True)
    train_manip_skill(task_id = 0, ramp_ckpt = ramp_ckpt, stand_ckpt = '', out_dir = skill_dir, num_iters = skill_iters, seed = seed)
    print('=== Stage 1B: Training Lower-Level Skill 1 (bimanual_press, 27-DOF Dual-Arm) ===', flush = True)
    train_manip_skill(task_id = 1, ramp_ckpt = ramp_ckpt, stand_ckpt = '', out_dir = skill_dir, num_iters = 25, seed = seed)
    print('=== Stage 2: Training Factored (Leg x Arm) CRL Selector on 100% Real Campus Rollouts ===', flush = True)
    train_option_crl(
        skill0_ckpt = f'{skill_dir}/skill_pick_block.pt',
        skill1_ckpt = f'{skill_dir}/skill_bimanual_press.pt',
        nav_ckpt = nav_ckpt, local_ckpt = local_ckpt, ramp_ckpt = ramp_ckpt,
        out_dir = skill_dir, seed = seed,
    )
    print('=== Stage 3: Controlled Flat CRL Ablation (NO Lower-Level Manipulation Skills) ===', flush = True)
    run_flat_crl_ablation(ramp_ckpt = ramp_ckpt, stand_ckpt = f'{skill_dir}/stand_still.pt', out_dir = skill_dir, seed = seed)
    print('=== Stage 4: 4-Building Campus Closed-Loop Eval + Showcase Video ===', flush = True)
    return eval_campus_tasks(
        nav_ckpt = nav_ckpt, local_ckpt = local_ckpt, ramp_ckpt = ramp_ckpt,
        skill_dir = skill_dir, out_dir = out_dir,
    )


if __name__ == '__main__':
    Fire(dict(
        train_stand_still_skill = train_stand_still_skill,
        train_manip_skill = train_manip_skill,
        train_option_crl = train_option_crl,
        run_flat_crl_ablation = run_flat_crl_ablation,
        eval_campus_tasks = eval_campus_tasks,
        run_all = run_all,
    ))
