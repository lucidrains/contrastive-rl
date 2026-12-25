#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "imageio",
#     "mujoco>=3.2.0",
#     "numpy",
#     "pillow",
# ]
# ///

"""
Realistic 5-room apartment environment for Asimov-1 humanoid navigation in MuJoCo.

Sources architectural geometry, textured furniture meshes, and room layouts from
SceneSmith (`nepfaff/scenesmith-example-scenes`, House/scene_195, Apache-2.0):
  - 5 rooms: hallway, living_room, bedroom (master), bedroom_2 (study/guest), bathroom
  - Real-world architectural scale (~8.0m x 10.5m, 2.70m walls, 0.90m doorways)
  - Optimized textured visual asset cache (~160 meshes, 512px textures) paired with
    53 tight primitive collision boxes (29 walls + front entry door + 23 floor furniture)
    so physics stepping and LiDAR raycasting run fast while visuals remain photorealistic.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np
from PIL import Image

# constants

SCENES_HF_URL = 'https://huggingface.co/datasets/nepfaff/scenesmith-example-scenes/resolve/main/House/scene_195.tar'
ASIMOV_REPO = 'https://github.com/asimovinc/asimov-1.git'
ASIMOV_SUBDIR = 'sim-model/asimov_1_25dof'
ASIMOV_XML_REL = Path(f'asimov-1/{ASIMOV_SUBDIR}/xml/asimov_1_25dof.xml')

ASIMOV_CONTROL_HZ = 50
ASIMOV_N_SUBSTEPS = 4
ASIMOV_PHYSICS_DT = 1. / (ASIMOV_CONTROL_HZ * ASIMOV_N_SUBSTEPS)
ASIMOV_STEP_DT = ASIMOV_PHYSICS_DT * ASIMOV_N_SUBSTEPS

ASIMOV_NUM_JOINTS = 25
ASIMOV_NUM_FEET = 2
ASIMOV_DIM_PROPRIO = 56
ASIMOV_DIM_STATE = 68

ASIMOV_PD_GAINS = (
    ('hip_pitch',      (150., 5., 45.)),
    ('hip_roll',       (150., 5., 45.)),
    ('hip_yaw',        (150., 5., 28.)),
    ('knee',           (150., 5., 45.)),
    ('ankle_pitch',    (110., 5., 40.)),
    ('ankle_roll',     ( 40., 2., 17.)),
    ('waist_yaw',      ( 65., 5., 40.)),
    ('neck_yaw',       ( 20., 2., 12.)),
    ('neck_pitch',     ( 20., 2., 12.)),
    ('shoulder_pitch', ( 57., 5., 30.)),
    ('shoulder_roll',  ( 86., 5., 25.)),
    ('shoulder_yaw',   ( 96., 5., 20.)),
    ('elbow',          ( 40., 2., 12.)),
    ('wrist_yaw',      ( 40., 2., 12.)),
)

ASIMOV_STAND_POSE = dict(
    left_hip_pitch_joint = -0.20,  right_hip_pitch_joint = 0.20,
    left_knee_joint = 0.45,        right_knee_joint = -0.45,
    left_ankle_pitch_joint = -0.25, right_ankle_pitch_joint = 0.25,
    left_shoulder_pitch_joint = -0.20, right_shoulder_pitch_joint = 0.20,
    left_shoulder_roll_joint = -0.08,  right_shoulder_roll_joint = 0.08,
    left_elbow_joint = 0.45,       right_elbow_joint = -0.45,
)

ASIMOV_LEG_SCALE = (0.60, 0.30, 0.30, 0.60, 0.35, 0.10)
ASIMOV_ARM_SCALE = (0.40, 0.20, 0.20, 0.25, 0.15)
ASIMOV_ACTION_SCALE = np.array((*ASIMOV_LEG_SCALE, *ASIMOV_LEG_SCALE, 0.25, 0.15, 0.15, *ASIMOV_ARM_SCALE, *ASIMOV_ARM_SCALE), dtype = np.float64)

ASIMOV_LEG_STD = (0.45, 0.14, 0.10, 0.50, 0.25, 0.08)
ASIMOV_ARM_STD = (0.35, 0.12, 0.15, 0.20, 0.15)
ASIMOV_POSE_STDS = np.array((*ASIMOV_LEG_STD, *ASIMOV_LEG_STD, 0.12, 0.12, 0.12, *ASIMOV_ARM_STD, *ASIMOV_ARM_STD), dtype = np.float32)
ASIMOV_LEG_MASK = np.array([True] * 12 + [False] * 13, dtype = bool)

ASIMOV_ROBOT_RADIUS = 0.26
ASIMOV_PELVIS_H_NOM = 0.616
ASIMOV_CAM_HEIGHT = 1.15
ASIMOV_CAM_FWD_OFFSET = 0.08
ASIMOV_STEREO_BASELINE = 0.10
ASIMOV_CAM_FOVY = 92.0
ASIMOV_CAM_ELEV_DEG = -16.0
ASIMOV_LIDAR_Z = 0.52
ASIMOV_LIDAR_MAX_RANGE = 5.50

ROOM_DISPLAY_NAMES = dict(
    hallway = 'Hallway',
    living_room = 'Living Room',
    bedroom = 'Master Bedroom',
    bedroom_2 = 'Study Bedroom',
    bathroom = 'Bathroom',
)

# tiny manipulands tucked inside furniture (excluded from floor colliders)
NON_FLOOR_COLLIDER_SUBSTRINGS = (
    'sneaker', 'book', 'envelope', 'candle', 'soap', 'toothbrush', 'towel',
    'washcloth', 'basket', 'toilet_paper', 'succulent', 'sculpture', 'frame',
    'scarf', 'tray', 'laptop', 'notebook', 'sticky', 'ring_dish', 'smartphone',
    'cordless', 'lamp_0', 'desk_lamp', 'vase', 'clock', 'print', 'painting',
    'drawing', 'mirror', 'wall_shelf', 'sconce', 'towel_bar', 'rug',
)
# floor-standing lamp kept explicitly as a collider
FORCE_FLOOR_COLLIDER_SUBSTRINGS = ('floor_lamp',)

CEILING_FIXTURE_SUBSTRINGS = (
    'flush_mount', 'recessed_light', 'recessed_spotlight', 'track_lighting',
    'pendant_chandelier', 'ceiling_spotlight', 'smoke_detector',
)

# Over-tessellated tiny props (< 25cm) that account for >1.4M triangles while barely visible
DROP_HEAVY_TINY_SUBSTRINGS = (
    'toilet_paper_roll', 'smoke_detector', 'recessed_light', 'recessed_spotlight',
    'toothbrush', 'washcloth', 'sticky_note', 'envelope', 'ring_dish', 'votive_candle',
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def _repo_root() -> Path:
    return Path(__file__).resolve().parent

def ensure_asimov_mjcf() -> Path:
    here = _repo_root()
    for root in (here, here.parent, Path.home() / 'dl', Path.home() / '.cache'):
        cand = root / ASIMOV_XML_REL
        if cand.exists():
            return cand

    parent = here.parent if os.access(here.parent, os.W_OK) else Path.home() / '.cache'
    target = parent / 'asimov-1'
    env = {**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'}
    subprocess.run(
        ['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse', ASIMOV_REPO, str(target)],
        check = True, env = env,
    )
    subprocess.run(['git', '-C', str(target), 'sparse-checkout', 'set', ASIMOV_SUBDIR], check = True, env = env)
    return parent / ASIMOV_XML_REL

def _ensure_raw_scene195(cache_root: Path) -> Path:
    raw_dir = cache_root / 'scene_195'
    scene_xml = raw_dir / 'mujoco' / 'scene.xml'
    sdf_dir = raw_dir / 'room_geometry'
    if scene_xml.is_file() and sdf_dir.is_dir():
        return raw_dir

    cache_root.mkdir(parents = True, exist_ok = True)
    tar_path = cache_root / 'scene_195.tar'
    if not tar_path.is_file():
        print(f'[RealisticApartment] Downloading SceneSmith 5-room apartment -> {tar_path}', flush = True)
        urllib.request.urlretrieve(SCENES_HF_URL, tar_path)

    print(f'[RealisticApartment] Extracting mujoco/ and room_geometry/ from {tar_path}...', flush = True)
    raw_dir.mkdir(parents = True, exist_ok = True)
    with tarfile.open(tar_path, 'r') as tf:
        members = [
            m for m in tf.getmembers()
            if m.name.startswith('./mujoco/scene.xml')
            or m.name.startswith('./mujoco/meshes/')
            or m.name.startswith('./room_geometry/')
        ]
        tf.extractall(raw_dir, members = members)
    return raw_dir

def _resize_texture(src: Path, dst: Path, max_dim: int = 512):
    dst.parent.mkdir(parents = True, exist_ok = True)
    with Image.open(src) as img:
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        img.save(dst, format = 'PNG', optimize = True)

def _is_floor_collider(body_name: str, lo: np.ndarray, hi: np.ndarray) -> bool:
    if any(k in body_name for k in FORCE_FLOOR_COLLIDER_SUBSTRINGS):
        return True
    if any(k in body_name for k in NON_FLOOR_COLLIDER_SUBSTRINGS):
        return False
    # Floor-standing substantial furniture: reaches near floor, stands above shin height, footprint >= 0.18m
    sx, sy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    return (float(lo[2]) < 0.18) and (float(hi[2]) > 0.20) and (max(sx, sy) >= 0.18)

def _build_optimized_scene195(raw_dir: Path, clean_dir: Path, max_tex_dim: int = 512) -> Path:
    """
    Build a fast-loading, photorealistic MuJoCo asset cache + structured metadata.json
    from raw SceneSmith scene_195:
      - Keeps all architectural meshes (floors, walls, windows), major furniture, rugs, art.
      - Resizes 4K textures to 512px PNG (~10x smaller & faster load, crisp visual quality).
      - Omits 7,601 slow CoACD collision meshes and replaces with 53 exact primitive boxes.
      - Tags ceiling fixtures as group="1" so overhead views stay unobstructed.
      - Adds a realistic front entrance door panel on the west hallway opening.
    """
    raw_xml = raw_dir / 'mujoco' / 'scene.xml'
    raw_meshes = raw_dir / 'mujoco' / 'meshes'
    sdf_dir = raw_dir / 'room_geometry'

    clean_meshes = clean_dir / 'meshes'
    clean_meshes.mkdir(parents = True, exist_ok = True)

    print(f'[RealisticApartment] Building optimized 5-room apartment cache -> {clean_dir}', flush = True)
    root = ET.parse(str(raw_xml)).getroot()
    wb = root.find('worldbody')
    asset = root.find('asset')
    assert exists(wb) and exists(asset)

    # First pass: strip joints, collision geoms, and dropped ultra-heavy micro-trinkets
    used_meshes: set[str] = set()
    used_materials: set[str] = set()

    for top_b in list(wb.findall('body')):
        tname = top_b.get('name', '')
        is_room = tname.startswith('room_geometry_')
        if (not is_room) and any(k in tname for k in DROP_HEAVY_TINY_SUBSTRINGS):
            wb.remove(top_b)
            continue

        is_ceiling = (not is_room) and any(k in tname for k in CEILING_FIXTURE_SUBSTRINGS)
        vis_grp = '1' if is_ceiling else '0'

        for b in list(top_b.iter('body')):
            for j in list(b.findall('joint')):
                b.remove(j)
            for g in list(b.findall('geom')):
                is_vis = (g.get('contype', '1') == '0' and g.get('conaffinity', '1') == '0')
                if not is_vis:
                    b.remove(g)
                    continue
                g.set('group', vis_grp)
                if 'mesh' in g.attrib:
                    used_meshes.add(g.attrib['mesh'])
                if 'material' in g.attrib:
                    used_materials.add(g.attrib['material'])

    # Prune unused meshes, materials, textures
    used_textures: set[str] = set()
    for mat in list(asset.findall('material')):
        if mat.get('name') not in used_materials:
            asset.remove(mat)
        elif 'texture' in mat.attrib:
            used_textures.add(mat.attrib['texture'])

    for m_el in list(asset.findall('mesh')):
        if m_el.get('name') not in used_meshes:
            asset.remove(m_el)
        else:
            fname = m_el.get('file')
            if exists(fname):
                src = raw_meshes / fname
                dst = clean_meshes / fname
                if src.exists() and not dst.exists():
                    shutil.copy2(src, dst)

    for t_el in list(asset.findall('texture')):
        tname = t_el.get('name', '')
        if tname not in used_textures:
            asset.remove(t_el)
        else:
            fname = t_el.get('file')
            if exists(fname):
                src = raw_meshes / fname
                dst = clean_meshes / fname
                if src.exists() and not dst.exists():
                    _resize_texture(src, dst, max_dim = max_tex_dim)

    # Remove default groundplane geom if present in worldbody (we add our own calibrated floor)
    for g in list(wb.findall('geom')):
        wb.remove(g)

    # Set clean relative compiler paths
    comp = root.find('compiler')
    if not exists(comp):
        comp = ET.SubElement(root, 'compiler')
    comp.set('meshdir', 'meshes')
    comp.set('texturedir', 'meshes')

    # Add realistic front entrance door (wood panel + trim + brass handle) closing hallway west opening
    ET.SubElement(asset, 'material', name = 'front_door_wood', rgba = '0.46 0.30 0.19 1.0', specular = '0.25', shininess = '0.35')
    ET.SubElement(asset, 'material', name = 'front_door_trim', rgba = '0.91 0.89 0.86 1.0', specular = '0.15')
    ET.SubElement(asset, 'material', name = 'front_door_brass', rgba = '0.78 0.64 0.30 1.0', specular = '0.7', shininess = '0.7')

    door_b = ET.SubElement(wb, 'body', name = 'hallway_front_door', pos = '-1.70 -0.75 0.0')
    ET.SubElement(door_b, 'geom', name = 'front_door_panel', type = 'box', pos = '0 0 1.08', size = '0.025 0.455 1.08', material = 'front_door_wood', contype = '0', conaffinity = '0', group = '0')
    ET.SubElement(door_b, 'geom', name = 'front_door_inset_top', type = 'box', pos = '0.022 0 1.52', size = '0.008 0.30 0.36', rgba = '0.40 0.25 0.15 1.0', contype = '0', conaffinity = '0', group = '0')
    ET.SubElement(door_b, 'geom', name = 'front_door_inset_bot', type = 'box', pos = '0.022 0 0.58', size = '0.008 0.30 0.34', rgba = '0.40 0.25 0.15 1.0', contype = '0', conaffinity = '0', group = '0')
    ET.SubElement(door_b, 'geom', name = 'front_door_header', type = 'box', pos = '0 0 2.43', size = '0.032 0.48 0.27', material = 'front_door_trim', contype = '0', conaffinity = '0', group = '0')
    ET.SubElement(door_b, 'geom', name = 'front_door_handle', type = 'box', pos = '0.055 0.34 0.98', size = '0.035 0.055 0.014', material = 'front_door_brass', contype = '0', conaffinity = '0', group = '0')

    vis_xml = clean_dir / 'apartment_visual.xml'
    vis_xml.write_text(ET.tostring(root, encoding = 'unicode'))

    # Compile visual XML once to measure exact world-space bounding boxes of every room & furniture item
    m = mujoco.MjModel.from_xml_path(str(vis_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def _top_body(bid: int) -> int:
        while m.body_parentid[bid] > 0:
            bid = m.body_parentid[bid]
        return bid

    def _geom_bbox(gid: int):
        mid = int(m.geom_dataid[gid])
        if mid < 0:
            return None
        vadr, vnum = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        verts = m.mesh_vert[vadr:vadr + vnum]
        R = d.geom_xmat[gid].reshape(3, 3)
        p = d.geom_xpos[gid]
        wv = verts @ R.T + p[None]
        return wv.min(axis = 0), wv.max(axis = 0)

    by_top: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    for gid in range(m.ngeom):
        tb = _top_body(int(m.geom_bodyid[gid]))
        tnm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, tb) or ''
        bb = _geom_bbox(gid)
        if not exists(bb):
            continue
        gnm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ''
        by_top.setdefault(tnm, []).append((gnm, bb[0], bb[1]))

    # 1) Rooms from floor mesh bounds
    rooms: dict[str, list[float]] = {}
    for tnm, items in by_top.items():
        if tnm.startswith('room_geometry_'):
            rname = tnm.replace('room_geometry_', '')
            for gnm, lo, hi in items:
                if 'floor' in gnm:
                    rooms[rname] = [round(float(lo[0]), 4), round(float(hi[0]), 4), round(float(lo[1]), 4), round(float(hi[1]), 4)]

    # 2) Exact architectural wall collision boxes from room_geometry/*.sdf
    wall_boxes: list[dict] = []
    for rname, (rx0, rx1, ry0, ry1) in sorted(rooms.items()):
        rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        sroot = ET.parse(str(sdf_dir / f'room_geometry_{rname}.sdf')).getroot()
        for col in sroot.findall('.//collision'):
            cname = col.get('name', '')
            if 'wall' not in cname:
                continue
            sz = [float(v) for v in col.find('.//size').text.split()]
            pose = [float(v) for v in col.find('pose').text.split()]
            wall_boxes.append(dict(
                name = f'{rname}_{cname}',
                cx = round(rcx + pose[0], 4),
                cy = round(rcy + pose[1], 4),
                cz = round(pose[2], 4),
                hx = round(0.5 * sz[0], 4),
                hy = round(0.5 * sz[1], 4),
                hz = round(0.5 * sz[2], 4),
                kind = 'wall',
            ))

    # Add closed front entrance door collider on hallway west opening
    wall_boxes.append(dict(
        name = 'hallway_front_door_col',
        cx = -1.70, cy = -0.75, cz = 1.35,
        hx = 0.04, hy = 0.48, hz = 1.35,
        kind = 'outer_wall',
    ))

    # 3) Floor-standing furniture collision boxes
    furniture_boxes: list[dict] = []
    for tnm, items in sorted(by_top.items()):
        if tnm.startswith('room_geometry_') or tnm == 'hallway_front_door':
            continue
        lo = np.min([x[1] for x in items], axis = 0)
        hi = np.max([x[2] for x in items], axis = 0)
        if not _is_floor_collider(tnm, lo, hi):
            continue
        # Slight 1cm inset so visual silhouettes match tight physical contacts cleanly
        hx = max(0.04, 0.5 * float(hi[0] - lo[0]) - 0.01)
        hy = max(0.04, 0.5 * float(hi[1] - lo[1]) - 0.01)
        hz = max(0.10, 0.5 * float(hi[2] - max(0.0, lo[2])))
        cz = max(0.0, float(lo[2])) + hz
        furniture_boxes.append(dict(
            name = tnm,
            cx = round(0.5 * float(lo[0] + hi[0]), 4),
            cy = round(0.5 * float(lo[1] + hi[1]), 4),
            cz = round(cz, 4),
            hx = round(hx, 4),
            hy = round(hy, 4),
            hz = round(hz, 4),
            kind = 'furniture',
        ))

    # 4) Exact interior doorways (from hallway north & south wall gaps)
    # Hallway center is (0.78, -0.75):
    #   north wall y = -0.025 -> bedroom_2 gap at x in [-1.409, -0.509] (center -0.959, w=0.90)
    #                         -> living_room gap at x in [1.751, 2.651] (center 2.201, w=0.90)
    #   south wall y = -1.475 -> bathroom gap at x in [-1.418, -0.518] (center -0.968, w=0.90)
    #                         -> bedroom gap at x in [2.031, 2.931] (center 2.481, w=0.90)
    doors = [
        dict(axis = 'x', cx = -0.959, cy = 0.00, width = 0.90, rooms = ['hallway', 'bedroom_2']),
        dict(axis = 'x', cx =  2.201, cy = 0.00, width = 0.90, rooms = ['hallway', 'living_room']),
        dict(axis = 'x', cx = -0.968, cy = -1.50, width = 0.90, rooms = ['hallway', 'bathroom']),
        dict(axis = 'x', cx =  2.481, cy = -1.50, width = 0.90, rooms = ['hallway', 'bedroom']),
    ]

    adj = dict(
        hallway = ['living_room', 'bedroom', 'bedroom_2', 'bathroom'],
        living_room = ['hallway'],
        bedroom = ['hallway'],
        bedroom_2 = ['hallway'],
        bathroom = ['hallway'],
    )

    all_x = [v for b in rooms.values() for v in b[:2]]
    all_y = [v for b in rooms.values() for v in b[2:]]
    xmin, xmax, ymin, ymax = min(all_x), max(all_x), min(all_y), max(all_y)

    meta = dict(
        scene_id = 'scenesmith_scene_195',
        source = 'nepfaff/scenesmith-example-scenes (House/scene_195.tar, Apache-2.0)',
        rooms = rooms,
        adj = adj,
        doors = doors,
        wall_boxes = wall_boxes,
        furniture_boxes = furniture_boxes,
        bounds = dict(
            xmin = round(xmin, 4), xmax = round(xmax, 4),
            ymin = round(ymin, 4), ymax = round(ymax, 4),
            cx = round(0.5 * (xmin + xmax), 4),
            cy = round(0.5 * (ymin + ymax), 4),
            half_w = round(0.5 * (xmax - xmin) + 0.15, 4),
            half_h = round(0.5 * (ymax - ymin) + 0.15, 4),
        ),
    )
    (clean_dir / 'metadata.json').write_text(json.dumps(meta, indent = 2))
    print(
        f'[RealisticApartment] Cached {len(used_meshes)} visual meshes, {len(used_textures)} textures, '
        f'{len(wall_boxes)} wall colliders, {len(furniture_boxes)} furniture colliders.',
        flush = True,
    )
    return clean_dir

def ensure_scenesmith_apartment(cache_root: Path | None = None, *, rebuild: bool = False) -> Path:
    root = default(cache_root, _repo_root() / '.cache' / 'scenesmith')
    clean_dir = root / 'scene_195_clean'
    if (not rebuild) and (clean_dir / 'apartment_visual.xml').is_file() and (clean_dir / 'metadata.json').is_file():
        return clean_dir
    raw_dir = _ensure_raw_scene195(root)
    return _build_optimized_scene195(raw_dir, clean_dir)

# structured layout & obstacle clearance

class BoxObs(NamedTuple):
    name: str
    cx: float
    cy: float
    cz: float
    hx: float
    hy: float
    hz: float
    kind: str

@dataclass
class RealisticApartmentLayout:
    clean_dir: Path
    rooms: dict[str, tuple[float, float, float, float]]
    adj: dict[str, tuple[str, ...]]
    doors: tuple[dict, ...]
    wall_boxes: tuple[BoxObs, ...]
    furniture_boxes: tuple[BoxObs, ...]
    cx: float
    cy: float
    half_w: float
    half_h: float
    robot_radius: float = ASIMOV_ROBOT_RADIUS
    grid_res: float = 0.05

    all_boxes: tuple[BoxObs, ...] = field(init = False)
    _bc: np.ndarray = field(init = False, repr = False)
    _bh: np.ndarray = field(init = False, repr = False)
    grid_xs: np.ndarray = field(init = False, repr = False)
    grid_ys: np.ndarray = field(init = False, repr = False)
    free_grid: np.ndarray = field(init = False, repr = False)
    free_points: np.ndarray = field(init = False, repr = False)
    room_free_points: dict[str, np.ndarray] = field(init = False, repr = False)

    def __post_init__(self):
        self.all_boxes = self.wall_boxes + self.furniture_boxes
        self._bc = np.array([[b.cx, b.cy] for b in self.all_boxes], dtype = np.float32)
        self._bh = np.array([[b.hx, b.hy] for b in self.all_boxes], dtype = np.float32)

        nx = int(round(2. * self.half_w / self.grid_res))
        ny = int(round(2. * self.half_h / self.grid_res))
        self.grid_xs = np.linspace(self.cx - self.half_w, self.cx + self.half_w, nx, dtype = np.float32)
        self.grid_ys = np.linspace(self.cy - self.half_h, self.cy + self.half_h, ny, dtype = np.float32)
        gx, gy = np.meshgrid(self.grid_xs, self.grid_ys, indexing = 'ij')
        pts = np.stack((gx.ravel(), gy.ravel()), axis = -1)

        in_fp = np.zeros(len(pts), dtype = bool)
        for x0, x1, y0, y1 in self.rooms.values():
            in_fp |= (pts[:, 0] >= x0 - 0.03) & (pts[:, 0] <= x1 + 0.03) & (pts[:, 1] >= y0 - 0.03) & (pts[:, 1] <= y1 + 0.03)

        clr = self.clearance(pts).reshape(nx, ny)
        passable = in_fp.reshape(nx, ny) & (clr >= self.robot_radius + 0.06)

        # Keep largest connected component seeded in hallway
        visited = np.zeros_like(passable)
        best: list[tuple[int, int]] = []
        for ix, iy in np.argwhere(passable):
            if visited[ix, iy]:
                continue
            comp, q = [], deque([(int(ix), int(iy))])
            visited[ix, iy] = True
            while q:
                ux, uy = q.popleft()
                comp.append((ux, uy))
                for vx, vy in ((ux + 1, uy), (ux - 1, uy), (ux, uy + 1), (ux, uy - 1)):
                    if 0 <= vx < nx and 0 <= vy < ny and passable[vx, vy] and not visited[vx, vy]:
                        visited[vx, vy] = True
                        q.append((vx, vy))
            if len(comp) > len(best):
                best = comp

        self.free_grid = np.zeros_like(passable)
        if best:
            self.free_grid[tuple(zip(*best))] = True

        ij = np.argwhere(self.free_grid)
        self.free_points = np.stack((self.grid_xs[ij[:, 0]], self.grid_ys[ij[:, 1]]), axis = -1).astype(np.float32)

        self.room_free_points = {}
        for rn, (x0, x1, y0, y1) in self.rooms.items():
            m = (self.free_points[:, 0] >= x0) & (self.free_points[:, 0] <= x1) & (self.free_points[:, 1] >= y0) & (self.free_points[:, 1] <= y1)
            self.room_free_points[rn] = self.free_points[m]

    def clearance(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype = np.float32).reshape(-1, 2)
        rel = np.abs(pts[:, None, :] - self._bc[None, :, :]) - self._bh[None, :, :]
        qx, qy = rel[..., 0], rel[..., 1]
        d = np.hypot(np.maximum(qx, 0.), np.maximum(qy, 0.)) + np.minimum(np.maximum(qx, qy), 0.)
        return d.min(axis = -1)

    def norm_xy_np(self, xy: np.ndarray) -> np.ndarray:
        return np.stack(((xy[..., 0] - self.cx) / self.half_w, (xy[..., 1] - self.cy) / self.half_h), axis = -1).astype(np.float32)

    def unnorm_xy_np(self, xy_n: np.ndarray) -> np.ndarray:
        return np.stack((xy_n[..., 0] * self.half_w + self.cx, xy_n[..., 1] * self.half_h + self.cy), axis = -1).astype(np.float32)

    def room_of(self, x: float, y: float) -> str:
        for rn, (x0, x1, y0, y1) in self.rooms.items():
            if (x0 - 0.05 <= x <= x1 + 0.05) and (y0 - 0.05 <= y <= y1 + 0.05):
                return rn
        # Nearest room center fallback
        best_r, best_d = 'hallway', 1e9
        for rn, (x0, x1, y0, y1) in self.rooms.items():
            d = math.hypot(x - 0.5 * (x0 + x1), y - 0.5 * (y0 + y1))
            if d < best_d:
                best_r, best_d = rn, d
        return best_r

    def sample_point_in_room(self, room_name: str, rng: np.random.Generator, extra_pad: float = 0.08) -> np.ndarray:
        pts = self.room_free_points[room_name]
        clr = self.clearance(pts)
        # Avoid spawning directly inside doorways so routes cleanly cross rooms
        door_clear = np.ones(len(pts), dtype = bool)
        for d in self.doors:
            door_clear &= np.hypot(pts[:, 0] - d['cx'], pts[:, 1] - d['cy']) >= 0.52
        mask = (clr >= self.robot_radius + extra_pad) & door_clear
        pool = pts[mask] if mask.any() else pts[clr >= self.robot_radius + 0.06]
        if not len(pool):
            pool = pts
        return pool[int(rng.integers(0, len(pool)))].copy()

def load_realistic_apartment_layout(cache_root: Path | None = None, *, robot_radius: float = ASIMOV_ROBOT_RADIUS) -> RealisticApartmentLayout:
    clean_dir = ensure_scenesmith_apartment(cache_root)
    meta = json.loads((clean_dir / 'metadata.json').read_text())
    b = meta['bounds']
    return RealisticApartmentLayout(
        clean_dir = clean_dir,
        rooms = {k: tuple(v) for k, v in meta['rooms'].items()},
        adj = {k: tuple(v) for k, v in meta['adj'].items()},
        doors = tuple(meta['doors']),
        wall_boxes = tuple(BoxObs(**w) for w in meta['wall_boxes']),
        furniture_boxes = tuple(BoxObs(**f) for f in meta['furniture_boxes']),
        cx = float(b['cx']),
        cy = float(b['cy']),
        half_w = float(b['half_w']),
        half_h = float(b['half_h']),
        robot_radius = robot_radius,
    )

# MuJoCo model compiler (Asimov-1 inside Realistic 5-Room Apartment)

def _configure_asimov_actuators(root: ET.Element):
    """Add exact position-PD affine actuators matching supermimic-pytorch/train_asimov.py."""
    act_el = root.find('actuator')
    if not exists(act_el):
        act_el = ET.SubElement(root, 'actuator')
    for j in root.findall('.//joint'):
        jtype = j.get('type', 'hinge')
        jname = j.get('name', '')
        if jtype != 'hinge' or not jname:
            continue
        kp, kd, eff = next(v for k, v in ASIMOV_PD_GAINS if k in jname)
        ET.SubElement(
            act_el, 'general',
            name = jname.replace('_joint', '_act'),
            joint = jname,
            dyntype = 'none',
            gaintype = 'fixed',
            biastype = 'affine',
            gainprm = f'{kp} 0 0',
            biasprm = f'0 {-kp} {-kd}',
            forcelimited = 'true',
            forcerange = f'{-eff} {eff}',
        )

def compute_asimov_home_pose(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Floor-aligned standing home pose matching supermimic-pytorch/train_asimov.py."""
    foot_geoms = np.array(
        [[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot{k}_collision') for k in (1, 2, 3, 4)] for s in ('left', 'right')],
        dtype = np.int64,
    )
    foot_rads = model.geom_size[foot_geoms, 0].copy()
    d0 = mujoco.MjData(model)
    mujoco.mj_resetData(model, d0)
    d0.qpos[2] = 0.70

    for i in range(ASIMOV_NUM_JOINTS):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i + 1)
        val = ASIMOV_STAND_POSE.get(jname, 0.0)
        d0.qpos[7 + i] = val
        d0.ctrl[i] = val

    mujoco.mj_forward(model, d0)
    d0.qpos[2] -= float((d0.geom_xpos[foot_geoms, 2] - foot_rads).min())
    mujoco.mj_forward(model, d0)
    return d0.qpos[:7 + ASIMOV_NUM_JOINTS].copy(), d0.ctrl[:ASIMOV_NUM_JOINTS].copy()

def build_asimov_apartment_model(
    layout: RealisticApartmentLayout | None = None,
    *,
    include_visual: bool = True,
    include_inhabitants: bool = False,
    surround_cams: bool = False,
    offwidth: int = 1280,
    offheight: int = 720,
) -> tuple[mujoco.MjModel, dict, np.ndarray, np.ndarray, RealisticApartmentLayout]:
    """
    Build a MuJoCo model combining the 25-DOF Asimov-1 humanoid with the realistic 5-room
    SceneSmith apartment.

    Geom group convention:
      group 0: Realistic apartment visual meshes (floors, walls, windows, furniture, rugs, art, front door)
      group 1: Ceiling light fixtures (visible in stereo & eye-level views, hidden in overhead cutaway)
      group 2: Asimov-1 robot visual meshes (hidden in onboard stereo cameras)
      group 3: Asimov-1 robot collision capsules & foot spheres (hidden in all renders)
      group 4: Exact apartment wall + furniture collision boxes (opaque for mj_multiRay LiDAR, hidden in renders)
      group 5: Goal floor marker ring (visible in overhead/follow video, hidden in stereo cameras)
    """
    lay = layout if exists(layout) else load_realistic_apartment_layout()
    asimov_xml = ensure_asimov_mjcf()
    asimov_meshes = (asimov_xml.parent.parent / 'meshes').resolve()

    aroot = ET.parse(str(asimov_xml)).getroot()

    # Remove Asimov's standalone floor & lights from worldbody (we provide unified apartment lighting & floor)
    awb = aroot.find('worldbody')
    assert exists(awb)
    for tag in ('light', 'geom'):
        for el in list(awb.findall(tag)):
            awb.remove(el)

    # Prefix/absolutize Asimov mesh file paths so both Asimov meshes and apartment meshes resolve cleanly
    aasset = aroot.find('asset')
    assert exists(aasset)
    for t_el in list(aasset.findall('texture')):
        aasset.remove(t_el)
    for mat_el in list(aasset.findall('material')):
        if mat_el.get('name') == 'groundplane':
            aasset.remove(mat_el)
    for m_el in list(aasset.findall('mesh')):
        f = m_el.get('file')
        if exists(f) and not os.path.isabs(f):
            m_el.set('file', str((asimov_meshes / f).resolve()))

    # Enhance Asimov's metallic shell material so the humanoid pops nicely against warm apartment interiors
    for mat in aasset.findall('material'):
        if mat.get('name') == 'visual_grey':
            mat.set('rgba', '0.78 0.81 0.86 1.0')
            mat.set('specular', '0.55')
            mat.set('shininess', '0.65')

    # Clean compiler element pointing to apartment meshes by default
    apt_meshes = (lay.clean_dir / 'meshes').resolve()
    comp = aroot.find('compiler')
    if not exists(comp):
        comp = ET.SubElement(aroot, 'compiler')
    comp.set('meshdir', str(apt_meshes))
    comp.set('texturedir', str(apt_meshes))
    comp.set('angle', 'radian')
    comp.set('autolimits', 'true')
    comp.set('boundmass', '0.001')
    comp.set('boundinertia', '0.001')

    # Physics options: preserve exact Asimov-1 contact physics!
    opt = aroot.find('option')
    if exists(opt):
        opt.set('timestep', f'{ASIMOV_PHYSICS_DT:.6f}')

    # Add Asimov PD actuators
    _configure_asimov_actuators(aroot)

    # Clean visual/lighting setup
    for vis_el in list(aroot.findall('visual')):
        aroot.remove(vis_el)
    vis = ET.SubElement(aroot, 'visual')
    ET.SubElement(vis, 'headlight', diffuse = '0.55 0.54 0.52', ambient = '0.32 0.31 0.30', specular = '0.15 0.15 0.15')
    ET.SubElement(vis, 'rgba', haze = '0.12 0.14 0.18 1.0')
    ET.SubElement(vis, 'global', azimuth = '135', elevation = '-45', fovy = '45', offwidth = str(offwidth), offheight = str(offheight))
    ET.SubElement(vis, 'quality', shadowsize = '2048')

    # Architectural backdrop skybox & dark slate exterior matte floor (matches Asimov foot friction!)
    ET.SubElement(aasset, 'texture', type = 'skybox', builtin = 'gradient', rgb1 = '0.18 0.21 0.26', rgb2 = '0.10 0.12 0.16', width = '64', height = '64')
    ET.SubElement(aasset, 'material', name = 'exterior_slate', rgba = '0.16 0.18 0.21 1.0', specular = '0.05', shininess = '0.1', reflectance = '0.0')

    # Lights: warm overhead sunlight + soft interior fill
    ET.SubElement(awb, 'light', pos = f'{lay.cx:.2f} {lay.cy:.2f} 8.5', dir = '0 0 -1', directional = 'true', diffuse = '0.55 0.53 0.49', specular = '0.15 0.15 0.15', castshadow = 'false')
    ET.SubElement(awb, 'light', pos = f'{lay.cx - 4.0:.2f} {lay.cy + 4.0:.2f} 6.0', dir = '0.35 -0.35 -1', directional = 'true', diffuse = '0.32 0.32 0.35', specular = '0.10 0.10 0.10', castshadow = 'false')
    ET.SubElement(awb, 'light', pos = f'{lay.cx + 4.0:.2f} {lay.cy - 4.0:.2f} 5.0', dir = '-0.35 0.35 -1', directional = 'true', diffuse = '0.24 0.23 0.21', specular = '0.05 0.05 0.05', castshadow = 'false')

    # Unified floor plane at z=0.0 with exact Asimov-1 ground contact friction
    ET.SubElement(
        awb, 'geom',
        name = 'floor', type = 'plane', pos = '0 0 0', size = '0 0 0.05',
        material = 'exterior_slate', friction = '1.2 0.5 0.1', condim = '3',
        contype = '1', conaffinity = '1', group = '0',
    )

    # Goal marker (visible in overhead/follow video via group 5, hidden in robot stereo cameras)
    ET.SubElement(
        awb, 'geom',
        name = 'goal_marker', type = 'cylinder', pos = '0 0 -10',
        size = '0.30 0.008', rgba = '1.0 0.78 0.12 0.92',
        contype = '0', conaffinity = '0', group = '5',
    )
    ET.SubElement(
        awb, 'geom',
        name = 'goal_beacon', type = 'cylinder', pos = '0 0 -10',
        size = '0.04 0.55', rgba = '1.0 0.80 0.15 0.55',
        contype = '0', conaffinity = '0', group = '5',
    )

    # Merge photorealistic apartment visual assets if requested
    if include_visual:
        vroot = ET.parse(str(lay.clean_dir / 'apartment_visual.xml')).getroot()
        vasset = vroot.find('asset')
        vwb = vroot.find('worldbody')
        assert exists(vasset) and exists(vwb)
        for child in list(vasset):
            aasset.append(child)
        for child in list(vwb):
            # Lift textured room floors +1mm above z=0 exterior slate, and rugs +4mm so rugs sit cleanly above hardwood
            if child.tag == 'body':
                cname = child.get('name', '')
                if cname.startswith('room_geometry_'):
                    for g in child.iter('geom'):
                        if 'floor' in g.get('name', ''):
                            pos_f = [float(v) for v in g.get('pos', '0 0 0').split()]
                            pos_f[2] += 0.001
                            g.set('pos', f'{pos_f[0]:.5f} {pos_f[1]:.5f} {pos_f[2]:.5f}')
                elif 'rug' in cname:
                    pos_f = [float(v) for v in child.get('pos', '0 0 0').split()]
                    pos_f[2] += 0.004
                    child.set('pos', f'{pos_f[0]:.5f} {pos_f[1]:.5f} {pos_f[2]:.5f}')
            awb.append(child)

    # Add tight primitive collision boxes (group 4, opaque alpha=1 for mj_multiRay LiDAR, hidden in renderers)
    obs_names: list[str] = []
    col_body = ET.SubElement(awb, 'body', name = 'apartment_colliders', pos = '0 0 0')
    for idx, b in enumerate(lay.all_boxes):
        gname = f'apt_col_{idx}'
        obs_names.append(gname)
        ET.SubElement(
            col_body, 'geom',
            name = gname, type = 'box',
            pos = f'{b.cx:.4f} {b.cy:.4f} {b.cz:.4f}',
            size = f'{b.hx:.4f} {b.hy:.4f} {b.hz:.4f}',
            rgba = '0.6 0.6 0.6 1.0',
            contype = '1', conaffinity = '1',
            group = '4',
        )

    # 4-camera onboard rig tracked to Asimov XY + yaw:
    #   - front head stereo pair (stereo_left, stereo_right) at z = 1.15m, -18 deg pitch
    #   - body flank cameras (body_left @ +120 deg, body_right @ -120 deg) at z = 0.90m, -20 deg pitch, 105 deg fovy
    def _cam_xyaxes(yaw_deg: float, down_deg: float) -> str:
        psi, th = math.radians(yaw_deg), math.radians(down_deg)
        rx, ry, rz = math.sin(psi), -math.cos(psi), 0.0
        ux, uy, uz = math.sin(th) * math.cos(psi), math.sin(th) * math.sin(psi), math.cos(th)
        return f'{rx:.6f} {ry:.6f} {rz:.6f} {ux:.6f} {uy:.6f} {uz:.6f}'

    rig = ET.SubElement(awb, 'body', name = 'stereo_rig', mocap = 'true', pos = f'0 0 {ASIMOV_CAM_HEIGHT:.4f}', quat = '1 0 0 0')
    front_xy = _cam_xyaxes(0.0, 18.0)
    for cam_name, dy in (('stereo_left', 0.5 * ASIMOV_STEREO_BASELINE), ('stereo_right', -0.5 * ASIMOV_STEREO_BASELINE)):
        ET.SubElement(
            rig, 'camera',
            name = cam_name,
            pos = f'{ASIMOV_CAM_FWD_OFFSET:.4f} {dy:.4f} 0',
            xyaxes = front_xy,
            fovy = f'{ASIMOV_CAM_FOVY:.1f}',
        )
    for cam_name, yaw_deg, dy in (('body_left', 120.0, 0.14), ('body_right', -120.0, -0.14)):
        ET.SubElement(
            rig, 'camera',
            name = cam_name,
            pos = f'-0.06 {dy:.4f} -0.25',
            xyaxes = _cam_xyaxes(yaw_deg, 20.0),
            fovy = '105.0',
        )

    # Optional 360-degree 4-camera surround rig (front/right/back/left, 104 deg fovy, -26 deg pitch at z=0.92m)
    # Zero horizontal blind spots (14 deg corner overlap) and full floor coverage down to ~0.32m from pelvis center
    if surround_cams:
        s_off = 0.12
        s_dz = 0.92 - ASIMOV_CAM_HEIGHT
        for cam_name, yaw_deg in (('cam_front', 0.0), ('cam_right', -90.0), ('cam_back', 180.0), ('cam_left', 90.0)):
            rad = math.radians(yaw_deg)
            ET.SubElement(
                rig, 'camera',
                name = cam_name,
                pos = f'{s_off * math.cos(rad):.4f} {s_off * math.sin(rad):.4f} {s_dz:.4f}',
                xyaxes = _cam_xyaxes(yaw_deg, 26.0),
                fovy = '104.0',
            )

    inhab_names = None
    if include_inhabitants:
        from asimov_inhabitants import add_asimov_inhabitants_xml
        inhab_names = add_asimov_inhabitants_xml(awb)

    with tempfile.NamedTemporaryFile(mode = 'w', suffix = '.xml', delete = True) as f:
        f.write(ET.tostring(aroot, encoding = 'unicode'))
        f.flush()
        model = mujoco.MjModel.from_xml_path(f.name)

    model.opt.timestep = ASIMOV_PHYSICS_DT
    home_qpos, home_ctrl = compute_asimov_home_pose(model)

    id_of = lambda obj, nm: int(mujoco.mj_name2id(model, obj, nm))
    pelvis_bid = id_of(mujoco.mjtObj.mjOBJ_BODY, 'pelvis_link')
    stereo_bid = id_of(mujoco.mjtObj.mjOBJ_BODY, 'stereo_rig')
    obs_gids = {id_of(mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in obs_names}

    # Collect all bodies belonging to Asimov-1 (descendants of pelvis_link)
    robot_bodies = {pelvis_bid}
    changed = True
    while changed:
        changed = False
        for bid in range(1, model.nbody):
            if bid not in robot_bodies and int(model.body_parentid[bid]) in robot_bodies:
                robot_bodies.add(bid)
                changed = True

    foot_geoms = np.array(
        [[id_of(mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot{k}_collision') for k in (1, 2, 3, 4)] for s in ('left', 'right')],
        dtype = np.int64,
    )
    foot_bodies = np.array([int(model.geom_bodyid[row[0]]) for row in foot_geoms], dtype = np.int64)

    handles = dict(
        pelvis_bid = pelvis_bid,
        floor_gid = id_of(mujoco.mjtObj.mjOBJ_GEOM, 'floor'),
        obs_gids = obs_gids,
        robot_bodies = robot_bodies,
        foot_geoms = foot_geoms,
        foot_rads = model.geom_size[foot_geoms, 0].copy(),
        foot_bodies = foot_bodies,
        joint_lo = model.jnt_range[1:1 + ASIMOV_NUM_JOINTS, 0].copy(),
        joint_hi = model.jnt_range[1:1 + ASIMOV_NUM_JOINTS, 1].copy(),
        stereo_rig_mid = int(model.body_mocapid[stereo_bid]),
        stereo_cams = (id_of(mujoco.mjtObj.mjOBJ_CAMERA, 'stereo_left'), id_of(mujoco.mjtObj.mjOBJ_CAMERA, 'stereo_right')),
        surround_cam_names = ('cam_front', 'cam_right', 'cam_back', 'cam_left') if surround_cams else (),
        goal_marker = id_of(mujoco.mjtObj.mjOBJ_GEOM, 'goal_marker'),
        goal_beacon = id_of(mujoco.mjtObj.mjOBJ_GEOM, 'goal_beacon'),
        inhab_col_set = set(),
    )
    if exists(inhab_names):
        from asimov_inhabitants import resolve_asimov_inhabitant_ids
        handles.update(resolve_asimov_inhabitant_ids(model, inhab_names))
    return model, handles, home_qpos, home_ctrl, lay

if __name__ == '__main__':
    import time

    t0 = time.perf_counter()
    lay = load_realistic_apartment_layout()
    print(f'Layout loaded in {time.perf_counter() - t0:.2f}s: {len(lay.rooms)} rooms, {len(lay.free_points)} free cells')
    for rn, pts in lay.room_free_points.items():
        print(f'  {rn:12s}: {len(pts):5d} free cells')

    t1 = time.perf_counter()
    m_fast, _, hq, hc, _ = build_asimov_apartment_model(lay, include_visual = False)
    print(f'Physics model built in {time.perf_counter() - t1:.2f}s (ngeom={m_fast.ngeom}, nbody={m_fast.nbody})')

    t2 = time.perf_counter()
    m_vis, _, _, _, _ = build_asimov_apartment_model(lay, include_visual = True)
    print(f'Visual model built in {time.perf_counter() - t2:.2f}s (ngeom={m_vis.ngeom}, nbody={m_vis.nbody})')

    df = mujoco.MjData(m_fast)
    df.qpos[:len(hq)] = hq
    df.qpos[:2] = [1.35, 1.30]
    df.ctrl[:] = hc
    mujoco.mj_forward(m_fast, df)

    t3 = time.perf_counter()
    for _ in range(200):
        mujoco.mj_step(m_fast, df)
    print(f'200 physics substeps (1.0s sim): {(time.perf_counter() - t3) * 1000:.1f}ms')
