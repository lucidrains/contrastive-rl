#!/usr/bin/env -S uv run --script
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
#     "supermimic-pytorch>=0.2.0",
#     "torch>=2.5",
#     "torch-einops-utils>=0.2.10",
#     "tqdm",
#     "vit-pytorch>=1.27.1",
#     "x-mlps-pytorch>=0.7.2",
# ]
#
# [tool.uv.sources]
# contrastive-rl-pytorch = { path = "." }
# ///

"""
Interactive Web Interface for Generalized Real2Sim2Real Apartment Navigation & Phone-SLAM
(Unitree Go2 quadruped, MicroDuck biped, or any registered robot in `apartment_robots.py`).

  - Zero-scroll superimposed orthographic 3D Real apartment + cyan Phone-SLAM Sim layout overlay
  - Direct click-to-navigate using the pure-pixel recurrent stereo-vision policy (no localizer)
  - Live Real / SLAM Sim world switch, 3D Angled / Follow camera with minimap, WASD teleop,
    doorway blocking, clutter shuffling, and slide-up Phone-SLAM scanner + JSON/Python exporter

Run:
  uv run web_apartment.py --robot unitree_go2 \
      --policy_ckpt videos/unitree_go2_apartment_e2e_real2sim2real/sim_policy/unitree_go2_apartment.pt \
      --scan_meta videos/unitree_go2_apartment_e2e_real2sim2real/slam_scan/slam_meta.json
"""

from __future__ import annotations

import io
import json
import math
import os
import queue
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')

import fire
import mujoco
import numpy as np
from PIL import Image
import torch

from torch_einops_utils import cast_tensor
from torch_einops_utils.shape import exists

import train_apartment as tma
from train_apartment import clamp
import slam_apartment as sma
from apartment_robots import RobotSpec, get_robot

ORTHO_PAD = 1.16  # orthographic viewport margin so floating HUD & Stereo PiP never clip apartment walls

def _encode_jpeg(rgb_u8: np.ndarray, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format = 'JPEG', quality = quality)
    return buf.getvalue()

def _se2_rot(th: float) -> np.ndarray:
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]], np.float32)

def _first_existing(paths: tuple[Path, ...]) -> str | None:
    return next((str(p) for p in paths if p.exists()), None)

def _layout_to_client_dict(lay: tma.Layout) -> dict:
    w = lay.world
    return dict(
        half_w = w.half_w,
        half_h = w.half_h,
        world_scale = w.scale,
        robot_radius = w.robot_radius,
        rooms = {k: list(v) for k, v in lay.rooms.items()},
        floor_patches = [
            dict(cx = g.cx, cy = g.cy, cz = g.cz, sx = g.size[0], sy = g.size[1], yaw = g.yaw, rgba = list(g.rgba))
            for g in sorted(lay.pools['floor_patches'], key = lambda x: x.cz)
        ],
        vis_furniture = [
            dict(shape = g.shape, cx = g.cx, cy = g.cy, sx = g.size[0], sy = g.size[1] if g.shape == 'box' else g.size[0], yaw = g.yaw, rgba = list(g.rgba))
            for g in (*lay.pools['vis_boxes'], *lay.pools['vis_cyls'])
            if not g.kind.startswith('door_blocker_')
        ],
        obstacles = [
            dict(
                shape = g.shape, cx = g.cx, cy = g.cy,
                sx = g.size[0], sy = g.size[1] if g.shape == 'box' else g.size[0],
                yaw = g.yaw, rgba = list(g.rgba), kind = g.kind,
            )
            for g in lay.obstacles
        ],
        doors = [
            dict(idx = i, axis = d.axis, cx = d.cx, cy = d.cy, width = d.width, rooms = list(d.rooms), blockable = d.blockable, blocked = i in lay.blocked_doors)
            for i, d in enumerate(lay.doors)
        ],
    )

class ApartmentSimServer:
    """Dedicated single-thread MuJoCo + PyTorch simulation engine for macOS OpenGL safety."""
    def __init__(
        self,
        *,
        robot: str | RobotSpec | None = None,
        policy_ckpt: str | None = None,
        scan_meta: str | None = None,
        slam_ckpt: str | None = None,
        layout_path: str | None = None,
        layout_seed: int = 10_000,
        phase1_ckpt: str | None = None,
        device: str | None = None,
    ):
        self.device = tma.select_device(device)
        self.robot_arg = robot
        self.policy_ckpt = Path(policy_ckpt) if exists(policy_ckpt) and Path(policy_ckpt).exists() else None
        self.slam_ckpt = Path(slam_ckpt) if exists(slam_ckpt) and Path(slam_ckpt).exists() else None
        self.scan_meta_path = Path(scan_meta) if exists(scan_meta) and Path(scan_meta).exists() else None
        self.layout_path = Path(layout_path) if exists(layout_path) and Path(layout_path).exists() else None
        self.layout_seed = layout_seed
        self.phase1_ckpt = phase1_ckpt

        self.cmd_q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.running = True
        self.ready_evt = threading.Event()
        self.init_error: Exception | None = None

        self.latest_state: dict = {}
        self.latest_view_jpg: bytes = b''
        self.latest_stereo_jpg: bytes = b''
        self.latest_layout_json: str = '{}'
        self.latest_layout_py: str = ''
        self.latest_scan_metrics: dict = {}
        self.latest_overlay_layout: dict | None = None

        self.thread = threading.Thread(target = self._run_loop, daemon = True)
        self.thread.start()
        self.ready_evt.wait(timeout = 45.0)
        if exists(self.init_error):
            raise self.init_error

    def send_cmd(self, cmd: str, payload: dict | None = None, *, wait: bool = False) -> dict:
        resp_q = queue.Queue(maxsize = 1) if wait else None
        self.cmd_q.put((cmd, payload or {}, resp_q))
        if wait:
            return resp_q.get(timeout = 60.0)
        return dict(ok = True)

    def stop(self):
        self.running = False
        self.cmd_q.put(('stop', {}, None))
        self.thread.join(timeout = 5.0)

    def _init_sim_thread(self):
        # load scan metadata if provided
        self.target_kind = 'procedural_10000'
        self.target_seed = self.layout_seed
        self.map_to_gt_se2 = (0.0, [0.0, 0.0])
        self.recon_spec: dict | None = None
        detected_robot: str | None = None

        if exists(self.scan_meta_path):
            meta = json.loads(self.scan_meta_path.read_text())
            if 'robot' in meta:
                detected_robot = str(meta['robot'])
            self.target_kind = str(meta.get('target', 'procedural_10000'))
            self.target_seed = int(meta.get('apt_seed', self.layout_seed))
            self.map_to_gt_se2 = (float(meta['map_to_gt_se2'][0]), [float(meta['map_to_gt_se2'][1][0]), float(meta['map_to_gt_se2'][1][1])])
            m = dict(meta.get('metrics', {}))
            if 'ate_cm' in meta:
                m.setdefault('ate_cm', meta['ate_cm'])
                m.setdefault('yaw_deg', meta.get('yaw_err_deg', 0.0))
                m.setdefault('loops', meta.get('n_loops', 0))
                m.setdefault('slam_mode', meta.get('slam_mode', 'vio'))
            self.latest_scan_metrics = m
            cands_lp = [self.scan_meta_path.parent / 'slam_layout.json', self.scan_meta_path.parent / 'reconstructed_layout.json']
            if meta.get('layout_json'):
                cands_lp.insert(0, Path(meta['layout_json']))
            for cand_lp in cands_lp:
                if cand_lp.is_file() and not exists(self.layout_path):
                    self.layout_path = cand_lp
                    break

        if exists(self.layout_path):
            self.recon_spec = json.loads(self.layout_path.read_text())
            self.latest_layout_json = json.dumps(self.recon_spec, indent = 2)
            self.latest_layout_py = sma.format_layout_as_python(self.recon_spec)

        # load policy & localizer if provided (also detects robot embodiment from checkpoint)
        self.actor: tma.StereoVisionApartmentActor | None = None
        self.localizer: tma.StereoVisualLocalizer | None = None
        self.policy_vision_only = False
        self.policy_pixel_only = False
        self.vision_size = tma.VISION_H
        saved_policy = None
        if exists(self.policy_ckpt):
            saved_policy = torch.load(self.policy_ckpt, map_location = self.device, weights_only = False)
            detected_robot = str(saved_policy.get('robot', 'microduck'))

        self.robot: RobotSpec = get_robot(self.robot_arg if exists(self.robot_arg) else (detected_robot or 'unitree_go2'))
        self.world = self.robot.world
        walker_p = Path(self.phase1_ckpt) if exists(self.phase1_ckpt) else tma.find_walker(Path('videos'), self.robot)
        if exists(saved_policy):
            if not exists(self.phase1_ckpt) and 'walker_ckpt' in saved_policy and Path(saved_policy['walker_ckpt']).exists():
                walker_p = Path(saved_policy['walker_ckpt'])
            self.vision_size = int(saved_policy.get('vision_shape', tma.VISION_SHAPE)[-1])
            self.actor = tma.StereoVisionApartmentActor.from_checkpoint(saved_policy, self.device).eval()
            self.policy_pixel_only = bool(saved_policy.get('pixel_only', False))
            self.policy_vision_only = bool(saved_policy.get('vision_only', False)) and not self.policy_pixel_only
            if self.policy_vision_only and 'localizer' in saved_policy:
                self.localizer = tma.StereoVisualLocalizer.from_checkpoint(saved_policy, self.device).eval()

        # lazy-load SLAM models if available
        self.slam_models = None
        if exists(self.slam_ckpt):
            vt, bn, _ = sma.load_slam_checkpoint(self.slam_ckpt, self.device)
            self.slam_models = (vt, bn)

        self.walker = tma.LearnedCommandWalker(walker_p, robot = self.robot)
        self.env = tma.ApartmentEnv(
            self.walker, layout_seed = self.layout_seed, layout_path = str(self.layout_path) if exists(self.layout_path) else None,
            horizon = 5000, seed = 101, robot = self.robot, block_doorways = False, render_stereo = True, vision_size = self.vision_size,
        )
        self.view_renderer = mujoco.Renderer(self.env.model, height = 468, width = 756)
        self.view_cam = mujoco.MjvCamera()
        self.cam_mode = 'topdown'
        self._configure_camera()

        # dedicated scan model for on-demand live phone SLAM from browser
        self.scan_model, self.scan_pool_ids = sma.build_phone_scan_model(self.world)
        self.scan_data = mujoco.MjData(self.scan_model)
        self.scan_renderer = mujoco.Renderer(self.scan_model, height = sma.PHONE_H, width = sma.PHONE_W)
        self.scan_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self.scan_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

        # Default to Real Apartment (Zero-Shot Transfer) when scan metadata exists, with instant toggle to SLAM Sim
        self.orig_target = (self.target_kind, self.target_seed)
        self.world_mode = 'real' if exists(self.scan_meta_path) else ('sim' if exists(self.recon_spec) else 'real')
        self.control_mode = 'auto' if exists(self.actor) else 'teleop'
        self.policy_matches_world = exists(self.actor)
        self.clutter_seed = 42
        self.forced_block_door = -1
        self.teleop_cmd = np.zeros(2, np.float32)
        self.teleop_until = 0.0
        self.goal_xy_active: np.ndarray | None = None
        self.trail: list[list[float]] = []
        self.pred_pose: dict | None = None
        self.loc_err_cm = 0.0
        self.loc_yaw_deg = 0.0
        self.loc_conf = 0.0
        self.collisions = 0
        self.reached = False
        self.step_idx = 0
        self.h_state = None
        self.loc_h = None
        self.prev_act = torch.zeros((1, tma.DIM_CMD), device = self.device)
        self.last_obs = None
        self.last_pose = np.zeros(4, np.float32)
        self.last_stereo = np.zeros((tma.VISION_VIEWS, tma.VISION_C, self.vision_size, self.vision_size), np.uint8)
        self.last_cmd = np.zeros(2, np.float32)

        self._rebuild_world(reset_robot = True)

    def _configure_camera(self):
        s = self.world.scale
        self.view_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        if self.cam_mode in ('topdown', 'overhead'):
            self.view_cam.distance, self.view_cam.azimuth, self.view_cam.elevation = 3.5 * s, 90.0, -90.0
            self.view_cam.lookat[:] = [0.0, 0.0, 0.0]
        elif self.cam_mode == 'angled':
            self.view_cam.distance, self.view_cam.azimuth, self.view_cam.elevation = 5.10 * s, 128.0, -52.0
            self.view_cam.lookat[:] = [0.05 * s, 0.0, 0.05 * s]
        elif self.cam_mode == 'follow':
            self.view_cam.distance, self.view_cam.elevation = 1.45 * s, -34.0

    def _make_active_layout(self) -> tuple[tma.Layout, dict | None]:
        block_on = self.forced_block_door >= 0
        if self.world_mode == 'sim' and exists(self.recon_spec):
            lay = tma.layout_from_spec(
                {**self.recon_spec, 'sim2real_dr': False},
                clutter_seed = self.clutter_seed,
                block_doorways = block_on,
                door_block_prob = 1.0 if block_on else 0.0,
                forced_block_door = self.forced_block_door if block_on else None,
                world = self.world,
            )
            return lay, None

        # GT "real" apartment
        if self.target_kind == 'random':
            lay = sma.RandomApartmentGenerator(self.target_seed, world = self.world).build(clutter_range = tma.CLUTTER_RANGE, clutter_seed = self.clutter_seed)
            if block_on and lay.blockable_doors:
                b_idx = self.forced_block_door if self.forced_block_door in lay.blockable_doors else lay.blockable_doors[0]
                tma._add_door_blocker(lay.pools, lay.doors[b_idx], b_idx, np.random.default_rng(self.clutter_seed + 99), world = self.world)
                lay = tma.Layout(rooms = lay.rooms, pools = lay.pools, adj = lay.adj, doors = lay.doors, blocked_doors = (b_idx,), door_mask = np.ones(len(lay.blockable_doors), np.float32), world = self.world)
        else:
            lay = tma.resolve_layout(
                self.target_seed if self.target_kind == 'procedural' else 10_000,
                clutter_seed = self.clutter_seed, block_doorways = block_on,
                door_block_prob = 1.0 if block_on else 0.0, forced_block_door = self.forced_block_door if block_on else None,
                world = self.world,
            )

        overlay = None
        if exists(self.recon_spec):
            # transform reconstructed walls & furniture into GT frame for visual overlay
            th, t_xy = self.map_to_gt_se2[0], np.array(self.map_to_gt_se2[1], np.float32)
            rot = _se2_rot(th)
            def xf_item(it: dict, kind: str) -> dict:
                p = np.array([it['cx'], it['cy']], np.float32) @ rot.T + t_xy
                fallback = 0.08 * self.world.scale
                return dict(
                    shape = it.get('shape', 'box'), cx = float(p[0]), cy = float(p[1]),
                    sx = float(it.get('sx', it.get('radius', fallback))), sy = float(it.get('sy', it.get('radius', fallback))),
                    yaw = float(it.get('yaw', 0.0) + th), kind = kind,
                )
            overlay = dict(
                walls = [xf_item(w, 'wall') for w in self.recon_spec.get('walls', ())],
                furniture = [xf_item(f, 'furniture') for f in self.recon_spec.get('furniture', ())],
            )
        return lay, overlay

    def _gt_to_map_xy(self, xy_gt: np.ndarray) -> np.ndarray:
        th, t_xy = self.map_to_gt_se2[0], np.array(self.map_to_gt_se2[1], np.float32)
        return (xy_gt - t_xy) @ _se2_rot(th)

    def _map_to_gt_xy(self, xy_map: np.ndarray) -> np.ndarray:
        th, t_xy = self.map_to_gt_se2[0], np.array(self.map_to_gt_se2[1], np.float32)
        return xy_map @ _se2_rot(th).T + t_xy

    def _rebuild_world(self, *, reset_robot: bool = True, start_xy = None, keep_goal: bool = False):
        lay, overlay = self._make_active_layout()
        self.env.apply_layout(lay)
        self.latest_overlay_layout = overlay

        if reset_robot:
            rng = np.random.default_rng(self.clutter_seed + 7 + (self.step_idx if exists(start_xy) else 0))
            rnames = list(lay.rooms)
            if exists(start_xy):
                grid = tma.free_space_grid(lay.rooms, lay.packed, world = self.world)[2]
                pt = np.asarray(start_xy, np.float32)
                if float(tma.obstacle_clearance(pt[None], lay.packed)[0]) < self.world.robot_radius + 0.06 * self.world.scale:
                    pt = tma.nearest_free(grid, pt, self.world)
                s_xy = pt
            else:
                s_xy = self.env.sample_point_in_room(rnames[0], rng)
            s_yaw = float(rng.uniform(-math.pi, math.pi))
            mujoco.mj_resetData(self.env.model, self.env.data)
            self.env.data.qpos[:len(self.env.home_qpos)], self.env.data.qpos[len(self.env.home_qpos):] = self.env.home_qpos, self.env._clutter_qpos
            self.env.data.qpos[:2], self.env.data.qpos[3:7] = s_xy, tma.yaw_quat(s_yaw)
            self.env.data.qvel[:], self.env.data.ctrl[:], self.env.step_count = 0.0, self.env.home_ctrl, 0
            mujoco.mj_forward(self.env.model, self.env.data)
            self.env.walker.reset()
            self.env.kin = tma.trunk_kinematics(self.env.model, self.env.data, self.env.home_qpos, self.env.vel_buf, robot = self.robot, trunk_body = self.env.trunk_bid)
            self.last_obs, self.last_pose, self.last_stereo = self.env._observe()
            self.h_state, self.loc_h = None, None
            self.prev_act = torch.zeros((1, tma.DIM_CMD), device = self.device)
            if not keep_goal:
                self.trail = [[float(self.last_pose[0]), float(self.last_pose[1])]]
                self.collisions = 0
                self.reached = False
                self.step_idx = 0
                self.goal_xy_active = None
            self.pred_pose = None
            if self.policy_vision_only and exists(self.localizer) and self.policy_matches_world:
                stereo_f = tma.stereo_to_float(cast_tensor(self.last_stereo, dtype = torch.uint8, device = self.device)[None])
                self._update_localizer_telemetry(stereo_f)
        else:
            mujoco.mj_forward(self.env.model, self.env.data)
            self.last_obs, self.last_pose, self.last_stereo = self.env._observe()

        self._render_and_publish()

    def _heuristic_waypoint_action(self) -> np.ndarray:
        """Simple grid-BFS velocity controller fallback when exploring a freshly-scanned apartment before CRL retraining."""
        if not exists(self.goal_xy_active):
            return np.array([-1.0, 0.0], np.float32)
        lay = self.env.layout
        grid = tma.free_space_grid(lay.rooms, lay.packed, world = self.world)[2]
        cur_xy = self.last_pose[:2]
        yaw = math.atan2(float(self.last_pose[3]), float(self.last_pose[2]))
        sc = tma.xy_to_grid(*tma.nearest_free(grid, cur_xy, self.world), self.world)
        gc = tma.xy_to_grid(*tma.nearest_free(grid, self.goal_xy_active, self.world), self.world)
        path = sma._bfs_path(grid, sc, gc)
        wp = np.array(tma.grid_xy(*path[min(5, len(path) - 1)], self.world), np.float32) if len(path) > 1 else self.goal_xy_active
        ang = float(sma.wrap_angle(math.atan2(float(wp[1] - cur_xy[1]), float(wp[0] - cur_xy[0])) - yaw))
        fwd = clamp(1.0 - 1.6 * abs(ang) / math.pi, -0.6, 1.0)
        turn = clamp(ang / 0.55, -1.0, 1.0)
        return np.array([fwd, turn], np.float32)

    @torch.no_grad()
    def _update_localizer_telemetry(self, stereo_f: Tensor) -> tuple | None:
        if not (self.policy_vision_only and exists(self.localizer) and self.policy_matches_world):
            return None
        loc_pred, self.loc_h = self.localizer.step(stereo_f, self.prev_act, h_prev = self.loc_h)
        scale_np = np.array(self.world.pos_scale, np.float32)
        p_xy_map = loc_pred.xy[0].cpu().numpy() * scale_np
        p_xy_disp = self._map_to_gt_xy(p_xy_map) if self.world_mode == 'real' else p_xy_map
        p_yaw_map = math.atan2(float(loc_pred.cs[0, 1]), float(loc_pred.cs[0, 0]))
        p_yaw_disp = float(sma.wrap_angle(p_yaw_map + (self.map_to_gt_se2[0] if self.world_mode == 'real' else 0.0)))
        true_yaw = math.atan2(float(self.last_pose[3]), float(self.last_pose[2]))
        p_sd = loc_pred.std_xy[0].cpu().numpy()
        self.loc_err_cm = float(np.linalg.norm(p_xy_disp - self.last_pose[:2])) * 100.0
        self.loc_yaw_deg = abs(float(sma.wrap_angle(p_yaw_disp - true_yaw))) * (180.0 / math.pi)
        self.loc_conf = float(loc_pred.conf_xy[0, 0].item())
        self.pred_pose = dict(x = float(p_xy_disp[0]), y = float(p_xy_disp[1]), yaw = p_yaw_disp, sx = float(p_sd[0]), sy = float(p_sd[1]))
        return loc_pred

    @torch.no_grad()
    def _compute_action(self) -> tuple[np.ndarray, bool]:
        if self.control_mode == 'teleop':
            if time.perf_counter() > self.teleop_until:
                return np.array([-1.0, 0.0], np.float32), False
            # Keep live localizer telemetry updated during manual driving too!
            stereo_f = tma.stereo_to_float(cast_tensor(self.last_stereo, dtype = torch.uint8, device = self.device)[None])
            self._update_localizer_telemetry(stereo_f)
            cmd = self.teleop_cmd.copy()
            self.prev_act = cast_tensor(cmd, dtype = torch.float32, device = self.device)[None]
            return cmd, True

        if not exists(self.goal_xy_active):
            return np.array([-1.0, 0.0], np.float32), False

        dist_g = float(np.linalg.norm(self.last_pose[:2] - self.goal_xy_active))
        if dist_g <= self.world.goal_radius * 0.9:
            if not self.reached:
                stereo_f = tma.stereo_to_float(cast_tensor(self.last_stereo, dtype = torch.uint8, device = self.device)[None])
                self._update_localizer_telemetry(stereo_f)
                self.reached = True
                self._render_and_publish()
            return np.array([-1.0, 0.0], np.float32), False

        if exists(self.actor) and self.policy_matches_world:
            stereo_f = tma.stereo_to_float(cast_tensor(self.last_stereo, dtype = torch.uint8, device = self.device)[None])
            goal_in_map = self._gt_to_map_xy(self.goal_xy_active) if self.world_mode == 'real' else self.goal_xy_active
            if self.policy_pixel_only:
                event_in = tma.norm_xy(cast_tensor(goal_in_map, device = self.device)[None], self.world)
                obs_t = cast_tensor(self.last_obs, device = self.device)[None] if exists(self.last_obs) else None
                state_in = tma.pixel_only_state(self.prev_act, obs_t, use_imu = bool(getattr(self.actor, 'use_imu', False)))
                act_t, self.h_state, _ = self.actor.step_recurrent(state_in, stereo_f, event_in, h_prev = self.h_state)
                self.prev_act = act_t
            elif self.policy_vision_only and exists(self.localizer):
                loc_pred = self._update_localizer_telemetry(stereo_f)
                state_in, loc_feat = tma.vision_only_state(loc_pred, self.prev_act, self.world)
                event_in = tma.norm_xy(cast_tensor(goal_in_map, device = self.device)[None], self.world)
                act_t, self.h_state, _ = self.actor.step_recurrent(state_in, stereo_f, event_in, h_prev = self.h_state, loc_feat = loc_feat)
                self.prev_act = act_t
            else:
                state_in = cast_tensor(self.last_obs[:self.actor.dim_state_in], device = self.device)[None]
                event_in = tma.world_goal_to_event(cast_tensor(self.last_pose, device = self.device)[None], cast_tensor(goal_in_map, device = self.device)[None], self.world)
                act_t, self.h_state, _ = self.actor.step_recurrent(state_in, stereo_f, event_in, h_prev = self.h_state)
                self.prev_act = act_t
            return act_t[0].cpu().numpy(), True

        return self._heuristic_waypoint_action(), True

    def _run_live_slam_scan(self, payload: dict) -> dict:
        if not exists(self.slam_models):
            return dict(ok = False, error = 'No SLAM checkpoint loaded. Launch with --slam_ckpt videos/microduck_apartment_slam/apartment_slam.pt')
        target = str(payload.get('target', 'random'))
        apt_seed = int(payload.get('apt_seed', int(time.time()) % 100_000))
        slam_mode = str(payload.get('slam_mode', 'vio'))

        gt_lay, desc = sma._resolve_target_layout(target, apt_seed, clutter_seed = 777, world = self.world)
        t0 = time.perf_counter()
        scan = sma.render_phone_scan(
            gt_lay, np.random.default_rng(apt_seed * 17 + 3), target_frames = 185,
            model = self.scan_model, pool_ids = self.scan_pool_ids, renderer = self.scan_renderer,
        )
        vt, bn = self.slam_models
        slam_out = sma.run_neural_slam(vt, bn, scan, self.device, slam_mode = slam_mode, world_scale = self.world.scale)
        spec = sma.bev_to_layout_json(slam_out['pred_bev'], procedural_clutter = True, world = self.world)
        dt = time.perf_counter() - t0

        rec_lay = tma.layout_from_spec(spec, clutter_seed = 0, world = self.world)
        metrics = sma.eval_reconstructed_layout(gt_lay, rec_lay, slam_out['map_to_gt_se2'])
        metrics.update(ate_cm = round(slam_out['ate_cm'], 2), yaw_deg = round(slam_out['yaw_err_deg'], 2), loops = slam_out['n_loops'], scan_sec = round(dt, 2), desc = desc, slam_mode = slam_mode)

        self.target_kind = target
        self.target_seed = apt_seed
        self.map_to_gt_se2 = slam_out['map_to_gt_se2']
        self.recon_spec = spec
        self.policy_matches_world = (exists(self.actor) and (target, apt_seed) == self.orig_target)
        self.forced_block_door = -1
        with self.lock:
            self.latest_layout_json = json.dumps(spec, indent = 2)
            self.latest_layout_py = sma.format_layout_as_python(spec)
            self.latest_scan_metrics = metrics
        self._rebuild_world(reset_robot = True)
        return dict(ok = True, metrics = metrics)

    def _render_and_publish(self):
        s = self.world.scale
        is_ortho = self.cam_mode in ('topdown', 'overhead')
        # show 3D floor goal disc in 3D perspective views; in orthographic top-down the Retina canvas beacon renders crisper
        if exists(self.goal_xy_active) and not is_ortho:
            self.env.model.geom_pos[self.env.pool_ids['goal_marker']] = [float(self.goal_xy_active[0]), float(self.goal_xy_active[1]), 0.008 * s]
        else:
            self.env.model.geom_pos[self.env.pool_ids['goal_marker']] = [0.0, 0.0, -25.0]
        if exists(self.pred_pose) and not is_ortho:
            self.env.model.geom_pos[self.env.pool_ids['loc_marker']] = [self.pred_pose['x'], self.pred_pose['y'], 0.005 * s]
        else:
            self.env.model.geom_pos[self.env.pool_ids['loc_marker']] = [0.0, 0.0, -25.0]

        if self.cam_mode == 'follow':
            yaw = math.atan2(float(self.last_pose[3]), float(self.last_pose[2]))
            self.view_cam.lookat[:] = [float(self.last_pose[0]), float(self.last_pose[1]), self.robot.tuning.trunk_h_nom]
            self.view_cam.azimuth = math.degrees(yaw) + 180.0

        tma.bind_gl_ctx(self.view_renderer)
        prev_ortho, prev_fovy = int(self.env.model.vis.global_.orthographic), float(self.env.model.vis.global_.fovy)
        try:
            if is_ortho:
                self.env.model.vis.global_.orthographic = 1
                self.env.model.vis.global_.fovy = 2.0 * self.world.half_h * ORTHO_PAD
            self.view_renderer.update_scene(self.env.data, camera = self.view_cam, scene_option = self.env._view_opt)
            view_rgb = self.view_renderer.render().copy()
        finally:
            if is_ortho:
                self.env.model.vis.global_.orthographic = prev_ortho
                self.env.model.vis.global_.fovy = prev_fovy
        view_jpg = _encode_jpeg(view_rgb, quality = 88)

        # combine left + right stereo views into one crisp JPEG (auto-scales 24x24 or 32x32 cleanly)
        st = self.last_stereo
        if st.ndim == 4:
            sc = max(1, 144 // int(st.shape[-1]))
            left = np.repeat(np.repeat(st[0].transpose(1, 2, 0), sc, 0), sc, 1)
            right = np.repeat(np.repeat(st[1].transpose(1, 2, 0), sc, 0), sc, 1)
            bar = np.full((left.shape[0], 6, 3), 24, np.uint8)
            stereo_jpg = _encode_jpeg(np.concatenate((left, bar, right), axis = 1), quality = 90)
        else:
            stereo_jpg = b''

        x, y = float(self.last_pose[0]), float(self.last_pose[1])
        yaw = math.atan2(float(self.last_pose[3]), float(self.last_pose[2]))
        dist_g = float(np.linalg.norm(self.last_pose[:2] - self.goal_xy_active)) if exists(self.goal_xy_active) else None
        state = dict(
            robot_info = dict(
                name = self.robot.name, display_name = self.robot.display_name,
                morphology = self.robot.morphology, emoji = self.robot.emoji,
                radius = self.world.robot_radius, world_scale = self.world.scale,
            ),
            world_mode = self.world_mode,
            control_mode = self.control_mode,
            cam_mode = self.cam_mode,
            ortho_pad = ORTHO_PAD,
            has_policy = exists(self.actor),
            policy_vision_only = self.policy_vision_only,
            policy_pixel_only = self.policy_pixel_only,
            vision_size = self.vision_size,
            policy_active = exists(self.actor) and self.policy_matches_world,
            has_slam = exists(self.slam_models),
            has_recon = exists(self.recon_spec),
            target = f'{self.target_kind}:{self.target_seed}',
            step = self.step_idx,
            collisions = self.collisions,
            reached = self.reached,
            room = self.env.room_of(x, y),
            robot = dict(x = x, y = y, yaw = yaw),
            pred_pose = self.pred_pose,
            loc_err_cm = round(self.loc_err_cm, 1),
            loc_yaw_deg = round(self.loc_yaw_deg, 1),
            loc_conf = round(self.loc_conf * 100.0, 1),
            goal = [float(self.goal_xy_active[0]), float(self.goal_xy_active[1])] if exists(self.goal_xy_active) else None,
            goal_dist = round(dist_g, 3) if exists(dist_g) else None,
            cmd = [round(float(self.last_cmd[0]), 2), round(float(self.last_cmd[1]), 2)],
            trail = self.trail[-160:],
            forced_block_door = self.forced_block_door,
            clutter_seed = self.clutter_seed,
            layout = _layout_to_client_dict(self.env.layout),
            overlay = self.latest_overlay_layout,
            scan_metrics = self.latest_scan_metrics,
        )
        with self.lock:
            self.latest_state = state
            self.latest_view_jpg = view_jpg
            self.latest_stereo_jpg = stereo_jpg

    def _handle_cmd(self, cmd: str, payload: dict) -> dict:
        if cmd == 'set_goal':
            gx, gy = float(payload['x']), float(payload['y'])
            # snap to nearest free point if clicked inside obstacle/wall
            lay = self.env.layout
            grid = tma.free_space_grid(lay.rooms, lay.packed, world = self.world)[2]
            pt = np.array([gx, gy], np.float32)
            if float(tma.obstacle_clearance(pt[None], lay.packed)[0]) < self.world.robot_radius + 0.04 * self.world.scale:
                pt = tma.nearest_free(grid, pt, self.world)
            self.goal_xy_active = pt
            self.reached = False
            self.h_state = None
            self.prev_act.zero_()
            self.control_mode = 'auto'
            self._render_and_publish()
            return dict(ok = True, goal = pt.tolist())
        if cmd == 'go_room':
            rn = str(payload['room'])
            if rn in self.env.layout.rooms:
                self.goal_xy_active = self.env.sample_point_in_room(rn, np.random.default_rng(self.step_idx + 17))
                self.reached = False
                self.h_state = None
                self.prev_act.zero_()
                self.control_mode = 'auto'
                self._render_and_publish()
            return dict(ok = True)
        if cmd == 'teleop':
            self.control_mode = 'teleop'
            self.goal_xy_active = None
            dur = clamp(float(payload.get('duration', 0.85)), 0.0, 3.0)
            self.teleop_cmd = np.array([clamp(float(payload.get('fwd', -1.0)), -1.0, 1.0), clamp(float(payload.get('turn', 0.0)), -1.0, 1.0)], np.float32)
            self.teleop_until = time.perf_counter() + dur if dur > 0.0 else 0.0
            self._render_and_publish()
            return dict(ok = True)
        if cmd == 'set_mode':
            self.control_mode = str(payload.get('mode', 'auto'))
            if self.control_mode == 'teleop':
                self.goal_xy_active = None
                self.teleop_until = 0.0
            self._render_and_publish()
            return dict(ok = True)
        if cmd == 'set_world':
            wm = str(payload.get('world', 'real'))
            if wm in ('real', 'sim'):
                self.world_mode = wm
                self.forced_block_door = -1
                self._rebuild_world(reset_robot = True)
            return dict(ok = True)
        if cmd == 'set_camera':
            cm = str(payload.get('camera', 'topdown'))
            if cm in ('topdown', 'overhead', 'angled', 'follow'):
                self.cam_mode = 'topdown' if cm == 'overhead' else cm
                self._configure_camera()
                self._render_and_publish()
            return dict(ok = True)
        if cmd == 'block_door':
            self.forced_block_door = int(payload.get('door', -1))
            self._rebuild_world(reset_robot = False)
            return dict(ok = True)
        if cmd == 'shuffle_clutter':
            self.clutter_seed = (self.clutter_seed * 1664525 + 1013904223) % 1_000_000
            self._rebuild_world(reset_robot = True)
            return dict(ok = True)
        if cmd == 'reset':
            self._rebuild_world(reset_robot = True)
            return dict(ok = True)
        if cmd == 'scan':
            return self._run_live_slam_scan(payload)
        return dict(ok = False, error = f'unknown cmd {cmd}')

    def _run_loop(self):
        try:
            self._init_sim_thread()
        except Exception as e:
            self.init_error = e
            self.ready_evt.set()
            return
        self.ready_evt.set()

        try:
            while self.running:
                # drain pending commands
                while True:
                    try:
                        cmd, payload, resp_q = self.cmd_q.get_nowait()
                    except queue.Empty:
                        break
                    if cmd == 'stop':
                        self.running = False
                        break
                    res = self._handle_cmd(cmd, payload)
                    if exists(resp_q):
                        resp_q.put(res)
                if not self.running:
                    break

                act, should_step = self._compute_action()
                if should_step:
                    self.last_cmd = act
                    obs, pose, stereo, fell, _, hit = self.env.step(act, fail_on_collision = False)
                    self.last_obs, self.last_pose, self.last_stereo = obs, pose, stereo
                    self.step_idx += 1
                    if hit:
                        self.collisions += 1
                    self.trail.append([float(pose[0]), float(pose[1])])
                    if fell:
                        # auto-stand back up at nearest obstacle-free spot (never wedge inside walls!)
                        self._rebuild_world(reset_robot = True, start_xy = pose[:2].copy(), keep_goal = (self.control_mode == 'auto'))
                    else:
                        self._render_and_publish()
                    time.sleep(0.01)
                else:
                    time.sleep(0.05)
        finally:
            tma.close_renderer(self.view_renderer)
            tma.close_renderer(self.scan_renderer)
            self.env.close()

MicroDuckSimServer = ApartmentSimServer

# single-page web UI (no external frontend dependencies)

INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Apartment Navigation — Real2Sim2Real & Phone-SLAM</title>
<style>
  :root {
    --bg: #090c12; --surface: #121722; --surface2: #192030; --glass: rgba(13, 18, 28, 0.78);
    --border: rgba(148, 163, 184, 0.16); --border-hi: rgba(56, 189, 248, 0.48);
    --text: #eef2f8; --muted: #8b98b0; --accent: #38bdf8; --cyan: #22d3ee;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100dvh; overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", sans-serif;
    background: radial-gradient(circle at 50% 0%, #131b2b 0%, var(--bg) 68%);
    color: var(--text); -webkit-font-smoothing: antialiased;
  }
  body { display: flex; flex-direction: column; }

  /* Slim 48px Header */
  header {
    height: 48px; flex: 0 0 48px; padding: 0 16px;
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    background: rgba(15, 20, 30, 0.92); backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border); z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 9px; font-weight: 700; font-size: 14.5px; letter-spacing: -0.02em; white-space: nowrap; }
  .pill {
    font-size: 11px; padding: 3px 9px; border-radius: 999px; background: var(--surface2);
    border: 1px solid var(--border); color: var(--muted); font-weight: 500; white-space: nowrap;
  }
  .pill.live { border-color: rgba(34,197,94,.42); color: #86efac; background: rgba(34,197,94,.12); }
  .pill.sim  { border-color: rgba(56,189,248,.42); color: #7dd3fc; background: rgba(56,189,248,.12); }
  .toolbar { display: flex; align-items: center; gap: 6px; flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; }
  .toolbar::-webkit-scrollbar { display: none; }

  .seg {
    display: inline-flex; background: var(--surface); border: 1px solid var(--border);
    border-radius: 8px; padding: 2px; gap: 2px;
  }
  .seg button {
    border: none; background: transparent; padding: 4px 9px; font-size: 11.5px; border-radius: 6px;
    color: var(--muted); font-weight: 500;
  }
  .seg button.active { background: rgba(56, 189, 248, 0.18); color: #e0f2fe; font-weight: 600; }
  .seg button:hover:not(.active) { color: var(--text); background: rgba(255,255,255,0.04); }

  button, select, input[type="number"] {
    background: var(--surface2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 10px; font-size: 11.5px; cursor: pointer; font-weight: 500;
    transition: border-color .14s, background .14s, transform .08s; white-space: nowrap;
  }
  button:hover:not(:disabled) { border-color: var(--border-hi); background: #222c40; }
  button:active:not(:disabled) { transform: translateY(0.5px); }
  button:disabled { opacity: 0.42; cursor: not-allowed; }
  button.active { background: rgba(56,189,248,.18); border-color: var(--accent); color: #bae6fd; font-weight: 600; }
  button.primary { background: #0284c7; border-color: #0ea5e9; color: #fff; font-weight: 600; }
  button.primary:hover { background: #0369a1; }

  /* Hero Superimposed Viewport (Zero-Scroll Exact 4.2:2.6 Fit) */
  .stage-shell {
    flex: 1 1 auto; min-height: 0; position: relative;
    display: flex; align-items: center; justify-content: center;
    padding: 10px 16px;
  }
  .stage {
    position: relative;
    width: min(calc(100vw - 32px), calc((100dvh - 122px) * 4.2 / 2.6));
    aspect-ratio: 4.2 / 2.6;
    border-radius: 14px; overflow: hidden;
    background: #0d1118;
    border: 1px solid rgba(148, 163, 184, 0.22);
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(255,255,255,0.03) inset;
    user-select: none;
  }
  #viewImg {
    position: absolute; inset: 0; width: 100%; height: 100%;
    object-fit: fill; display: block; pointer-events: none;
  }
  .stage:not(.is-3d) #viewImg { filter: brightness(0.90) contrast(1.07) saturate(1.14); }
  .stage::after {
    content: ''; position: absolute; inset: 0; pointer-events: none; z-index: 5;
    border-radius: 14px; box-shadow: inset 0 0 28px rgba(7, 10, 18, 0.52);
  }
  #mapCanvas {
    position: absolute; inset: 0; width: 100%; height: 100%;
    cursor: crosshair; display: block; z-index: 4;
  }
  /* When viewing 3D Angled or Follow cam, morph mapCanvas cleanly into a clickable corner minimap */
  .stage.is-3d #mapCanvas {
    inset: auto auto 12px 12px;
    width: 280px; height: 173px;
    border-radius: 10px;
    border: 1px solid rgba(56, 189, 248, 0.42);
    background: rgba(10, 14, 22, 0.88);
    box-shadow: 0 10px 28px rgba(0,0,0,0.55);
  }

  /* Floating Glass HUD Overlay (Top-Left Telemetry) */
  .hud-tl {
    position: absolute; top: 10px; left: 10px; z-index: 6; pointer-events: none;
    display: flex; align-items: center; gap: 10px; padding: 6px 12px;
    background: var(--glass); backdrop-filter: blur(10px);
    border: 1px solid var(--border); border-radius: 10px; font-size: 11.5px;
  }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); flex-shrink: 0; }
  .status-dot.ok { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .status-dot.walk { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .hud-sep { width: 1px; height: 13px; background: var(--border); }
  .hud-kv { display: inline-flex; align-items: baseline; gap: 4px; font-variant-numeric: tabular-nums; }
  .hud-kv span:first-child { color: var(--muted); font-size: 10.5px; }
  .hud-kv b { color: var(--text); font-weight: 650; }
  .hud-kv b.ok { color: #86efac; }
  .hud-kv b.bad { color: #fca5a5; }

  /* Floating Legend Pill (Top-Right) */
  .hud-tr {
    position: absolute; top: 10px; right: 10px; z-index: 6; pointer-events: none;
    display: flex; align-items: center; gap: 10px; padding: 5px 10px;
    background: var(--glass); backdrop-filter: blur(10px);
    border: 1px solid var(--border); border-radius: 10px; font-size: 10.5px; color: var(--muted);
  }
  .dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }

  /* Floating PiP Stereo Eyes (Bottom-Right) */
  .hud-br {
    position: absolute; bottom: 10px; right: 10px; z-index: 6; pointer-events: none;
    padding: 5px 6px 6px; background: var(--glass); backdrop-filter: blur(10px);
    border: 1px solid var(--border); border-radius: 10px;
    display: flex; flex-direction: column; gap: 4px;
  }
  .hud-br .lbl { font-size: 9.5px; color: var(--muted); display: flex; justify-content: space-between; letter-spacing: 0.01em; }
  #stereoImg { width: 124px; height: 62px; border-radius: 5px; border: 1px solid var(--border); image-rendering: pixelated; display: block; object-fit: cover; }

  /* Compact 54px Bottom Control Dock */
  footer.dock {
    height: 54px; flex: 0 0 54px; padding: 0 16px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    background: rgba(15, 20, 30, 0.94); backdrop-filter: blur(12px);
    border-top: 1px solid var(--border); z-index: 20;
  }
  .dock-group { display: flex; align-items: center; gap: 6px; }
  .dock-lbl { font-size: 11px; color: var(--muted); white-space: nowrap; }
  .slider-wrap { display: inline-flex; align-items: center; gap: 6px; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 4px 9px; }
  input[type="range"] { width: 74px; accent-color: var(--cyan); cursor: pointer; margin: 0; }
  .dpad-inline { display: inline-flex; align-items: center; gap: 3px; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 2px; }
  .dpad-inline button { width: 28px; height: 26px; padding: 0; border: none; background: transparent; border-radius: 6px; font-size: 11px; font-weight: 700; }
  .dpad-inline button:hover { background: rgba(56,189,248,0.16); }
  .dpad-inline button.active { background: rgba(56,189,248,0.32); color: #fff; }

  /* Sleek Slide-Up Phone-SLAM & Layout Code Drawer (Never Causes Page Scroll!) */
  .drawer {
    position: fixed; left: 16px; right: 16px; bottom: 62px; max-width: 960px; margin: 0 auto;
    background: rgba(16, 22, 33, 0.96); backdrop-filter: blur(16px);
    border: 1px solid rgba(56, 189, 248, 0.30); border-radius: 14px;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.72);
    padding: 14px 16px; z-index: 30;
    display: none; flex-direction: column; gap: 10px;
    max-height: min(50dvh, 380px);
  }
  button.room-here { border-color: rgba(34, 197, 94, 0.45); color: #bbf7d0; background: rgba(34, 197, 94, 0.11); }
  .drawer.open { display: flex; }
  .drawer-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
  pre {
    margin: 0; flex: 1 1 auto; min-height: 120px; max-height: 250px; overflow: auto;
    font-size: 11px; line-height: 1.45; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    background: #080b10; border: 1px solid var(--border); border-radius: 8px; padding: 10px; color: #cbd5e1;
  }
  @media (max-width: 920px) {
    .hud-tr, .hide-sm { display: none; }
    .stage.is-3d #mapCanvas { width: 200px; height: 124px; }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span id="robotBrand">🐕 Unitree Go2</span>
    <span id="worldBadge" class="pill live">Real · Zero-Shot</span>
    <span id="policyBadge" class="pill hide-sm">Pure-Pixel Stereo + GRU</span>
  </div>
  <div class="toolbar">
    <div class="seg" title="Switch underlying 3D MuJoCo world">
      <button id="btnReal" class="active" onclick="setWorld('real')">Real</button>
      <button id="btnSim" onclick="setWorld('sim')">SLAM Sim</button>
    </div>
    <div class="seg" title="Camera view">
      <button id="camTop" class="active" onclick="setCam('topdown')">Superimposed Map</button>
      <button id="camAng" onclick="setCam('angled')">3D Angled</button>
      <button id="camFol" onclick="setCam('follow')">Follow</button>
    </div>
    <button onclick="apiPost('/api/cmd', {cmd:'shuffle_clutter'})" title="Randomize unseen floor clutter">Shuffle Clutter</button>
    <button onclick="apiPost('/api/cmd', {cmd:'reset'})" title="Reset robot pose">Reset</button>
  </div>
</header>

<div class="stage-shell">
  <div class="stage" id="stage">
    <img id="viewImg" alt="Live MuJoCo apartment" />
    <canvas id="mapCanvas"></canvas>

    <!-- Floating Top-Left Live Telemetry -->
    <div class="hud-tl">
      <span id="statusDot" class="status-dot"></span>
      <span id="statusText" style="font-weight:600;">Click anywhere on the apartment to walk</span>
      <span class="hud-sep"></span>
      <span class="hud-kv"><span>Room</span><b id="mRoom">—</b></span>
      <span class="hud-kv"><span>Dist</span><b id="mDist">—</b></span>
      <span class="hud-kv"><span>Col</span><b id="mCol" class="ok">0</b></span>
      <span class="hud-kv hide-sm"><span>Step</span><b id="mStep">0</b></span>
    </div>

    <!-- Floating Top-Right Minimal Legend -->
    <div class="hud-tr">
      <span><i class="dot" style="background:#22d3ee"></i>SLAM Sim Overlay</span>
      <span><i class="dot" style="background:#22c55e"></i><span id="pathLegend">Robot Path</span></span>
      <span><i class="dot" style="background:#f59e0b"></i>Click Goal</span>
    </div>

    <!-- Floating Bottom-Right 32x32 Stereo Eyes PiP -->
    <div class="hud-br">
      <div class="lbl"><span id="stereoLbl">Stereo Eyes (32×32)</span><span>L | R</span></div>
      <img id="stereoImg" alt="Stereo camera" />
    </div>
  </div>
</div>

<!-- Compact Zero-Scroll Bottom Dock -->
<footer class="dock">
  <div class="dock-group" id="roomsBar">
    <span class="dock-lbl">Go:</span>
  </div>

  <div class="dock-group">
    <div class="slider-wrap" title="Fade superimposed Phone-SLAM Sim walls & furniture over Real apartment">
      <span class="dock-lbl">SLAM Overlay</span>
      <input id="overlayAlpha" type="range" min="0" max="100" value="65" oninput="document.getElementById('ovPct').textContent=this.value+'%';drawOverlay()" />
      <span id="ovPct" class="dock-lbl" style="width:28px;text-align:right;font-variant-numeric:tabular-nums;">65%</span>
    </div>
    <button id="btn2D" onclick="toggle2D()" class="hide-sm" title="Blend schematic 2D floorplan fill">2D Fill</button>
    <select id="doorSel" onchange="blockDoor(parseInt(this.value))" class="hide-sm" title="Block doorway">
      <option value="-1">Doors: Open</option>
    </select>
    <div class="dpad-inline" title="Manual teleop (or use WASD / Arrow keys)">
      <button id="dLeft" onpointerdown="holdTeleop(-1.0,1.0,'dLeft')" onpointerup="releaseTeleop()" onpointercancel="releaseTeleop()" onpointerleave="releaseTeleop()">◀</button>
      <button id="dFwd" onpointerdown="holdTeleop(1.0,0,'dFwd')" onpointerup="releaseTeleop()" onpointercancel="releaseTeleop()" onpointerleave="releaseTeleop()">▲</button>
      <button id="dStop" onclick="stopTeleop()">■</button>
      <button id="dRight" onpointerdown="holdTeleop(-1.0,-1.0,'dRight')" onpointerup="releaseTeleop()" onpointercancel="releaseTeleop()" onpointerleave="releaseTeleop()">▶</button>
    </div>
  </div>

  <div class="dock-group">
    <button id="btnDrawer" onclick="toggleDrawer()">📱 SLAM & Code ▴</button>
  </div>
</footer>

<!-- Floating Phone-SLAM Scanner & Layout Code Drawer -->
<div class="drawer" id="drawer">
  <div class="drawer-row">
    <div class="dock-group" style="flex-wrap:wrap;">
      <strong style="font-size:13px;">📱 Phone-SLAM Scanner</strong>
      <select id="scanTarget">
        <option value="random">Random Unseen Apartment</option>
        <option value="procedural_10000">OOD Benchmark (6-room)</option>
      </select>
      <input id="scanSeed" type="number" value="90003" style="width:76px;" title="Apartment seed" />
      <select id="scanMode">
        <option value="vio">Phone VIO + VGGT RGB-D Loops</option>
        <option value="vision_only">Vision-Only VGGT+TTT</option>
        <option value="submap_direct">Streaming VGGT+TTT Submaps</option>
      </select>
      <button id="btnScan" class="primary" onclick="runScan()">Wave Phone & Scan</button>
      <span id="scanStatus" class="dock-lbl"></span>
    </div>
    <button onclick="toggleDrawer()">✕ Close</button>
  </div>
  <div id="slamMetricsBox" class="dock-lbl"></div>
  <div class="drawer-row">
    <span class="dock-lbl">Generated Layout (`layout.json` -> `train_apartment.py`)</span>
    <div class="dock-group">
      <button onclick="toggleCode('json')" id="btnCodeJson" class="active">JSON</button>
      <button onclick="toggleCode('py')" id="btnCodePy">Python</button>
      <button onclick="downloadLayout()">Download JSON</button>
    </div>
  </div>
  <pre id="codeView">Loading generated layout...</pre>
</div>

<script>
let state = null;
let codeMode = 'json';
let codeCache = { json: '', py: '' };
let keysDown = new Set();
let teleopTimer = null;
let show2DFill = false;
let hoverWorld = null;
let clickAnim = null;     // {x, y, t0}
let pendingGoal = null;   // optimistic goal for 0ms click responsiveness

const stage = document.getElementById('stage');
const canvas = document.getElementById('mapCanvas');
const ctx = canvas.getContext('2d');

async function apiPost(url, body) {
  const r = await fetch(url, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
  return await r.json();
}
function setWorld(w) { pendingGoal = null; apiPost('/api/cmd', {cmd: 'set_world', world: w}); }
function setCam(c) { apiPost('/api/cmd', {cmd: 'set_camera', camera: c}); }
function blockDoor(d) { apiPost('/api/cmd', {cmd: 'block_door', door: d}); }
function toggle2D() {
  show2DFill = !show2DFill;
  document.getElementById('btn2D').classList.toggle('active', show2DFill);
  drawOverlay();
}
function toggleDrawer() {
  const dr = document.getElementById('drawer');
  const open = dr.classList.toggle('open');
  document.getElementById('btnDrawer').classList.toggle('active', open);
  document.getElementById('btnDrawer').textContent = open ? '📱 SLAM & Code ▾' : '📱 SLAM & Code ▴';
}

async function runScan() {
  const btn = document.getElementById('btnScan');
  const st = document.getElementById('scanStatus');
  btn.disabled = true;
  st.textContent = 'Scanning apartment & running VGGT+TTT SLAM...';
  try {
    const res = await apiPost('/api/cmd', {
      cmd: 'scan',
      target: document.getElementById('scanTarget').value,
      apt_seed: parseInt(document.getElementById('scanSeed').value || '90003'),
      slam_mode: document.getElementById('scanMode').value,
    });
    if (res.ok) {
      const m = res.metrics;
      st.textContent = `Done in ${m.scan_sec}s · ATE=${m.ate_cm}cm · Wall F1=${m.wall_f1_4cm.toFixed(0)}%`;
      await refreshCode();
    } else {
      st.textContent = res.error || 'Scan failed';
    }
  } finally { btn.disabled = false; }
}

async function refreshCode() {
  const r = await fetch('/api/layout');
  codeCache = await r.json();
  document.getElementById('codeView').textContent = codeMode === 'json' ? codeCache.json : codeCache.py;
}
function toggleCode(mode) {
  codeMode = mode;
  document.getElementById('btnCodeJson').classList.toggle('active', mode === 'json');
  document.getElementById('btnCodePy').classList.toggle('active', mode === 'py');
  document.getElementById('codeView').textContent = mode === 'json' ? codeCache.json : codeCache.py;
}
function downloadLayout() {
  const blob = new Blob([codeCache.json || '{}'], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'reconstructed_layout.json';
  a.click();
}

function holdTeleop(fwd, turn, btnId = null) {
  if (teleopTimer) { clearInterval(teleopTimer); teleopTimer = null; }
  pendingGoal = null;
  ['dFwd','dLeft','dRight'].forEach(id => document.getElementById(id)?.classList.toggle('active', id === btnId));
  apiPost('/api/cmd', {cmd: 'teleop', fwd, turn, duration: 1.2});
  teleopTimer = setInterval(() => apiPost('/api/cmd', {cmd: 'teleop', fwd, turn, duration: 0.7}), 220);
}
function releaseTeleop() {
  if (teleopTimer) { clearInterval(teleopTimer); teleopTimer = null; }
  setTimeout(() => ['dFwd','dLeft','dRight'].forEach(id => document.getElementById(id)?.classList.remove('active')), 250);
}
function stopTeleop() {
  releaseTeleop();
  apiPost('/api/cmd', {cmd: 'teleop', fwd: -1.0, turn: 0.0, duration: 0.0});
}

function sendKeysTeleop() {
  if (!keysDown.size) return;
  pendingGoal = null;
  let fwd = -1.0, turn = 0.0;
  if (keysDown.has('w') || keysDown.has('arrowup')) fwd = 1.0;
  if (keysDown.has('a') || keysDown.has('arrowleft')) turn = 1.0;
  if (keysDown.has('d') || keysDown.has('arrowright')) turn = -1.0;
  if (keysDown.has('s') || keysDown.has('arrowdown')) { fwd = -1.0; turn = 0.0; }
  apiPost('/api/cmd', {cmd: 'teleop', fwd, turn, duration: 0.45});
}
window.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  if (['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright'].includes(k)) {
    e.preventDefault(); keysDown.add(k); sendKeysTeleop();
  }
});
window.addEventListener('keyup', e => keysDown.delete(e.key.toLowerCase()));
setInterval(sendKeysTeleop, 180);

/* Crisp Retina Canvas Backing Resize */
function syncCanvasSize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const cw = Math.max(1, Math.round(rect.width * dpr));
  const ch = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw; canvas.height = ch;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  return { w: rect.width, h: rect.height };
}
new ResizeObserver(() => drawOverlay()).observe(canvas);

function eventToWorld(e) {
  if (!state || !state.layout) return null;
  const rect = canvas.getBoundingClientRect();
  const u = (e.clientX - rect.left) / rect.width;
  const v = (e.clientY - rect.top) / rect.height;
  const isMini = state.cam_mode !== 'topdown' && state.cam_mode !== 'overhead';
  const pad = isMini ? 1.0 : (state.ortho_pad || 1.0);
  const hw = state.layout.half_w * pad, hh = state.layout.half_h * pad;
  return { x: -hw + u * (2 * hw), y: hh - v * (2 * hh) };
}

canvas.addEventListener('mousemove', e => { hoverWorld = eventToWorld(e); });
canvas.addEventListener('mouseleave', () => { hoverWorld = null; });
canvas.addEventListener('click', e => {
  const pt = eventToWorld(e);
  if (!pt) return;
  pendingGoal = [pt.x, pt.y];
  clickAnim = { x: pt.x, y: pt.y, t0: performance.now() };
  drawOverlay();
  apiPost('/api/cmd', {cmd: 'set_goal', x: pt.x, y: pt.y}).then(res => {
    if (res && res.goal) pendingGoal = res.goal;
  });
});

function rgbaStr(c, alphaMul = 1.0) {
  return `rgba(${Math.round(c[0]*255)},${Math.round(c[1]*255)},${Math.round(c[2]*255)},${(c[3] ?? 1) * alphaMul})`;
}

function drawOverlay() {
  if (!state || !state.layout) return;
  const { w, h } = syncCanvasSize();
  const lay = state.layout;
  const isMini = state.cam_mode !== 'topdown' && state.cam_mode !== 'overhead';
  const pad = isMini ? 1.0 : (state.ortho_pad || 1.0);
  const hw = lay.half_w * pad, hh = lay.half_h * pad;
  const sxS = w / (2 * hw), syS = h / (2 * hh);
  const w2c = (x, y) => [(x + hw) * sxS, (hh - y) * syS];

  ctx.clearRect(0, 0, w, h);

  // Full 2D vector schematic fill (always on inside corner minimap, or when user toggles "2D Fill")
  if (isMini || show2DFill) {
    const aFill = isMini ? 0.96 : 0.72;
    if (isMini) { ctx.fillStyle = '#0c1018'; ctx.fillRect(0, 0, w, h); }
    for (const fp of lay.floor_patches) {
      const [cx, cy] = w2c(fp.cx, fp.cy);
      ctx.fillStyle = rgbaStr(fp.rgba, aFill);
      ctx.fillRect(cx - fp.sx * sxS, cy - fp.sy * syS, 2 * fp.sx * sxS, 2 * fp.sy * syS);
    }
    for (const g of (lay.vis_furniture || [])) {
      const [cx, cy] = w2c(g.cx, g.cy);
      ctx.save(); ctx.translate(cx, cy); ctx.rotate(-g.yaw);
      ctx.fillStyle = rgbaStr(g.rgba, aFill);
      ctx.strokeStyle = 'rgba(0,0,0,0.45)'; ctx.lineWidth = 1;
      if (g.shape === 'box') { ctx.fillRect(-g.sx*sxS, -g.sy*syS, 2*g.sx*sxS, 2*g.sy*syS); ctx.strokeRect(-g.sx*sxS, -g.sy*syS, 2*g.sx*sxS, 2*g.sy*syS); }
      else { ctx.beginPath(); ctx.arc(0, 0, g.sx*sxS, 0, Math.PI*2); ctx.fill(); ctx.stroke(); }
      ctx.restore();
    }
    const kindC = { outer_wall: '#2b241f', wall: '#463c34' };
    for (const g of lay.obstacles) {
      if (g.kind === 'furniture' && lay.vis_furniture && lay.vis_furniture.length) continue;
      const [cx, cy] = w2c(g.cx, g.cy);
      ctx.save(); ctx.translate(cx, cy); ctx.rotate(-g.yaw);
      ctx.fillStyle = g.kind.startsWith('door_blocker_') ? '#ef4444' : (kindC[g.kind] || rgbaStr(g.rgba, aFill));
      if (g.shape === 'box') ctx.fillRect(-g.sx*sxS, -g.sy*syS, 2*g.sx*sxS, 2*g.sy*syS);
      else { ctx.beginPath(); ctx.arc(0, 0, g.sx*sxS, 0, Math.PI*2); ctx.fill(); }
      ctx.restore();
    }
  }

  // Superimposed Phone-SLAM Sim Layout Overlay (aligned <0.5px directly over the live 3D Real apartment!)
  const ovAlpha = parseFloat(document.getElementById('overlayAlpha').value) / 100.0;
  if (ovAlpha > 0.01 && state.overlay) {
    ctx.save();
    for (const g of state.overlay.walls) {
      const [cx, cy] = w2c(g.cx, g.cy);
      ctx.save(); ctx.translate(cx, cy); ctx.rotate(-g.yaw);
      const rw = 2 * g.sx * sxS, rh = 2 * g.sy * syS;
      ctx.fillStyle = `rgba(14, 165, 233, ${0.20 * ovAlpha})`;
      ctx.fillRect(-rw/2, -rh/2, rw, rh);
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = `rgba(6, 14, 28, ${0.36 * ovAlpha})`;
      ctx.lineWidth = isMini ? 2.1 : 3.2;
      ctx.strokeRect(-rw/2, -rh/2, rw, rh);
      ctx.strokeStyle = `rgba(34, 211, 238, ${0.96 * ovAlpha})`;
      ctx.lineWidth = isMini ? 1.1 : 1.8;
      ctx.strokeRect(-rw/2, -rh/2, rw, rh);
      ctx.restore();
    }
    for (const g of state.overlay.furniture) {
      const [cx, cy] = w2c(g.cx, g.cy);
      ctx.save(); ctx.translate(cx, cy); ctx.rotate(-g.yaw);
      ctx.fillStyle = `rgba(14, 165, 233, ${0.15 * ovAlpha})`;
      ctx.strokeStyle = `rgba(56, 189, 248, ${0.84 * ovAlpha})`;
      ctx.lineWidth = isMini ? 0.9 : 1.4;
      ctx.setLineDash([4, 3]);
      if (g.shape === 'box') {
        const rw = 2 * g.sx * sxS, rh = 2 * g.sy * syS;
        ctx.fillRect(-rw/2, -rh/2, rw, rh); ctx.strokeRect(-rw/2, -rh/2, rw, rh);
      } else {
        ctx.beginPath(); ctx.arc(0, 0, g.sx * sxS, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }
      ctx.restore();
    }
    ctx.restore();
  }

  // Smart furniture-avoiding glassmorphic room labels (auto-scaled for minimap so labels never touch!)
  const furnItems = [...(lay.vis_furniture || []), ...(lay.obstacles || []).filter(o => o.kind !== 'wall' && o.kind !== 'outer_wall')];
  ctx.font = isMini ? '600 7.5px -apple-system, sans-serif' : '600 10.5px -apple-system, sans-serif';
  ctx.textAlign = 'left'; ctx.textBaseline = 'top';
  for (const [rn, b] of Object.entries(lay.rooms)) {
    const [x0, x1, y0, y1] = b;
    const padX = isMini ? 3 : 6, padY = isMini ? 1.5 : 3;
    const tw = ctx.measureText(rn).width + padX * 2;
    const th = isMini ? 11 : 16;
    const ws = lay.world_scale || 1.0;
    const inset = 0.08 * ws;
    const cands = [
      { wx: x0 + inset, wy: y1 - inset, ax: 0, ay: 0, bias: 0.03 * ws },
      { wx: x0 + inset, wy: y0 + inset, ax: 0, ay: -th, bias: 0.01 * ws },
      { wx: x1 - inset, wy: y1 - inset, ax: -tw, ay: 0, bias: 0.0 },
      { wx: x1 - inset, wy: y0 + inset, ax: -tw, ay: -th, bias: 0.0 },
    ];
    let best = cands[0], bestScore = -1e9;
    for (const c of cands) {
      let minD = 9.0 * ws;
      for (const f of furnItems) {
        const dx = Math.max(0, Math.abs(c.wx - f.cx) - f.sx);
        const dy = Math.max(0, Math.abs(c.wy - f.cy) - f.sy);
        minD = Math.min(minD, Math.hypot(dx, dy));
      }
      const sc = Math.min(minD, 0.35 * ws) + c.bias;
      if (sc > bestScore) { bestScore = sc; best = c; }
    }
    const [bx, by] = w2c(best.wx, best.wy);
    const lx = bx + best.ax, ly = by + best.ay;
    ctx.fillStyle = rn === state.room ? 'rgba(20, 83, 45, 0.72)' : 'rgba(9, 12, 18, 0.58)';
    ctx.beginPath(); ctx.roundRect(lx, ly, tw, th, isMini ? 3 : 5); ctx.fill();
    ctx.fillStyle = rn === state.room ? '#bbf7d0' : 'rgba(241, 245, 249, 0.90)';
    ctx.fillText(rn, lx + padX, ly + padY);
  }

  // Glowing live MicroDuck trajectory trail
  if (state.trail && state.trail.length > 1) {
    ctx.save();
    ctx.beginPath();
    state.trail.forEach((p, idx) => {
      const [cx, cy] = w2c(p[0], p[1]);
      if (idx === 0) ctx.moveTo(cx, cy); else ctx.lineTo(cx, cy);
    });
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(34, 197, 94, 0.28)'; ctx.lineWidth = isMini ? 4 : 7; ctx.stroke();
    ctx.strokeStyle = 'rgba(34, 197, 94, 0.94)'; ctx.lineWidth = isMini ? 1.8 : 2.8; ctx.stroke();
    ctx.restore();
  }

  // Hover crosshair reticle + room target badge (only in top-down direct-click mode)
  if (hoverWorld && !isMini) {
    const [hx, hy] = w2c(hoverWorld.x, hoverWorld.y);
    let hoverRoom = null;
    for (const [rn, b] of Object.entries(lay.rooms)) {
      const [x0, x1, y0, y1] = b;
      if (hoverWorld.x >= x0 && hoverWorld.x <= x1 && hoverWorld.y >= y0 && hoverWorld.y <= y1) {
        hoverRoom = rn; break;
      }
    }
    ctx.save();
    ctx.strokeStyle = hoverRoom ? 'rgba(245, 158, 11, 0.80)' : 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.arc(hx, hy, 10, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(hx - 15, hy); ctx.lineTo(hx - 5, hy);
    ctx.moveTo(hx + 5, hy); ctx.lineTo(hx + 15, hy);
    ctx.moveTo(hx, hy - 15); ctx.lineTo(hx, hy - 5);
    ctx.moveTo(hx, hy + 5); ctx.lineTo(hx, hy + 15);
    ctx.stroke();
    if (hoverRoom) {
      const tag = `Go → ${hoverRoom}`;
      ctx.font = '600 10px -apple-system, sans-serif';
      const tw = ctx.measureText(tag).width + 12;
      const tx = Math.min(w - tw - 8, hx + 14), ty = Math.max(8, hy - 22);
      ctx.fillStyle = 'rgba(12, 17, 27, 0.84)';
      ctx.beginPath(); ctx.roundRect(tx, ty, tw, 17, 5); ctx.fill();
      ctx.fillStyle = '#fde68a';
      ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      ctx.fillText(tag, tx + 6, ty + 3);
    }
    ctx.restore();
  }

  // Clicked Goal Beacon + Expanding Click Ripple
  const activeGoal = state.goal || pendingGoal;
  if (activeGoal) {
    const [gx, gy] = w2c(activeGoal[0], activeGoal[1]);
    const now = performance.now();
    if (clickAnim) {
      const t = (now - clickAnim.t0) / 550;
      if (t < 1) {
        ctx.save();
        ctx.beginPath(); ctx.arc(gx, gy, 8 + t * 34, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(245, 158, 11, ${(1 - t) * 0.95})`; ctx.lineWidth = 2.5; ctx.stroke();
        ctx.restore();
      } else { clickAnim = null; }
    }
    const pulse = 0.5 + 0.5 * Math.sin(now / 260);
    ctx.beginPath(); ctx.arc(gx, gy, (isMini ? 7 : 12) + pulse * 3, 0, Math.PI * 2);
    ctx.fillStyle = state.reached ? 'rgba(34, 197, 94, 0.25)' : 'rgba(245, 158, 11, 0.24)'; ctx.fill();
    ctx.beginPath(); ctx.arc(gx, gy, isMini ? 4 : 6.5, 0, Math.PI * 2);
    ctx.fillStyle = state.reached ? '#22c55e' : '#f59e0b';
    ctx.strokeStyle = '#090c12'; ctx.lineWidth = 1.8; ctx.fill(); ctx.stroke();
  }

  // Optional localizer 1-sigma ellipse (when localizer checkpoint loaded)
  if (state.pred_pose) {
    const pp = state.pred_pose;
    const [px, py] = w2c(pp.x, pp.y);
    ctx.beginPath();
    ctx.ellipse(px, py, Math.max(4, pp.sx * sxS), Math.max(4, pp.sy * syS), 0, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(56,189,248,0.85)'; ctx.lineWidth = 1.6;
    ctx.fillStyle = 'rgba(56,189,248,0.14)'; ctx.fill(); ctx.stroke();
  }

  // Crisp subtle robot heading ring (in top-down, leaves the real 3D robot clearly visible inside!)
  const r = state.robot;
  const [rx, ry] = w2c(r.x, r.y);
  ctx.save(); ctx.translate(rx, ry); ctx.rotate(-r.yaw);
  if (isMini || show2DFill) {
    ctx.beginPath();
    ctx.moveTo(10, 0); ctx.lineTo(-7, -6); ctx.lineTo(-4, 0); ctx.lineTo(-7, 6); ctx.closePath();
    ctx.fillStyle = '#22c55e'; ctx.strokeStyle = '#052e16'; ctx.lineWidth = 1.5; ctx.fill(); ctx.stroke();
  } else {
    const rRad = (lay.robot_radius || 0.095) * 1.18;
    const rad = Math.max(13, rRad * sxS);
    ctx.beginPath(); ctx.arc(0, 0, rad, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(34, 197, 94, 0.88)'; ctx.lineWidth = 2.0; ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(rad + 9, 0); ctx.lineTo(rad + 1, -5.5); ctx.lineTo(rad + 1, 5.5); ctx.closePath();
    ctx.fillStyle = '#22c55e'; ctx.strokeStyle = '#052e16'; ctx.lineWidth = 1.2; ctx.fill(); ctx.stroke();
  }
  ctx.restore();
}

/* Smooth 60fps animation loop for hover crosshair, click ripple & pulsing beacon */
function animLoop() {
  drawOverlay();
  requestAnimationFrame(animLoop);
}

let lastRoomsKey = '';
let lastDoorsKey = '';
function updateUI(s) {
  state = s;
  if (s.goal) pendingGoal = null;
  const is3D = s.cam_mode !== 'topdown' && s.cam_mode !== 'overhead';
  stage.classList.toggle('is-3d', is3D);

  if (s.robot_info) {
    const ri = s.robot_info;
    document.getElementById('robotBrand').textContent = `${ri.emoji || '🤖'} ${ri.display_name}`;
    document.getElementById('pathLegend').textContent = `${ri.display_name} Path`;
    document.title = `${ri.display_name} Apartment — Real2Sim2Real & Phone-SLAM`;
  }

  document.getElementById('btnReal').classList.toggle('active', s.world_mode === 'real');
  document.getElementById('btnSim').classList.toggle('active', s.world_mode === 'sim');
  document.getElementById('btnSim').disabled = !s.has_recon;
  document.getElementById('camTop').classList.toggle('active', !is3D);
  document.getElementById('camAng').classList.toggle('active', s.cam_mode === 'angled');
  document.getElementById('camFol').classList.toggle('active', s.cam_mode === 'follow');

  const wb = document.getElementById('worldBadge');
  wb.textContent = s.world_mode === 'real' ? 'Real · Zero-Shot' : 'SLAM Sim';
  wb.className = 'pill ' + (s.world_mode === 'real' ? 'live' : 'sim');

  const pb = document.getElementById('policyBadge');
  pb.textContent = s.policy_active
    ? (s.policy_pixel_only ? `Pure-Pixel ${s.vision_size || 32}×${s.vision_size || 32} Stereo + GRU` : (s.policy_vision_only ? 'Vision-Only + Localizer' : 'Stereo CRL'))
    : (s.control_mode === 'teleop' ? 'Manual Teleop' : 'Waypoint Preview');
  if (s.vision_size) document.getElementById('stereoLbl').textContent = `Stereo Eyes (${s.vision_size}×${s.vision_size})`;

  document.getElementById('mRoom').textContent = s.room;
  document.getElementById('mDist').textContent = s.goal_dist != null ? (s.goal_dist >= 1.0 ? `${s.goal_dist.toFixed(2)}m` : `${(s.goal_dist * 100).toFixed(0)}cm`) : '—';
  const colEl = document.getElementById('mCol');
  colEl.textContent = String(s.collisions);
  colEl.className = s.collisions === 0 ? 'ok' : 'bad';
  document.getElementById('mStep').textContent = `${s.step}`;

  const dot = document.getElementById('statusDot');
  const stTxt = document.getElementById('statusText');
  if (s.reached) {
    dot.className = 'status-dot ok'; stTxt.textContent = 'Goal reached · click anywhere for next';
  } else if (s.goal) {
    dot.className = 'status-dot walk'; stTxt.textContent = 'Walking (pure-pixel zero-shot)...';
  } else if (s.control_mode === 'teleop') {
    dot.className = 'status-dot'; stTxt.textContent = 'Manual WASD · click floorplan to auto-walk';
  } else {
    dot.className = 'status-dot'; stTxt.textContent = 'Click anywhere on the apartment to walk';
  }

  const sm = s.scan_metrics;
  if (sm && sm.wall_f1_4cm != null) {
    const nrec = sm.rec_rooms ?? sm.recon_rooms ?? '?';
    const rgbS = sm.floor_rgb_mae != null ? ` · Floor RGB MAE=${Number(sm.floor_rgb_mae).toFixed(3)}` : '';
    document.getElementById('slamMetricsBox').textContent =
      `Phone-SLAM (${sm.slam_mode || 'vio'}): ATE=${Number(sm.ate_cm).toFixed(1)}cm (${Number(sm.yaw_deg).toFixed(1)}°, ${sm.loops} loops) · Wall=${Number(sm.wall_chamfer_cm).toFixed(1)}cm (F1=${Number(sm.wall_f1_4cm).toFixed(1)}%) · Furn=${Number(sm.furn_iou).toFixed(0)}%${rgbS} · ${nrec}/${sm.gt_rooms} rooms`;
  }

  const rnames = Object.keys(s.layout.rooms);
  const rkey = rnames.join(',');
  if (rkey !== lastRoomsKey) {
    lastRoomsKey = rkey;
    document.getElementById('roomsBar').innerHTML =
      '<span class="dock-lbl">Go:</span>' + rnames.map(r => `<button data-room="${r}" onclick="apiPost('/api/cmd',{cmd:'go_room',room:'${r}'})">${r}</button>`).join('');
  }
  document.querySelectorAll('#roomsBar button[data-room]').forEach(b => b.classList.toggle('room-here', b.dataset.room === s.room));

  const bdoors = s.layout.doors.filter(d => d.blockable);
  const dkey = bdoors.map(d => d.idx).join(',');
  if (dkey !== lastDoorsKey) {
    lastDoorsKey = dkey;
    document.getElementById('doorSel').innerHTML =
      '<option value="-1">Doors: Open</option>' + bdoors.map(d => `<option value="${d.idx}">Block D${d.idx} (${d.rooms[0]}↔${d.rooms[1]})</option>`).join('');
  }
  document.getElementById('doorSel').value = String(s.forced_block_door);
}

let imgBusy = false;
async function pollLoop() {
  try {
    const r = await fetch('/api/state');
    const s = await r.json();
    updateUI(s);
    if (!imgBusy) {
      imgBusy = true;
      const t = Date.now();
      const vImg = document.getElementById('viewImg');
      const sImg = document.getElementById('stereoImg');
      vImg.onload = vImg.onerror = () => { imgBusy = false; };
      vImg.src = `/api/view.jpg?t=${t}`;
      sImg.src = `/api/stereo.jpg?t=${t}`;
    }
  } catch (e) { imgBusy = false; }
  setTimeout(pollLoop, 85);
}

refreshCode();
pollLoop();
requestAnimationFrame(animLoop);
</script>
</body>
</html>
"""

def make_handler(sim: ApartmentSimServer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ('/', '/index.html'):
                self._send(200, INDEX_HTML.encode('utf-8'), 'text/html; charset=utf-8')
            elif path == '/api/state':
                with sim.lock:
                    data = json.dumps(sim.latest_state).encode('utf-8')
                self._send(200, data, 'application/json')
            elif path == '/api/layout':
                with sim.lock:
                    data = json.dumps(dict(json = sim.latest_layout_json, py = sim.latest_layout_py)).encode('utf-8')
                self._send(200, data, 'application/json')
            elif path == '/api/view.jpg':
                with sim.lock:
                    jpg = sim.latest_view_jpg
                self._send(200, jpg, 'image/jpeg')
            elif path == '/api/stereo.jpg':
                with sim.lock:
                    jpg = sim.latest_stereo_jpg
                self._send(200, jpg, 'image/jpeg')
            else:
                self._send(404, b'not found', 'text/plain')

        def do_POST(self):
            path = urlparse(self.path).path
            if path != '/api/cmd':
                self._send(404, b'not found', 'text/plain')
                return
            n = int(self.headers.get('Content-Length', '0'))
            body = json.loads(self.rfile.read(n).decode('utf-8')) if n > 0 else {}
            cmd = str(body.get('cmd', ''))
            res = sim.send_cmd(cmd, body, wait = (cmd == 'scan' or cmd == 'set_goal'))
            self._send(200, json.dumps(res).encode('utf-8'), 'application/json')
    return Handler

def main(
    robot: str = 'unitree_go2',
    host: str = '127.0.0.1',
    port: int = 8765,
    policy_ckpt: str | None = None,
    scan_meta: str | None = None,
    slam_ckpt: str | None = None,
    layout_path: str | None = None,
    layout_seed: int = 10_000,
    phase1_ckpt: str | None = None,
    device: str | None = None,
):
    spec = get_robot(robot)
    rname = spec.name
    e2e_dir = Path(f'videos/{rname}_apartment_e2e_real2sim2real')

    if not exists(policy_ckpt):
        policy_ckpt = _first_existing((
            e2e_dir / f'sim_policy/{rname}_apartment.pt',
            Path(f'videos/{rname}_apartment_e2e_pixel_90003/sim_policy/{rname}_apartment.pt'),
            Path(f'videos/{rname}_apartment_pixel_only/{rname}_apartment.pt'),
            Path(f'videos/{rname}_apartment_vision_only_blocked_doors/{rname}_apartment.pt'),
            Path(f'videos/{rname}_apartment_vision_only/{rname}_apartment.pt'),
            Path(f'videos/{rname}_apartment_hyperbolic/{rname}_apartment.pt'),
        ))
    if not exists(scan_meta):
        scan_meta = _first_existing((
            e2e_dir / 'slam_scan/slam_meta.json',
            Path(f'videos/{rname}_apartment_e2e_pixel_90003/slam_scan/slam_meta.json'),
        ))
    if not exists(slam_ckpt):
        slam_ckpt = _first_existing((
            Path('videos/apartment_slam/apartment_slam.pt'),
            Path('videos/microduck_apartment_slam/apartment_slam.pt'),
        ))

    sim = ApartmentSimServer(
        robot = spec, policy_ckpt = policy_ckpt, scan_meta = scan_meta, slam_ckpt = slam_ckpt,
        layout_path = layout_path, layout_seed = layout_seed, phase1_ckpt = phase1_ckpt, device = device,
    )
    server = ThreadingHTTPServer((host, port), make_handler(sim))
    print(f'[{spec.display_name} Apartment Web UI] Serving at http://{host}:{port}', flush = True)
    print(f'  robot       : {spec.name} ({spec.morphology}, {spec.num_joints}-DoF, scale={spec.tuning.world_scale:.1f}x)', flush = True)
    print(f'  policy_ckpt : {policy_ckpt}', flush = True)
    print(f'  scan_meta   : {scan_meta}', flush = True)
    print(f'  slam_ckpt   : {slam_ckpt if (exists(slam_ckpt) and Path(slam_ckpt).exists()) else None}', flush = True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        sim.stop()

if __name__ == '__main__':
    fire.Fire(main)
