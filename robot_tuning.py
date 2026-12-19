"""
Per-embodiment tunable parameters for apartment navigation and Phase 1 gait training.
Edit values here when fine-tuning a robot or adding a new embodiment.
"""

from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen = True)
class EmbodimentTuning:
    # apartment scale & safety margin
    world_scale: float = 1.0
    robot_radius: float = 0.088
    halo_m: float = 0.032                       # canonical lidar safety halo (scales with world_scale)

    # actuators & motion limits
    action_scale: float | tuple[float, ...] = 0.5
    kp: float = 50.0                            # affine_pd stiffness
    kd: float = 1.0                             # affine_pd damping
    kp_mult: float = 3.0                        # position_mult stiffness multiplier
    kv: float = 0.1                             # position_mult velocity damping
    vx_max: float = 0.16                        # max forward speed (m/s)
    w_max: float = 0.85                         # max yaw rate (rad/s)
    smooth_alpha: float = 0.60                  # Phase 2 command EMA smoothing (1.0 = off)

    # stereo camera & lidar mount
    lidar_z: float = 0.06
    cam_height: float = 0.21
    cam_fwd_offset: float = 0.05
    stereo_baseline: float = 0.07
    cam_fovy: float = 100.0
    cam_elev_deg: float = -25.0

    # Phase 1 gait stability & reward shaping
    trunk_h_nom: float = 0.12
    min_trunk_h: float = 0.065
    min_upright: float = 0.55
    foot_clearance_target: float = 0.025
    terminate_on_body_floor: bool = False       # True terminates on any non-foot floor contact
    yaw_reward_weight: float = 2.5
    stride_reward_weight: float = 4.5
    pair_sync_weight: float = 0.8
    p_stop: float = 0.15                        # fraction of zero-velocity stop commands

    # Phase 2 odometry prior (measured walker vx / w ratios)
    walker_vx_ratio: float = 0.45
    walker_w_ratio: float = 0.55

MICRODUCK_TUNING = EmbodimentTuning(
    world_scale = 1.0,
    robot_radius = 0.088,
    halo_m = 0.032,
    action_scale = 0.5,
    kp_mult = 3.0,
    kv = 0.1,
    vx_max = 0.16,
    w_max = 0.85,
    smooth_alpha = 0.60,
    lidar_z = 0.06,
    cam_height = 0.21,
    cam_fwd_offset = 0.05,
    stereo_baseline = 0.07,
    cam_elev_deg = -25.0,
    trunk_h_nom = 0.12,
    min_trunk_h = 0.065,
    min_upright = 0.55,
    foot_clearance_target = 0.025,
    terminate_on_body_floor = False,
    yaw_reward_weight = 2.5,
    stride_reward_weight = 4.5,
    pair_sync_weight = 0.8,
    p_stop = 0.15,
    walker_vx_ratio = 0.423,
    walker_w_ratio = 0.592,
)

UNITREE_GO2_TUNING = EmbodimentTuning(
    world_scale = 4.0,                          # 16.8m x 10.4m (r / scale = 0.090m ~= MicroDuck 0.088m)
    robot_radius = 0.36,
    halo_m = 0.032,
    action_scale = (0.30, 0.50, 0.55) * 4,      # hip, thigh, calf
    kp = 50.0,
    kd = 1.0,
    vx_max = 0.60,
    w_max = 1.20,
    smooth_alpha = 0.60,
    lidar_z = 0.24,
    cam_height = 0.44,
    cam_fwd_offset = 0.28,
    stereo_baseline = 0.14,
    cam_elev_deg = -26.0,
    trunk_h_nom = 0.295,
    min_trunk_h = 0.16,
    min_upright = 0.55,
    foot_clearance_target = 0.055,
    terminate_on_body_floor = False,
    yaw_reward_weight = 2.5,
    stride_reward_weight = 4.5,
    pair_sync_weight = 0.8,
    p_stop = 0.15,
    walker_vx_ratio = 0.46,
    walker_w_ratio = 0.50,
)

EMBODIMENT_TUNING: dict[str, EmbodimentTuning] = dict(
    microduck = MICRODUCK_TUNING,
    unitree_go2 = UNITREE_GO2_TUNING,
)
