import json
import math
from pathlib import Path

import numpy as np
import torch
from torch_einops_utils.shape import exists

import apartment_robots as ar
import slam_apartment as sa
import slam_microduck_apartment as sma
import train_apartment as ta
import train_microduck_apartment as tma


def test_phone_cam_rot_and_backprojection():
    for yaw, pitch, roll in ((0.0, -0.35, 0.0), (1.1, -0.42, 0.08), (-2.3, -0.25, -0.05)):
        rot = sma.phone_cam_rot(yaw, pitch, roll)
        assert np.allclose(rot.T @ rot, np.eye(3), atol = 1e-6)
        assert abs(np.linalg.det(rot) - 1.0) < 1e-6

    rays = sma.gravity_ray_map(-0.4, 0.05)
    assert rays.shape == (3, sma.PHONE_H, sma.PHONE_W)
    assert np.allclose(np.linalg.norm(rays, axis = 0), 1.0, atol = 1e-5)

    depth = np.full((sma.PHONE_H, sma.PHONE_W), 1.5, np.float32)
    pts = sma.backproject_local(depth, 0.0, 0.0)
    c = pts[sma.PHONE_H // 2, sma.PHONE_W // 2]
    assert abs(c[0] - 1.5) < 0.02
    assert abs(c[1]) < 0.04
    assert abs(c[2]) < 0.04


def test_se2_pose_graph_loop_closure():
    t_len = 20
    gt = np.zeros((t_len, 3), np.float32)
    for k in range(1, t_len):
        th = 2.0 * math.pi * k / t_len
        gt[k] = [math.cos(th) - 1.0, math.sin(th), float(sma.wrap_angle(th + 0.5 * math.pi))]

    edges, init = [], np.zeros((t_len, 3), np.float32)
    for k in range(t_len - 1):
        dx, dy, dth = sma._rel_se2(gt[k], gt[k + 1])
        dx_n, dy_n, dth_n = dx + 0.008, dy, dth + 0.032
        edges.append((k, k + 1, dx_n, dy_n, dth_n, 40.0, 60.0, False))
        init[k + 1] = sma._compose_se2(init[k], dx_n, dy_n, dth_n)

    dx_l, dy_l, dth_l = sma._rel_se2(gt[-1], gt[0])
    edges.append((t_len - 1, 0, dx_l, dy_l, dth_l, 200.0, 300.0, True))

    _, _, aligned_open = sma.align_se2_umeyama(init, gt)
    err_open = float(np.linalg.norm(aligned_open[:, :2] - gt[:, :2], axis = -1).mean())

    opt = sma.optimize_pose_graph_se2(init, edges)
    _, _, aligned_opt = sma.align_se2_umeyama(opt, gt)
    err_opt = float(np.linalg.norm(aligned_opt[:, :2] - gt[:, :2], axis = -1).mean())
    assert err_opt < err_open * 0.45
    open_gap = float(np.linalg.norm(init[-1, :2] - init[0, :2]) - np.linalg.norm(gt[-1, :2] - gt[0, :2]))
    opt_gap = float(np.linalg.norm(opt[-1, :2] - opt[0, :2]) - np.linalg.norm(gt[-1, :2] - gt[0, :2]))
    assert abs(opt_gap) < abs(open_gap) * 0.25


def test_random_apartment_and_vivid_bev_vectorizer_roundtrip(tmp_path: Path):
    for seed in (2001, 2002, 2003, 2004, 2005):
        lay = sma.RandomApartmentGenerator(seed).build(clutter_range = (4, 8))
        assert 3 <= len(lay.rooms) <= 7
        assert len(lay.free_points) > 200
        assert all(len(pts) > 0 for pts in lay.room_free_points.values())

    # Round-trip on OOD ProceduralApartment(10_000)
    gt_lay = tma.resolve_layout(10_000, clutter_seed = 0)
    gt_bev = sma.rasterize_gt_bev(gt_lay)
    pred_bev = dict(
        floor_prob = gt_bev['floor'], wall_prob = gt_bev['wall'], door_prob = gt_bev['door'],
        furn_prob = gt_bev['furn'], furn_h = gt_bev['furn_h'],
        floor_rgb = gt_bev['floor_rgb'], obs_rgb = gt_bev['obs_rgb'],
    )
    spec = sma.bev_to_layout_json(pred_bev, procedural_clutter = True)
    p = tmp_path / 'recon.json'
    p.write_text(json.dumps(spec))
    rec_lay = tma.load_layout_json(p, clutter_seed = 123, block_doorways = True, door_block_prob = 1.0)
    assert len(rec_lay.rooms) == 6
    assert len(rec_lay.doors) == 6
    assert len(rec_lay.blockable_doors) == 4
    assert len(rec_lay.pools['clutter_boxes']) + len(rec_lay.pools['clutter_cyls']) + len(rec_lay.pools['clutter_spheres']) >= 6

    m = sma.eval_reconstructed_layout(gt_lay, rec_lay, (0.0, [0.0, 0.0]))
    assert m['wall_chamfer_cm'] < 2.2
    assert m['wall_f1_4cm'] > 93.0
    assert m['furn_iou'] > 82.0
    assert m['free_iou'] > 90.0
    assert m['floor_rgb_mae'] < 0.04


def test_neural_slam_module_shapes_and_ttt_grads():
    vggt_ttt = sma.build_streaming_vggt_ttt(dim = 48, depth = 3, heads = 4, dense_dim = 24, chunk_size = 5, chunk_overlap = 2, tbptt_steps = 3)
    bn = sma.BEVLayoutNet(c_base = 16)

    video = torch.randn(2, 11, 6, sma.PHONE_H, sma.PHONE_W)
    out = vggt_ttt(video)
    assert out.pose_enc.shape == (2, 11, 5)
    assert out.pose_iters.shape == (2, 11, 3, 5)
    assert out.rel_pose.shape == (2, 11, 4)
    assert out.depth.shape == (2, 11, sma.PHONE_H, sma.PHONE_W, 1)
    assert out.depth_conf.shape == (2, 11, sma.PHONE_H, sma.PHONE_W)
    assert out.sem_logits.shape == (2, 11, sma.PHONE_H, sma.PHONE_W, sma.NUM_SEM)
    assert out.place_emb.shape == (2, 11, 64)
    assert out.overlap_logit.shape == (2, 11, 1)

    loss = out.pose_enc.pow(2).mean() + out.rel_pose.pow(2).mean() + out.depth.pow(2).mean() + out.sem_logits.pow(2).mean()
    loss.backward()
    assert all(exists(w.log_lr_wd.grad) for w in vggt_ttt.ttt_wrappers)
    assert exists(vggt_ttt.ttt_gate.proj.weight.grad)
    vggt_ttt.reset()

    bev = torch.randn(2, sma.BEV_IN_CH, tma.GRID_NX, tma.GRID_NY)
    bo = bn(bev)
    assert bo['wall_logit'].shape == (2, tma.GRID_NX, tma.GRID_NY)
    assert bo['furn_h'].shape == (2, tma.GRID_NX, tma.GRID_NY)


def test_unitree_go2_scale_layout_and_bev_roundtrip(tmp_path: Path):
    go2 = ar.get_robot('unitree_go2')
    t = go2.tuning
    w = go2.world
    assert t is ar.EMBODIMENT_TUNING['unitree_go2']
    assert w.scale == t.world_scale == 4.0
    assert math.isclose(w.half_w, 2.1 * t.world_scale)
    assert math.isclose(w.half_h, 1.3 * t.world_scale)

    lay_rand = sa.RandomApartmentGenerator(2001, world = w).build(clutter_range = (4, 8), clutter_seed = 7)
    assert 3 <= len(lay_rand.rooms) <= 7
    assert lay_rand.world.scale == t.world_scale
    assert len(lay_rand.free_points) > 120
    assert all(len(pts) > 0 for pts in lay_rand.room_free_points.values())

    # Scale-invariant BEV rasterize -> vectorize round-trip at Unitree Go2 scale
    gt_lay = ta.resolve_layout(10_000, clutter_seed = 0, world = w)
    gt_bev = sa.rasterize_gt_bev(gt_lay)
    pred_bev = dict(
        floor_prob = gt_bev['floor'], wall_prob = gt_bev['wall'], door_prob = gt_bev['door'],
        furn_prob = gt_bev['furn'], furn_h = gt_bev['furn_h'],
        floor_rgb = gt_bev['floor_rgb'], obs_rgb = gt_bev['obs_rgb'],
    )
    spec = sa.bev_to_layout_json(pred_bev, procedural_clutter = True, world = w)
    assert math.isclose(spec['world_scale'], t.world_scale)
    assert math.isclose(spec['robot_radius'], t.robot_radius)

    p = tmp_path / 'go2_recon.json'
    p.write_text(json.dumps(spec))
    rec_lay = ta.load_layout_json(p, clutter_seed = 123, block_doorways = True, door_block_prob = 1.0, world = w)
    assert rec_lay.world.scale == t.world_scale
    assert len(rec_lay.rooms) == 6
    assert len(rec_lay.doors) == 6

    m = sa.eval_reconstructed_layout(gt_lay, rec_lay, (0.0, [0.0, 0.0]))
    assert m['wall_chamfer_canon_cm'] < 2.2
    assert m['wall_f1_4cm'] > 93.0
    assert m['furn_iou'] > 82.0
    assert m['free_iou'] > 88.0
    assert m['floor_rgb_mae'] < 0.04

    # Phone walkthrough scales linearly with WorldConfig.scale (preserving perspective projection)
    gt_unit = ta.resolve_layout(10_000, clutter_seed = 0, world = ar.MICRODUCK_SPEC.world)
    p_u, _ = sa.plan_phone_walkthrough(gt_unit, np.random.default_rng(123))
    p_g, _ = sa.plan_phone_walkthrough(gt_lay, np.random.default_rng(123))
    assert p_u.shape[1] == 6 and p_g.shape[1] == 6
    assert abs(float(p_g[:, 2].mean()) / float(p_u[:, 2].mean()) - t.world_scale) < 0.05


def test_generalized_robot_registry_and_unitree_go2_env():
    assert {'microduck', 'unitree_go2'}.issubset(set(ar.list_robots()))
    assert ar.get_robot('go2') is ar.UNITREE_GO2_SPEC
    assert tma.ApartmentEnv is ta.ApartmentEnv
    assert tma.MicroDuckApartmentEnv is ta.ApartmentEnv
    assert sma.RandomApartmentGenerator is sa.RandomApartmentGenerator

    go2 = ar.get_robot('unitree_go2')
    model, hq, hc = ar.build_open_floor_model(go2)
    open_envs = ar.OpenFloorRobotEnvs(go2, model, hq, hc, num_envs = 2, horizon = 10)
    st, ct, term, _ = open_envs.step(np.zeros((2, go2.num_joints), np.float32))
    assert st.shape == (2, go2.dim_wm_state)
    assert ct.shape == (2, 4)
    assert not term.any()

    rew = ar.GeneralizedCommandReward(go2)
    r = rew(torch.from_numpy(st[:, None]).repeat(1, 5, 1), torch.tensor([[0.4, 0.], [0.3, 0.5]], dtype = torch.float32))
    assert r.shape == (2, 5) and torch.isfinite(r).all()

    class _ZeroWalker:
        def reset(self): pass
        def step(self, proprio, cmd): return np.zeros(go2.num_joints, np.float32)

    env = ta.ApartmentEnv(_ZeroWalker(), layout_seed = 10_000, horizon = 20, seed = 7, robot = go2, render_stereo = True)
    try:
        obs, pose, stereo, goal = env.reset()
        assert env.world.scale == go2.tuning.world_scale == 4.0
        assert obs.shape == (ta.DIM_CRITIC_OBS,)
        assert pose.shape == (ta.DIM_POSE,)
        assert stereo.shape == ta.VISION_SHAPE
        assert goal.shape == (2,)
        obs2, pose2, stereo2, term2, trunc2, hit2 = env.step(np.array([-1.0, 0.0], np.float32))
        assert obs2.shape == obs.shape and stereo2.shape == stereo.shape
        assert not term2 and not trunc2 and not hit2
    finally:
        env.close()


def test_office_space_and_one_way_doors(tmp_path: Path):
    for rname in ('microduck', 'unitree_go2'):
        spec = ar.get_robot(rname)
        w = spec.world.with_extent(ta.OFFICE_HALF_W, ta.OFFICE_HALF_H)
        lay = ta.resolve_layout(10_000, clutter_seed = 42, office = True, one_way_doors = True, world = w)

        assert set(lay.rooms) == {'reception', 'open_office', 'conference', 'eng_lab', 'lounge', 'pantry'}
        assert len(lay.doors) == 7
        assert len(lay.one_way_doors) == 6
        assert len(lay.two_way_doors) == 1
        assert all(len(pts) > 50 for pts in lay.room_free_points.values())
        assert all(len(items) <= ta.POOL_CAP[k] for k, items in lay.pools.items())

        hops = ta._directed_shortest_hops(lay.adj)
        assert all(set(hops[sr]) == set(lay.rooms) for sr in lay.rooms)

        for di in lay.one_way_doors:
            fr, to, _, _ = ta.door_one_way_spec(lay.doors[di], lay.rooms)
            assert hops[fr][to] == 1
            assert hops[to][fr] == 3

        a2, b2 = lay.doors[lay.two_way_doors[0]].rooms
        assert hops[a2][b2] == 1
        assert hops[b2][a2] == 1

    duck = ar.get_robot('microduck')

    class _ZeroWalker:
        def reset(self):
            pass

        def step(self, proprio, cmd):
            return np.zeros(duck.num_joints, np.float32)

    env = ta.ApartmentEnv(_ZeroWalker(), layout_seed = 10_000, horizon = 30, seed = 3, robot = duck, office = True, one_way_doors = True, render_stereo = True)
    try:
        env.load_layout(clutter_seed = 7)
        d0_k, g0 = next((k, g) for k, g in enumerate(env._one_way_gates) if g.from_room == 'reception')
        d5_k = next(k for k, g in enumerate(env._one_way_gates) if g.from_room == 'lounge')
        p_rec = np.array([g0.door.cx - 0.35 * g0.nx, g0.door.cy - 0.35 * g0.ny], np.float32)
        p_oo = np.array([g0.door.cx + 0.35 * g0.nx, g0.door.cy + 0.35 * g0.ny], np.float32)

        env.reset(clutter_seed = 7, start_xy = p_rec, start_yaw = math.atan2(g0.ny, g0.nx))
        assert env._gate_open[d0_k] is True
        assert env._gate_open[d5_k] is False

        # hysteresis: stays open across threshold, snaps closed once cleared, stays closed from exit side
        env._update_one_way_gates(g0.door.cx, g0.door.cy)
        assert env._gate_open[d0_k] is True

        env._update_one_way_gates(g0.door.cx + 0.25 * g0.nx, g0.door.cy + 0.25 * g0.ny)
        assert env._gate_open[d0_k] is False

        env._update_one_way_gates(g0.door.cx + 0.05 * g0.nx, g0.door.cy + 0.05 * g0.ny)
        assert env._gate_open[d0_k] is False

        # LiDAR sees through open D0 from reception, hits closed gate from open_office, and restores state
        fwd_ray = ta.N_RAYS // 2
        r_open = float(env.kinematic_obs_at(float(p_rec[0]), float(p_rec[1]), math.atan2(g0.ny, g0.nx))[ta.DIM_ONBOARD + fwd_ray])
        r_closed = float(env.kinematic_obs_at(float(p_oo[0]), float(p_oo[1]), math.atan2(-g0.ny, -g0.nx))[ta.DIM_ONBOARD + fwd_ray])
        assert r_open > r_closed + 0.15
        assert env._gate_open[d0_k] is False

        crl = ta.LatentRolloutContrastiveRL(
            dim_state = ta.DIM_CRITIC_AUG, dim_action = ta.DIM_CMD, dim_goal = ta.DIM_GOAL_FOURIER,
            model_based = True, horizon = 4, dim_hidden = 64, dim_embed = 32, depth = 2,
            distance_type = 'hyperbolic', hyperbolic_curvature = 0.5,
        )
        asym = ta.measure_critic_asymmetry(crl, env, torch.device('cpu'), clutter_seed = 7, pts_per_room = 4)
        assert len(asym['ow_doors']) == 6
        assert len(asym['tw_doors']) == 1
        assert set(asym['by_hop']) == {0, 1, 2, 3, 4}

        ta.save_distance_map(crl, env, torch.device('cpu'), tmp_path / 'dist_map.png', 'Test Office')
        assert (tmp_path / 'dist_map.png').exists()
    finally:
        env.close()

