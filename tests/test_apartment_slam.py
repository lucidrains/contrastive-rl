import json
import math
from pathlib import Path

import numpy as np
import torch
from torch_einops_utils.shape import exists

import train_microduck_apartment as tma
import slam_microduck_apartment as sma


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


def test_gaussian_splat_render_grad_and_zbuf(tmp_path: Path):
    from gaussian_splat import GaussianSplat, composite_dynamic_zbuf

    n = 64
    means = torch.randn(n, 3) * 0.4 + torch.tensor([1.0, 0.0, 0.15])
    splat = GaussianSplat(
        means = means,
        log_scales = torch.full((n, 3), math.log(0.04)),
        quats = torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1),
        raw_opacity = torch.full((n,), 1.5),
        raw_rgb = torch.zeros(n, 3),
    )
    cam_pos = torch.tensor([[0.0, 0.0, 0.21], [0.0, -0.07, 0.21]])
    cam_rot = torch.from_numpy(sma.phone_cam_rot(0.0, -0.2, 0.0).astype(np.float32))[None].repeat(2, 1, 1)

    rgb, dep = splat.render(cam_pos, cam_rot, fovy = 100.0, height = 16, width = 16)
    assert rgb.shape == (2, 16, 16, 3) and dep.shape == (2, 16, 16)
    (rgb.mean() + dep.mean()).backward()
    assert exists(splat.means.grad) and torch.isfinite(splat.means.grad).all()
    assert exists(splat.raw_rgb.grad) and torch.isfinite(splat.raw_rgb.grad).all()

    p = splat.save(tmp_path / 'test_splat.pt')
    reloaded = GaussianSplat.load(p)
    assert reloaded.num_gaussians == n

    rgb_gs = np.full((8, 8, 3), 100, np.uint8)
    rgb_dyn = np.full((8, 8, 3), 220, np.uint8)
    dep_gs = np.full((8, 8), 1.5, np.float32)
    dep_dyn = np.full((8, 8), 5.0, np.float32)
    dep_dyn[2:4, 2:4] = 0.6
    comp = composite_dynamic_zbuf(rgb_gs, dep_gs, rgb_dyn, dep_dyn)
    assert (comp[2:4, 2:4] == 220).all() and (comp[0, 0] == 100).all()
