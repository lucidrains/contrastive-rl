<img src="./crtr.png" width="450px"></img>

## contrastive-rl

For following a [new line of research](https://arxiv.org/abs/2206.07568) that started in 2022 from [Eysenbach](https://ben-eysenbach.github.io/) et al.

This is important not because of contrastive learning, but because it happens to be a special case where the RL and SSL algorithm is one. It reveals how "traditional" RL is unable to build up representations alone.

*Update: Finally seeing it, at about 3-5k steps*

## install

```shell
$ pip install contrastive-rl-pytorch
```

## usage

```python
import torch
from contrastive_rl_pytorch import ContrastiveRLTrainer

from x_mlps_pytorch import AttnResidualNormedMLP

encoder = AttnResidualNormedMLP(dim = 256, dim_in = 16, dim_out = 128, depth = 4, use_rmsnorm = True)

trainer = ContrastiveRLTrainer(encoder)

trajectories = torch.randn(256, 512, 16)

trainer(trajectories, 100)

# train for 100 steps and save

torch.save(encoder.state_dict(), './trained.pt')
```

## discount conditioning (multi-horizon)

You can condition both the critic and actor on discount factor $\gamma$ to learn across multiple timescales simultaneously (multi-horizon conditioning / Geometric Horizon Models).

Following [Farebrother et al.](https://arxiv.org/abs/2602.19634), the discount is transformed into a 3-feature embedding $(\gamma, 1 - \gamma, -\log(1 - \gamma))$, where $-\log(1 - \gamma) = \log(H)$ provides linear sensitivity to the effective timescale $H = \frac{1}{1 - \gamma}$:

```python
import torch
from contrastive_rl_pytorch import (
    ContrastiveRLTrainer,
    ActorTrainer,
    default_discount_transform
)
from x_mlps_pytorch import MLP

# critic and actor accept discount embedding (dim = 3)

critic = MLP(16 + 4 + 3, 256, 128)
goal_encoder = MLP(16, 256, 128)
actor = MLP(16 + 16 + 3, 256, 4)

# train across a continuum of horizons via uniform discount sampling

critic_trainer = ContrastiveRLTrainer(
    critic,
    goal_encoder,
    discount = (0.85, 0.999),
    discount_condition = True,
    discount_transform = default_discount_transform
)

actor_trainer = ActorTrainer(
    actor,
    critic,
    goal_encoder,
    discount = (0.85, 0.999),
    discount_condition = True,
    discount_transform = default_discount_transform,
    num_discrete_actions = 4
)

trajectories = torch.randn(32, 100, 16)
actions = torch.randn(32, 100, 4)

critic_trainer(trajectories, 100, actions = actions)
actor_trainer(trajectories, 100)

# at inference, dynamically steer the policy with any desired horizon:

state = torch.randn(1, 16)
goal = torch.randn(1, 16)

# far horizon (H ~ 1000): aggressive transit towards distant goals
action_far = actor(torch.cat((state, goal, default_discount_transform(0.999)), dim = -1)).argmax(dim = -1)

# short horizon (H ~ 7): gentle terminal settling and obstacle avoidance
action_near = actor(torch.cat((state, goal, default_discount_transform(0.85)), dim = -1)).argmax(dim = -1)
```

## orthogonal transition (C-Slerp)

`ContrastiveLearning(rotation_dim = d)` replaces the base critic with an orthogonal-transition critic. It learns a Cayley-parameterized orthogonal matrix that rotates the goal embedding, making the critic asymmetric. The matrix initializes to identity.

Use it as `contrastive_learn`; `train_cartpole.py` exposes it as `--orthogonal_transition`.

```python
from contrastive_rl_pytorch import ContrastiveLearning, ContrastiveRLTrainer

trainer = ContrastiveRLTrainer(
    encoder,
    goal_encoder,
    contrastive_learn = ContrastiveLearning(rotation_dim = 128)
)
```

## hyperbolic waypoint planning (H-Bisect)

Extends C-Slerp to hyperbolic embeddings (proposed by Neon et al.). Because direct hyperbolic geodesics curve into the empty interior of the hyperboloid, `HyperbolicMidpointNet` learns to predict on-manifold midpoints from `(start, midpoint, end)` trajectory triplets, and `h_bisect_plan` recursively bisects from the goal back toward the current state.

Pass `cond` for belief-conditioned rerouting, or `lorentz_dim` on `ContrastiveLearning(use_hyperbolic = True)` for asymmetric Lorentz transitions.

```python
import torch
from contrastive_rl_pytorch import (
    HyperbolicMidpointNet,
    h_bisect_plan,
    hyperboloid_expmap_0,
    hyperboloid_geodesic_dist
)

midpoint_net = HyperbolicMidpointNet(dim = 16, curvature = 0.5)

z_start = hyperboloid_expmap_0(torch.randn(32, 16))
z_mid = hyperboloid_expmap_0(torch.randn(32, 16))
z_end = hyperboloid_expmap_0(torch.randn(32, 16))

loss = midpoint_net.loss(z_start, z_end, z_mid)
loss.backward()

state_embed = hyperboloid_expmap_0(torch.randn(16))
goal_embed = hyperboloid_expmap_0(torch.randn(16))

score_fn = lambda state, waypoints: -hyperboloid_geodesic_dist(state, waypoints)

plan = h_bisect_plan(
    state_embed,
    goal_embed,
    midpoint_net,
    num_waypoints = 5,
    threshold = -2.,
    score_fn = score_fn
)
```

```shell
$ uv run train_maze_h_bisect.py --layout medium --compare
```

## temporal distance regularization

`SigmoidContrastiveLearning(time_weight = ..., sep_weight = ...)` adds ChronoSRL's `L_time` and `L_sep` to the sigmoid critic. Set `goal_discount` separately from `discount` to use a different horizon for goal sampling.

## 1-step ceiling & goal-anchored Bellman CRL (`step_ceiling_aux_loss`)

`ContrastiveLearning(step_ceiling_aux_loss = True)` adds the 1-step ceiling from [Wang et al. (ICML 2023)](https://arxiv.org/abs/2304.01203). Use `infonce_pos_weight` (default `1.`) to downweight or zero out InfoNCE's positive pull (`0.` requires `step_ceiling_aux_loss = True`) while keeping single- or multi-temperature `logsumexp` uniformity.

- `step_ceiling_mode = 'edge'` (default): caps $\text{ReLU}(d(s_t, s_{t+1}) - c_t)$ on metric distances (`use_hyperbolic` geodesic or `use_euclidean`).
- `step_ceiling_mode = 'bellman'` + `goal_anchored = True`: subtracts each goal's self-energy $\tilde{d}(s, g) = d(s, g) - d(g, g)$ so $\tilde{d}(g, g) \equiv 0$, and caps directed 1-step drops $d(s_t, g) - d(s_{t+1}, g) \le c_t$ — works on asymmetric bilinear, Euclidean, and hyperbolic critics including 1-way paths.

```python
import torch
from contrastive_rl_pytorch import ContrastiveLearning

# directed asymmetric critic (bilinear, Euclidean, or hyperbolic)
cl = ContrastiveLearning(
    l2norm_embed = False,
    step_ceiling_aux_loss = True,
    step_ceiling_mode = 'bellman',
    goal_anchored = True,
    infonce_pos_weight = 0.,   # 0. drops InfoNCE positives completely
    multi_temps = (2.0, 10.0),
    multi_temp_weights = (0.16, 0.75)
)

phi_s, phi_g, psi_g = torch.randn(32, 8), torch.randn(32, 8), torch.randn(32, 8)
step_u, step_v = torch.randn(32, 8), torch.randn(32, 8)
loss = cl(phi_s, psi_g, goal_anchor_embeds = phi_g, step_embeds1 = step_u, step_embeds2 = step_v, step_cost = 0.25)
```

## safe contrastive rl

Following [Li et al.](https://arxiv.org/abs/2608.26571), attach a survival predictor $Z_\psi$ trained from Gymnasium's `info['success']` / `info['is_success']` or `truncated` (`survived_from_gym`), adding $-\log(p_{\text{surv}} + \epsilon)$ to the goal distance during policy extraction. Set `mass_weighted_infonce = True` for optional survival-mass weighting of InfoNCE rows.

```python
from contrastive_rl_pytorch import (
    ContrastiveRLTrainer,
    ActorTrainer,
    SurvivalPredictor,
    LatentRolloutContrastiveRL,
    survived_from_gym
)

# survived = survived_from_gym(terminated, truncated, info)

survival_encoder = SurvivalPredictor(dim_state + dim_action)

critic_trainer = ContrastiveRLTrainer(encoder, goal_encoder, survival_encoder = survival_encoder)
actor_trainer = ActorTrainer(actor, encoder, goal_encoder, survival_encoder = survival_encoder)

# or with LatentRolloutContrastiveRL (model_based = True or False)
crl = LatentRolloutContrastiveRL(dim_state = 8, dim_action = 2, predict_survival = True)

# factorized multi-head Safe-CRL (distinct one-bit hazard channels with per-head discounts & tolerances)
from contrastive_rl_pytorch import (
    TwinSurvivalPredictor,
    calc_multi_survival_targets,
    multi_survival_distance_penalty
)

surv_critic = TwinSurvivalPredictor(dim_state = 8, dim_action = 2, num_heads = 4, separate_heads = True)
crl_multi = LatentRolloutContrastiveRL(
    dim_state = 8,
    dim_action = 2,
    predict_survival = True,
    num_survival_heads = 4,
    survival_head_weights = (3.5, 1.5, 4.5, 7.5),
    survival_head_tolerances = (0.90, 0.95, 0.94, 0.96)
)
```

`train_lunar_continuous.py` and `train_lunar.py` expose `--predict_survival` and `--mass_weighted_infonce`.

## quick test

make sure `uv` is installed `pip install uv`

then

```shell
$ uv run train_cartpole.py --critic_action_repr softmax_probs
```

categorical actions, with the critic conditioned on the softmax probabilities, solve cartpole within a few dozen episodes

for a harder continuous control example

```shell
$ uv run train_lunar.py --cpu
```

wait until 3-5k steps at least

## experiments

### microduck stereo-vision apartment navigation

Stereo `VisionSimba` policy navigating a cluttered 6-room apartment with rigid-body contacts and fail-on-first-collision evaluation, combining hyperbolic geodesic [LatentRolloutContrastiveRL](https://arxiv.org/abs/2610.20009) with Safe-CRL survival barriers. With `--block_doorways`, interior doorways are randomly sealed with apartment objects and a recurrent stereo-vision policy reroutes around the apartment via an alternate path using vision alone (left: open doorway direct route; right: same start/goal with doorway blocked by a bench):

<a href="./assets/microduck_apartment.mp4"><img src="./assets/microduck_apartment.webp" width="720px"></img></a>

With `--inhabitants`, animated moving NPC inhabitants — a toy dog, toy cat, miniature human, and toy toddler — roam the 6-room apartment alongside MicroDuck. A factorized 4-head Safe-CRL critic (`static_col`, `fall`, `dynamic_dir_col`, and `vicinity_yield`, with FiLM state-action gating in `TwinSurvivalPredictor`) learns from one-bit hazard signals to stay still whenever any NPC enters unobstructed vicinity and never collide along the motion direction (**`0.0%`** dynamic collisions across 24 roaming routes and 8 dedicated Dog/Cat/Human/Toddler scenarios, **`99.8%`** roaming / **`98.0%`** scenario vicinity-yield accuracy, `1.16 cm` idle sway in vicinity vs `3.46 cm` cruising when clear):

<a href="./assets/microduck_apartment_inhabitants.mp4"><img src="./assets/microduck_apartment_inhabitants.webp" width="720px"></img></a>

Learned 4-head Safe-CRL action-space survival landscape (top: dog inside unobstructed vicinity carving a stay-still island at `(-1, 0)`; bottom: open path):

<img src="./assets/microduck_inhabitants_safe_crl_landscape.png" width="640px"></img>

```shell
$ uv run train_microduck_apartment.py

# with randomly blocked doorways (vision-only rerouting)
$ uv run train_microduck_apartment.py --block_doorways

# pure-pixel recurrent navigation (32x32 stereo + GRU + IMU, no localizer)
$ uv run train_microduck_apartment.py --vision_only

# moving NPC inhabitants (dog, cat, human, toddler) with 4-head Safe-CRL
$ uv run train_microduck_apartment.py --inhabitants
```

### asimov-1 humanoid apartment navigation

25-DOF [Asimov-1](https://github.com/asimovinc/asimov-1) humanoid navigating a 5-room [SceneSmith](https://github.com/nepfaff/scenesmith) apartment (`House/scene_195`) with rigid-body contacts and strict fail-on-first-collision evaluation. A unified omnidirectional SuperMimic locomotion policy (`omni.pt`: continuous 3D `(vx, vy, wz)` forward walking, lateral obstacle strafing, low-drift turning, backwalking, and stopping) is hardened with asymmetric `sim_context` PhysicsDR, critic- and lean-targeted impulsive shoves, sustained torso wrenches, and imagined world-model perturbations (`100%` survival across `8/9` OOD physics and force benchmarks including `0.40 m/s` shoves, `80 N` wrenches, `0.75x` weak servos, and combined OOD + push).

Orchestrated at `4.2 Hz` by hyperbolic geodesic [LatentRolloutContrastiveRL](https://arxiv.org/abs/2610.20009) + 2-segment Latent CEM-AWR + Safe-CRL, then distilled via DAgger + latent alignment into a recurrent 4-camera permutation-equivariant `VGGTAggregator (pi^3) + GRU` policy (zero LiDAR at eval): **`20/20` (`100%`, `0.998` SPL, `0%` falls)** strict zero-collision reach (`10%` blind-camera ablation), **`58/60` (`96.7%`, `0.962` SPL, `0%` falls)** across unseen cross-room routes, and **`95–100%`** zero-collision reach under live mid-corridor `0.28 m/s` shoves and sustained `75 N` torso wrenches:

<a href="./assets/asimov_apartment.mp4"><img src="./assets/asimov_apartment.webp" width="720px"></img></a>

Live in-apartment adversarial push recovery (`0.38 m/s` mid-corridor shoves, pure 4-camera vision):

<a href="./assets/asimov_apartment_push.mp4"><img src="./assets/asimov_apartment_push.webp" width="720px"></img></a>

Learned hyperbolic geodesic distance map across the 5-room apartment (`c = 0.5`):

<img src="./assets/asimov_geodesic_distance_map.png" width="560px"></img>

With `--inhabitants`, real-scale animated moving inhabitants — a dog (`0.44 m`), cat (`0.38 m`), adult human (`1.54 m`), and toddler (`0.84 m`) — roam the 5-room SceneSmith apartment alongside Asimov-1. A factorized 4-head Safe-CRL critic (`static_col`, `fall`, `dynamic_dir_col`, `vicinity_yield`) hardened with an `8.5 cm` static safety halo (`85.0%` roaming / `100.0%` encounter-scenario reach, `0.0%` static & dynamic collisions) is distilled with a training-only 36-ray radial wall-clearance barrier into a pure-RGB C4-equivariant 4-camera 360° surround-vision student (zero LiDAR, zero depth, zero NPC coordinates at eval): **`5.0%`** roaming (`1/20`) / **`0.0%`** encounter-scenario (`0/8`) static collisions (**`3.6%`** overall across 28 routes), **`0.0%`** dynamic collisions, **`0.0%`** falls, **`98.7%`** roaming / **`98.9%`** scenario vicinity-yield accuracy (`0.56 cm` idle sway in vicinity vs `5.48 cm` cruising when clear — `9.8x` stillness separation), **`65.0%`** roaming / **`75.0%`** scenario reach (`0.90–1.00` SPL on reached trajectories; remaining misses are zero-collision timeouts), dropping to **`0.0%`** reach / **`0.0%`** yield / **`100.0%`** collision when the 4 cameras are zeroed:

<a href="./assets/asimov_apartment_inhabitants.mp4"><img src="./assets/asimov_apartment_inhabitants.webp" width="720px"></img></a>

Converged pure-RGB 360°-vision trajectories across Dog, Cat, Human, Toddler encounters and multi-room roaming routes (orange rings mark `STAND` yields inside the `0.50 m` vicinity):

<img src="./assets/asimov_inhabitants_trajectories.png" width="720px"></img>

Learned 4-head Safe-CRL action-space survival landscape across omnidirectional `(a_vx, a_vy)` commands (top: dog in `0.30 m` vicinity carving a sharp `STAND` island at `(0, 0)`; middle: human ahead at `0.72 m` blocking forward walk while keeping lateral strafing green; bottom: clear path):

<img src="./assets/asimov_inhabitants_safe_crl_landscape.png" width="640px"></img>

```shell
# train unified adversarially-hardened omnidirectional locomotion policy
$ uv run train_asimov_skills.py train --skill omni
$ uv run train_asimov_skills.py eval_robustness

# train Stage 2A (Hyperbolic CRL + 2-segment Latent CEM) + Stage 2B (4-cam VGGT-pi3)
$ uv run train_asimov_apartment.py train

# evaluate live in-apartment adversarial push stress
$ uv run train_asimov_apartment.py eval_push_stress

# moving NPC inhabitants (dog, cat, human, toddler) with 4-head Safe-CRL + 360-cam C4 yield gate
$ uv run train_asimov_apartment.py --inhabitants
```

### asimov-1 3-story house navigation

25-DOF Asimov-1 navigating a 3-story, 12-room house connected by `10°` switchback ramps (`up to 46 m` routes, strict fail-on-first-collision). Stacks a SuperMimic `±14°` ramp skill, a residual PPO anti-freeze local skill, and a continuous 3D Goal-Anchored Bilinear CRL critic (`K = 16, R^6`) trained with `step_ceiling_mode = 'bellman'`, `goal_anchored = True`, and `infonce_pos_weight = 0.`: **`22/24` (`91.7%`, `0%` falls, `9/10` 2-story, `0.844` SPL, `ρ = 0.994`)**.

<a href="./assets/asimov_multistory.mp4"><img src="./assets/asimov_multistory.webp" width="720px"></img></a>

<img src="./assets/asimov_multistory_geodesic_distance_map.png" width="640px"></img>

<img src="./assets/asimov_multistory_trajectories.png" width="640px"></img>

```shell
$ uv run train_asimov_multistory.py train_ramp_skill
$ uv run train_asimov_multistory.py train_local_skill
$ uv run train_asimov_multistory.py train_hier_crl
```

### asimov-1 4-building campus navigation

25-DOF Asimov-1 navigating a 4-building, 3-story campus connected by `2.4 m` paved roads and courtyard walls (`up to 96.5 m` routes, strict fail-on-first-collision). Off-road terrain is a rough, low-friction heightfield where stepping off pavement physically trips the humanoid (no barriers, no road mask). Reuses the ramp and local skills with a symmetric hyperbolic CRL critic (`K = 12, H^8_{0.5}`) + 1-step ceiling and empirical fall-rate edge cost: **`17/20` (`85.0%`, `8/8` diagonal 2F↔3F, `100%` on-road, `0%` col, `0.762` SPL, `ρ = 0.986`)**.

<a href="./assets/asimov_campus.mp4"><img src="./assets/asimov_campus.webp" width="720px"></img></a>

<img src="./assets/asimov_campus_geodesic_distance_map.png" width="640px"></img>

<img src="./assets/asimov_campus_trajectories.png" width="640px"></img>

```shell
$ uv run train_asimov_campus.py verify_campus
$ uv run train_asimov_campus.py train_campus_crl
```

### asimov-1 campus navigation + tabletop manipulation

Extends the 4-building, 3-story campus to the 27-DOF Asimov-1 with parallel-jaw grippers and 36 room tables randomly hosting either `pick_block` (single-arm grasp, lift, and carry of a `4.4 cm` block to a target zone) or `bimanual_press` (simultaneous two-hand depression and `0.3 s` hold of dual spring-loaded plungers). Lower-level skills factor legs (`LEG_NAV_STEP`, `LEG_FINE_ALIGN`, and freestanding double-support `LEG_STAND_STILL` — `100%` open-floor survival, `93.5%` both feet flat, `3.76 cm` median max foot height vs `14.77 cm` marching) from arms (`ARM_TUCK`, `ARM_READY`, `ARM_PICK_BLOCK`, `ARM_DUAL_PRESS` via 8-D Cartesian EE + 50 Hz 4×5 level-jaw DLS-IK).

A reward-free factored `(Leg × Arm)` Contrastive RL critic (`ContrastiveWrapper` InfoNCE, $\gamma = 0.82$, $\varepsilon z$-greedy exploration on 528 real MuJoCo campus trajectories — zero rewards, zero `task_id`, zero hardcoded leg-arm pairing) composes all 12 pairs directly from physical state and tabletop observations (`NAV_STEP+TUCK` to clear narrow ramps, `FINE_ALIGN+READY` to dock, `STAND_STILL+{PICK_BLOCK, DUAL_PRESS}` at the table): **`100.0%`** leg and arm selection accuracy across all reached tables (`17/17`), **`87.5%`** (`7/8`) conditional `pick_block` (+27.5 pts over marching legs) and **`66.7%`** (`6/9`) conditional `bimanual_press`, **`54.2%`** (`13/24`) end-to-end completion (`70.8%` nav) — versus **`0.0%`** across all four ablations (Campus Flat CRL without lower manipulation skills, Isolated At-Table Flat CRL on the same `stand_still` legs, Blind-Table CRL, and Random `L×A`).

<a href="./assets/asimov_campus_tasks.mp4"><img src="./assets/asimov_campus_tasks.webp" width="720px"></img></a>

<img src="./assets/asimov_campus_tasks_ablation.png" width="720px"></img>

```shell
$ uv run asimov_campus_tasks.py train_stand_still_skill
$ uv run asimov_campus_tasks.py train_manip_skill --task_id 0 --stand_ckpt ""
$ uv run asimov_campus_tasks.py train_manip_skill --task_id 1 --stand_ckpt ""
$ uv run asimov_campus_tasks.py train_option_crl
$ uv run asimov_campus_tasks.py run_flat_crl_ablation
$ uv run asimov_campus_tasks.py eval_campus_tasks
```

### real2sim2real via phone-slam

For controllable navigation of a robot in your apartment/home: simulated handheld phone walkthrough (`48x64` RGB + IMU) -> streaming `TTTWrapper(SemanticVGGT)` ([VGGT](https://arxiv.org/abs/2503.11651) + [end-to-end TTT](https://arxiv.org/abs/2512.23675) via `vit-pytorch`) + `BEVLayoutNet` -> vectorized `slam_layout.json` -> pure-pixel `32x32` stereo `VisionSimba + GRU` policy trained strictly inside the scanned layout under `sim2real_dr` (no localizer, pose, or LiDAR) -> zero-shot transfer back to the unseen ground-truth apartment with unseen clutter.

On held-out `RandomApartment(90003)`: `5.2 cm` ATE, `2.0 cm` wall Chamfer (`93.1%` F1), `24/24` (`100%`) strict zero-collision zero-shot reach (`0/8` blind-stereo). On cyclic 6-room `ProceduralApartment(10_000)`: `43/50` (`86%`) strict zero-collision.

<a href="./assets/microduck_apartment_real2sim2real.mp4"><img src="./assets/microduck_apartment_real2sim2real.webp" width="720px"></img></a>

```shell
# train phone-SLAM
$ uv run slam_microduck_apartment.py train

# scan unseen apartment -> slam_layout.json + .py
$ uv run slam_microduck_apartment.py scan --target random --apt_seed 90003

# end-to-end real2sim2real
$ uv run slam_microduck_apartment.py e2e --target random --apt_seed 90003

# superimposed orthographic floorplan + live 3D web UI
$ uv run web_microduck_apartment.py
```

## citations

```bibtex
@misc{eysenbach2023contrastivelearninggoalconditionedreinforcement,
    title   = {Contrastive Learning as Goal-Conditioned Reinforcement Learning},
    author  = {Benjamin Eysenbach and Tianjun Zhang and Ruslan Salakhutdinov and Sergey Levine},
    year    = {2023},
    eprint  = {2206.07568},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2206.07568},
}
```

```bibtex
@misc{ziarko2025contrastiverepresentationstemporalreasoning,
    title   = {Contrastive Representations for Temporal Reasoning},
    author  = {Alicja Ziarko and Michal Bortkiewicz and Michal Zawalski and Benjamin Eysenbach and Piotr Milos},
    year    = {2025},
    eprint  = {2508.13113},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2508.13113},
}
```

```bibtex
@inproceedings{anonymous2025hierarchical,
    title   = {Hierarchical Contrastive Reinforcement Learning: learn representation more suitable for {RL} environments},
    author  = {Anonymous},
    booktitle = {Submitted to The Fourteenth International Conference on Learning Representations},
    year    = {2025},
    url     = {https://openreview.net/forum?id=rTCSFOzVcK},
    note    = {under review}
}
```

```bibtex
@misc{liu2024singlegoalneedskills,
    title   = {A Single Goal is All You Need: Skills and Exploration Emerge from Contrastive RL without Rewards, Demonstrations, or Subgoals},
    author  = {Grace Liu and Michael Tang and Benjamin Eysenbach},
    year    = {2024},
    eprint  = {2408.05804},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2408.05804},
}
```

```bibtex
@inproceedings{anonymous2025demystifying,
    title   = {Demystifying Emergent Exploration in Goal-Conditioned {RL}},
    author  = {Anonymous},
    booktitle = {Submitted to The Fourteenth International Conference on Learning Representations},
    year    = {2025},
    url     = {https://openreview.net/forum?id=mwgYORsqtv},
    note    = {under review}
}
```

```bibtex
@inproceedings{wang2025,
    title   = {1000 Layer Networks for Self-Supervised {RL}: Scaling Depth Can Enable New Goal-Reaching Capabilities},
    author  = {Kevin Wang and Ishaan Javali and Micha{\l} Bortkiewicz and Tomasz Trzcinski and Benjamin Eysenbach},
    booktitle = {The Thirty-ninth Annual Conference on Neural Information Processing Systems},
    year    = {2025},
    url     = {https://openreview.net/forum?id=s0JVsx3bx1}
}
```

```bibtex
@misc{nimonkar2025selfsupervisedgoalreachingresultsmultiagent,
    title   = {Self-Supervised Goal-Reaching Results in Multi-Agent Cooperation and Exploration},
    author  = {Chirayu Nimonkar and Shlok Shah and Catherine Ji and Benjamin Eysenbach},
    year    = {2025},
    eprint  = {2509.10656},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2509.10656},
}
```

```bibtex
@misc{yin2026emergentdexteritydiverseresets,
    title   = {Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning},
    author  = {Patrick Yin and Tyler Westenbroek and Zhengyu Zhang and Joshua Tran and Ignacio Dagnino and Eeshani Shilamkar and Numfor Mbiziwo-Tiapo and Simran Bagaria and Xinlei Liu and Galen Mullins and Andrey Kolobov and Abhishek Gupta},
    year    = {2026},
    eprint  = {2603.15789},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2603.15789},
}
```

```bibtex
@inproceedings{wang2023optimal,
    title   = {Optimal Goal-Reaching Reinforcement Learning via Quasimetric Learning},
    author  = {Tongzhou Wang and Antonio Torralba and Phillip Isola and Amy Zhang},
    booktitle = {International Conference on Machine Learning (ICML)},
    year    = {2023},
    url     = {https://arxiv.org/abs/2304.01203}
}
```

```bibtex
@misc{korniak2026stepstimelearningrepresentations,
    title   = {Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL},
    author  = {Michal Korniak and Kamil Dybek and Benjamin Eysenbach and Marco Bagatella and Micha{\l} Bortkiewicz},
    year    = {2026},
    eprint  = {2608.30640},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2608.30640}
}
```

```bibtex
@article{farebrother2026compositional,
    title   = {Compositional Planning with Jumpy World Models},
    author  = {Jesse Farebrother and Matteo Pirotta and Andrea Tirinzoni and Marc G. Bellemare and Alessandro Lazaric and Ahmed Touati},
    journal = {arXiv preprint arXiv:2602.19634},
    year    = {2026}
}
```

```bibtex
@inproceedings{he2026distributions,
    title   = {Distributions as Actions: A Unified Framework for Diverse Action Spaces},
    author  = {Jiamin He and A. Rupam Mahmood and Martha White},
    booktitle = {International Conference on Learning Representations (ICLR)},
    year    = {2026},
    eprint  = {2506.16608},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG}
}
```

```bibtex
@misc{park2026hyperspherical,
    title   = {Hyperspherical Contrastive Representations Unlock Planning and Exploration},
    author  = {Jonghae Park and Sungil Son and Jonghun Shin and Junseo Lee and H. Jin Kim and Benjamin Eysenbach},
    year    = {2026},
    eprint  = {2610.20409},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2610.20409}
}
```

```bibtex
@misc{bohlinger2026chronosrl,
    title   = {ChronoSRL: Temporal Geometry for Self-Supervised Reinforcement Learning},
    author  = {Nico Bohlinger and Jan Peters},
    year    = {2026},
    eprint  = {2609.36238},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2609.36238}
}
```

```bibtex
@misc{osman2026selfsupervised,
    title   = {Self-Supervised On-Policy Reinforcement Learning via Contrastive Proximal Policy Optimisation},
    author  = {Asim Osman and Sasha Abramowitz and Mark Bergh and Ulrich Armel Mbou Sob and Ruan John de Kock and Omayma Mahjoub and Oussama Hidaoui and Noah De Nicola and Arnol Manuel Fokam and Felix Chalumeau and Daniel Rajaonarivonivelomanantsoa and Siddarth Singh and Refiloe Shabe and Juan Claude Formanek and Simon Verster Du Toit and Arnu Pretorius},
    year    = {2026},
    eprint  = {2605.13554},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2605.13554}
}
```

```bibtex
@inproceedings{mysore2022multicritic,
    title   = {Multi-Critic Actor Learning: Teaching RL Policies to Act with Style},
    author  = {Siddharth Mysore and George Cheng and Yunqi Zhao and Kate Saenko and Meng Wu},
    booktitle = {International Conference on Learning Representations},
    year    = {2022},
    url     = {https://openreview.net/forum?id=rJvY_5OzoI}
}
```

```bibtex
@misc{wu2026factorizedspectral,
    title   = {Factorized Spectral Representations for Reinforcement Learning},
    author  = {Junyi Wu and Dan Li},
    year    = {2026},
    eprint  = {2607.13498},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2607.13498}
}
```

```bibtex
@misc{liao2026supermimicscalinghumanoidwholebody,
    title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
    author  = {Qiayuan Liao and Yiyang Shao and Junfeng Long and Kevin Zakka and Roberto Horowitz and Pieter Abbeel and Koushil Sreenath},
    year    = {2026},
    eprint  = {2610.28480},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2610.28480}
}
```

```bibtex
@misc{li2026arrivesurvivescalingsafe,
    title   = {Arrive and Survive: Scaling Safe Goal-Conditioned Policy Learning from One-Bit Failure Signals},
    author  = {Guopeng Li and Yiyang Duan and Yiru Jiao and Chengcheng Xu},
    year    = {2026},
    eprint  = {2608.26571},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2608.26571}
}
```

```bibtex
@misc{tiofack2026svlgoalconditionedreinforcementlearning,
    title   = {SVL: Goal-Conditioned Reinforcement Learning as Survival Learning},
    author  = {Franki Nguimatsia Tiofack and Fabian Schramm and Th{\'e}otime Le Hellard and Justin Carpentier},
    year    = {2026},
    eprint  = {2604.17551},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2604.17551}
}
```

```bibtex
@misc{nguimatsiatiofack2026survivalreinforcementlearning,
    title   = {Survival Reinforcement Learning: Toward Scalable Self-Supervised RL},
    author  = {Franki Nguimatsia-Tiofack and Fabian Schramm and Th{\'e}otime Le Hellard and Justin Carpentier},
    year    = {2026},
    eprint  = {2605.31273},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2605.31273}
}
```

```bibtex
@inproceedings{anonymous2027rdr,
    title     = {Relative Deadline Regret for Goal-Conditioned Reinforcement Learning},
    author    = {Anonymous},
    booktitle = {Submitted to The Fifteenth International Conference on Learning Representations},
    year      = {2027},
    url       = {https://openreview.net/forum?id=w4UZCp5F3b},
    note      = {under review}
}
```

```bibtex
@misc{klein2026outperforming1000euclideanlayers,
    title   = {Outperforming 1000 Euclidean Layers With Hyperbolic Goal-Conditioned RL},
    author  = {Timo Klein and Thomas Lang and Andrii Shkabrii and Lukas Miklautz and Claudia Plant and Yllka Velaj and Sebastian Tschiatschek},
    year    = {2026},
    eprint  = {2610.20009},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2610.20009}
}
```

```bibtex
@misc{wang2025vggtvisualgeometrygrounded,
    title   = {VGGT: Visual Geometry Grounded Transformer},
    author  = {Jianyuan Wang and Minghao Chen and Nikita Karaev and Andrea Vedaldi and Christian Rupprecht and David Novotny},
    year    = {2025},
    eprint  = {2503.11651},
    archivePrefix = {arXiv},
    primaryClass = {cs.CV},
    url     = {https://arxiv.org/abs/2503.11651}
}
```

```bibtex
@misc{tandon2025e2ettt,
    title   = {End-to-End Test-Time Training for Long Context},
    author  = {Arnuv Tandon and Karan Dalal and Xinhao Li and Daniel Koceja and Marcel Rød and Sam Buchanan and Xiaolong Wang and Jure Leskovec and Sanmi Koyejo and Tatsunori Hashimoto and Carlos Guestrin and Jed McCaleb and Yejin Choi and Yu Sun},
    year    = {2025},
    eprint  = {2512.23675},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2512.23675}
}
```
