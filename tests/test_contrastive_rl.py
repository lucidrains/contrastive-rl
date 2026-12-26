import copy
import math
import pytest
param = pytest.mark.parametrize

import torch
from torch import nn

def exists(v):
    return v is not None

def test_contrast_loss():
    from contrastive_rl_pytorch.contrastive_rl import ContrastiveLearning
    embeds1 = torch.randn(10, 512)
    embeds2 = torch.randn(10, 512)
    contrastive_learn = ContrastiveLearning()
    loss = contrastive_learn(embeds1, embeds2)
    assert loss.numel() == 1

def test_contrast_loss_lse_reg():
    from contrastive_rl_pytorch.contrastive_rl import ContrastiveLearning

    with pytest.raises(AssertionError):
        ContrastiveLearning(symmetric = True, l2norm_embed = False, lse_reg_weight = 0.01)

    with pytest.raises(AssertionError):
        ContrastiveLearning(symmetric = False, l2norm_embed = True, lse_reg_weight = 0.01)

    learn = ContrastiveLearning(symmetric = False, l2norm_embed = False, lse_reg_weight = 0.01)
    loss = learn(torch.randn(10, 128), torch.randn(10, 128))

    assert loss.numel() == 1

def test_contrast_wrapper():
    from contrastive_rl_pytorch.contrastive_rl import ContrastiveWrapper, ContrastiveLearning

    from x_mlps_pytorch import MLP
    encoder = MLP(16, 256, 128)

    past_obs = torch.randn(10, 16)
    future_obs = torch.randn(10, 16)

    wrapper = ContrastiveWrapper(encoder, ContrastiveLearning())

    loss = wrapper(past_obs, future_obs)
    assert loss.numel() == 1

@param('var_traj_len', (False, True))
@param('repetition_factor', (1, 2))
@param('use_sigmoid', (False, True))
@param('orthogonal_transition', (False, True))
def test_contrast_trainer(
    var_traj_len,
    repetition_factor,
    use_sigmoid,
    orthogonal_transition
):
    from contrastive_rl_pytorch.contrastive_rl import ContrastiveRLTrainer, ContrastiveLearning, SigmoidContrastiveLearning
    from x_mlps_pytorch import MLP

    encoder = MLP(16, 256, 128)
    goal_encoder = MLP(16, 256, 128)

    if orthogonal_transition:
        contrastive_learn = ContrastiveLearning(rotation_dim = 128)
    elif use_sigmoid:
        contrastive_learn = SigmoidContrastiveLearning()
    else:
        contrastive_learn = ContrastiveLearning()

    trainer = ContrastiveRLTrainer(
        encoder,
        goal_encoder,
        cpu = True,
        repetition_factor = repetition_factor,
        contrastive_learn = contrastive_learn
    )

    trajectories = torch.randn(256, 512, 16)

    trainer(trajectories, 2, lens = torch.randint(256, 512, (256,)) if var_traj_len else None)

@param('var_traj_len', (False, True))
@param('repetition_factor', (1, 2))
@param('goal_discount', (None, 0.95))
def test_temporal_distance_critic(var_traj_len, repetition_factor, goal_discount):
    from contrastive_rl_pytorch import ActorTrainer, ContrastiveRLTrainer, TemporalDistanceLearning
    from x_mlps_pytorch import MLP

    dim_state, dim_goal, dim_action, dim_embed = 16, 16, 2, 64

    encoder = MLP(dim_state + dim_action, 64, dim_embed)
    goal_encoder = MLP(dim_goal, 64, dim_embed)
    actor = MLP(dim_state + dim_goal, 64, dim_action)

    contrastive_learn = TemporalDistanceLearning()

    critic_trainer = ContrastiveRLTrainer(
        encoder,
        goal_encoder,
        batch_size = 32,
        repetition_factor = repetition_factor,
        discount = 0.999,
        goal_discount = goal_discount,
        cpu = True,
        contrastive_learn = contrastive_learn
    )

    trajectories = torch.randn(32, 64, dim_state)
    actions = torch.nn.functional.one_hot(torch.randint(0, dim_action, (32, 64)), dim_action)
    lens = torch.randint(32, 64, (32,)) if var_traj_len else None

    critic_loss = critic_trainer(trajectories, 2, lens = lens, actions = actions, pbar = False)
    assert torch.isfinite(torch.tensor(critic_loss))

    actor_trainer = ActorTrainer(
        actor,
        encoder,
        goal_encoder,
        batch_size = 16,
        num_discrete_actions = dim_action,
        cpu = True,
        contrastive_learn = contrastive_learn
    )

    actor_loss = actor_trainer(trajectories, 2, lens = lens, target_goals = torch.zeros(dim_goal), pbar = False)
    assert torch.isfinite(torch.tensor(actor_loss))

@param('use_sigmoid', (False, True))
def test_traditional_crl(use_sigmoid, tmp_path):
    import torch.nn.functional as F
    from contrastive_rl_pytorch import ContrastiveRLTrainer, ContrastiveLearning, SigmoidContrastiveLearning
    from x_mlps_pytorch.residual_normed_mlp import ResidualNormedMLP

    encoder = ResidualNormedMLP(dim = 10, dim_in = 16 + 4, dim_out = 128, keel_post_ln = True)
    goal_encoder = ResidualNormedMLP(dim = 10, dim_in = 16, dim_out = 128, keel_post_ln = True)

    if use_sigmoid:
        contrastive_learn = SigmoidContrastiveLearning()
    else:
        contrastive_learn = ContrastiveLearning()

    trainer = ContrastiveRLTrainer(encoder, goal_encoder, cpu = True, contrastive_learn = contrastive_learn)

    trajectories = torch.randn(256, 512, 16)
    actions = F.one_hot(torch.randint(0, 4, (256, 512)), 4)

    trainer(trajectories, 100, lens = torch.randint(384, 512, (256,)), actions = actions)

    torch.save(encoder.state_dict(), tmp_path / 'trained.pt')

@param('use_sigmoid', (False, True))
def test_train_policy(use_sigmoid, tmp_path):
    from contrastive_rl_pytorch import ActorTrainer, ContrastiveLearning, SigmoidContrastiveLearning

    from x_mlps_pytorch.residual_normed_mlp import ResidualNormedMLP

    actor = ResidualNormedMLP(dim = 10, dim_in = 16 * 2, dim_out = 4, keel_post_ln = True)
    encoder = ResidualNormedMLP(dim = 10, dim_in = 16 + 4, dim_out = 128, keel_post_ln = True)
    goal_encoder = ResidualNormedMLP(dim = 10, dim_in = 16, dim_out = 128, keel_post_ln = True)

    if use_sigmoid:
        contrastive_learn = SigmoidContrastiveLearning()
    else:
        contrastive_learn = ContrastiveLearning()

    actor_trainer = ActorTrainer(actor, encoder, goal_encoder, cpu = True, contrastive_learn = contrastive_learn)

    trajectories = torch.randn(256, 512, 16)

    lens = torch.randint(384, 512, (256,))

    actor_trainer(trajectories, 16, lens = lens)

    torch.save(actor.state_dict(), tmp_path / 'trained-actor.pt')

def test_readme():
    import torch
    from contrastive_rl_pytorch import ContrastiveRLTrainer
    from x_mlps_pytorch import AttnResidualNormedMLP

    encoder = AttnResidualNormedMLP(dim = 256, dim_in = 16, dim_out = 128, depth = 4, use_rmsnorm = True)

    trainer = ContrastiveRLTrainer(encoder)

    trajectories = torch.randn(256, 512, 16)

    trainer(trajectories, 1)

@param('num_discrete_actions', (2, 4))
@param('normalize_q_values', (False, True))
@param('use_target_goals', ('none', '1d', '2d'))
@param('use_sigmoid', (False, True))
def test_discrete_actor_trainer(
    num_discrete_actions,
    normalize_q_values,
    use_target_goals,
    use_sigmoid
):
    from contrastive_rl_pytorch import ActorTrainer, ContrastiveLearning, SigmoidContrastiveLearning
    from x_mlps_pytorch import MLP

    dim_state = 16
    dim_goal = 16
    dim_action = num_discrete_actions
    dim_contrastive_embed = 64

    actor = MLP(dim_state + dim_goal, 64, 64, dim_action)
    encoder = MLP(dim_state + dim_action, 64, 64, dim_contrastive_embed)
    goal_encoder = MLP(dim_goal, 64, 64, dim_contrastive_embed)

    contrastive_learn = SigmoidContrastiveLearning() if use_sigmoid else ContrastiveLearning()

    actor_trainer = ActorTrainer(
        actor,
        encoder,
        goal_encoder,
        num_discrete_actions = num_discrete_actions,
        normalize_q_values = normalize_q_values,
        cpu = True,
        contrastive_learn = contrastive_learn
    )

    trajectories = torch.randn(32, 64, dim_state)
    lens = torch.randint(32, 64, (32,))

    target_goals = None
    if use_target_goals == '1d':
        target_goals = torch.randn(dim_goal)
    elif use_target_goals == '2d':
        target_goals = torch.randn(8, dim_goal)

    loss = actor_trainer(trajectories, 2, lens = lens, target_goals = target_goals, pbar = False)
    assert isinstance(loss, float) and not torch.tensor(loss).isnan()

@param('use_target_goals', (False, True))
@param('use_sigmoid', (False, True))
def test_continuous_actor_trainer(use_target_goals, use_sigmoid):
    from contrastive_rl_pytorch import ActorTrainer, ContrastiveLearning, SigmoidContrastiveLearning
    from x_mlps_pytorch import MLP

    dim_state = 16
    dim_goal = 16
    dim_action = 2
    dim_contrastive_embed = 64

    actor = MLP(dim_state + dim_goal, 64, 64, dim_action)
    encoder = MLP(dim_state + dim_action, 64, 64, dim_contrastive_embed)
    goal_encoder = MLP(dim_goal, 64, 64, dim_contrastive_embed)

    contrastive_learn = SigmoidContrastiveLearning() if use_sigmoid else ContrastiveLearning()

    actor_trainer = ActorTrainer(
        actor,
        encoder,
        goal_encoder,
        cpu = True,
        contrastive_learn = contrastive_learn
    )

    trajectories = torch.randn(32, 64, dim_state)
    target_goals = torch.randn(dim_goal) if use_target_goals else None

    loss = actor_trainer(
        trajectories,
        2,
        target_goals = target_goals,
        sample_fn = lambda logits: torch.tanh(logits),
        pbar = False
    )
    assert isinstance(loss, float) and not torch.tensor(loss).isnan()

@param('use_sigmoid', (False, True))
@param('l2norm_embed', (False, True))
def test_euclidean_contrast_learning(use_sigmoid, l2norm_embed):
    from contrastive_rl_pytorch import ContrastiveLearning, SigmoidContrastiveLearning
    cls = SigmoidContrastiveLearning if use_sigmoid else ContrastiveLearning
    cl = cls(use_euclidean = True, l2norm_embed = l2norm_embed)

    embeds1 = torch.randn(10, 32)
    embeds2 = torch.randn(10, 32)

    loss = cl(embeds1, embeds2)
    assert loss.numel() == 1 and not loss.isnan()

    scores = cl(embeds1, embeds2, return_contrastive_score = True)
    assert scores.shape == (10,) and not scores.isnan().any()

    # batched score (e.g. discrete actions)
    e1 = torch.randn(10, 4, 32)
    e2 = torch.randn(10, 4, 32)
    scores_batched = cl(e1, e2, return_contrastive_score = True)
    assert scores_batched.shape == (10, 4) and not scores_batched.isnan().any()

@param('use_sigmoid', (False, True))
def test_euclidean_discrete_actor_trainer(use_sigmoid):
    from contrastive_rl_pytorch import ActorTrainer, ContrastiveLearning, SigmoidContrastiveLearning
    from x_mlps_pytorch import MLP

    dim_state = 8
    dim_goal = 8
    dim_action = 4
    dim_embed = 32

    actor = MLP(dim_state + dim_goal, 32, dim_action)
    encoder = MLP(dim_state + dim_action, 32, dim_embed)
    goal_encoder = MLP(dim_goal, 32, dim_embed)

    cls = SigmoidContrastiveLearning if use_sigmoid else ContrastiveLearning
    cl = cls(use_euclidean = True)

    actor_trainer = ActorTrainer(
        actor,
        encoder,
        goal_encoder,
        num_discrete_actions = dim_action,
        cpu = True,
        contrastive_learn = cl
    )

    trajectories = torch.randn(16, 32, dim_state)
    target_goals = torch.randn(dim_goal)

    loss = actor_trainer(trajectories, 2, target_goals = target_goals, pbar = False)
    assert isinstance(loss, float) and not torch.tensor(loss).isnan()

def test_sample_random_state_ignores_padding():
    from contrastive_rl_pytorch.contrastive_rl import sample_random_state

    class FakeBuffer:
        num_episodes = 2

        def get_all_data(self, fields = None, meta_fields = None):
            return dict(
                state = torch.tensor([[[1., 2.], [3., 4.]], [[5., 6.], [0., 0.]]]),
                episode_lens = torch.tensor([2, 1])
            )

    for _ in range(64):
        state = sample_random_state(FakeBuffer(), None, 1.)
        assert state.shape == (2,)
        assert not torch.allclose(state, torch.zeros(2))

@param('discount', (0.9, 0.99, 1.0))
@param('as_tensor', (False, True))
def test_sample_truncated_geometric(discount, as_tensor):
    from contrastive_rl_pytorch import sample_truncated_geometric, sample_truncated_geometric_time
    assert sample_truncated_geometric is sample_truncated_geometric_time

    max_steps = torch.tensor([5, 10, 50, 100]) if as_tensor else 20
    delta = sample_truncated_geometric(max_steps, discount)

    if as_tensor:
        assert (delta >= 1).all()
        assert (delta <= max_steps).all()
    else:
        assert 1 <= delta.item() <= max_steps

    # test boundary behavior with rand_uniform=0 and rand_uniform=1

    rem = torch.tensor([5, 10, 25, 50])
    rand_0 = torch.zeros_like(rem, dtype = torch.float32)
    rand_1 = torch.ones_like(rem, dtype = torch.float32) * (1. - 1e-7)

    assert (sample_truncated_geometric(rem, discount, rand_uniform = rand_0) == 1).all()
    assert (sample_truncated_geometric(rem, discount, rand_uniform = rand_1) == rem).all()

    # test tensor / batched discount

    tensor_discount = torch.full_like(rem, discount, dtype = torch.float32)
    delta_tensor = sample_truncated_geometric(rem, tensor_discount)
    assert (delta_tensor >= 1).all() and (delta_tensor <= rem).all()

def test_discount_conditioned_e2e():
    from contrastive_rl_pytorch import (
        ContrastiveRLTrainer,
        ActorTrainer,
        default_discount_transform
    )
    from x_mlps_pytorch import MLP

    dim_state = 8
    dim_goal = 8
    dim_action = 4
    dim_discount = 3

    critic = MLP(dim_state + dim_action + dim_discount, 64, 32)
    goal_encoder = MLP(dim_goal, 64, 32)
    actor = MLP(dim_state + dim_goal + dim_discount, 64, dim_action)

    critic_trainer = ContrastiveRLTrainer(
        critic,
        goal_encoder,
        discount = (0.85, 0.999),
        discount_condition = True,
        discount_transform = default_discount_transform,
        cpu = True
    )

    actor_trainer = ActorTrainer(
        actor,
        critic,
        goal_encoder,
        discount = (0.85, 0.999),
        discount_condition = True,
        discount_transform = default_discount_transform,
        num_discrete_actions = dim_action,
        cpu = True
    )

    trajectories = torch.randn(16, 32, dim_state)
    actions = torch.randn(16, 32, dim_action)

    c_loss = critic_trainer(trajectories, 2, actions = actions, pbar = False)
    a_loss = actor_trainer(trajectories, 2, target_goals = torch.randn(dim_goal), pbar = False)

    assert isinstance(c_loss, float) and not torch.tensor(c_loss).isnan()
    assert isinstance(a_loss, float) and not torch.tensor(a_loss).isnan()

    state = torch.randn(1, dim_state)
    goal = torch.randn(1, dim_goal)
    discount = default_discount_transform(0.999)

    action = actor(torch.cat((state, goal, discount), dim = -1)).argmax(dim = -1)
    assert action.shape == (1,)

def test_hyperspherical_contrastive():
    from torch_einops_utils.shape import shape
    from x_mlps_pytorch import MLP

    from contrastive_rl_pytorch import ContrastiveLearning, ContrastiveWrapper

    dim, batch = 16, 10

    contrastive_learn = ContrastiveLearning(rotation_dim = dim)
    wrapper = ContrastiveWrapper(
        MLP(dim + 2, 64, dim),
        contrastive_learn,
        future_encoder = MLP(dim, 64, dim)
    )

    loss = wrapper(torch.randn(batch, dim), torch.randn(batch, dim), torch.randn(batch, 2))
    loss.backward()

    rotation = contrastive_learn.rotation.detach()  # d d
    d, = shape(rotation, '[d] _')

    assert torch.allclose(rotation.T @ rotation, torch.eye(d), atol = 1e-5)
    assert exists(contrastive_learn.rotation_param.grad)

def test_orthogonal_transition_matches_c_slerp():
    import torch.nn.functional as F
    from contrastive_rl_pytorch import ContrastiveLearning

    dim, batch = 8, 7

    learn = ContrastiveLearning(rotation_dim = dim, scale = 1.)

    with torch.no_grad():
        learn.rotation_param.copy_(torch.randn(dim, dim))

    embeds1 = torch.randn(batch, dim)
    embeds2 = torch.randn(batch, dim)

    e1 = F.normalize(embeds1, dim = -1)
    e2 = F.normalize(embeds2, dim = -1)
    R = learn.rotation

    # rotated pairwise logits
    logits = e1 @ R @ e2.T

    labels = torch.arange(batch)
    expected = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) * 0.5

    assert torch.allclose(learn(embeds1, embeds2), expected, atol = 1e-6)
    assert torch.allclose(learn(embeds1, embeds2, return_contrastive_score = True), logits.diagonal(), atol = 1e-6)
    assert torch.allclose(R.T @ R, torch.eye(dim), atol = 1e-5)

def test_orthogonal_transition_critic():
    from contrastive_rl_pytorch import ContrastiveLearning, ContrastiveRLTrainer
    from x_mlps_pytorch import MLP

    dim_state, dim_goal, dim_action, dim_embed = 8, 2, 2, 16

    encoder = MLP(dim_state + dim_action, 64, dim_embed)
    goal_encoder = MLP(dim_goal, 64, dim_embed)

    trainer = ContrastiveRLTrainer(
        encoder,
        goal_encoder,
        batch_size = 8,
        repetition_factor = 1,
        state_to_goal_fn = lambda t: t[..., :dim_goal],
        contrastive_learn = ContrastiveLearning(rotation_dim = dim_embed),
        cpu = True
    )

    trajectories = torch.randn(16, 32, dim_state)
    actions = torch.randn(16, 32, dim_action)

    loss = trainer(trajectories, 2, actions = actions, pbar = False)
    assert torch.isfinite(torch.tensor(loss))

def test_temporal_distance_valid_combinations():
    from contrastive_rl_pytorch import SigmoidContrastiveLearning, TemporalDistanceLearning

    assert issubclass(TemporalDistanceLearning, SigmoidContrastiveLearning)

    with pytest.raises(AssertionError):
        # squared-chord temporal distance needs normalized embeddings
        SigmoidContrastiveLearning(
            use_euclidean = False,
            l2norm_embed = False,
            time_weight = 1.
        )

    batch, dim = 8, 16
    embeds1 = torch.randn(batch, dim)
    embeds2 = torch.randn(batch, dim)
    delta_times = torch.randint(1, 8, (batch, 1))
    raw_discount = torch.full((batch, 1), 0.9)

    for use_euclidean, l2norm_embed in ((True, False), (True, True), (False, True)):
        learn = SigmoidContrastiveLearning(
            use_euclidean = use_euclidean,
            l2norm_embed = l2norm_embed,
            time_weight = 1.,
            sep_weight = 1.
        )

        loss = learn(
            embeds1,
            embeds2,
            delta_times = delta_times,
            raw_discount = raw_discount,
            goal_states = embeds2
        )

        assert torch.isfinite(loss)

def test_temporal_distance_changes_loss():
    from contrastive_rl_pytorch import SigmoidContrastiveLearning

    batch, dim = 8, 16
    embeds1 = torch.randn(batch, dim)
    embeds2 = torch.randn(batch, dim)
    delta_times = torch.randint(1, 8, (batch, 1))
    raw_discount = torch.full((batch, 1), 0.9)

    base = SigmoidContrastiveLearning(use_euclidean = True, l2norm_embed = False)
    temporal = SigmoidContrastiveLearning(
        use_euclidean = True,
        l2norm_embed = False,
        time_weight = 1.,
        sep_weight = 1.
    )

    base_loss = base(embeds1, embeds2)
    temporal_loss = temporal(
        embeds1,
        embeds2,
        delta_times = delta_times,
        raw_discount = raw_discount,
        goal_states = embeds2
    )

    assert not torch.allclose(base_loss, temporal_loss)

def test_orthogonal_transition_with_temporal():
    from contrastive_rl_pytorch import ContrastiveLearning

    dim, batch = 8, 7
    learn = ContrastiveLearning(rotation_dim = dim, time_weight = 1., sep_weight = 1.)

    embeds1 = torch.randn(batch, dim)
    embeds2 = torch.randn(batch, dim)
    delta_times = torch.randint(1, 8, (batch, 1))
    raw_discount = torch.full((batch, 1), 0.9)

    loss = learn(
        embeds1,
        embeds2,
        delta_times = delta_times,
        raw_discount = raw_discount,
        goal_states = embeds2
    )

    assert torch.isfinite(loss)

def test_sigmoid_orthogonal_transition_with_temporal():
    from contrastive_rl_pytorch import SigmoidContrastiveLearning

    dim, batch = 8, 7
    learn = SigmoidContrastiveLearning(
        l2norm_embed = True,
        rotation_dim = dim,
        time_weight = 1.,
        sep_weight = 1.
    )

    embeds1 = torch.randn(batch, dim)
    embeds2 = torch.randn(batch, dim)
    delta_times = torch.randint(1, 8, (batch, 1))
    raw_discount = torch.full((batch, 1), 0.9)

    loss = learn(
        embeds1,
        embeds2,
        delta_times = delta_times,
        raw_discount = raw_discount,
        goal_states = embeds2
    )

    assert torch.isfinite(loss)
    assert torch.allclose(learn.rotation.T @ learn.rotation, torch.eye(dim), atol = 1e-5)

def test_temporal_distance_types():
    from contrastive_rl_pytorch import SigmoidContrastiveLearning

    batch, dim = 8, 16
    embeds1 = torch.randn(batch, dim)
    embeds2 = torch.randn(batch, dim)
    delta_times = torch.randint(1, 8, (batch, 1))
    raw_discount = torch.full((batch, 1), 0.9)

    for distance_type in ('euclidean', 'chord', 'squared_chord'):
        learn = SigmoidContrastiveLearning(
            l2norm_embed = True,
            time_weight = 1.,
            sep_weight = 1.,
            temporal_distance_type = distance_type
        )

        loss = learn(
            embeds1,
            embeds2,
            delta_times = delta_times,
            raw_discount = raw_discount,
            goal_states = embeds2
        )

        assert torch.isfinite(loss)

def test_chord_and_squared_chord_distance():
    from contrastive_rl_pytorch.contrastive_rl import calc_distance

    a = torch.tensor([1., 0., 0., 0.])
    b = torch.tensor([0., 1., 0., 0.])
    c = -a

    assert torch.allclose(calc_distance(a, a), torch.tensor(0.), atol = 1e-6)
    assert torch.allclose(calc_distance(a, b), torch.tensor(2.), atol = 1e-6)
    assert torch.allclose(calc_distance(a, c), torch.tensor(4.), atol = 1e-6)

    assert torch.allclose(calc_distance(a, a, distance_type = 'chord'), torch.tensor(0.), atol = 1e-6)
    assert torch.allclose(calc_distance(a, b, distance_type = 'chord'), torch.tensor(2.).sqrt(), atol = 1e-6)
    assert torch.allclose(calc_distance(a, c, distance_type = 'chord'), torch.tensor(2.), atol = 1e-6)

def test_c_slerp_plan_e2e():
    import torch.nn.functional as F
    from contrastive_rl_pytorch import CSlerpPlan, c_slerp_plan

    dim = 8
    state = F.normalize(torch.randn(dim), dim = -1)
    goal = F.normalize(torch.randn(dim), dim = -1)

    # orthogonal state encoder / decoder

    rotation = torch.linalg.qr(torch.randn(dim, dim)).Q
    encode = lambda x: rotation @ x
    decode_state = lambda embed: rotation.T @ embed

    state_embed, goal_embed = encode(state), encode(goal)

    # deterministic plan, identity rotation

    plan = c_slerp_plan(state_embed, goal_embed, num_waypoints = 2, alpha = 0.)
    assert isinstance(plan, CSlerpPlan)

    # decode plan fields

    waypoints, num_waypoints, selected_index, subgoal = plan
    assert num_waypoints == 2
    assert waypoints.shape == (3, dim)
    assert torch.allclose(waypoints.norm(dim = -1), torch.ones(3), atol = 1e-5)
    assert selected_index is None and subgoal is None

    # waypoints progress toward goal, last one is goal

    cos = waypoints @ goal_embed
    assert torch.all(cos[1:] > cos[:-1])
    assert torch.allclose(waypoints[-1], goal_embed, atol = 1e-5)

    # decode state from last waypoint

    assert torch.allclose(decode_state(waypoints[-1]), goal, atol = 1e-5)

    # furthest reachable waypoint becomes subgoal

    score_fn = lambda state, waypoints: waypoints @ state
    plan = c_slerp_plan(state_embed, goal_embed, num_waypoints = 2, alpha = 0., threshold = -1., score_fn = score_fn)

    waypoints, num_waypoints, selected_index, subgoal = plan
    assert selected_index == 2
    assert torch.allclose(subgoal, waypoints[2], atol = 1e-5)

    # decode state from subgoal

    assert torch.allclose(decode_state(subgoal), goal, atol = 1e-5)


def test_latent_world_model_rollout():
    from contrastive_rl_pytorch import LatentWorldModel

    dim, action_dim, batch, horizon = 8, 4, 5, 3
    model = LatentWorldModel(dim, action_dim, dim_hidden = 32, depth = 2)

    latent = torch.randn(batch, dim)
    latent = latent / latent.norm(dim = -1, keepdim = True)
    actions = torch.randn(batch, horizon, action_dim)

    next_latent = model(latent, actions[:, 0])
    assert next_latent.shape == (batch, dim)
    assert torch.allclose(next_latent.norm(dim = -1), torch.ones(batch), atol = 1e-5)

    latents = model.rollout(latent, actions)
    assert latents.shape == (batch, horizon + 1, dim)
    assert torch.allclose(latents.norm(dim = -1), torch.ones(batch, horizon + 1), atol = 1e-5)

    latents.sum().backward()


def test_contrastive_world_model_losses():
    from contrastive_rl_pytorch import ContrastiveLearning, ContrastiveWorldModel

    dim_state, action_dim, dim_embed, batch, horizon = 16, 4, 8, 6, 3

    state_encoder = torch.nn.Sequential(
        torch.nn.Linear(dim_state, 32),
        torch.nn.SiLU(),
        torch.nn.Linear(32, dim_embed)
    )

    model = ContrastiveWorldModel(
        state_encoder,
        action_dim = action_dim,
        dim_embed = dim_embed,
        contrastive_learn = ContrastiveLearning(l2norm_embed = True),
        discrete_action = True,
        dim_hidden = 32
    )

    state = torch.randn(batch, dim_state)
    next_state = torch.randn(batch, dim_state)
    goal = torch.randn(batch, dim_state)
    action = torch.randint(0, action_dim, (batch,))

    state_embed = model.encode_state(state)
    goal_embed = model.encode_goal(goal)

    assert torch.allclose(state_embed.norm(dim = -1), torch.ones(batch), atol = 1e-5)
    assert torch.allclose(goal_embed.norm(dim = -1), torch.ones(batch), atol = 1e-5)

    losses = model.losses(state, action, next_state, goal)

    for name, loss in losses.items():
        assert torch.isfinite(loss), name

    losses['loss'].backward()

    states = torch.randn(batch, horizon + 1, dim_state)
    actions = torch.randint(0, action_dim, (batch, horizon))

    sequence_loss = model.sequence_world_model_loss(states, actions)
    assert torch.isfinite(sequence_loss)

    sequence_q_loss = model.sequence_q_contrastive_loss(states, actions, goal)
    assert torch.isfinite(sequence_q_loss)

    # q(s, a) = v(s') where s' is the predicted next latent

    with torch.no_grad():
        q_value = model.q_value(state, action, goal)
        next_embed = model.predict_next(state, action)
        value = model.value(next_embed, model.encode_goal(goal))

    assert torch.allclose(q_value, value, atol = 1e-6)


def test_world_model_planner_cem_and_c_slerp():
    from contrastive_rl_pytorch import (
        ContrastiveLearning,
        ContrastiveWorldModel,
        WorldModelPlanner
    )

    dim_state, action_dim, dim_embed = 16, 4, 8

    state_encoder = torch.nn.Sequential(
        torch.nn.Linear(dim_state, 32),
        torch.nn.SiLU(),
        torch.nn.Linear(32, dim_embed)
    )

    model = ContrastiveWorldModel(
        state_encoder,
        action_dim = action_dim,
        dim_embed = dim_embed,
        contrastive_learn = ContrastiveLearning(l2norm_embed = True),
        discrete_action = True,
        dim_hidden = 32
    )

    planner = WorldModelPlanner(
        model,
        horizon = 2,
        num_samples = 16,
        num_elites = 4,
        num_iters = 2,
        discrete_action = True,
        num_actions = action_dim,
        c_slerp_kwargs = dict(num_waypoints = 2, alpha = 0., threshold = 0.)
    )

    state = torch.randn(dim_state)
    goal = torch.randn(dim_state)

    plan = planner.plan(state, goal)
    assert plan.actions.shape == (2,)
    assert plan.latents.shape == (3, dim_embed)
    assert torch.isfinite(plan.score)

    slerp_plan = planner.plan(
        state,
        goal,
        use_c_slerp = True
    )

    assert slerp_plan.actions.shape == (2,)
    assert slerp_plan.latents.shape == (3, dim_embed)
    assert slerp_plan.waypoints.shape == (3, dim_embed)
    assert slerp_plan.subgoal.shape == (dim_embed,)

    # continuous branch also returns a valid action sequence

    continuous_planner = WorldModelPlanner(
        model,
        horizon = 2,
        num_samples = 16,
        num_elites = 4,
        num_iters = 2,
        discrete_action = False,
        action_low = -1.,
        action_high = 1.
    )

    continuous_plan = continuous_planner.plan(state, goal)
    assert continuous_plan.actions.shape == (2, action_dim)
    assert continuous_plan.latents.shape == (3, dim_embed)


def make_encoders(dim_state = 8, dim_action = 4, dim_embed = 32, extra = 0, seed = 0):
    torch.manual_seed(seed)

    state_encoder = nn.Sequential(
        nn.Linear(dim_state + extra, 32),
        nn.SiLU(),
        nn.Linear(32, dim_embed)
    )

    action_encoder = nn.Sequential(
        nn.Linear(dim_action, 32),
        nn.SiLU(),
        nn.Linear(32, dim_embed)
    )

    return state_encoder, action_encoder


@param('block_size', (1, 2, 4, 8, 32))
def test_block_tucker_shapes(block_size):
    from contrastive_rl_pytorch import BlockDiagonalTuckerActionEncoder

    dim_state, dim_action, dim_embed = 8, 4, 32
    state_encoder, action_encoder = make_encoders(dim_state, dim_action, dim_embed)

    encoder = BlockDiagonalTuckerActionEncoder(
        state_encoder,
        action_encoder,
        dim_state = dim_state,
        dim_action = dim_action,
        block_size = block_size,
        dim_embed = dim_embed
    )

    x = torch.randn(5, dim_state + dim_action)
    out = encoder(x)

    assert out.shape == (5, dim_embed * block_size)
    assert encoder.output_dim == dim_embed * block_size


def test_block_tucker_cp_equivalence():
    from contrastive_rl_pytorch import FactorizedActionEncoder, BlockDiagonalTuckerActionEncoder

    dim_state, dim_action, dim_embed = 8, 4, 32
    state_encoder, action_encoder = make_encoders(dim_state, dim_action, dim_embed)

    cp = FactorizedActionEncoder(
        copy.deepcopy(state_encoder),
        copy.deepcopy(action_encoder),
        dim_state = dim_state,
        dim_action = dim_action
    )

    block = BlockDiagonalTuckerActionEncoder(
        copy.deepcopy(state_encoder),
        copy.deepcopy(action_encoder),
        dim_state = dim_state,
        dim_action = dim_action,
        block_size = 1,
        dim_embed = dim_embed
    )

    x = torch.randn(5, dim_state + dim_action)

    assert torch.allclose(cp(x), block(x), atol = 1e-6)
    assert block(x).shape == (5, dim_embed)


def test_block_tucker_full_equivalence():
    from contrastive_rl_pytorch import TuckerActionEncoder, BlockDiagonalTuckerActionEncoder

    dim_state, dim_action, dim_embed = 8, 4, 16
    state_encoder, action_encoder = make_encoders(dim_state, dim_action, dim_embed)

    full = TuckerActionEncoder(
        copy.deepcopy(state_encoder),
        copy.deepcopy(action_encoder),
        dim_state = dim_state,
        dim_action = dim_action
    )

    block = BlockDiagonalTuckerActionEncoder(
        copy.deepcopy(state_encoder),
        copy.deepcopy(action_encoder),
        dim_state = dim_state,
        dim_action = dim_action,
        block_size = dim_embed,
        dim_embed = dim_embed
    )

    x = torch.randn(5, dim_state + dim_action)

    assert torch.allclose(full(x), block(x), atol = 1e-6)
    assert block(x).shape == (5, dim_embed * dim_embed)


def test_block_tucker_matches_manual_blocks():
    from contrastive_rl_pytorch import BlockDiagonalTuckerActionEncoder

    dim_state, dim_action, dim_embed, block_size = 8, 4, 16, 4
    state_encoder, action_encoder = make_encoders(dim_state, dim_action, dim_embed)

    encoder = BlockDiagonalTuckerActionEncoder(
        state_encoder,
        action_encoder,
        dim_state = dim_state,
        dim_action = dim_action,
        block_size = block_size,
        dim_embed = dim_embed
    )

    x = torch.randn(5, dim_state + dim_action)
    state, action = x[:, :dim_state], x[:, dim_state:]

    with torch.no_grad():
        phi_s = state_encoder(state).reshape(5, -1, block_size)
        phi_a = action_encoder(action).reshape(5, -1, block_size)
        expected = torch.einsum('b g i, b g j -> b g i j', phi_s, phi_a).reshape(5, -1)

    assert torch.allclose(encoder(x), expected, atol = 1e-6)


def test_block_tucker_extra_features():
    from contrastive_rl_pytorch import BlockDiagonalTuckerActionEncoder

    dim_state, dim_action, dim_embed, extra, block_size = 8, 4, 16, 3, 4
    state_encoder, action_encoder = make_encoders(dim_state, dim_action, dim_embed, extra = extra)

    encoder = BlockDiagonalTuckerActionEncoder(
        state_encoder,
        action_encoder,
        dim_state = dim_state,
        dim_action = dim_action,
        block_size = block_size,
        dim_embed = dim_embed
    )

    x = torch.randn(5, dim_state + dim_action + extra)
    out = encoder(x)

    assert out.shape == (5, dim_embed * block_size)


def test_block_tucker_invalid_block():
    from contrastive_rl_pytorch import BlockDiagonalTuckerActionEncoder

    state_encoder, action_encoder = make_encoders(dim_embed = 10)

    with pytest.raises(AssertionError):
        BlockDiagonalTuckerActionEncoder(
            state_encoder,
            action_encoder,
            dim_state = 8,
            dim_action = 4,
            block_size = 4,
            dim_embed = 10
        )


def test_block_tucker_trainer_step():
    from contrastive_rl_pytorch import (
        BlockDiagonalTuckerActionEncoder,
        ContrastiveRLTrainer,
        ContrastiveLearning
    )
    from x_mlps_pytorch import MLP

    dim_state, dim_action, dim_embed, block_size = 8, 4, 16, 4
    state_encoder, action_encoder = make_encoders(dim_state, dim_action, dim_embed)

    encoder = BlockDiagonalTuckerActionEncoder(
        state_encoder,
        action_encoder,
        dim_state = dim_state,
        dim_action = dim_action,
        block_size = block_size,
        dim_embed = dim_embed
    )

    goal_encoder = MLP(dim_state, 32, dim_embed * block_size)

    trainer = ContrastiveRLTrainer(
        encoder,
        goal_encoder,
        batch_size = 8,
        repetition_factor = 1,
        cpu = True,
        contrastive_learn = ContrastiveLearning()
    )

    trajectories = torch.randn(16, 20, dim_state)
    actions = torch.randn(16, 20, dim_action)
    loss = trainer(
        trajectories,
        1,
        lens = torch.full((16,), 20),
        actions = actions,
        pbar = False
    )

    assert isinstance(loss, float)
    assert torch.isfinite(torch.tensor(loss))


def test_temporal_distance_loss_with_extra_negatives():
    from contrastive_rl_pytorch import ContrastiveLearning, ContrastiveWrapper
    from x_mlps_pytorch import MLP

    encoder = MLP(8, 16, 12)
    goal_encoder = MLP(4, 16, 12)
    cl = ContrastiveLearning(
        use_euclidean = True,
        l2norm_embed = True,
        symmetric = True,
        time_weight = 0.5,
        sep_weight = 0.25,
        goal_eps = 0.05
    )
    wrapper = ContrastiveWrapper(encoder, cl, future_encoder = goal_encoder)

    past = torch.randn(6, 8)
    future = torch.randn(6, 4)
    extra_negatives = torch.randn(6, 4)
    delta_times = torch.randint(1, 5, (6, 1))
    raw_discount = torch.full((6, 1), 0.95)

    loss = wrapper(
        past,
        future,
        delta_times = delta_times,
        raw_discount = raw_discount,
        extra_negatives = extra_negatives
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()


@param('mode', ('uniform', 'terminal', 'exp_decay', 'exp_grow', 'linear_grow', 'linear_decay', 'td_lambda', 'u_shaped'))
@param('horizon', (1, 4, 16))
def test_step_weights(mode, horizon):
    from contrastive_rl_pytorch import calc_step_weights

    w = calc_step_weights(horizon, mode = mode, decay = 0.85, td_lambda = 0.85)
    assert w.shape == (horizon,)
    assert (w >= 0.).all()
    assert torch.allclose(w.sum(), torch.tensor(1.), atol = 1e-6)


@param('model_based', (False, True))
@param('horizon', (8, 16))
def test_model_free_and_model_based_crl(model_based, horizon):
    from contrastive_rl_pytorch import LatentRolloutContrastiveRL, MeanConcBetaActor

    batch, wm_horizon = 8, 4
    dim_state, dim_action, dim_hidden, dim_embed = 8, 2, 32, 16

    crl = LatentRolloutContrastiveRL(
        dim_state = dim_state,
        dim_action = dim_action,
        model_based = model_based,
        horizon = horizon,
        dim_hidden = dim_hidden,
        dim_embed = dim_embed,
        depth = 3
    )
    actor = MeanConcBetaActor(crl.actor_input_dim, dim_action, dim_hidden = dim_hidden, depth = 2)

    s = torch.randn(batch, dim_state)
    a = torch.randn(batch, dim_action).clamp(-1., 1.)
    g = torch.randn(batch, dim_state)
    seq_s = torch.randn(batch, wm_horizon + 1, dim_state)
    seq_a = torch.randn(batch, wm_horizon, dim_action).clamp(-1., 1.)
    seq_g = torch.randn(batch, dim_state)

    repr_losses = crl.representation_loss(s, g, seq_s, seq_a, seq_g, past_action = a)
    repr_losses.total.backward()
    crl.update_ema()

    out = crl.actor_loss(actor, s, g)
    out.loss.backward()

    act = crl.act(actor, s[0], g[0], deterministic = True)

    assert torch.isfinite(repr_losses.total) and torch.isfinite(out.loss)
    assert out.distances.shape == (batch, horizon if model_based else 1)
    assert act.shape == (dim_action,) and (act.abs() <= 1.).all()


@param('residual', (True, False))
@param('recirc_op', ('film', 'concat', 'gated_res', 'add'))
@param('weight_mode', ('uniform', 'terminal', 'exp_decay', 'td_lambda'))
@param('median_grad_clip', (False, True))
def test_latent_rollout_contrastive_rl(residual, recirc_op, weight_mode, median_grad_clip):
    from contrastive_rl_pytorch import LatentRolloutContrastiveRL, MeanConcBetaActor

    batch, horizon, wm_horizon = 8, 4, 3
    dim_state, dim_action, dim_hidden, dim_embed = 8, 2, 32, 16

    crl = LatentRolloutContrastiveRL(
        dim_state = dim_state,
        dim_action = dim_action,
        horizon = horizon,
        dim_hidden = dim_hidden,
        dim_embed = dim_embed,
        depth = 3,
        residual = residual,
        recirc_op = recirc_op,
        bptt_grad_decay = 0.9,
        imag_latent_noise = 0.01,
        median_grad_clip = median_grad_clip
    )
    actor = MeanConcBetaActor(crl.actor_input_dim, dim_action, dim_hidden = dim_hidden, depth = 2)

    s = torch.randn(batch, dim_state)
    g = torch.randn(batch, dim_state)
    seq_s = torch.randn(batch, wm_horizon + 1, dim_state)
    seq_a = torch.randn(batch, wm_horizon, dim_action).clamp(-1., 1.)
    seq_g = torch.randn(batch, dim_state)
    valid = torch.ones(batch, wm_horizon, dtype = torch.bool)

    losses = crl.representation_loss(s, g, seq_s, seq_a, seq_g, valid_wm = valid, valid_crl = valid)
    assert torch.isfinite(losses.total)
    losses.total.backward()
    crl.update_ema()

    crl.zero_grad()
    actor.zero_grad()
    out = crl.actor_loss(actor, s, g, weight_mode = weight_mode)
    assert torch.isfinite(out.loss)
    assert out.distances.shape == (batch, horizon)
    out.loss.backward()

    actor_grad = sum(p.grad.norm().item() for p in actor.parameters() if p.grad is not None)
    assert actor_grad > 0.

    act = crl.act(actor, s[0], g[0], deterministic = True)
    assert act.shape == (dim_action,) and (act.abs() <= 1.).all()


# Safe-CRL (Arrive and Survive, Li et al. 2026)

def test_gym_survival_signal_and_targets():
    import numpy as np
    from contrastive_rl_pytorch import (
        survived_from_gym,
        calc_survival_targets,
        survival_distance_penalty
    )

    # survived = info['success'/'is_success'] or (truncated and not terminated)

    assert not survived_from_gym(True, False, {})
    assert survived_from_gym(True, False, {'success': True})
    assert survived_from_gym(True, False, {'is_success': True})
    assert survived_from_gym(False, True, {'success': False})
    assert not survived_from_gym(True, True, {'success': False})   # crash on TimeLimit step

    # vectorized Gymnasium dict with _success / _is_success masks

    term = np.array([True, True, False, True])
    trunc = np.array([False, False, True, True])
    infos = {'is_success': np.array([False, True, False, True]), '_is_success': np.array([True, True, True, False])}
    assert np.array_equal(survived_from_gym(term, trunc, infos), np.array([False, True, True, False]))

    # survival mass & targets: failed -> 1 - gamma^(L - 1), succeeded -> 1, truncated -> right-censored weight

    gamma = 0.9
    out = calc_survival_targets(
        torch.tensor([1, 2, 5, 5]),
        survived = torch.tensor([False, False, True, True]),
        truncated = torch.tensor([False, False, False, True]),
        discount = gamma
    )
    assert torch.allclose(out.survival_mass, torch.tensor([0., 1. - gamma, 1., 1.]), atol = 1e-6)
    assert torch.allclose(out.survival_weight, torch.tensor([1., 1., 1., 1. - gamma ** 5]), atol = 1e-6)

    # -log(prob_survival + eps) penalty decreases monotonically with survival probability

    pen = survival_distance_penalty(torch.tensor([0., 0.5, 1.]), eps = 1e-6)
    assert torch.isfinite(pen).all() and pen[0] > pen[1] > pen[2]


@param('discrete', (False, True))
@param('mass_weighted_infonce', (False, True))
def test_survival_crl_e2e(discrete, mass_weighted_infonce):
    from contrastive_rl_pytorch import (
        ContrastiveLearning,
        ContrastiveRLTrainer,
        ActorTrainer,
        SurvivalPredictor
    )
    from x_mlps_pytorch import MLP

    dim_state, dim_action, dim_embed = 8, 4, 16
    encoder = MLP(dim_state + dim_action, 32, dim_embed)
    goal_encoder = MLP(dim_state, 32, dim_embed)
    actor = MLP(dim_state * 2, 32, dim_action)
    survival_encoder = SurvivalPredictor(dim_state + dim_action, dim_hidden = 32, depth = 2)
    cl = ContrastiveLearning(l2norm_embed = False, use_euclidean = True, symmetric = False, lse_reg_weight = 0.1)

    critic_trainer = ContrastiveRLTrainer(
        encoder,
        goal_encoder,
        batch_size = 8,
        repetition_factor = 1,
        cpu = True,
        contrastive_learn = cl,
        survival_encoder = survival_encoder,
        mass_weighted_infonce = mass_weighted_infonce
    )

    actor_trainer = ActorTrainer(
        actor,
        encoder,
        goal_encoder,
        batch_size = 8,
        num_discrete_actions = dim_action if discrete else None,
        cpu = True,
        contrastive_learn = cl,
        survival_encoder = survival_encoder
    )

    trajs = torch.randn(16, 20, dim_state)
    actions = torch.nn.functional.one_hot(torch.randint(0, dim_action, (16, 20)), dim_action).float()
    lens = torch.randint(5, 20, (16,))
    terminated = torch.tensor([True] * 12 + [False] * 4)
    success = torch.tensor([True] * 4 + [False] * 12)

    before = [p.clone() for p in survival_encoder.parameters()]
    c_loss = critic_trainer(trajs, 2, lens = lens, actions = actions, terminated = terminated, truncated = ~terminated, success = success, pbar = False)
    assert torch.isfinite(torch.tensor(c_loss))
    assert any(not torch.allclose(a, b) for a, b in zip(before, survival_encoder.parameters()))

    snap = [p.clone() for p in survival_encoder.parameters()]
    a_loss = actor_trainer(trajs, 2, lens = lens, target_goals = torch.zeros(dim_state), sample_fn = None if discrete else torch.tanh, pbar = False)
    assert torch.isfinite(torch.tensor(a_loss))
    assert all(torch.allclose(a, b) for a, b in zip(snap, survival_encoder.parameters()))


@param('model_based', (False, True))
def test_latent_rollout_survival_e2e(model_based):
    from contrastive_rl_pytorch import (
        LatentRolloutContrastiveRL,
        MeanConcBetaActor,
        calc_survival_targets
    )

    batch, horizon, wm_horizon = 8, 4, 3
    dim_state, dim_action, dim_hidden, dim_embed = 8, 2, 32, 16

    crl = LatentRolloutContrastiveRL(
        dim_state = dim_state,
        dim_action = dim_action,
        model_based = model_based,
        horizon = horizon,
        dim_hidden = dim_hidden,
        dim_embed = dim_embed,
        depth = 3,
        predict_survival = True
    )
    actor = MeanConcBetaActor(crl.actor_input_dim, dim_action, dim_hidden = dim_hidden, depth = 2)

    s, g = torch.randn(batch, dim_state), torch.randn(batch, dim_state)
    a = torch.randn(batch, dim_action).clamp(-1., 1.)
    seq_s = torch.randn(batch, wm_horizon + 1, dim_state)
    seq_a = torch.randn(batch, wm_horizon, dim_action).clamp(-1., 1.)
    survived = torch.tensor([False, False, False, False, True, True, True, True])

    surv_0 = calc_survival_targets(torch.randint(1, 20, (batch,)), survived = survived, state_level = model_based)
    surv_seq = calc_survival_targets(torch.randint(1, 20, (batch, wm_horizon)), survived = survived[:, None].expand(batch, wm_horizon))

    losses = crl.representation_loss(
        s, g, seq_s, seq_a, g,
        past_action = a,
        survival_mass = surv_0.survival_mass,
        survival_target = surv_0.survival_target,
        survival_weight = surv_0.survival_weight,
        seq_survival_target = surv_seq.survival_target,
        seq_survival_weight = surv_seq.survival_weight
    )
    losses.total.backward()
    assert torch.isfinite(losses.total) and torch.isfinite(losses.survival)
    assert sum(p.grad.norm().item() for p in crl.survival_head.parameters() if p.grad is not None) > 0.

    crl.zero_grad()
    actor.zero_grad()
    out = crl.actor_loss(actor, s, g)
    out.loss.backward()
    assert torch.isfinite(out.loss) and 0. <= out.survival_prob.item() <= 1.
    assert sum(p.grad.norm().item() for p in actor.parameters() if p.grad is not None) > 0.
    assert sum(p.grad.norm().item() for p in crl.survival_head.parameters() if p.grad is not None) == 0.

@param('use_survival', (False, True))
@param('discount_condition', (False, True))
@param('action_bounds', ((-1., 1.), None))
def test_actor_trainer_candidate_awr(use_survival, discount_condition, action_bounds):
    from contrastive_rl_pytorch import ActorTrainer, SurvivalPredictor

    dim_state = 4
    dim_action = 2
    dim_embed = 16
    dim_disc = 1 if discount_condition else 0

    encoder = nn.Sequential(nn.Linear(dim_state + dim_action + dim_disc, 32), nn.SiLU(), nn.Linear(32, dim_embed))
    goal_encoder = nn.Sequential(nn.Linear(dim_state, 32), nn.SiLU(), nn.Linear(32, dim_embed))
    actor = nn.Sequential(nn.Linear(dim_state * 2 + dim_disc, 32), nn.SiLU(), nn.Linear(32, dim_action), nn.Tanh())
    survival_encoder = SurvivalPredictor(dim_state + dim_action + dim_disc, dim_hidden = 16, depth = 1) if use_survival else None

    actor_trainer = ActorTrainer(
        actor,
        encoder,
        goal_encoder,
        batch_size = 8,
        cpu = True,
        discount = (0.9, 0.99),
        discount_condition = discount_condition,
        num_action_candidates = 8,
        action_bounds = action_bounds,
        survival_encoder = survival_encoder
    )

    trajs = torch.randn(16, 12, dim_state)
    before = [p.clone() for p in actor.parameters()]
    loss = actor_trainer(trajs, 3, pbar = False)

    assert torch.isfinite(torch.tensor(loss)) and loss >= 0.
    assert any(not torch.allclose(a, b) for a, b in zip(before, actor.parameters()))

@param('curvature', (0.1, 0.5, 1.0))
def test_hyperboloid_math_and_gradients(curvature):
    import math
    from contrastive_rl_pytorch import (
        HTCLinear,
        HyperboloidHead,
        hyperboloid_expmap_0,
        hyperboloid_geodesic_dist,
        hyperboloid_minkowski_inner
    )

    torch.manual_seed(0)

    u = torch.randn(12, 8, dtype = torch.float64) * 1.2
    v = torch.randn(12, 8, dtype = torch.float64) * 1.2

    x = hyperboloid_expmap_0(u, curvature = curvature)
    y = hyperboloid_expmap_0(v, curvature = curvature)

    # expmap lands on the hyperboloid

    expected_self_inner = torch.full((12,), -1. / curvature, dtype = torch.float64)
    assert torch.allclose(hyperboloid_minkowski_inner(x, x), expected_self_inner, atol = 1e-10)

    # geodesic distance matches direct arcosh formula and pairwise matches matrix diagonal

    pairwise_dist = hyperboloid_geodesic_dist(x, y, curvature = curvature, all_pairs = False, smoothened = False)
    matrix_dist = hyperboloid_geodesic_dist(x, y, curvature = curvature, all_pairs = True, smoothened = False)

    inner = hyperboloid_minkowski_inner(x, y, all_pairs = True)
    expected_dist = torch.acosh((-curvature * inner).clamp(min = 1.)) / math.sqrt(curvature)

    assert torch.allclose(matrix_dist, expected_dist, atol = 1e-10)
    assert torch.allclose(matrix_dist.diagonal(), pairwise_dist, atol = 1e-12)

    # HTC layer and head stay on the manifold with finite gradients at origin and coincidence

    htc = HTCLinear(8, 12, curvature = curvature)
    assert htc(x.float()).shape == (12, 13)

    origin = torch.zeros(4, 8, requires_grad = True)
    points = torch.randn(4, 8, requires_grad = True)

    head = HyperboloidHead(8, curvature = curvature, depth = 2)
    h_origin, h_points = head(origin), head(points)

    assert h_origin.shape == (4, 9)

    manifold_rel_err = ((hyperboloid_minkowski_inner(h_points, h_points) + 1. / curvature) / h_points[:, 0].square()).abs().max()
    assert manifold_rel_err < 1e-5

    loss = (
        hyperboloid_geodesic_dist(h_origin, h_points, curvature = curvature, all_pairs = True).sum()
        + hyperboloid_geodesic_dist(h_points, h_points, curvature = curvature, all_pairs = False).sum()
    )
    loss.backward()

    assert torch.isfinite(origin.grad).all()
    assert torch.isfinite(points.grad).all()
    assert origin.grad.abs().sum() > 0.

@param('use_sigmoid', (False, True))
@param('hyperbolic_depth', (0, 1))
@param('hyperbolic_energy', ('geodesic', 'minkowski'))
def test_hyperbolic_contrastive_rl_end_to_end(use_sigmoid, hyperbolic_depth, hyperbolic_energy):
    from contrastive_rl_pytorch import (
        ActorTrainer,
        ContrastiveLearning,
        ContrastiveRLTrainer,
        ContrastiveWrapper,
        SigmoidContrastiveLearning
    )

    dim_state, dim_action, dim_embed = 6, 2, 16

    encoder = nn.Sequential(nn.Linear(dim_state + dim_action, 32), nn.SiLU(), nn.Linear(32, dim_embed))
    goal_encoder = nn.Sequential(nn.Linear(dim_state, 32), nn.SiLU(), nn.Linear(32, dim_embed))
    actor = nn.Sequential(nn.Linear(dim_state * 2, 32), nn.SiLU(), nn.Linear(32, dim_action), nn.Tanh())

    hyp_kwargs = dict(
        use_hyperbolic = True,
        hyperbolic_curvature = 0.5,
        hyperbolic_dim = dim_embed if hyperbolic_depth > 0 else None,
        hyperbolic_depth = hyperbolic_depth,
        hyperbolic_energy = hyperbolic_energy
    )

    if use_sigmoid:
        contrastive_learn = SigmoidContrastiveLearning(**hyp_kwargs)
    else:
        contrastive_learn = ContrastiveLearning(lse_reg_weight = 0.1, **hyp_kwargs)

    num_critic_params = sum(p.numel() for p in contrastive_learn.parameters())
    assert num_critic_params == 0 if hyperbolic_depth == 0 else num_critic_params > 0

    critic_trainer = ContrastiveRLTrainer(
        encoder,
        goal_encoder,
        batch_size = 16,
        repetition_factor = 2,
        contrastive_learn = contrastive_learn,
        cpu = True
    )

    actor_trainer = ActorTrainer(
        actor,
        encoder,
        goal_encoder,
        batch_size = 16,
        contrastive_learn = contrastive_learn,
        cpu = True
    )

    trajectories = torch.randn(16, 12, dim_state)
    actions = torch.randn(16, 12, dim_action).clamp(-1., 1.)

    critic_loss = critic_trainer(trajectories, 2, actions = actions, pbar = False)
    actor_loss = actor_trainer(trajectories, 2, pbar = False)

    assert torch.isfinite(torch.tensor(critic_loss))
    assert torch.isfinite(torch.tensor(actor_loss))

    wrapper = ContrastiveWrapper(encoder, contrastive_learn, future_encoder = goal_encoder)
    distances = wrapper.distance_pairs(torch.randn(8, dim_state + dim_action), torch.randn(8, dim_state))

    assert distances.shape == (8,)
    assert torch.isfinite(distances).all()
    assert (distances >= 0.).all()

@param('model_based', (False, True))
@param('distance_type', ('hyperbolic', 'hyperbolic_minkowski', 'dot', 'cosine', 'euclidean'))
def test_latent_rollout_distance_types(model_based, distance_type):
    from contrastive_rl_pytorch import LatentRolloutContrastiveRL, MeanConcBetaActor

    def has_grad(module):
        return any(p.grad is not None and p.grad.norm() > 0. for p in module.parameters())

    batch, horizon, wm_horizon = 8, 3, 4
    dim_state, dim_action, dim_hidden, dim_embed = 8, 2, 32, 16

    crl = LatentRolloutContrastiveRL(
        dim_state = dim_state,
        dim_action = dim_action,
        model_based = model_based,
        horizon = horizon,
        dim_hidden = dim_hidden,
        dim_embed = dim_embed,
        depth = 3,
        distance_type = distance_type,
        hyperbolic_curvature = 0.5,
        hyperbolic_depth = 1
    )
    actor = MeanConcBetaActor(crl.actor_input_dim, dim_action, dim_hidden = dim_hidden, depth = 2)

    states = torch.randn(batch, dim_state)
    goals = torch.randn(batch, dim_state)
    actions = torch.randn(batch, dim_action).clamp(-1., 1.)
    seq_states = torch.randn(batch, wm_horizon + 1, dim_state)
    seq_actions = torch.randn(batch, wm_horizon, dim_action).clamp(-1., 1.)

    # representation step updates critic (including hyperbolic heads when enabled)

    losses = crl.representation_loss(states, goals, seq_states, seq_actions, goals, past_action = actions)
    losses.total.backward()

    assert torch.isfinite(losses.total)
    assert torch.isfinite(losses.crl)

    is_hyperbolic = distance_type in ('hyperbolic', 'hyperbolic_minkowski')
    if is_hyperbolic:
        assert has_grad(crl.phi_hyp)
        assert has_grad(crl.psi_hyp)

    # actor step updates actor only and keeps hyperbolic critic heads frozen

    crl.zero_grad()
    actor.zero_grad()

    actor_out = crl.actor_loss(actor, states, goals)
    actor_out.loss.backward()

    assert torch.isfinite(actor_out.loss)
    assert has_grad(actor)

    if is_hyperbolic:
        assert not has_grad(crl.phi_hyp)


@param('curvature', (0.25, 0.5, 1.0))
def test_h_bisect_primitives_and_lorentz(curvature):
    from contrastive_rl_pytorch import (
        LorentzIsometry,
        hslerp,
        hyperboloid_expmap_0,
        hyperboloid_geodesic_dist,
        hyperboloid_logmap_0,
        hyperboloid_midpoint,
        hyperboloid_to_poincare
    )

    torch.manual_seed(0)
    dim = 8

    u = torch.randn(6, dim, dtype = torch.float64) * 1.5
    v = torch.randn(6, dim, dtype = torch.float64) * 1.5

    x = hyperboloid_expmap_0(u, curvature = curvature)
    y = hyperboloid_expmap_0(v, curvature = curvature)

    # logmap_0 is the exact inverse of expmap_0

    assert torch.allclose(hyperboloid_logmap_0(x, curvature = curvature), u, atol = 1e-9)

    # Poincare projection stays strictly inside the unit ball

    poinc = hyperboloid_to_poincare(x, curvature = curvature, unit_ball = True)
    assert poinc.shape == (6, dim)
    assert (poinc.norm(dim = -1) < 1.).all()

    # hslerp has constant geodesic speed and matches hyperboloid_midpoint at t = 0.5

    ts = torch.linspace(0., 1., 5, dtype = torch.float64)
    pts = hslerp(x[0], y[0], ts, curvature = curvature)
    assert pts.shape == (5, dim + 1)

    d_xy = hyperboloid_geodesic_dist(x[0], y[0], curvature = curvature, smoothened = False)
    d_xt = hyperboloid_geodesic_dist(x[0].unsqueeze(0).expand_as(pts), pts, curvature = curvature, smoothened = False)
    assert torch.allclose(d_xt, ts * d_xy, atol = 1e-8)

    mid = hyperboloid_midpoint(x[0], y[0], curvature = curvature)
    assert torch.allclose(mid, pts[2], atol = 1e-8)
    assert torch.allclose(hslerp(x[0], y[0], 0.5, curvature = curvature), mid, atol = 1e-8)

    # large-radius float32 stability (no cancellation or overflow)

    far_u = torch.randn(4, dim) * 14.
    far_x = hyperboloid_expmap_0(far_u, curvature = curvature)
    far_mid = hyperboloid_midpoint(far_x, far_x, curvature = curvature)
    assert torch.isfinite(far_mid).all()
    assert torch.allclose(far_mid, far_x, rtol = 1e-5, atol = 1e-5)

    huge_u = (torch.randn(4, dim) * 1e6).requires_grad_(True)
    huge_x = hyperboloid_expmap_0(huge_u, curvature = curvature)
    assert torch.isfinite(huge_x).all()
    huge_x.sum().backward()
    assert torch.isfinite(huge_u.grad).all()

    from contrastive_rl_pytorch.h_bisect import _hslerp_weights, _wrapped_normal_std

    for energy in ('geodesic', 'minkowski'):
        std = _wrapped_normal_std(torch.tensor(100.), 1., math.sqrt(curvature), energy, 1e-7)
        assert torch.isfinite(std)

    phi_large = torch.tensor([100.], requires_grad = True)
    wx, wy = _hslerp_weights(phi_large, torch.tensor([0.5]))
    (wx + wy).backward()
    assert torch.isfinite(wx) and torch.isfinite(wy) and torch.isfinite(phi_large.grad)

    # LorentzIsometry stays in SO^+(1, d) and preserves hyperbolic geodesic distances

    for mode in ('full', 'rotation', 'boost'):
        lorentz = LorentzIsometry(dim, mode = mode).double()
        with torch.no_grad():
            if lorentz.rot_param is not None:
                lorentz.rot_param.normal_(std = 0.3)
            if lorentz.boost_param is not None:
                lorentz.boost_param.normal_(std = 0.4)

        L = lorentz.matrix()
        J = torch.diag(torch.tensor([-1.] + [1.] * dim, dtype = torch.float64))
        assert torch.allclose(L.T @ J @ L, J, atol = 1e-10)
        assert L[0, 0] >= 1. - 1e-10

        d_orig = hyperboloid_geodesic_dist(x, y, curvature = curvature, smoothened = False)
        d_iso = hyperboloid_geodesic_dist(lorentz(x), lorentz(y), curvature = curvature, smoothened = False)
        assert torch.allclose(d_orig, d_iso, atol = 1e-9)


def test_h_bisect_plan_e2e():
    from contrastive_rl_pytorch import (
        HBisectPlan,
        HyperbolicMidpointNet,
        LorentzIsometry,
        h_bisect_plan,
        hyperboloid_expmap_0,
        hyperboloid_geodesic_dist
    )

    torch.manual_seed(0)
    dim, curvature = 8, 0.5

    pts = hyperboloid_expmap_0(torch.randn(16, dim) * 1.5, curvature = curvature)
    state_embed, goal_embed = pts[0], pts[1]

    # 1. closed-form H-Slerp (midpoint_fn = None), identical unpack interface to c_slerp_plan

    plan = h_bisect_plan(state_embed, goal_embed, curvature = curvature, num_waypoints = 3, alpha = 0.)
    assert isinstance(plan, HBisectPlan)
    waypoints, num_waypoints, selected_index, subgoal = plan
    assert num_waypoints == 3
    assert waypoints.shape == (4, dim + 1)
    assert selected_index is None and subgoal is None
    assert torch.allclose(waypoints[-1], goal_embed, atol = 1e-5)

    d_to_goal = hyperboloid_geodesic_dist(waypoints, goal_embed.unsqueeze(0).expand_as(waypoints), curvature = curvature, smoothened = False)
    assert torch.all(d_to_goal[1:] < d_to_goal[:-1])

    # 2. bank-free HyperbolicMidpointNet (1D & batched 2D, with belief cond)

    score_fn = lambda st, wps: -hyperboloid_geodesic_dist(st.unsqueeze(0).expand_as(wps), wps, curvature = curvature, smoothened = False)
    batched_score = lambda st, wps: -hyperboloid_geodesic_dist(st.unsqueeze(1).expand_as(wps), wps, curvature = curvature, smoothened = False)

    mid_net = HyperbolicMidpointNet(dim, dim_cond = 3, dim_hidden = 32, curvature = curvature)
    cond = torch.randn(5, 3)
    loss = mid_net.loss(pts[:5], pts[5:10], pts[10:15], cond = cond)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in mid_net.parameters())

    with torch.no_grad():
        mplan_1d = h_bisect_plan(
            state_embed,
            goal_embed,
            mid_net,
            cond = cond[0],
            curvature = curvature,
            num_waypoints = 3,
            threshold = -100.,
            score_fn = score_fn
        )
        assert mplan_1d.waypoints.shape == (4, dim + 1)
        assert mplan_1d.selected_index == 3
        assert torch.allclose(mplan_1d.subgoal, goal_embed, atol = 1e-5)

        mplan_2d = h_bisect_plan(
            pts[:5],
            pts[5:10],
            mid_net,
            cond = cond,
            curvature = curvature,
            num_waypoints = 3,
            alpha = 0.2,
            threshold = -2.,
            score_fn = batched_score
        )
        assert mplan_2d.waypoints.shape == (5, 4, dim + 1)
        assert mplan_2d.selected_index.shape == (5,)
        assert mplan_2d.subgoal.shape == (5, dim + 1)
        assert torch.isfinite(mplan_2d.subgoal).all()

        mplan_2d_shared_cond = h_bisect_plan(
            pts[:5],
            pts[5:10],
            mid_net,
            cond = cond[0],
            curvature = curvature,
            num_waypoints = 3,
            threshold = -2.,
            score_fn = batched_score
        )
        assert mplan_2d_shared_cond.waypoints.shape == (5, 4, dim + 1)
        assert torch.isfinite(mplan_2d_shared_cond.subgoal).all()

    # 3. Lorentz isometry SO^+(1, d) with closed-form HC-Slerp

    lorentz = LorentzIsometry(dim, mode = 'full')
    with torch.no_grad():
        lorentz.rot_param.normal_(std = 0.2)
        lorentz.boost_param.normal_(std = 0.2)

    bplan = h_bisect_plan(
        pts[:5],
        pts[5:10],
        lorentz = lorentz,
        curvature = curvature,
        num_waypoints = None,
        max_num_waypoints = 3,
        alpha = 0.2,
        threshold = -2.,
        score_fn = batched_score
    )
    assert bplan.waypoints.shape == (5, 4, dim + 1)
    assert bplan.selected_index.shape == (5,)
    assert bplan.subgoal.shape == (5, dim + 1)
    assert torch.isfinite(bplan.subgoal).all()

    zplan = h_bisect_plan(state_embed, goal_embed, mid_net, cond = cond[0], curvature = curvature, num_waypoints = 0, score_fn = score_fn)
    assert zplan.waypoints.shape == (1, dim + 1) and zplan.selected_index == 0


def test_lorentz_critic_and_world_model_planner_h_bisect():
    from contrastive_rl_pytorch import (
        ContrastiveLearning,
        ContrastiveWorldModel,
        HyperbolicMidpointNet,
        WorldModelPlanner
    )

    torch.manual_seed(0)
    dim_state, action_dim, dim_embed = 12, 4, 8

    state_encoder = nn.Sequential(nn.Linear(dim_state, 32), nn.SiLU(), nn.Linear(32, dim_embed))

    cl = ContrastiveLearning(
        use_hyperbolic = True,
        hyperbolic_curvature = 0.5,
        lorentz_dim = dim_embed
    )

    model = ContrastiveWorldModel(
        state_encoder,
        action_dim = action_dim,
        dim_embed = dim_embed,
        contrastive_learn = cl,
        discrete_action = True,
        dim_hidden = 32
    )

    state = torch.randn(8, dim_state)
    next_state = torch.randn(8, dim_state)
    goal = torch.randn(8, dim_state)
    action = torch.randint(0, action_dim, (8,))

    losses = model.losses(state, action, next_state, goal)
    losses['loss'].backward()
    assert cl.lorentz.rot_param.grad is not None
    assert cl.lorentz.boost_param.grad is not None

    mid_net = HyperbolicMidpointNet(dim_embed, dim_hidden = 32, curvature = 0.5).eval()

    planner = WorldModelPlanner(
        model,
        horizon = 2,
        num_samples = 16,
        num_elites = 4,
        num_iters = 2,
        discrete_action = True,
        num_actions = action_dim,
        use_h_bisect = True,
        h_bisect_kwargs = dict(num_waypoints = 3, threshold = -5.)
    )

    hb_plan = planner.plan(state[0], goal[0], midpoint_fn = mid_net)
    assert hb_plan.actions.shape == (2,)
    assert hb_plan.waypoints.shape == (4, dim_embed + 1)
    assert hb_plan.subgoal.shape == (dim_embed + 1,)
    assert torch.isfinite(hb_plan.score)

    # minkowski energy critic propagates energy to h_bisect_plan

    cl_mink = ContrastiveLearning(
        use_hyperbolic = True,
        hyperbolic_curvature = 0.5,
        hyperbolic_energy = 'minkowski',
        lorentz_dim = dim_embed
    )
    model_mink = ContrastiveWorldModel(
        state_encoder,
        action_dim = action_dim,
        dim_embed = dim_embed,
        contrastive_learn = cl_mink,
        discrete_action = True,
        dim_hidden = 32
    )
    planner_mink = WorldModelPlanner(
        model_mink,
        horizon = 2,
        num_samples = 16,
        num_elites = 4,
        num_iters = 2,
        discrete_action = True,
        num_actions = action_dim,
        use_h_bisect = True,
        h_bisect_kwargs = dict(max_num_waypoints = 3, alpha = 0.1, threshold = -5.)
    )
    mink_plan = planner_mink.plan(state[0], goal[0])
    assert mink_plan.actions.shape == (2,)
    assert torch.isfinite(mink_plan.score)


# Multi-Head Safe-CRL

@param('separate_heads', (False, True))
def test_multi_head_survival_predictor_and_targets(separate_heads):
    from contrastive_rl_pytorch import (
        SurvivalPredictor,
        TwinSurvivalPredictor,
        calc_multi_survival_targets,
        multi_survival_distance_penalty
    )

    batch, num_heads, dim_state, dim_action = 8, 4, 12, 2
    discounts = (0.65, 0.65, 0.72, 0.20)
    steps = torch.tensor([[1, 5, 2, 1]] * 4 + [[6, 6, 6, 6]] * 4)
    failed = torch.tensor([[True, False, True, True]] * 4 + [[False, False, False, False]] * 4)

    targets = calc_multi_survival_targets(steps, failed = failed, discounts = discounts, truncated = ~failed)
    assert targets.survival_mass.shape == (batch, num_heads)
    assert targets.survival_target.shape == (batch, num_heads)
    assert targets.survival_weight.shape == (batch, num_heads)
    assert targets.joint_survival_mass.shape == (batch,)
    # immediate failure on head 0 & 3 -> 0 survival mass; 2-step failure on head 2 -> 1 - 0.72^1 = 0.28
    assert torch.isclose(targets.survival_mass[0, 0], torch.tensor(0.), atol = 1e-6)
    assert torch.isclose(targets.survival_mass[0, 2], torch.tensor(1. - 0.72), atol = 1e-6)
    assert torch.isclose(targets.survival_mass[0, 3], torch.tensor(0.), atol = 1e-6)
    assert torch.allclose(targets.joint_survival_mass, targets.survival_mass.prod(dim = -1))

    # single SurvivalPredictor with num_heads = 4
    pred = SurvivalPredictor(dim_state + dim_action, dim_hidden = 32, depth = 2, num_heads = num_heads)
    sa = torch.randn(batch, dim_state + dim_action)
    assert pred(sa).shape == (batch, num_heads)
    assert pred.prob(sa).shape == (batch, num_heads)
    assert pred.joint_prob(sa).shape == (batch,)
    assert pred.min_head_prob(sa).shape == (batch,)

    # TwinSurvivalPredictor with num_heads = 4 (shared vs separate heads)
    twin = TwinSurvivalPredictor(
        dim_state,
        dim_action,
        num_heads = num_heads,
        dim_action_embed = 16,
        dim_hidden = 32,
        depth = 2,
        separate_heads = separate_heads
    )
    s, a = torch.randn(batch, dim_state), torch.randn(batch, dim_action).clamp(-1., 1.)
    p_min = twin.min_prob(s, a)
    assert p_min.shape == (batch, num_heads)
    assert (p_min >= 0.).all() and (p_min <= 1.).all()

    pen = twin.penalty(s, a, head_weights = (2.0, 1.0, 3.0, 4.0), head_tolerances = (0.92, 0.96, None, None))
    assert pen.shape == (batch,) and torch.isfinite(pen).all()

    # hinged tolerance should zero out penalty when prob >= tolerance
    hi_prob = torch.full((batch, num_heads), 0.99)
    pen_hi = multi_survival_distance_penalty(hi_prob, head_weights = (1., 1., 1., 1.), head_tolerances = (0.90, 0.90, 0.90, 0.90))
    assert torch.allclose(pen_hi, torch.zeros(batch), atol = 1e-5)

    loss = twin.loss(s, a, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert sum(p.grad.norm().item() for p in twin.parameters() if p.grad is not None) > 0.


@param('model_based', (False, True))
def test_latent_rollout_multi_head_survival_e2e(model_based):
    from contrastive_rl_pytorch import (
        LatentRolloutContrastiveRL,
        MeanConcBetaActor,
        calc_multi_survival_targets
    )

    batch, horizon, wm_horizon, num_heads = 8, 4, 3, 4
    dim_state, dim_action, dim_hidden, dim_embed = 10, 2, 32, 16
    discounts = (0.65, 0.65, 0.72, 0.20)

    crl = LatentRolloutContrastiveRL(
        dim_state = dim_state,
        dim_action = dim_action,
        model_based = model_based,
        horizon = horizon,
        dim_hidden = dim_hidden,
        dim_embed = dim_embed,
        depth = 3,
        predict_survival = True,
        num_survival_heads = num_heads,
        survival_head_weights = (1.0, 0.5, 2.0, 3.0),
        survival_head_tolerances = (0.92, 0.96, None, None)
    )
    actor = MeanConcBetaActor(crl.actor_input_dim, dim_action, dim_hidden = dim_hidden, depth = 2)

    s, g = torch.randn(batch, dim_state), torch.randn(batch, dim_state)
    a = torch.randn(batch, dim_action).clamp(-1., 1.)
    seq_s = torch.randn(batch, wm_horizon + 1, dim_state)
    seq_a = torch.randn(batch, wm_horizon, dim_action).clamp(-1., 1.)

    failed_0 = torch.randint(0, 2, (batch, num_heads)).bool()
    surv_0 = calc_multi_survival_targets(torch.randint(1, 12, (batch, num_heads)), failed = failed_0, discounts = discounts, state_level = model_based)
    failed_seq = torch.randint(0, 2, (batch, wm_horizon, num_heads)).bool()
    surv_seq = calc_multi_survival_targets(torch.randint(1, 12, (batch, wm_horizon, num_heads)), failed = failed_seq, discounts = discounts)

    losses = crl.representation_loss(
        s, g, seq_s, seq_a, g,
        past_action = a,
        survival_mass = surv_0.joint_survival_mass,
        survival_target = surv_0.survival_target,
        survival_weight = surv_0.survival_weight,
        seq_survival_mass = surv_seq.joint_survival_mass,
        seq_survival_target = surv_seq.survival_target,
        seq_survival_weight = surv_seq.survival_weight
    )
    losses.total.backward()
    assert torch.isfinite(losses.total) and torch.isfinite(losses.survival)
    assert sum(p.grad.norm().item() for p in crl.survival_head.parameters() if p.grad is not None) > 0.

    crl.zero_grad()
    actor.zero_grad()
    out = crl.actor_loss(actor, s, g)
    out.loss.backward()
    assert torch.isfinite(out.loss) and 0. <= out.survival_prob.item() <= 1.
    assert sum(p.grad.norm().item() for p in actor.parameters() if p.grad is not None) > 0.
    assert sum(p.grad.norm().item() for p in crl.survival_head.parameters() if p.grad is not None) == 0.


def test_actor_trainer_multi_head_survival():
    from contrastive_rl_pytorch import ActorTrainer, SurvivalPredictor

    dim_state, dim_action, dim_embed, num_heads = 6, 2, 16, 4
    encoder = nn.Sequential(nn.Linear(dim_state + dim_action, 32), nn.SiLU(), nn.Linear(32, dim_embed))
    goal_encoder = nn.Sequential(nn.Linear(dim_state, 32), nn.SiLU(), nn.Linear(32, dim_embed))
    actor = nn.Sequential(nn.Linear(dim_state * 2, 32), nn.SiLU(), nn.Linear(32, dim_action), nn.Tanh())
    survival_encoder = SurvivalPredictor(dim_state + dim_action, dim_hidden = 24, depth = 2, num_heads = num_heads)

    trainer = ActorTrainer(
        actor,
        encoder,
        goal_encoder,
        batch_size = 8,
        cpu = True,
        survival_encoder = survival_encoder,
        survival_head_weights = (1., 0.5, 2., 3.),
        survival_head_tolerances = (0.92, 0.96, None, None),
        num_action_candidates = 8
    )
    trajs = torch.randn(16, 10, dim_state)
    loss = trainer(trajs, 2, pbar = False)
    assert torch.isfinite(torch.tensor(loss))


@param('infonce_pos_weight', (0., 0.1, 1.))
@param('multi_temps', (None, (2.0, 10.0)))
def test_step_ceiling_aux_loss(infonce_pos_weight, multi_temps):
    from contrastive_rl_pytorch import (
        ContrastiveLearning,
        SigmoidContrastiveLearning,
        multi_temp_infonce_loss,
        step_ceiling_loss
    )

    # zero below ceiling, positive with grad above

    assert torch.isclose(step_ceiling_loss(torch.tensor([0.1, 0.5, 1.0]), step_cost = 1.0), torch.tensor(0.), atol = 1e-7)

    d_over = torch.tensor([0.5, 1.4], requires_grad = True)
    l_ceil = step_ceiling_loss(d_over, step_cost = torch.tensor([0.5, 1.0]), quad_weight = 100., lin_weight = 5.)
    l_ceil.backward()
    assert l_ceil.item() > 0. and d_over.grad[0].item() == 0. and d_over.grad[1].item() > 0.

    # multi-temp InfoNCE primitive matches F.cross_entropy at pos_weight = 1 and works for 0 / 0.1

    pts = torch.randn(16, 8, requires_grad = True)
    dist = torch.cdist(pts, pts)
    loss_mt = multi_temp_infonce_loss(dist, temps = (2.0, 10.0), weights = (0.16, 0.75), pos_weight = infonce_pos_weight)
    loss_mt.backward()
    assert torch.isfinite(loss_mt) and pts.grad.norm().item() > 0.

    if infonce_pos_weight == 1.:
        ref = 0.5 * (
            torch.nn.functional.cross_entropy(-dist.detach() / 2.0, torch.arange(16)) +
            torch.nn.functional.cross_entropy((-dist.detach() / 2.0).T, torch.arange(16))
        )
        got = multi_temp_infonce_loss(dist.detach(), temps = (2.0,), weights = (1.0,), pos_weight = 1.0)
        assert torch.allclose(got, ref, atol = 1e-5)

    # guards: metric distance required for triangle inequality, and pos_weight == 0 requires step_ceiling_aux_loss = True

    with pytest.raises(AssertionError, match = 'triangle inequality'):
        ContrastiveLearning(step_ceiling_aux_loss = True)

    with pytest.raises(AssertionError, match = 'triangle inequality'):
        SigmoidContrastiveLearning(step_ceiling_aux_loss = True)

    with pytest.raises(AssertionError, match = 'geodesic'):
        ContrastiveLearning(use_hyperbolic = True, hyperbolic_energy = 'minkowski', step_ceiling_aux_loss = True)

    with pytest.raises(AssertionError):
        ContrastiveLearning(use_hyperbolic = True, step_ceiling_aux_loss = False, infonce_pos_weight = 0.)

    # valid metric distances: hyperbolic geodesic & Euclidean (L2 / chord)

    for euc_l2 in (False, True):
        cl_euc = ContrastiveLearning(use_euclidean = True, l2norm_embed = euc_l2, step_ceiling_aux_loss = True)
        assert torch.isfinite(cl_euc(torch.randn(8, 8), torch.randn(8, 8), step_cost = 0.5))

    cl = ContrastiveLearning(
        use_hyperbolic = True,
        hyperbolic_curvature = 0.5,
        step_ceiling_aux_loss = True,
        infonce_pos_weight = infonce_pos_weight,
        multi_temps = multi_temps,
        multi_temp_weights = (0.16, 0.75) if exists(multi_temps) else None
    )

    # drop-in (embeds1, embeds2) as 1-step transitions

    a1 = torch.randn(12, 8, requires_grad = True)
    a2 = (a1.detach() + 0.6 * torch.randn(12, 8)).requires_grad_(True)
    loss_dropin = cl(a1, a2, step_cost = 0.25)
    loss_dropin.backward()
    assert torch.isfinite(loss_dropin) and a1.grad.norm().item() > 0. and a2.grad.norm().item() > 0.

    # separate contrastive batch + explicit 1-step transitions

    u1, u2 = torch.randn(12, 8, requires_grad = True), torch.randn(12, 8, requires_grad = True)
    t1 = torch.randn(16, 8, requires_grad = True)
    t2 = (t1.detach() + 0.6 * torch.randn(16, 8)).requires_grad_(True)
    loss_sep = cl(u1, u2, step_embeds1 = t1, step_embeds2 = t2, step_cost = 0.25)
    loss_sep.backward()
    assert torch.isfinite(loss_sep) and u1.grad.norm().item() > 0. and t1.grad.norm().item() > 0.
    assert cl(u1.detach(), u2.detach(), return_contrastive_score = True).shape == (12,)

    # SigmoidContrastiveLearning also supports step_ceiling_aux_loss

    scl = SigmoidContrastiveLearning(use_hyperbolic = True, step_ceiling_aux_loss = True)
    s1, s2 = torch.randn(8, 8, requires_grad = True), torch.randn(8, 8, requires_grad = True)
    loss_scl = scl(s1, s2, step_cost = 0.25)
    loss_scl.backward()
    assert torch.isfinite(loss_scl) and s1.grad.norm().item() > 0.


@param('cfg', (
    dict(l2norm_embed = False, use_euclidean = False, use_hyperbolic = False),
    dict(l2norm_embed = False, use_euclidean = True, use_hyperbolic = False),
    dict(l2norm_embed = False, use_euclidean = False, use_hyperbolic = True, hyperbolic_energy = 'geodesic'),
    dict(l2norm_embed = False, use_euclidean = False, use_hyperbolic = True, hyperbolic_energy = 'minkowski'),
))
def test_goal_anchored_bellman_step_ceiling(cfg):
    from contrastive_rl_pytorch import (
        ContrastiveLearning,
        ContrastiveRLTrainer,
        bellman_step_ceiling_loss
    )

    # bellman_step_ceiling_loss broadcasts 1D edge costs over (E, G) and (K, E, G)

    d_cur = torch.randn(4, 10, 6, requires_grad = True)
    d_nxt = torch.randn(4, 10, 6, requires_grad = True)
    cost = torch.full((10,), 0.25)
    l_b = bellman_step_ceiling_loss(d_cur, d_nxt, step_cost = cost)
    l_b.backward()
    assert torch.isfinite(l_b) and d_cur.grad.norm().item() > 0. and d_nxt.grad.norm().item() > 0.

    # guards: invalid mode, and pos_weight == 0 without goal_anchored on dot-product

    with pytest.raises(AssertionError, match = 'step_ceiling_mode'):
        ContrastiveLearning(use_hyperbolic = True, step_ceiling_aux_loss = True, step_ceiling_mode = 'invalid')

    with pytest.raises(AssertionError, match = 'goal_anchored'):
        ContrastiveLearning(
            l2norm_embed = False,
            step_ceiling_aux_loss = True,
            step_ceiling_mode = 'bellman',
            infonce_pos_weight = 0.
        )

    # goal-anchored asymmetric critic satisfies s(g, g) == 0 identically for every energy

    cl = ContrastiveLearning(
        step_ceiling_aux_loss = True,
        step_ceiling_mode = 'bellman',
        goal_anchored = True,
        infonce_pos_weight = 0.,
        multi_temps = (2.0, 10.0),
        multi_temp_weights = (0.16, 0.75),
        **cfg
    )

    phi_s = torch.randn(12, 8, requires_grad = True)
    phi_g = torch.randn(12, 8, requires_grad = True)
    psi_g = torch.randn(12, 8, requires_grad = True)

    self_scores = cl(phi_g.detach(), psi_g.detach(), return_contrastive_score = True, goal_anchor_embeds = phi_g.detach())
    assert torch.allclose(self_scores, torch.zeros_like(self_scores), atol = 1e-5)

    # exact formula check for bilinear: sim(s, g) = (phi(s) - phi(g))^T psi(g)

    if not cfg['use_euclidean'] and not cfg['use_hyperbolic']:
        pair_scores = cl(phi_s.detach(), psi_g.detach(), return_contrastive_score = True, goal_anchor_embeds = phi_g.detach())
        expected = ((phi_s.detach() - phi_g.detach()) * psi_g.detach()).sum(dim = -1) * cl.scale
        assert torch.allclose(pair_scores, expected, atol = 1e-5)

    # forward + backward with separate 1-step transitions and variable edge costs

    t_u = torch.randn(16, 8, requires_grad = True)
    t_v = torch.randn(16, 8, requires_grad = True)
    loss = cl(
        phi_s,
        psi_g,
        goal_anchor_embeds = phi_g,
        step_embeds1 = t_u,
        step_embeds2 = t_v,
        step_cost = torch.full((16,), 0.25)
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert all(t.grad.norm().item() > 0. for t in (phi_s, phi_g, psi_g, t_u, t_v))

    # end-to-end ContrastiveRLTrainer with asymmetric encoders

    enc_s = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 8))
    enc_g = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 8))
    trainer = ContrastiveRLTrainer(
        enc_s,
        future_encoder = enc_g,
        batch_size = 8,
        repetition_factor = 1,
        cpu = True,
        contrastive_learn = cl
    )
    trajs = torch.randn(16, 10, 6)
    loss_val = trainer(trajs, 2, pbar = False)
    assert torch.isfinite(torch.tensor(loss_val))


