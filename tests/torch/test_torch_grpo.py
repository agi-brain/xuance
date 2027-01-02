"""CPU tests for GRPO math, rollout collection, optimization, and persistence."""

import csv
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box, Dict, Discrete, MultiDiscrete
from torch import nn

from xuance import get_runner
from xuance.common import BaseCallback, DummyOnPolicyBuffer, get_arguments
from xuance.torch.agents import GRPO_Agent, PPO_Agent, REGISTRY_Agents
from xuance.torch.agents.policy_gradient.grpo_agent import _EpisodeTracker
from xuance.torch.learners import GRPO_Learner, REGISTRY_Learners
from xuance.torch.learners.policy_gradient.grpo_learner import _preserve_eval_mode
from xuance.torch.learners.policy_gradient.grpo_learner import (
    compute_group_advantages_from_returns as group_advantages,
)
from xuance.torch.learners.policy_gradient.grpo_learner import (
    compute_group_relative_advantages as rollout,
)
from xuance.torch.learners.policy_gradient.grpo_learner import (
    compute_schulman_k3_kl as k3,
)
from xuance.torch.rl_models import CategoricalActor, GaussianActor
from xuance.torch.rl_models.architectures import VanillaPolicyGradient
from xuance.torch.rl_models.modules import ActionOutput
from xuance.torch.utils import TensorOnPolicyBuffer


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def runners(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    opened = []

    def build(env_id="CartPole-v1", **kwargs):
        settings = {
            "device": "cpu",
            "dl_toolbox": "torch",
            "render": False,
            "parallels": 2,
            "horizon_size": 8,
            "n_epochs": 2,
            "n_minibatch": 2,
            "running_steps": 32,
            "eval_interval": 16,
            "test_episode": 1,
            "seed": 37,
            "env_seed": 37,
        }
        settings.update(kwargs)
        runner = get_runner(algo="grpo", env="classic_control", env_id=env_id, parser_args=Namespace(**settings))
        opened.append(runner)
        return runner

    yield build
    for runner in opened:
        if runner.envs is not None:
            runner._finalize()


def test_sequential_groups_population_std_and_partial_tail():
    values = np.array([1, 3, 5, 9, 11], dtype=np.float64)
    advantages, stats = group_advantages(values, 3, adv_eps=0.25)
    expected = np.array([-2, 0, 2]) / (np.sqrt(8 / 3) + 0.25)
    np.testing.assert_allclose(advantages, [*expected, -0.8, 0.8])
    assert advantages.dtype == np.float32
    np.testing.assert_array_equal(values, [1, 3, 5, 9, 11])
    assert stats["n_groups"] == 2
    assert stats["group_mean_return"] == 6.5
    assert stats["group_mean_std"] == pytest.approx((np.sqrt(8 / 3) + 1) / 2)


@pytest.mark.parametrize("normalize", [True, False])
def test_exact_zeros_and_empty_groups(normalize):
    adv, _ = group_advantages([0.1] * 3 + [9], 3, normalize, zero_std_tol=0)
    np.testing.assert_array_equal(adv, np.zeros(4))
    adv, _ = group_advantages([1, 3], 1, normalize)
    np.testing.assert_array_equal(adv, [0, 0])
    empty, stats = group_advantages([], 2, normalize)
    assert empty.size == stats["n_groups"] == 0
    assert np.isfinite(list(stats.values())).all()


def test_tolerance_epsilon_dr_grpo_and_clipping():
    x = [-2.0, 2.0, -4.0, 4.0]
    adv, _ = group_advantages(x, 2, zero_std_tol=4, adv_eps=1)
    np.testing.assert_allclose(adv, [0, 0, -0.8, 0.8])
    adv, _ = group_advantages(x, 2, False, zero_std_tol=10, adv_clip=3)
    np.testing.assert_array_equal(adv, [-2, 2, -3, 3])
    np.testing.assert_array_equal(group_advantages(x, 2, adv_clip=0.25)[0], [-0.25, 0.25] * 2)
    near = [1.0, 1.0 + 1e-10]
    np.testing.assert_array_equal(group_advantages(near, 2)[0], [0, 0])
    assert group_advantages(near, 2, False)[0][0] < 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("group_size", 0),
        ("group_size", -1),
        ("group_size", 2.5),
        ("adv_eps", 0),
        ("adv_eps", np.nan),
        ("zero_std_tol", -1),
        ("zero_std_tol", np.inf),
        ("adv_clip", 0),
        ("adv_clip", -1),
        ("adv_clip", np.nan),
    ],
)
def test_invalid_group_options(key, value):
    options = {"group_size": 2, key: value}
    with pytest.raises(ValueError, match=key):
        group_advantages([1], **options)
    with pytest.raises(ValueError, match=key):
        rollout([[1]], [[True]], **options)


@pytest.mark.parametrize("values", [1, [[1]], [np.nan], [np.inf], [-np.inf]])
def test_invalid_trajectory_returns(values):
    with pytest.raises(ValueError, match="returns"):
        group_advantages(values, 2)


@pytest.mark.parametrize(
    "rewards,dones",
    [
        ([1], [True]),
        ([[1]], [True]),
        ([[1]], [[True, False]]),
        ([], []),
        ([[]], [[]]),
        ([[np.inf]], [[False]]),
        ([[np.nan]], [[True]]),
    ],
)
def test_invalid_rollout_arrays(rewards, dones):
    with pytest.raises(ValueError, match="rewards"):
        rollout(rewards, dones)


@pytest.mark.parametrize(
    "key,value",
    [
        ("return_mode", "gae"),
        ("gamma", -0.1),
        ("gamma", 1.1),
        ("gamma", np.nan),
        ("initial_returns", [0, 1]),
        ("initial_returns", [np.inf]),
        ("initial_lengths", [[1]]),
        ("initial_lengths", [-1]),
        ("initial_lengths", [0.5]),
        ("initial_lengths", [np.nan]),
    ],
)
def test_invalid_rollout_options(key, value):
    with pytest.raises(ValueError, match=key):
        rollout([[0]], [[False]], **{key: value})


def test_episode_discount_group_order_and_no_reward_leakage():
    rewards = [[2, 4, 8, 6], [10, 2, 4, 2]]
    dones = [[False, True, True, False], [True, False, True, True]]
    adv, returns, stats = rollout(rewards, dones, group_size=2, gamma=0.5, std_normalize=False)
    # Completed segment totals follow environment order: [4, 8], [10, 4], [2].
    np.testing.assert_array_equal(returns, [[4, 4, 8, 6], [10, 4, 4, 2]])
    np.testing.assert_array_equal(adv, [[-2, -2, 2, 0], [3, -3, -3, 0]])
    assert adv.dtype == returns.dtype == np.float32
    assert stats["n_complete_episodes"] == 5
    assert stats["n_incomplete_segments"] == 1
    np.testing.assert_array_equal(stats["carry_returns"], [6, 0])
    np.testing.assert_array_equal(stats["carry_lengths"], [1, 0])
    assert stats["carry_lengths"].dtype == np.int64


@pytest.mark.parametrize("mode", ["episode", "rtg"])
@pytest.mark.parametrize("mask", [False, True])
def test_partial_tails_never_change_completed_groups(mode, mask):
    adv, returns, stats = rollout(
        [[1, 100], [3, 200]], [[1, 0], [1, 0]], return_mode=mode, std_normalize=False, mask_incomplete_episodes=mask
    )
    np.testing.assert_array_equal(adv[:, 0], [-1, 1])
    np.testing.assert_array_equal(adv[:, 1], [0, 0] if mask else [-50, 50])
    np.testing.assert_array_equal(returns[:, 1], [100, 200])
    np.testing.assert_array_equal(stats["carry_returns"], [100, 200])
    assert stats["n_groups"] == (1 if mask else 2)


@pytest.mark.parametrize("mode", ["episode", "rtg"])
def test_mask_falls_back_to_relative_signal_without_completions(mode):
    adv, _, stats = rollout([[1], [3]], [[0], [0]], return_mode=mode, mask_incomplete_episodes=True)
    np.testing.assert_allclose(adv, [[-1], [1]])
    assert stats["n_complete_episodes"] == 0
    assert stats["n_incomplete_segments"] == 2


@pytest.mark.parametrize("mode", ["episode", "rtg"])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_discounted_prefix_survives_multiple_rollouts_then_resets(mode, gamma):
    prior = np.array([1.0])
    lengths = np.array([1])
    _, _, tail = rollout(
        [[2, 3]], [[0, 0]], gamma=gamma, return_mode=mode, initial_returns=prior, initial_lengths=lengths
    )
    np.testing.assert_array_equal(prior, [1])
    np.testing.assert_array_equal(lengths, [1])
    assert tail["carry_returns"][0] == 1 + 2 * gamma + 3 * gamma**2
    assert tail["carry_lengths"][0] == 3
    _, returns, stats = rollout(
        [[4, 5, 6]],
        [[0, 1, 0]],
        gamma=gamma,
        return_mode=mode,
        initial_returns=tail["carry_returns"],
        initial_lengths=tail["carry_lengths"],
    )
    total = sum((i + 1) * gamma**i for i in range(5))
    expected = [total, total, 6] if mode == "episode" else [4 + 5 * gamma, 5, 6]
    np.testing.assert_array_equal(returns[0], expected)
    np.testing.assert_array_equal(stats["carry_returns"], [6])
    np.testing.assert_array_equal(stats["carry_lengths"], [1])


@pytest.mark.parametrize("normalize", [False, True])
def test_rtg_pools_steps_within_segment_groups(normalize):
    adv, returns, stats = rollout(
        [[1, 4, 10, 2, 8]], [[0, 1, 1, 0, 1]], gamma=0.5, group_size=2, return_mode="rtg", std_normalize=normalize
    )
    np.testing.assert_array_equal(returns[0], [3, 4, 10, 6, 8])
    first = np.array([3, 4, 10])
    centered = first - first.mean()
    expected = centered / (first.std() + 1e-8) if normalize else centered
    np.testing.assert_allclose(adv[0, :3], expected)
    np.testing.assert_array_equal(adv[0, 3:], [0, 0] if normalize else [-1, 1])
    assert stats["n_groups"] == 2
    clipped, _, _ = rollout(
        [[1, 4, 10]], [[0, 1, 1]], gamma=0.5, return_mode="rtg", std_normalize=normalize, adv_clip=0.1
    )
    np.testing.assert_allclose(clipped[0], [-0.1, -0.1, 0.1])


@pytest.mark.parametrize("done", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_single_rtg_segment_keeps_only_unstandardized_differences(done, normalize):
    adv, returns, stats = rollout(
        [[2, 8]], [[False, done]], gamma=0.5, group_size=1, return_mode="rtg", std_normalize=normalize
    )
    np.testing.assert_array_equal(returns, [[6, 8]])
    np.testing.assert_array_equal(adv, [[0, 0]] if normalize else [[-1, 1]])
    assert stats["group_mean_return"] == 7 and stats["group_mean_std"] == 1


def test_rtg_zero_variance_and_tolerance():
    adv, _, _ = rollout([[2, 2], [2, 2]], [[0, 1], [0, 1]], return_mode="rtg", gamma=0)
    np.testing.assert_array_equal(adv, np.zeros((2, 2)))
    adv, _, _ = rollout([[1], [2]], [[1], [1]], return_mode="rtg", zero_std_tol=1)
    np.testing.assert_array_equal(adv, [[0], [0]])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_k3_precision_clamp_sign_and_gradients(dtype):
    limit = 10 if dtype == torch.float16 else 20
    maximum = torch.finfo(dtype).max
    actual = torch.tensor([maximum, -maximum, 0, -1, 1, -1e4, 1e4, -limit], dtype=dtype, requires_grad=True)
    ref = torch.tensor([-maximum, maximum, 0, 0, 0, 1e4, -1e4, 0], dtype=dtype, requires_grad=True)
    result = k3(actual, ref)
    assert result.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert torch.isfinite(result).all() and (result >= 0).all()
    expected = torch.tensor([-limit, limit, 0, 1, -1, limit, -limit, limit], dtype=result.dtype)
    torch.testing.assert_close(result, expected.exp() - expected - 1)
    result.sum().backward()
    assert torch.isfinite(actual.grad).all()
    assert actual.grad[3] < 0 < actual.grad[4]
    assert ref.grad is None


def test_k3_small_policy_changes_do_not_round_to_zero():
    delta = torch.tensor([-1e-4, 1e-4])
    result = k3(torch.zeros_like(delta), delta)
    expected = delta.double().expm1() - delta.double()
    torch.testing.assert_close(result.double(), expected, atol=0, rtol=0.001)


def test_k3_mixed_precision():
    low = torch.tensor([-50.0], dtype=torch.float16)
    high = torch.zeros(1, dtype=torch.float64)
    assert k3(low, high).dtype == torch.float64
    assert k3(low, high).item() == pytest.approx(np.exp(10) - 11)
    assert k3(high, low).item() == pytest.approx(np.exp(-10) + 9)


def test_eval_mode_restores_mixed_subtrees_on_exception():
    model = nn.Sequential(nn.BatchNorm1d(3), nn.Dropout(), nn.Sequential(nn.Linear(3, 3)))
    model[-1].eval()
    flags = [m.training for m in model.modules()]
    x = torch.randn(5, 3)
    with pytest.raises(RuntimeError, match="intentional"), _preserve_eval_mode(model):
        assert not any(m.training for m in model.modules())
        torch.testing.assert_close(model(x), model(x))
        raise RuntimeError("intentional")
    assert [m.training for m in model.modules()] == flags
    assert model[0].num_batches_tracked.item() == 0


@pytest.mark.parametrize(
    "env,env_id,policy",
    [
        ("classic_control", "CartPole-v1", "Categorical_Actor"),
        ("classic_control", "Acrobot-v1", "Categorical_Actor"),
        ("classic_control", "Pendulum-v1", "Gaussian_Actor"),
        ("box2d", "LunarLander-v3", "Categorical_Actor"),
        ("mujoco", "Hopper-v5", "Gaussian_Actor"),
    ],
)
def test_yaml_and_registries(env, env_id, policy):
    config = get_arguments("grpo", env, env_id)
    assert config.env_id == env_id
    assert config.policy == policy and config.runner == "DRL"
    assert REGISTRY_Agents[config.agent] is GRPO_Agent
    assert REGISTRY_Learners[config.learner] is GRPO_Learner
    assert not config.use_gae and not config.use_advnorm
    assert config.group_size == config.parallels == 8
    assert config.adv_eps > 0 and config.std_normalize


@pytest.mark.parametrize("env_id,actor", [("CartPole-v1", CategoricalActor), ("Pendulum-v1", GaussianActor)])
@pytest.mark.parametrize("tensor_memory", [False, True])
def test_actor_only_and_action_contract(runners, env_id, actor, tensor_memory):
    agent = runners(env_id, use_tensor_memory=tensor_memory, kl_beta=0).agent
    assert isinstance(agent.model, VanillaPolicyGradient)
    assert isinstance(agent.model.actor, actor)
    assert all(name.startswith("actor.") for name, _ in agent.model.named_parameters())
    assert agent.learner.ref_model is None
    config = deepcopy(agent.config)
    config.learner = "PPO_Learner"
    config.activation_action = "tanh"  # PPO requires a named, parameter-free output activation.
    config.vf_coef = 0.5
    config.critic_hidden_size = config.actor_hidden_size
    ppo = PPO_Agent(config, observation_space=agent.observation_space, action_space=agent.action_space)
    try:
        assert sum(p.numel() for p in agent.model.parameters()) < sum(p.numel() for p in ppo.model.parameters())
    finally:
        ppo.finish()

    obs = agent.train_envs.buf_obs
    out = agent.get_actions(obs, return_logpi=True, return_dists=True)
    assert isinstance(out, ActionOutput) and torch.is_tensor(out.actions)
    assert out.actions.shape == (2,) + agent.action_space.shape
    assert out.values.shape == out.log_probs.shape == out.distributions.shape == (2,)
    assert torch.is_tensor(out.values) == torch.is_tensor(out.log_probs) == tensor_memory
    assert not out.actions.requires_grad
    np.testing.assert_array_equal(out.values, [0.0, 0.0])
    with torch.no_grad():
        expected = agent.model(obs).distributions.log_prob(out.actions)
    torch.testing.assert_close(torch.as_tensor(agent.get_aux_info(out)["old_logp"]), expected)
    deterministic = agent.get_actions(obs, deterministic=True)
    assert deterministic.log_probs is deterministic.distributions is None
    torch.testing.assert_close(deterministic.actions, agent.get_actions(obs, deterministic=True).actions)


@pytest.mark.parametrize(
    "name,value",
    [
        *(
            (key, value)
            for key in ("group_size", "horizon_size", "n_minibatch", "n_epochs")
            for value in (True, False, 2.0, 2.5, "2", None, 0, -1)
        ),
        ("return_mode", "value"),
        ("std_normalize", "False"),
        ("mask_incomplete_episodes", "False"),
        ("adv_eps", 0),
        ("adv_eps", None),
        ("adv_clip", -1),
        ("adv_clip", True),
        ("zero_std_tol", -1),
        ("zero_std_tol", False),
        ("gamma", np.nan),
        ("gamma", None),
    ],
)
def test_invalid_agent_config(name, value, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("xuance.torch.agents.base.agent.SummaryWriter", Mock())
    config = get_arguments("grpo", "classic_control", "CartPole-v1")
    setattr(config, name, value)
    with pytest.raises(ValueError, match=name):
        GRPO_Agent(config, observation_space=Box(-1, 1, (4,)), action_space=Discrete(2))


def test_initial_gaussian_variance_must_be_representable(runners):
    agent = runners("Pendulum-v1").agent
    for value in (np.nan, np.inf, -1e4, 1e4, True, "invalid"):
        agent.config.initial_log_std = value
        with pytest.raises(ValueError, match="initial_log_std"):
            agent._build_model()


def test_unsupported_action_space(runners):
    agent = runners().agent
    agent.action_space = MultiDiscrete([2, 2])
    with pytest.raises(NotImplementedError, match="Discrete and Box"):
        agent._build_model()
    for shape in ((), (2, 2)):
        agent.action_space = Box(-1, 1, shape)
        with pytest.raises(ValueError, match="Box"):
            agent._build_model()


@pytest.mark.parametrize(
    "name,value",
    [
        ("clip_range", 0),
        ("clip_range", np.inf),
        ("clip_range_high", -0.1),
        ("clip_range_high", np.nan),
        ("kl_beta", -1),
        ("kl_beta", True),
        ("kl_beta", np.inf),
        ("ent_coef", -1),
        ("ent_coef", np.nan),
        ("target_kl", 0),
        ("target_kl", np.inf),
        ("ref_update_interval", -1),
        ("ref_update_interval", 1.5),
        ("ref_update_interval", True),
    ],
)
def test_invalid_learner_config(name, value):
    config = get_arguments("grpo", "classic_control", "CartPole-v1")
    config.episode_length = 500
    setattr(config, name, value)
    with pytest.raises(ValueError, match=name):
        GRPO_Learner(config, nn.Linear(4, 2), BaseCallback())


@pytest.mark.parametrize(
    "key,invalid",
    [
        ("kl_beta", [-1, np.nan, np.inf, -np.inf, True, None]),
        ("ref_sync_count", [-1, -0.1, 1.5, np.inf, True, None]),
    ],
)
def test_invalid_restored_kl_state_is_rejected_before_mutation(runners, key, invalid):
    learner = runners().agent.learner
    learner.sync_ref_policy()
    reference = learner.ref_model
    for value in invalid:
        with pytest.raises(ValueError, match=key):
            learner.load_extra_state({key: value})
        assert learner.ref_model is reference and learner.ref_sync_count == 1 and learner.kl_beta == 0.01


def test_iteration_budget_with_short_and_uneven_rollouts(runners):
    agent = runners(running_steps=3, horizon_size=5, n_minibatch=3, use_linear_lr_decay=True).agent
    assert agent.learner.total_iters == agent.learner.scheduler.total_iters == 1
    agent.config.running_steps = 20
    assert agent.learner.estimate_total_iterations() == 2 * 2 * 4


def test_optional_defaults_and_disabled_reference(runners):
    config = deepcopy(runners().config)
    for name in (
        "group_size",
        "return_mode",
        "adv_clip",
        "adv_eps",
        "std_normalize",
        "mask_incomplete_episodes",
        "clip_range",
        "clip_range_high",
        "kl_beta",
        "ref_update_interval",
        "target_kl",
        "ent_coef",
    ):
        delattr(config, name)
    agent = GRPO_Agent(config, observation_space=Box(-1, 1, (4,)), action_space=Discrete(2))
    try:
        assert agent.group_size == 2 and agent.return_mode == "episode" and agent.std_normalize
        assert not agent.mask_incomplete_episodes and agent.adv_clip is None and agent.adv_eps == 1e-8
        learner = agent.learner
        assert learner.clip_range_low == learner.clip_range_high == 0.2
        assert learner.kl_beta == learner.ref_update_interval == 0
        assert learner.target_kl is learner.ref_model is learner.scheduler is None
        assert learner.ent_coef == 0.01
        learner.sync_ref_policy()
        assert learner.get_extra_state() == {"ref_sync_count": 0, "kl_beta": 0.0}
    finally:
        agent.finish()


def _samples(agent, ratios=(1.0, 1.0, 1.0, 1.0)):
    obs = torch.eye(4)
    actions = torch.tensor([0, 1, 0, 1])
    with torch.no_grad(), _preserve_eval_mode(agent.model):
        logp = agent.model(obs).distributions.log_prob(actions)
    return {
        "obs": obs,
        "actions": actions,
        "advantages": torch.tensor([1.0, -1.0, 1.0, -1.0]),
        "aux_batch": {"old_logp": logp - torch.tensor(ratios).log()},
    }


def test_clip_higher_objective_callbacks_and_rank_metrics(runners):
    agent = runners(clip_range=0.2, clip_range_high=0.5, kl_beta=0, ent_coef=0, use_grad_clip=False).agent
    learner = agent.learner
    learner.callback = Mock(wraps=BaseCallback())
    learner.callback.on_update_start.return_value = {"start": 1}
    learner.callback.on_update_end.return_value = {"end": 1}
    learner.distributed_training, learner.rank = True, 3
    ratios = [1.4, 0.6, 2.0, 1.25]
    info = learner.update(**_samples(agent, ratios))
    assert info["actor_loss/rank_3"] == pytest.approx(-(1.4 - 0.8 + 1.5 - 1.25) / 4)
    assert info["clip_ratio/rank_3"] == 0.5
    assert info["kl_loss/rank_3"] == 0.0
    assert info["approx_kl/rank_3"] == pytest.approx(np.mean(1 / np.array(ratios) + np.log(ratios) - 1))
    assert info["start"] == info["end"] == 1
    learner.callback.on_update_start.assert_called_once()
    learner.callback.on_update_end.assert_called_once()
    assert all(name.endswith("/rank_3") for name in info if name not in ("start", "end"))


def test_extreme_old_logp_and_kl_stop_reset(runners):
    agent = runners(target_kl=0.01).agent
    samples = _samples(agent)
    samples["aux_batch"]["old_logp"] = torch.tensor([-1000, 1000, -1000, 1000])
    info = agent.learner.update(**samples)
    assert np.isfinite(list(info.values())).all()
    assert info["clip_ratio"] == 1
    assert agent.learner.early_stop and agent.learner.last_approx_kl == info["approx_kl"]
    agent.learner.update(**_samples(agent))
    assert not agent.learner.early_stop


def test_early_stop_skips_remaining_batches_and_epochs(runners):
    agent = runners(n_epochs=4, n_minibatch=4, target_kl=0.001).agent
    agent.memory.size = agent.horizon_size
    agent.memory.auxiliary_infos["old_logp"].fill(-9)
    info = agent.train_epochs(4)
    assert info["early_stop_epoch"] == agent.learner.iterations == 1
    assert info["approx_kl"] > 0.001


def _assert_frozen(learner):
    assert not any(module.training for module in learner.ref_model.modules())
    assert all(not p.requires_grad and p.grad is None for p in learner.ref_model.parameters())
    optimized = {id(p) for group in learner.optimizer.param_groups for p in group["params"]}
    assert not any(id(p) in optimized for p in learner.ref_model.parameters())


def test_reference_kl_sync_and_linear_schedule(runners):
    agent = runners(ref_update_interval=2, use_linear_lr_decay=True, end_factor_lr_decay=0.5).agent
    learner = agent.learner
    _assert_frozen(learner)
    assert isinstance(learner.optimizer, torch.optim.Adam) and learner.optimizer.defaults["eps"] == 1e-5
    assert isinstance(learner.scheduler, torch.optim.lr_scheduler.LinearLR)
    initial = learner.get_extra_state()["ref_policy_state_dict"]
    first = learner.update(**_samples(agent))
    assert first["kl_loss"] == 0 and first["learning_rate"] < agent.config.learning_rate
    assert learner.ref_sync_count == 0
    torch.testing.assert_close(learner.ref_model.state_dict(), initial)
    second = learner.update(**_samples(agent))
    assert second["kl_loss"] > 0 and learner.ref_sync_count == 1
    torch.testing.assert_close(learner.ref_model.state_dict(), agent.model.state_dict())
    assert any(not torch.equal(initial[k], v) for k, v in agent.model.state_dict().items())
    learner.ref_model.train().requires_grad_(True)
    learner.sync_ref_policy()
    _assert_frozen(learner)
    assert learner.ref_sync_count == 2


def test_reference_gradient_without_policy_or_entropy_signal(runners):
    agent = runners(kl_beta=0.5, ent_coef=0.0).agent
    learner = agent.learner
    with torch.no_grad():
        agent.model.actor.actor_head.logits[-1].bias[0] += 1
    batch = _samples(agent)
    batch["advantages"].zero_()
    before = deepcopy(agent.model.state_dict())
    reference = deepcopy(learner.ref_model.state_dict())
    info = learner.update(**batch)
    assert info["actor_loss"] == 0 and info["kl_loss"] > 0
    assert any(not torch.equal(before[k], v) for k, v in agent.model.state_dict().items())
    torch.testing.assert_close(reference, learner.ref_model.state_dict())
    _assert_frozen(learner)


def test_load_reference_after_categorical_update_and_disable_again(runners):
    learner = runners().agent.learner
    agent = runners(kl_beta=0).agent
    agent.learner.update(**_samples(agent))
    disabled = agent.learner.get_extra_state()
    agent.learner.load_extra_state(learner.get_extra_state())
    _assert_frozen(agent.learner)
    assert agent.learner.update(**_samples(agent))["kl_loss"] > 0
    agent.learner.load_extra_state(disabled)
    assert agent.learner.ref_model is None and agent.learner.kl_beta == 0


def test_eval_collection_and_update_preserve_batchnorm_and_dropout(runners):
    agent = runners().agent
    head = agent.model.actor.actor_head
    head.logits = nn.Sequential(nn.BatchNorm1d(64), nn.Dropout(0.5), head.logits)
    agent.model.train()
    head.logits[-1].eval()
    callback = Mock(wraps=BaseCallback())
    learner = agent.learner = GRPO_Learner(agent.config, agent.model, callback)
    ref = learner.ref_model
    ref.actor.actor_head.logits[:2].train()
    modules = [m for model in (agent.model, ref) for m in model.modules()]
    flags = [m.training for m in modules]
    buffers = [(buf, buf.clone()) for model in (agent.model, ref) for buf in model.buffers()]

    def check_state():
        assert [m.training for m in modules] == flags
        for buf, saved in buffers:
            torch.testing.assert_close(buf, saved, rtol=0, atol=0)

    obs = torch.eye(4)
    out = agent.get_actions(obs, return_logpi=True)
    check_state()
    samples = {"obs": obs, "actions": out.actions, "advantages": torch.arange(4), "aux_batch": agent.get_aux_info(out)}
    info = learner.update(**samples)
    assert info["approx_kl"] == info["kl_loss"] == 0
    captured = callback.on_update_end.call_args.kwargs
    assert torch.equal(captured["log_prob"], torch.as_tensor(out.log_probs))
    assert torch.equal(captured["ratio"], torch.ones(4))
    assert all(p.grad is None for p in ref.parameters())
    check_state()
    assert agent.test(1, test_envs=_VectorEnv("numpy", False)) == [11]
    check_state()

    def fail(model, inputs):
        assert not model.training
        raise RuntimeError("forward failed")

    for model, call in (
        (agent.model, lambda: agent.get_actions(obs)),
        (agent.model, lambda: agent.test(1, test_envs=_VectorEnv("numpy", False))),
        (agent.model, lambda: learner.update(**samples)),
        (ref, lambda: learner.update(**samples)),
    ):
        with (
            model.actor.actor_head.logits[1].register_forward_pre_hook(fail),
            pytest.raises(RuntimeError, match="forward failed"),
        ):
            call()
        check_state()
        assert learner.iterations == 1


@pytest.mark.parametrize("tensor_memory", [False, True])
def test_finalization_preserves_dr_grpo_minibatches_and_carry(runners, tensor_memory):
    agent = runners(
        use_tensor_memory=tensor_memory,
        gamma=0.5,
        horizon_size=2,
        n_minibatch=12,
        use_gae=True,
        use_advnorm=True,
        std_normalize=False,
    ).agent
    memory = agent.memory
    assert agent.batch_size == 1
    assert isinstance(memory, TensorOnPolicyBuffer if tensor_memory else DummyOnPolicyBuffer)
    assert not memory.use_gae and not memory.use_advnorm
    memory.size = 2
    memory.rewards[:] = torch.tensor([[2, 4], [4, 8]]) if tensor_memory else [[2, 4], [4, 8]]
    stats = agent._finalize_rollout_advantages()
    assert stats == {
        "group_mean_return": 6.0,
        "group_mean_std": 2.0,
        "n_complete_episodes": 0,
        "n_incomplete_segments": 2,
    }
    np.testing.assert_array_equal(memory.returns, [[4, 4], [8, 8]])
    np.testing.assert_array_equal(memory.sample(np.array([0]))["advantages"], [-2])
    np.testing.assert_array_equal(memory.sample(np.array([2]))["advantages"], [2])
    memory.dones[:] = True
    agent._finalize_rollout_advantages()
    np.testing.assert_array_equal(memory.returns, [[4.5, 4], [9, 8]])
    np.testing.assert_array_equal(agent._carry_lengths, [0, 0])
    memory.rewards[:] = 1
    agent._finalize_rollout_advantages()
    np.testing.assert_array_equal(memory.sample(np.arange(4))["advantages"], np.zeros(4))


def test_minibatches_cover_indices_once_per_epoch(runners, monkeypatch):
    agent = runners(horizon_size=5, n_minibatch=3).agent
    seen = []
    monkeypatch.setattr(agent.memory, "sample", lambda indices: {"indices": indices.copy()})

    def collect(indices):
        seen.append(indices)
        return {}

    monkeypatch.setattr(agent.learner, "update", collect)
    agent.train_epochs(2)
    assert [len(batch) for batch in seen] == [3, 3, 3, 1] * 2
    first, second = np.concatenate(seen).reshape(2, -1)
    for order in (first, second):
        np.testing.assert_array_equal(np.sort(order), np.arange(10))
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("tensor_memory", [False, True])
def test_rollout_samples_keep_every_field_aligned(runners, tensor_memory):
    agent = runners(
        use_tensor_memory=tensor_memory, horizon_size=3, gamma=1, group_size=2, std_normalize=False, use_obsnorm=False
    ).agent
    memory = agent.memory
    agent.train_envs = _VectorEnv("numpy", False)
    agent.train_envs.buf_obs[1] = 10
    collected = []

    def step(actions):
        collected.append(actions.copy())
        obs = agent.train_envs.buf_obs
        obs[:] = np.array([0, 10])[:, None] + (7 if len(collected) == 2 else 1)
        done = np.full(2, len(collected) == 2)
        return obs, np.array([1, 3]), done, np.zeros_like(done), {}

    agent.train_envs.step = step

    def check_batch(n_epochs):
        order = np.array([5, 0, 3, 2, 1, 4])
        samples = memory.sample(order)
        expected_obs = np.repeat(np.array([0, 1, 7, 10, 11, 17], np.float32)[:, None], 4, axis=1)
        expected_actions = np.stack(collected, axis=1).reshape(-1)
        with torch.no_grad():
            logp = agent.model(expected_obs).distributions.log_prob(torch.as_tensor(expected_actions))
        np.testing.assert_array_equal(samples["obs"], expected_obs[order])
        np.testing.assert_array_equal(samples["actions"], expected_actions[order])
        np.testing.assert_allclose(samples["aux_batch"]["old_logp"], logp[order], atol=1e-6)
        np.testing.assert_array_equal(samples["returns"], np.array([2, 2, 1, 6, 6, 3])[order])
        np.testing.assert_array_equal(samples["advantages"], np.array([-2, -2, -1, 2, 2, 1])[order])
        return {}

    agent.train_epochs = Mock(side_effect=check_batch)
    agent.train(3)
    agent.train_epochs.assert_called_once()


class _VectorEnv:
    """Two workers finish simultaneously via different done flags every other step."""

    num_envs = 2
    max_episode_steps = 2

    def __init__(self, backend, list_infos):
        self.data_backend = backend
        self.list_infos = list_infos
        self.array = torch.as_tensor if backend == "torch" else np.asarray
        self.closed = False
        self.reset()

    def reset(self):
        self.buf_obs = self.array(np.zeros((2, 4), dtype=np.float32))
        self.t = 0
        return self.buf_obs, [{}, {}]

    def step(self, actions):
        assert torch.is_tensor(actions) == (self.data_backend == "torch")
        if self.t and self.t % 2 == 0:
            np.testing.assert_array_equal(self.buf_obs, np.full((2, 4), 7))
        self.t += 1
        done = self.t % 2 == 0
        self.buf_obs[:] = -1 if done else 1
        if self.list_infos:
            infos = [{}, {}]
            if done:
                # One worker reports its own totals. The other needs local counters.
                infos = [
                    {"reset_obs": np.full(4, 7), "episode_score": 11, "episode_step": 2},
                    {"reset_obs": np.full(4, 7)},
                ]
        else:
            infos = {"envs_info": [{}, {}]}
            if done:
                self.buf_obs[:] = 7
                infos.update(
                    final_indices=self.array([0, 1]),
                    episode_rewards=self.array([11.0, 6.0]),
                    episode_steps=self.array([2, 2]),
                    final_obs=self.array(np.full((2, 4), -1)),
                )
        return (
            self.buf_obs,
            self.array(np.array([1.0, 3.0], dtype=np.float32)),
            self.array([done, False]),
            self.array([False, done]),
            infos,
        )

    def close(self):
        self.closed = True


def test_missing_dict_statistics_fall_back_independently_and_reset_only_done_workers():
    tracker = _EpisodeTracker(2)

    def step(done, **infos):
        return tracker.update(None, None, torch.tensor([1.0, 3.0]), torch.tensor(done), infos)

    assert step([0, 0]) == []
    assert step([0, 1], final_indices=[1], episode_steps=[0, 9]) == [(1, 9, 6.0)]
    assert step([1, 0], episode_rewards=[11, 0]) == [(0, 3, 11.0)]
    assert step([1, 1]) == [(0, 1, 1.0), (1, 2, 6.0)]
    np.testing.assert_array_equal(tracker.steps, [0, 0])
    np.testing.assert_array_equal(tracker.scores, [0, 0])
    assert step([0, 1], final_indices=[1], episode_steps=None, episode_rewards=[7.0]) == [(1, 1, 7.0)]
    assert step([1, 1], final_indices=[1, 0]) == [(1, 1, 3.0), (0, 2, 2.0)]


def test_worker_reset_updates_separate_nested_observation_buffers():
    tracker = _EpisodeTracker(2)
    obs = {"vec": {"x": torch.zeros(2, 3)}}
    envs = Namespace(buf_obs=deepcopy(obs))
    reset = {"vec": {"x": np.full(3, 5.0)}}
    assert tracker.update(envs, obs, [1, 2], [False, True], [{}, {"reset_obs": reset}]) == [(1, 1, 2)]
    for batch in (obs, envs.buf_obs):
        torch.testing.assert_close(batch["vec"]["x"], torch.tensor([[0.0] * 3, [5.0] * 3]))


@pytest.mark.parametrize("tensor_memory", [False, True])
@pytest.mark.parametrize("dict_obs", [False, True])
def test_singleton_normalized_rollouts_vector_actions_and_strided_obs(runners, tensor_memory, dict_obs):
    config = deepcopy(
        runners(
            "Pendulum-v1",
            parallels=2,
            horizon_size=1,
            n_minibatch=5,
            n_epochs=1,
            running_steps=3,
            use_obsnorm=True,
            use_rewnorm=True,
            use_tensor_memory=tensor_memory,
        ).config
    )
    del config.activation_action
    config.initial_log_std = None
    vector = np.arange(4, dtype=np.float32)[None, ::-1]
    space = Dict({"x": Dict({"v": Box(-5, 5, (4,))}), "y": Discrete(2)}) if dict_obs else Box(-5, 5, (4,))
    obs = {"y": np.array([1]), "x": {"v": vector}} if dict_obs else vector
    envs = Namespace(
        num_envs=1,
        max_episode_steps=1,
        observation_space=space,
        action_space=Box(-1, 1, (4,)),
        buf_obs=obs,
        reset=lambda: (obs, {}),
    )

    def step(actions):
        assert actions.shape == (1, 4)
        actions[:] = 100  # Mutating an environment input must not change the stored action.
        return obs, np.array([[2.0]]), np.array([[True]]), np.array([[False]]), {}

    envs.step = step
    agent = GRPO_Agent(config, envs=envs)
    try:
        torch.testing.assert_close(agent.model.actor.actor_head.log_std, -torch.ones(4))
        assert agent.get_actions(obs).actions.shape == (1, 4)
        stats = agent.train(2)
        assert agent.learner.total_iters == 3
        assert agent.batch_size == 1 and agent.learner.iterations == agent.current_step == 2
        assert stats["approx_kl"] == 0 and np.isfinite(list(stats.values())).all()
        assert stats["Train-Episode-Rewards/rank_0"] == 2
        assert agent.memory.actions.shape == (1, 1, 4) and (agent.memory.actions != 100).all()
        assert agent.memory.auxiliary_infos["old_logp"].shape == (1, 1)
        np.testing.assert_array_equal(agent.memory.advantages, [[0]])
        np.testing.assert_array_equal(agent.memory.rewards, [[config.rewnorm_range]])
        expected = [3, 2, 1, 0, 0, 1] if dict_obs else [3, 2, 1, 0]
        np.testing.assert_allclose(agent.obs_rms.mean, expected, rtol=1e-4)
        assert agent.test(1, test_envs=envs, close_envs=False) == [2]
        np.testing.assert_array_equal(vector, [[3, 2, 1, 0]])
    finally:
        agent.finish()


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("tensor_memory", [False, True])
@pytest.mark.parametrize("list_infos", [True, False])
def test_vector_backends_reset_scoring_and_callbacks(runners, backend, tensor_memory, list_infos):
    agent = runners(
        use_tensor_memory=tensor_memory, horizon_size=4, use_obsnorm=False, gamma=1.0, n_epochs=1, n_minibatch=1
    ).agent
    envs = _VectorEnv(backend, list_infos)
    agent.train_envs = envs
    agent.callback = Mock(wraps=BaseCallback())
    agent.train(1)
    assert agent.memory.size == 1 and agent.learner.iterations == 0
    stats = agent.train(3)
    assert agent.memory.size == 0 and agent.learner.iterations == 1
    assert agent.current_step == 8
    np.testing.assert_array_equal(agent.current_episode, [2, 2])
    assert stats["Train-Episode-Rewards/rank_0"] == 8.5
    assert stats["Episode-Steps/rank_0"] == 2
    assert stats["n_complete_episodes"] == 4
    assert stats["n_incomplete_segments"] == 0
    assert stats["approx_kl"] == pytest.approx(0, abs=1e-6)
    np.testing.assert_array_equal(agent.memory.observations[0, :, 0], [0, 1, 7, 1])
    np.testing.assert_array_equal(agent.memory.returns, [[2] * 4, [6] * 4])
    np.testing.assert_array_equal(agent.memory.final_values, np.zeros((2, 4)))
    np.testing.assert_array_equal(envs.buf_obs, np.full((2, 4), 7))
    assert agent.callback.on_train_episode_info.call_count == 4
    assert agent.callback.on_train_step.call_count == agent.callback.on_train_step_end.call_count == 4
    agent.callback.on_train_epochs_end.assert_called_once()

    agent.use_obsnorm = True
    agent.model.actor.actor_head.eval()
    before = [m.training for m in agent.model.modules()]
    rms = [deepcopy(getattr(agent.obs_rms, field)) for field in ("count", "mean", "var")]

    def check_eval(**kwargs):
        assert not any(m.training for m in kwargs["model"].modules())

    agent.callback.on_test_step.side_effect = check_eval
    agent.log_infos = Mock()
    assert agent.test(3, test_envs=envs, close_envs=False) == [11, 6, 11]
    assert not envs.closed
    metrics = agent.log_infos.call_args.args[0]
    assert metrics["Test-Episode-Rewards/Mean-Score"] == pytest.approx(28 / 3)
    assert agent.callback.on_test_step.call_count == 4
    assert agent.callback.on_test_end.call_args.kwargs["current_episode"] == 3
    assert agent.test(1, deterministic_policy=False, test_envs=envs) == [11]
    assert envs.closed
    assert before == [m.training for m in agent.model.modules()]
    for saved, name in zip(rms, ("count", "mean", "var")):
        np.testing.assert_array_equal(saved, getattr(agent.obs_rms, name))


def test_evaluation_cleanup_on_error_and_zero_episodes(runners):
    agent = runners().agent
    with pytest.raises(ValueError, match="test_envs"):
        agent.test(1)
    envs = _VectorEnv("numpy", False)
    for count in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="test_episodes"):
            agent.test(count, test_envs=envs, close_envs=False)
    assert not envs.closed and envs.t == 0
    envs.step = Mock(side_effect=RuntimeError("step failed"))
    with pytest.raises(RuntimeError, match="step failed"):
        agent.test(1, test_envs=envs)
    assert envs.closed and agent.model.training


def test_subprocess_resume_with_in_progress_episode_and_rollout(runners, tmp_path):
    agent = runners(vectorize="SubprocVecEnv", parallels=1, horizon_size=4, gamma=1).agent
    agent.train(3)
    assert agent.memory.size == 3
    checkpoint = agent.save_checkpoint(str(tmp_path / "partial.pt"))
    restored = runners(parallels=1, horizon_size=4, gamma=1, use_tensor_memory=True).agent
    # Continue with the original subprocess, whose environment state matches the checkpoint.
    restored.train_envs = agent.train_envs
    restored.load_checkpoint(checkpoint)
    assert restored.memory.size == restored.memory.ptr == 3
    for name, values in agent._rollout_fields().items():
        np.testing.assert_array_equal(restored._rollout_fields()[name][:, :3], values[:, :3])
    restored.train(1)
    assert restored.learner.iterations == 4 and restored.current_step == 4
    np.testing.assert_array_equal(restored._carry_returns, [4])
    np.testing.assert_array_equal(restored._carry_lengths, [4])
    np.testing.assert_array_equal(restored._episodes.steps, [4])
    np.testing.assert_array_equal(restored._episodes.scores, [4])
    restored._load_agent_state({"carry_lengths": [2]})
    np.testing.assert_array_equal(restored._episodes.steps, [0])
    np.testing.assert_array_equal(restored._episodes.scores, [0])


@pytest.mark.parametrize("kl_beta", [0.0, 0.01])
@pytest.mark.parametrize("tensor_memory", [True, False])
def test_model_and_checkpoint_roundtrips(runners, tmp_path, tensor_memory, kl_beta):
    agent = runners(
        "Pendulum-v1",
        use_tensor_memory=tensor_memory,
        kl_beta=kl_beta,
        ref_update_interval=3,
        use_linear_lr_decay=True,
        end_factor_lr_decay=0.5,
    ).agent
    agent.train(8)
    assert agent.learner.iterations == 4 and agent.learner.ref_sync_count == int(kl_beta > 0)
    assert np.all(agent._carry_lengths == 8)
    policy = deepcopy(agent.model.state_dict())
    ref = deepcopy(agent.learner.ref_model.state_dict()) if kl_beta else None
    if kl_beta:
        assert any(not torch.equal(policy[k], ref[k]) for k in ref)
    agent.save_model("actor", model_path=str(tmp_path))
    state = torch.load(tmp_path / "actor.pth", map_location="cpu", weights_only=True)
    torch.testing.assert_close(state["extra_state"], agent.learner.get_extra_state())
    assert ("ref_policy_state_dict" in state["extra_state"]) == bool(kl_beta)
    checkpoint = agent.save_checkpoint(str(tmp_path / "resume.pt"), extra_state={"epoch": 1})

    restored = runners(
        "Pendulum-v1",
        use_tensor_memory=tensor_memory,
        kl_beta=0 if kl_beta else 0.1,
        use_linear_lr_decay=True,
        end_factor_lr_decay=0.5,
    ).agent

    def check_learner_and_normalizer():
        torch.testing.assert_close(restored.model.state_dict(), policy)
        assert restored.learner.kl_beta == kl_beta
        assert restored.learner.ref_sync_count == agent.learner.ref_sync_count
        if kl_beta:
            torch.testing.assert_close(restored.learner.ref_model.state_dict(), ref)
            _assert_frozen(restored.learner)
        else:
            assert restored.learner.ref_model is None
        assert restored.learner.iterations == 4
        torch.testing.assert_close(restored.learner.optimizer.state_dict(), agent.learner.optimizer.state_dict())
        assert restored.learner.scheduler.state_dict() == agent.learner.scheduler.state_dict()
        for name in ("count", "mean", "var"):
            np.testing.assert_array_equal(getattr(restored.obs_rms, name), getattr(agent.obs_rms, name))

    restored.train(16)  # Load with a cached distribution from a gradient update.
    restored.load_model(str(tmp_path), model="actor")
    check_learner_and_normalizer()
    restored.learner.sync_ref_policy()
    restored.train(9)
    assert restored.memory.size == 1
    assert restored.load_checkpoint(checkpoint) == {"epoch": 1}
    check_learner_and_normalizer()
    assert restored.memory.size == 0
    assert restored.current_step == agent.current_step
    np.testing.assert_array_equal(restored.current_episode, agent.current_episode)
    np.testing.assert_array_equal(restored.returns, agent.returns)
    np.testing.assert_array_equal(restored._carry_returns, agent._carry_returns)
    np.testing.assert_array_equal(restored._carry_lengths, agent._carry_lengths)
    np.testing.assert_array_equal(restored._episodes.steps, agent._episodes.steps)
    np.testing.assert_array_equal(restored._episodes.scores, agent._episodes.scores)


@pytest.mark.parametrize("env_id", ["CartPole-v1", "Pendulum-v1"])
def test_seed_reproducibility(runners, env_id):
    def run(seed):
        agent = runners(env_id, seed=seed, env_seed=seed).agent
        info = agent.train(16)
        return agent.memory.actions.copy(), agent.model.state_dict(), info

    first, second = run(23), run(23)
    np.testing.assert_array_equal(first[0], second[0])
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)
    assert first[2] == second[2]
    assert not np.array_equal(first[0], run(24)[0])


@pytest.mark.parametrize("env_id", ["CartPole-v1", "Pendulum-v1"])
@pytest.mark.parametrize("tensor_memory", [False, True])
def test_runner_train_test_benchmark(runners, env_id, tensor_memory, tmp_path):
    def build():
        return runners(env_id, use_tensor_memory=tensor_memory)

    train = build()
    train.run(mode="train")
    assert train.agent.learner.iterations == 8
    model_dir = Path(train.agent.model_dir_save)
    assert (model_dir / "final_train_model.pth").is_file()
    test = build()
    test.agent.callback = Mock(wraps=BaseCallback())
    test.run(
        mode="test", render=False, model_path=str(model_dir), model_name="final_train_model", test_episodes=1, n_envs=2
    )
    scores = test.agent.callback.on_test_end.call_args.kwargs["scores"]
    assert len(scores) == 1 and np.isfinite(scores[0])
    benchmark = build()
    benchmark.run(mode="benchmark", benchmark_result_path=str(tmp_path / "evaluation"))
    with (tmp_path / "evaluation" / "test_scores.csv").open(newline="") as file:
        header, *rows = csv.reader(file)
    assert header == ["step", "return_episode_0"]
    assert [int(row[0]) for row in rows] == [0, 16, 32]
    assert all(len(row) == 2 and np.isfinite(float(row[1])) for row in rows)
    assert benchmark.agent.learner.iterations == 8
