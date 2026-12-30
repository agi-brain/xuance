import os
import tempfile
import unittest
from argparse import Namespace

import gymnasium as gym
import numpy as np
import torch

from xuance import get_runner
from xuance.common import get_arguments
from xuance.torch.agents import REGISTRY_Agents, TQC_Agent
from xuance.torch.learners import REGISTRY_Learners, TQC_Learner
from xuance.torch.learners.policy_gradient.tqc_learner import quantile_huber_loss


def _make_tqc_config(
    tmpdir: str,
    n_critics: int = 3,
    n_quantiles: int = 5,
    top_quantiles_to_drop_per_net: int = 1,
    use_automatic_entropy_tuning: bool = True,
    alpha: float = 0.2,
    representation: str = "Basic_MLP",
) -> Namespace:
    return Namespace(
        agent="TQC",
        dl_toolbox="torch",
        device="cpu",
        distributed_training=False,
        seed=1,
        env_name="Classic Control",
        env_id="Pendulum-v1",
        env_seed=1,
        vectorize="DummyVecEnv",
        representation=representation,
        policy="Gaussian_TQC",
        learner="TQC_Learner",
        runner="DRL",
        representation_hidden_size=[32] if representation == "Basic_MLP" else None,
        actor_hidden_size=[32, 32] if representation == "Basic_Identical" else [32],
        critic_hidden_size=[32, 32] if representation == "Basic_Identical" else [32],
        activation="relu",
        activation_action="tanh",
        parallels=2,
        buffer_size=200,
        batch_size=16,
        learning_rate_actor=3e-4,
        learning_rate_critic=3e-4,
        gamma=0.98,
        alpha=alpha,
        use_automatic_entropy_tuning=use_automatic_entropy_tuning,
        tau=0.05,
        n_critics=n_critics,
        n_quantiles=n_quantiles,
        top_quantiles_to_drop_per_net=top_quantiles_to_drop_per_net,
        quantile_huber_kappa=1.0,
        training_frequency=1,
        running_steps=200,
        start_training=16,
        use_grad_clip=False,
        grad_clip_norm=0.5,
        use_actions_mask=False,
        use_obsnorm=False,
        use_rewnorm=False,
        obsnorm_range=5,
        rewnorm_range=5,
        render=False,
        render_mode="rgb_array",
        fps=50,
        logger="tensorboard",
        log_dir=os.path.join(tmpdir, "logs"),
        model_dir=os.path.join(tmpdir, "models"),
        eval_interval=100,
        test_episode=2,
    )


def _make_fake_samples(obs_dim: int, act_dim: int, batch_size: int = 16, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.standard_normal((batch_size, obs_dim)).astype(np.float32),
        "actions": rng.uniform(-1.0, 1.0, size=(batch_size, act_dim)).astype(np.float32),
        "obs_next": rng.standard_normal((batch_size, obs_dim)).astype(np.float32),
        "rewards": rng.standard_normal((batch_size,)).astype(np.float32),
        "terminals": np.zeros((batch_size,), dtype=np.float32),
    }


class TestTQCUnit(unittest.TestCase):
    def test_registries_and_yaml_configs(self):
        self.assertIs(REGISTRY_Agents["TQC"], TQC_Agent)
        self.assertIs(REGISTRY_Learners["TQC_Learner"], TQC_Learner)

        for env, env_id in [
            ("classic_control", "Pendulum-v1"),
            ("box2d", "BipedalWalker-v3"),
            ("mujoco", "Ant-v4"),
        ]:
            cfg = get_arguments(algo="tqc", env=env, env_id=env_id)
            self.assertEqual(cfg.agent, "TQC")
            self.assertEqual(cfg.learner, "TQC_Learner")
            self.assertEqual(cfg.n_critics, 5)
            self.assertEqual(cfg.n_quantiles, 25)
            self.assertEqual(cfg.top_quantiles_to_drop_per_net, 2)

    def test_discrete_action_space_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
            act_space = gym.spaces.Discrete(2)
            cfg = _make_tqc_config(tmpdir)
            with self.assertRaises(NotImplementedError):
                TQC_Agent(config=cfg, envs=None, observation_space=obs_space, action_space=act_space)

    def test_quantile_huber_loss_math_and_validation(self):
        # Zero loss when predictions and targets coincide.
        preds_zero = torch.full((4, 3, 5), 2.0)
        targets_zero = torch.full((4, 6), 2.0)
        self.assertAlmostEqual(quantile_huber_loss(preds_zero, targets_zero).item(), 0.0, places=6)

        # Asymmetric weighting for M=2 quantiles (tau = [0.25, 0.75]):
        # Overestimation (delta = -0.5 < 0) penalizes tau=0.25 by 0.75 and tau=0.75 by 0.25 -> mean weight 0.5.
        # Underestimation (delta = +0.5 > 0) penalizes tau=0.25 by 0.25 and tau=0.75 by 0.75 -> mean weight 0.5.
        # On a single quantile index check: lower quantile penalizes overestimation more than underestimation.
        target = torch.zeros((2, 1))
        low_tau_over = torch.tensor([[[-0.5, 0.0]], [[-0.5, 0.0]]])  # delta = +0.5 at idx 0
        low_tau_under = torch.tensor([[[0.5, 0.0]], [[0.5, 0.0]]])  # delta = -0.5 at idx 0
        loss_pos_delta = quantile_huber_loss(low_tau_over, target, kappa=1.0).item()
        loss_neg_delta = quantile_huber_loss(low_tau_under, target, kappa=1.0).item()
        self.assertGreater(loss_neg_delta, loss_pos_delta)

        with self.assertRaises(ValueError):
            quantile_huber_loss(torch.zeros((2, 3)), target)
        with self.assertRaises(ValueError):
            quantile_huber_loss(preds_zero, torch.zeros((4, 2, 2)))
        with self.assertRaises(ValueError):
            quantile_huber_loss(preds_zero, targets_zero, kappa=0.0)

    def test_quantile_shapes_truncation_and_updates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
            act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
            cfg = _make_tqc_config(tmpdir, n_critics=3, n_quantiles=5, top_quantiles_to_drop_per_net=2)
            agent = TQC_Agent(config=cfg, envs=None, observation_space=obs_space, action_space=act_space)
            try:
                obs_t = torch.randn(8, 4)
                act_t = torch.randn(8, 2)
                quantiles = agent.model.Qaction(obs_t, act_t)
                self.assertEqual(quantiles.shape, (8, 3, 5))
                self.assertEqual(agent.learner.n_target_quantiles, 3 * (5 - 2))

                # Deterministic evaluation mode should be reproducible.
                obs_np = np.zeros((2, 4), dtype=np.float32)
                a1 = agent.get_actions(obs_np, test_mode=True).env_actions
                a2 = agent.get_actions(obs_np, test_mode=True).env_actions
                self.assertTrue(torch.allclose(a1, a2))
                self.assertTrue(torch.all(torch.abs(a1) <= 1.0))

                # Verify update step updates actor, critic, target_critic, and log_alpha cleanly.
                samples = _make_fake_samples(obs_dim=4, act_dim=2, batch_size=16)

                actor_before = [p.detach().clone() for p in agent.model.actor.parameters()]
                critic_before = [p.detach().clone() for p in agent.model.critic.parameters()]
                target_before = [p.detach().clone() for p in agent.model.target_critic.parameters()]
                log_alpha_before = agent.learner.log_alpha.detach().clone()

                info = agent.learner.update(**samples)
                for key in ("Qloss", "Ploss", "Qvalue", "alpha_loss", "alpha", "actor_lr", "critic_lr"):
                    self.assertIn(key, info)
                    self.assertTrue(np.isfinite(info[key]))

                actor_changed = any(not torch.equal(a, b) for a, b in zip(actor_before, agent.model.actor.parameters()))
                critic_changed = any(not torch.equal(a, b) for a, b in zip(critic_before, agent.model.critic.parameters()))
                target_changed = any(not torch.equal(a, b) for a, b in zip(target_before, agent.model.target_critic.parameters()))
                self.assertTrue(actor_changed)
                self.assertTrue(critic_changed)
                self.assertTrue(target_changed)
                self.assertFalse(torch.equal(log_alpha_before, agent.learner.log_alpha))
                for p in agent.model.target_critic.parameters():
                    self.assertFalse(p.requires_grad)

                # Compare truncated target mean vs untruncated target mean directly.
                next_obs = torch.as_tensor(samples["obs_next"], dtype=torch.float32)
                with torch.no_grad():
                    _, t_quantiles = agent.model.Qtarget(next_obs)
                    sorted_q, _ = torch.sort(t_quantiles.reshape(16, -1), dim=-1)
                    truncated_mean = sorted_q[:, :agent.learner.n_target_quantiles].mean()
                    full_mean = sorted_q.mean()
                    self.assertLessEqual(truncated_mean.item(), full_mean.item() + 1e-6)
            finally:
                agent.finish()

    def test_fixed_alpha_mode_and_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
            act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
            cfg = _make_tqc_config(tmpdir, use_automatic_entropy_tuning=False, alpha=0.15)
            cfg.use_obsnorm = True
            agent_a = TQC_Agent(config=cfg, envs=None, observation_space=obs_space, action_space=act_space)
            agent_b = TQC_Agent(config=cfg, envs=None, observation_space=obs_space, action_space=act_space)
            try:
                samples = _make_fake_samples(obs_dim=3, act_dim=1, batch_size=16)
                agent_a.obs_rms.update(samples["obs"])
                info = agent_a.learner.update(**samples)
                self.assertNotIn("alpha", info)
                self.assertAlmostEqual(agent_a.learner.alpha, 0.15, places=6)

                save_dir = os.path.join(tmpdir, "ckpt")
                agent_a.save_model(model_name="tqc_ckpt", model_path=save_dir)
                agent_b.load_model(path=save_dir, model="tqc_ckpt")
                for pa, pb in zip(agent_a.model.parameters(), agent_b.model.parameters()):
                    self.assertTrue(torch.allclose(pa, pb))
                self.assertTrue(np.allclose(agent_a.obs_rms.mean, agent_b.obs_rms.mean))
            finally:
                agent_a.finish()
                agent_b.finish()

    def test_runner_smoke_pendulum(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            parser_args = Namespace(
                dl_toolbox="torch",
                device="cpu",
                parallels=2,
                buffer_size=100,
                batch_size=16,
                n_critics=3,
                n_quantiles=5,
                top_quantiles_to_drop_per_net=1,
                start_training=20,
                running_steps=64,
                eval_interval=32,
                test_episode=2,
                render=False,
                log_dir=os.path.join(tmpdir, "logs"),
                model_dir=os.path.join(tmpdir, "models"),
            )
            runner = get_runner(algo="tqc", env="classic_control", env_id="Pendulum-v1", parser_args=parser_args)
            runner.run(mode="train", running_steps=64)


if __name__ == "__main__":
    unittest.main()
