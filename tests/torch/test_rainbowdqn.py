import os
import tempfile
import unittest
from argparse import Namespace

import gymnasium as gym
import numpy as np
import torch

from xuance import get_runner
from xuance.common import PerNStepOffPolicyBuffer, PerNStepOffPolicyBuffer_Atari, get_arguments
from xuance.torch.agents import REGISTRY_Agents, RainbowDQN_Agent
from xuance.torch.learners import REGISTRY_Learners, RainbowDQN_Learner
from xuance.torch.learners.qlearning_family.rainbowdqn_learner import project_distribution
from xuance.torch.rl_models.architectures import RainbowDeepQNetwork
from xuance.torch.rl_models.heads import RainbowQValueHead
from xuance.torch.rl_models.modules import NoisyLinear
from xuance.torch.rl_models.representations import Basic_CNN, Basic_MLP


def _make_rainbow_config(tmpdir: str,
                         representation: str = "Basic_MLP",
                         sync_frequency: int = 2,
                         n_step: int = 3,
                         batch_size: int = 16,
                         buffer_size: int = 200,
                         parallels: int = 2) -> Namespace:
    is_cnn = representation == "Basic_CNN"
    return Namespace(
        agent="RainbowDQN",
        dl_toolbox="torch",
        device="cpu",
        distributed_training=False,
        seed=1,
        env_name="Atari" if is_cnn else "Classic Control",
        env_id="ALE/Breakout-v5" if is_cnn else "CartPole-v1",
        env_seed=1,
        vectorize="Dummy_Atari" if is_cnn else "DummyVecEnv",
        representation=representation,
        policy="Rainbow_Q_network",
        learner="RainbowDQN_Learner",
        runner="DRL",
        representation_hidden_size=None if is_cnn else [32],
        filters=[8, 16] if is_cnn else None,
        kernels=[4, 3] if is_cnn else None,
        strides=[2, 1] if is_cnn else None,
        q_hidden_size=[32],
        activation="relu",
        parallels=parallels,
        buffer_size=buffer_size,
        batch_size=batch_size,
        learning_rate=1e-3,
        adam_eps=1.5e-4,
        gamma=0.99,
        v_min=-10.0,
        v_max=10.0,
        atom_num=51,
        noisy_std=0.5,
        n_step=n_step,
        PER_alpha=0.5,
        PER_beta0=0.4,
        PER_eps=1e-6,
        sync_frequency=sync_frequency,
        training_frequency=1,
        running_steps=128,
        start_training=16,
        n_epochs=1,
        use_grad_clip=True,
        grad_clip_norm=10.0,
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
        eval_interval=64,
        test_episode=2,
    )


class TestRainbowDQNUnit(unittest.TestCase):
    def test_registries(self):
        self.assertIs(REGISTRY_Agents["RainbowDQN"], RainbowDQN_Agent)
        self.assertIs(REGISTRY_Learners["RainbowDQN_Learner"], RainbowDQN_Learner)

    def test_noisy_linear_train_eval_and_grad(self):
        torch.manual_seed(0)
        layer = NoisyLinear(8, 4, std_init=0.5)
        x = torch.randn(5, 8)

        layer.train()
        out_a = layer(x)
        layer.reset_noise()
        out_b = layer(x)
        self.assertFalse(torch.allclose(out_a, out_b))

        layer.eval()
        out_eval_1 = layer(x)
        layer.reset_noise()
        out_eval_2 = layer(x)
        expected = torch.nn.functional.linear(x, layer.weight_mu, layer.bias_mu)
        self.assertTrue(torch.allclose(out_eval_1, expected))
        self.assertTrue(torch.allclose(out_eval_2, expected))

        layer.train()
        loss = layer(x).pow(2).mean()
        loss.backward()
        for param_name in ("weight_mu", "weight_sigma", "bias_mu", "bias_sigma"):
            grad = getattr(layer, param_name).grad
            self.assertIsNotNone(grad)
            self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_rainbow_head_and_network(self):
        torch.manual_seed(1)
        head = RainbowQValueHead(
            feature_dim=16,
            hidden_size=[32],
            n_actions=3,
            atom_num=11,
            noisy_std=0.5,
            activation=torch.nn.ReLU,
        )
        features = torch.randn(4, 16)
        probs, log_probs = head(features, return_log_probs=True)
        self.assertEqual(probs.shape, (4, 3, 11))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(4, 3), atol=1e-5))
        self.assertTrue(torch.allclose(log_probs.exp(), probs, atol=1e-5))

        rep = Basic_MLP(input_shape=(4,), hidden_sizes=[16], activation=torch.nn.ReLU)
        net = RainbowDeepQNetwork(
            representation=rep,
            hidden_size=[16],
            action_space=gym.spaces.Discrete(3),
            atom_num=11,
            v_min=-5.0,
            v_max=5.0,
            activation=torch.nn.ReLU,
        )
        obs = torch.randn(2, 4)
        avail = torch.tensor([[1, 0, 0], [0, 0, 1]], dtype=torch.float32)
        out = net(obs, avail_actions=avail)
        self.assertEqual(out.actions.tolist(), [0, 2])
        target_out = net.target(obs, avail_actions=avail)
        self.assertEqual(target_out.actions.tolist(), [0, 2])

        with torch.no_grad():
            for p in net.eval_Z_head.parameters():
                p.add_(1.0)
        self.assertFalse(
            all(
                torch.allclose(ep, tp)
                for ep, tp in zip(net.eval_Z_head.parameters(), net.target_Z_head.parameters())
            )
        )
        net.copy_target()
        for ep, tp in zip(net.eval_Z_head.parameters(), net.target_Z_head.parameters()):
            self.assertTrue(torch.allclose(ep, tp))

    def test_project_distribution_edge_cases(self):
        supports = torch.linspace(-2.0, 2.0, 5)  # [-2, -1, 0, 1, 2], delta_z = 1.0
        delta_z = 1.0
        next_dist = torch.tensor([
            [0.0, 0.0, 1.0, 0.0, 0.0],  # atom 0.0
            [0.5, 0.0, 0.0, 0.0, 0.5],  # atoms -2.0 and +2.0
            [0.0, 0.5, 0.5, 0.0, 0.0],
            [0.2, 0.3, 0.3, 0.1, 0.1],
        ])
        rewards = torch.tensor([-10.0, 10.0, 0.0, 0.5])
        terminals = torch.tensor([0.0, 0.0, 0.0, 1.0])
        discounts = torch.tensor([0.9, 0.9, 1.0, 0.729])

        proj = project_distribution(
            next_dist=next_dist,
            rewards=rewards,
            terminals=terminals,
            discounts=discounts,
            supports=supports,
            v_min=-2.0,
            v_max=2.0,
            delta_z=delta_z,
        )
        self.assertTrue(torch.allclose(proj.sum(dim=-1), torch.ones(4), atol=1e-6))
        self.assertTrue(torch.allclose(proj[0], torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])))
        self.assertTrue(torch.allclose(proj[1], torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0])))
        self.assertTrue(torch.allclose(proj[2], torch.tensor([0.0, 0.5, 0.5, 0.0, 0.0])))
        self.assertTrue(torch.allclose(proj[3], torch.tensor([0.0, 0.0, 0.5, 0.5, 0.0])))

    def test_per_nstep_buffer_returns_flushing_and_is_weights(self):
        obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        act_space = gym.spaces.Discrete(3)
        gamma = 0.5
        buf = PerNStepOffPolicyBuffer(
            observation_space=obs_space,
            action_space=act_space,
            auxiliary_shape=None,
            n_envs=3,
            buffer_size=60,
            batch_size=8,
            alpha=0.6,
            n_step=3,
            gamma=gamma,
            priority_eps=1e-6,
        )

        # Feed 4 steps for env 0 (terminates at step 2 -> no cross-episode leak into step 3),
        # 2 steps for env 1 (truncated at step 1), and 4 steps for env 2 (no termination).
        for step in range(4):
            obs = np.array([[step, 0.0], [step, 1.0], [step, 2.0]], dtype=np.float32)
            next_obs = obs + 10.0
            acts = np.array([step % 3, (step + 1) % 3, (step + 2) % 3], dtype=np.int64)
            rews = np.array([float(step + 1), float((step + 1) * 2), float((step + 1) * 3)], dtype=np.float32)
            terms = np.array([step == 2, False, False], dtype=bool)
            truncs = np.array([False, step == 1, False], dtype=bool)
            buf.store(obs, acts, rews, terms, next_obs, truncations=truncs)

        # Stored transitions in insertion order:
        # step 1 (env 1 truncated): flushed [0,1] -> idx 0, [1] -> idx 1; steps 2,3 remain in deque
        # step 2 (env 0 terminated): flushed [0,1,2] -> idx 2, [1,2] -> idx 3, [2] -> idx 4; step 3 remains in deque
        # step 2..3 (env 2 running): pushed [0,1,2] -> idx 5, [1,2,3] -> idx 6
        self.assertEqual(buf.size, 7)

        # Verify exact n-step returns, terminals & discounts recorded in flat arrays.
        # Entry 0 (env 1, truncated at step 1, steps 0..1): 2 + 0.5*4 = 4.0, terminal=0.0, discount=0.25
        self.assertAlmostEqual(float(buf.rewards[0]), 4.0, places=6)
        self.assertEqual(float(buf.terminals[0]), 0.0)
        self.assertAlmostEqual(float(buf.discounts[0]), 0.25, places=6)
        # Entry 1 (env 1, step 1 only): reward=4.0, terminal=0.0, discount=0.5
        self.assertAlmostEqual(float(buf.rewards[1]), 4.0, places=6)
        self.assertAlmostEqual(float(buf.discounts[1]), 0.5, places=6)
        # Entry 2 (env 0, steps 0..2): 1 + 0.5*2 + 0.25*3 = 2.75, terminal=1.0, discount=0.125
        self.assertAlmostEqual(float(buf.rewards[2]), 2.75, places=6)
        self.assertEqual(float(buf.terminals[2]), 1.0)
        self.assertAlmostEqual(float(buf.discounts[2]), 0.125, places=6)
        # Entry 3 (env 0, steps 1..2): 2 + 0.5*3 = 3.5, terminal=1.0, discount=0.25
        self.assertAlmostEqual(float(buf.rewards[3]), 3.5, places=6)
        self.assertAlmostEqual(float(buf.discounts[3]), 0.25, places=6)
        # Entry 5 (env 2, steps 0..2): 3 + 0.5*6 + 0.25*9 = 8.25, terminal=0.0, discount=0.125
        self.assertAlmostEqual(float(buf.rewards[5]), 8.25, places=6)
        self.assertEqual(float(buf.terminals[5]), 0.0)
        self.assertAlmostEqual(float(buf.discounts[5]), 0.125, places=6)

        batch = buf.sample(beta=0.4)
        self.assertEqual(batch["obs"].shape, (8, 2))
        self.assertEqual(batch["actions"].shape, (8,))
        self.assertTrue(np.all((batch["weights"] > 0.0) & (batch["weights"] <= 1.0 + 1e-6)))

        # Updating priority of index 3 high should bias subsequent samples toward index 3.
        buf.update_priorities(np.arange(buf.size), np.array([0.01] * 3 + [100.0] + [0.01] * 3))
        sampled_indices = buf.sample(beta=0.4, batch_size=64)["indices"]
        self.assertGreater(np.sum(sampled_indices == 3), 32)

        atari_space = gym.spaces.Box(low=0, high=255, shape=(84, 84, 4), dtype=np.uint8)
        atari_buf = PerNStepOffPolicyBuffer_Atari(
            observation_space=atari_space,
            action_space=act_space,
            auxiliary_shape=None,
            n_envs=2,
            buffer_size=16,
            batch_size=4,
            n_step=3,
        )
        self.assertEqual(atari_buf.observations.dtype, np.uint8)
        self.assertEqual(atari_buf.next_observations.dtype, np.uint8)

    def test_learner_update_double_dqn_and_target_sync(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
            act_space = gym.spaces.Discrete(2)
            cfg = _make_rainbow_config(tmpdir, sync_frequency=2, batch_size=8)
            agent = RainbowDQN_Agent(config=cfg, envs=None, observation_space=obs_space, action_space=act_space)
            try:
                rng = np.random.default_rng(7)
                samples = {
                    "obs": rng.standard_normal((8, 4)).astype(np.float32),
                    "actions": rng.integers(0, 2, size=(8,), dtype=np.int64),
                    "obs_next": rng.standard_normal((8, 4)).astype(np.float32),
                    "rewards": rng.standard_normal((8,)).astype(np.float32),
                    "terminals": np.zeros((8,), dtype=np.float32),
                    "discounts": np.full((8,), 0.99 ** 3, dtype=np.float32),
                    "weights": np.ones((8,), dtype=np.float32),
                }
                initial_target = [p.clone() for p in agent.model.target_Z_head.parameters()]

                priorities_1, info_1 = agent.learner.update(**samples)
                self.assertEqual(priorities_1.shape, (8,))
                self.assertTrue(np.all(np.isfinite(priorities_1)) and np.all(priorities_1 >= 0.0))
                self.assertTrue(np.isfinite(info_1["Qloss"]))
                # Step 1 < sync_frequency=2 -> target should NOT sync yet.
                self.assertTrue(
                    all(torch.allclose(p0, p1) for p0, p1 in zip(initial_target, agent.model.target_Z_head.parameters()))
                )

                # Step 2 == sync_frequency=2 -> target MUST sync with online network.
                agent.learner.update(**samples)
                for ep, tp in zip(agent.model.eval_Z_head.parameters(), agent.model.target_Z_head.parameters()):
                    self.assertTrue(torch.allclose(ep, tp))
            finally:
                agent.finish()

    def test_save_load_and_eval_determinism(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
            act_space = gym.spaces.Discrete(2)
            cfg = _make_rainbow_config(tmpdir, batch_size=8)
            agent_a = RainbowDQN_Agent(config=cfg, envs=None, observation_space=obs_space, action_space=act_space)
            agent_b = RainbowDQN_Agent(config=cfg, envs=None, observation_space=obs_space, action_space=act_space)
            try:
                obs = np.ones((4, 4), dtype=np.float32)
                agent_a.obs_rms.update(obs)
                samples = {
                    "obs": np.random.randn(8, 4).astype(np.float32),
                    "actions": np.random.randint(0, 2, size=(8,), dtype=np.int64),
                    "obs_next": np.random.randn(8, 4).astype(np.float32),
                    "rewards": np.random.randn(8).astype(np.float32),
                    "terminals": np.zeros((8,), dtype=np.float32),
                }
                agent_a.learner.update(**samples)
                save_dir = os.path.join(tmpdir, "ckpt")
                agent_a.save_model(model_name="rainbow_ckpt", model_path=save_dir)
                agent_b.load_model(path=save_dir, model="rainbow_ckpt")

                for pa, pb in zip(agent_a.model.parameters(), agent_b.model.parameters()):
                    self.assertTrue(torch.allclose(pa, pb))

                act_1 = agent_b.get_actions(obs, test_mode=True).env_actions
                act_2 = agent_b.get_actions(obs, test_mode=True).env_actions
                self.assertTrue(np.array_equal(act_1, act_2))
            finally:
                agent_a.finish()
                agent_b.finish()

    def test_atari_cnn_pipeline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            obs_space = gym.spaces.Box(low=0, high=255, shape=(84, 84, 4), dtype=np.uint8)
            act_space = gym.spaces.Discrete(4)
            cfg = _make_rainbow_config(tmpdir, representation="Basic_CNN", batch_size=4, buffer_size=32, parallels=2)
            agent = RainbowDQN_Agent(config=cfg, envs=None, observation_space=obs_space, action_space=act_space)
            try:
                self.assertIsInstance(agent.model.representation, Basic_CNN)
                self.assertIsInstance(agent.memory, PerNStepOffPolicyBuffer_Atari)
                rng = np.random.default_rng(123)
                for _ in range(6):
                    obs = rng.integers(0, 256, size=(2, 84, 84, 4), dtype=np.uint8)
                    next_obs = rng.integers(0, 256, size=(2, 84, 84, 4), dtype=np.uint8)
                    acts = rng.integers(0, 4, size=(2,), dtype=np.int64)
                    rews = rng.standard_normal((2,)).astype(np.float32)
                    terms = np.zeros((2,), dtype=bool)
                    agent.memory.store(obs, acts, rews, terms, next_obs)

                samples = agent.memory.sample(beta=0.4)
                self.assertEqual(samples["obs"].dtype, np.uint8)
                priorities, info = agent.learner.update(**samples)
                agent.memory.update_priorities(samples["indices"], priorities)
                self.assertTrue(np.isfinite(info["Qloss"]))
            finally:
                agent.finish()

    def test_runner_smoke_train_benchmark_and_config_loading(self):
        for env_name, env_id in [
            ("classic_control", "CartPole-v1"),
            ("classic_control", "Acrobot-v1"),
            ("classic_control", "MountainCar-v0"),
            ("box2d", "LunarLander-v3"),
            ("box2d", "CarRacing-v3"),
            ("atari", "ALE/Breakout-v5"),
        ]:
            cfg = get_arguments(algo="rainbow", env=env_name, env_id=env_id)
            self.assertEqual(cfg.agent, "RainbowDQN")
            self.assertEqual(cfg.learner, "RainbowDQN_Learner")

        for mode in ("train", "benchmark"):
            with tempfile.TemporaryDirectory() as tmpdir:
                parser_args = Namespace(
                    dl_toolbox="torch",
                    device="cpu",
                    parallels=2,
                    buffer_size=128,
                    batch_size=16,
                    start_training=16,
                    running_steps=128,
                    eval_interval=64,
                    test_episode=2,
                    render=False,
                    log_dir=os.path.join(tmpdir, "logs"),
                    model_dir=os.path.join(tmpdir, "models"),
                    result_dir=os.path.join(tmpdir, "results"),
                )
                runner = get_runner(algo="rainbow", env="classic_control", env_id="CartPole-v1", parser_args=parser_args)
                runner.run(mode=mode, running_steps=128, eval_interval=64)


if __name__ == "__main__":
    unittest.main()
