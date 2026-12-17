import os
from argparse import Namespace
from unittest import TestCase
import numpy as np
import torch
from gymnasium import spaces

from xuance.common import get_arguments
from xuance.environment import NativeVecEnv, make_envs, REGISTRY_ENV
from xuance.torch.agents import PPO_Agent
from xuance.torch.utils import TensorEnvWrapper, TensorOnPolicyBuffer


class _MockTensorNativeEnv(NativeVecEnv):
    """Fast Genesis-free GPU/CPU tensor NativeVecEnv used to verify XuanCe's zero-copy PPO pipeline."""

    def __init__(self, config: Namespace):
        self.config = config
        num_envs = int(getattr(config, "parallels", 4))
        self.max_episode_steps = int(getattr(config, "max_episode_steps", 8))
        req_dev = str(getattr(config, "device", "cpu"))
        self.sim_device = torch.device(req_dev if ("cuda" in req_dev and torch.cuda.is_available()) else "cpu")
        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        act_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        super().__init__(num_envs, obs_space, act_space)
        self.is_tensor_env = True
        self.buf_obs = torch.zeros((num_envs, 6), dtype=torch.float32, device=self.sim_device)
        self._steps = torch.zeros((num_envs,), dtype=torch.int64, device=self.sim_device)
        self._scores = torch.zeros((num_envs,), dtype=torch.float32, device=self.sim_device)
        self.last_action_was_tensor = False
        self.closed_count = 0

    def reset(self):
        self._steps.zero_()
        self._scores.zero_()
        self.buf_obs.uniform_(-0.2, 0.2)
        infos = [{"episode_step": 0, "episode_score": 0.0} for _ in range(self.num_envs)]
        return self.buf_obs.clone(), infos

    def step_wait(self):
        self.last_action_was_tensor = isinstance(self.actions, torch.Tensor)
        act = (
            self.actions.to(device=self.sim_device, dtype=torch.float32)
            if isinstance(self.actions, torch.Tensor)
            else torch.as_tensor(np.asarray(self.actions), dtype=torch.float32, device=self.sim_device)
        )
        self._steps += 1
        rewards = 1.0 - 0.1 * torch.sum(act * act, dim=-1)
        self._scores += rewards
        terminated = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.sim_device)
        if self.num_envs > 1:
            terminated[0] = (self._steps[0] % 3) == 0
        truncated = (self._steps >= self.max_episode_steps) & (~terminated)
        obs_next = torch.randn((self.num_envs, 6), dtype=torch.float32, device=self.sim_device)

        done_ids = torch.nonzero(terminated | truncated, as_tuple=False).flatten()
        infos = [{"episode_step": int(self._steps[i].item()), "episode_score": float(self._scores[i].item())}
                 for i in range(self.num_envs)]
        if done_ids.numel() > 0:
            for idx in done_ids.tolist():
                reset_obs = torch.zeros((6,), dtype=torch.float32, device=self.sim_device)
                obs_next_i = reset_obs
                self.buf_obs[idx] = obs_next_i
                infos[idx]["reset_obs"] = obs_next_i
                self._steps[idx] = 0
                self._scores[idx] = 0.0
        else:
            self.buf_obs.copy_(obs_next)
        self.waiting = False
        return obs_next, rewards, terminated, truncated, infos

    def close_extras(self):
        self.closed_count += 1


class TestGenesisHumanoidPipeline(TestCase):
    def test_native_vec_env_dispatch_and_tensor_wrapper(self):
        key = "_MockNativeTensorTest"
        REGISTRY_ENV[key] = _MockTensorNativeEnv
        try:
            cfg = Namespace(
                env_name=key,
                env_id="Mock-v0",
                env_seed=1,
                parallels=4,
                vectorize="NativeVecEnv",
                device="cpu",
                max_episode_steps=5,
            )
            vec_env = make_envs(cfg)
            self.assertIsInstance(vec_env, _MockTensorNativeEnv)
            wrapped = TensorEnvWrapper(vec_env, device="cpu")
            obs, _ = wrapped.reset()
            self.assertIsInstance(obs, torch.Tensor)
            acts = torch.zeros((4, 3), dtype=torch.float32)
            next_obs, rew, term, trunc, infos = wrapped.step(acts)
            self.assertTrue(vec_env.last_action_was_tensor)
            self.assertEqual(next_obs.shape, (4, 6))
            self.assertEqual(rew.shape, (4,))
            self.assertEqual(term.dtype, torch.bool)
            wrapped.close()
            self.assertEqual(vec_env.closed_count, 1)
        finally:
            REGISTRY_ENV.pop(key, None)

    def test_finish_all_paths_matches_per_env_gae(self):
        obs_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        act_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        n_envs, horizon = 6, 8

        buf_vec = TensorOnPolicyBuffer(
            obs_space, act_space, {"old_logp": ()}, n_envs, horizon,
            use_gae=True, use_advnorm=False, gamma=0.99, gae_lam=0.95, device=torch.device("cpu")
        )
        buf_ref = TensorOnPolicyBuffer(
            obs_space, act_space, {"old_logp": ()}, n_envs, horizon,
            use_gae=True, use_advnorm=False, gamma=0.99, gae_lam=0.95, device=torch.device("cpu")
        )

        torch.manual_seed(7)
        for t in range(horizon):
            obs = torch.randn(n_envs, 4)
            acts = torch.randn(n_envs, 2)
            rews = torch.randn(n_envs)
            vals = torch.randn(n_envs)
            terms = torch.zeros(n_envs)
            if t == 3:
                terms[2] = 1.0
            aux = {"old_logp": torch.randn(n_envs)}
            buf_vec.store(obs, acts, rews, vals, terms, aux)
            buf_ref.store(obs, acts, rews, vals, terms, aux)

        # Simulate mid-horizon episode reset on env 1
        buf_vec.finish_path(torch.tensor(0.4), 1)
        buf_ref.finish_path(torch.tensor(0.4), 1)
        # Re-sync start_ids only on env 1 after step 4
        buf_vec.start_ids[1] = 4
        buf_ref.start_ids[1] = 4

        next_vals = torch.randn(n_envs)
        final_terms = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 0.0])

        buf_vec.finish_all_paths(next_vals, final_terms)
        for i in range(n_envs):
            buf_ref.finish_path(0.0 if final_terms[i] else next_vals[i], i)

        self.assertTrue(torch.allclose(buf_vec.advantages, buf_ref.advantages, atol=1e-5))
        self.assertTrue(torch.allclose(buf_vec.returns, buf_ref.returns, atol=1e-5))

    def test_ppo_agent_with_tensor_native_env_and_save_load(self):
        import tempfile
        key = "_MockNativePPOTest"
        REGISTRY_ENV[key] = _MockTensorNativeEnv
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                for n_envs in (4, 40):
                    cfg = get_arguments("ppo", "genesis_humanoid", "UnitreeG1-RunPush-v0")
                    cfg.env_name = key
                    cfg.env_id = "Mock-v0"
                    cfg.parallels = n_envs
                    cfg.horizon_size = 4
                    cfg.n_epochs = 2
                    cfg.n_minibatch = 2
                    cfg.running_steps = n_envs * 8
                    cfg.max_episode_steps = 5
                    cfg.device = "cuda:0" if torch.cuda.is_available() else "cpu"
                    cfg.log_dir = os.path.join(tmpdir, f"logs_{n_envs}")
                    cfg.model_dir = os.path.join(tmpdir, f"models_{n_envs}")

                    envs = make_envs(cfg)
                    agent = PPO_Agent(cfg, envs)
                    info = agent.train(train_steps=8)
                    self.assertIn("actor_loss", info)
                    if n_envs > 32:
                        self.assertIn("Train-Episode-Rewards/rank_0/mean", info)

                    agent.save_model("test_model", model_path=cfg.model_dir)
                    agent.load_model(cfg.model_dir, model="test_model")

                    test_envs = make_envs(cfg)
                    scores = agent.test(test_episodes=2, test_envs=test_envs, close_envs=True)
                    self.assertGreaterEqual(len(scores), 2)

                    eval_agent = PPO_Agent(
                        cfg,
                        envs=None,
                        observation_space=envs.observation_space,
                        action_space=envs.action_space,
                    )
                    eval_agent.finish()
                    envs.close()
                    agent.finish()
        finally:
            REGISTRY_ENV.pop(key, None)

    def test_genesis_humanoid_config_loads(self):
        for env_id in ("UnitreeG1-RunPush-v0", "UnitreeG1-Backflip-v0"):
            cfg = get_arguments("ppo", "genesis_humanoid", env_id)
            self.assertEqual(cfg.env_name, "GenesisHumanoid")
            self.assertEqual(cfg.env_id, env_id)
            self.assertEqual(cfg.vectorize, "NativeVecEnv")
            self.assertTrue(cfg.use_tensor_memory)
